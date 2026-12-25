#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod core;
mod dpapi;
mod gesture;
mod img_ops;
mod overlay;
mod settings;
mod vision;

use crate::core::{
    FaceGallery, FrameFaceSummary, PresenceState, PresenceStateMachine, StateSnapshot,
};
use crate::gesture::{GestureSmoother, HandDetection, HandGesture, HAND_CONNECTIONS};
use crate::img_ops::{assess_face_quality, RgbFrame};
use crate::overlay::OverlayController;
use crate::settings::{app_data_dir, AppSettings, PerfMode, PrivacyEffect};
use crate::vision::VisionEngine;

use eframe::egui::{self, Color32, ColorImage, CornerRadius, Pos2, Rect, RichText, Stroke, TextureHandle, Vec2};
use global_hotkey::{hotkey::{Code, HotKey, Modifiers}, GlobalHotKeyEvent, GlobalHotKeyManager};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution};
use nokhwa::Camera;
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn log_diag(msg: &str) {
    let path = app_data_dir().join("rust_debug.log");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{}", msg);
    }
}
use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, TrayIconBuilder};

const ENROLL_STEPS: &[&str] = &[
    "1. Neutral expression — look straight ahead",
    "2. Big natural smile",
    "3. Serious / frown expression",
    "4. Open mouth (talking expression)",
    "5. Turn head slightly LEFT",
    "6. Turn head slightly RIGHT",
    "7. Tilt head slightly UP",
    "8. Tilt head slightly DOWN (or diff. lighting)",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Monitor,
    Register,
    Effects,
    Settings,
}

#[derive(Clone)]
struct FaceOverlayBox {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    is_owner: bool,
    score: f32,
}

struct SharedState {
    settings: AppSettings,
    gallery: FaceGallery,
    paused: bool,
    preview_overlay: bool,
    want_camera_frame: bool,
    capture_requested: bool,
    reload_camera: bool,
    reset_sm: bool,

    // Live vision outputs
    engine_status: String,
    hands_available: bool,
    snapshot: StateSnapshot,
    frame_rgb: Option<RgbFrame>,
    frame_seq: u64,
    faces: Vec<FaceOverlayBox>,
    hands: Vec<HandDetection>,
    enroll_quality: (bool, f32, String),
    captured_samples: Vec<Vec<f32>>,
    captured_msg: String,
    should_quit: bool,
}

impl SharedState {
    fn new(settings: AppSettings, gallery: FaceGallery) -> Self {
        let init_snap = PresenceStateMachine::new().mark_camera_unavailable(0.0, &AppSettings { fail_closed_on_camera_error: false, ..settings.clone() }, "Initializing vision engine…");
        Self {
            settings,
            gallery,
            paused: false,
            preview_overlay: false,
            want_camera_frame: true,
            capture_requested: false,
            reload_camera: false,
            reset_sm: false,
            engine_status: "Loading ONNX Runtime & models…".into(),
            hands_available: false,
            snapshot: StateSnapshot {
                state: PresenceState::Initializing,
                privacy_active: false,
                absence_elapsed_sec: 0.0,
                absence_remaining_sec: init_snap.absence_remaining_sec,
                owner_streak: 0,
                total_faces: 0,
                owner_matched: false,
                unknown_count: 0,
                best_score: 0.0,
                active_gesture: HandGesture::None,
                peace_hold_remaining_sec: 0.0,
                gesture_locked: false,
                reason: "Loading models…".into(),
            },
            frame_rgb: None,
            frame_seq: 0,
            faces: Vec::new(),
            hands: Vec::new(),
            enroll_quality: (false, 0.0, "Waiting for webcam…".into()),
            captured_samples: Vec::new(),
            captured_msg: String::new(),
            should_quit: false,
        }
    }
}

fn open_webcam(index: u32) -> Result<Camera, String> {
    let idx = CameraIndex::Index(index);

    // Log available cameras for diagnostics
    if let Ok(devs) = nokhwa::query(nokhwa::utils::ApiBackend::Auto) {
        let names: Vec<String> = devs.iter().map(|d| format!("[{:?}] {}", d.index(), d.human_name())).collect();
        log_diag(&format!("Cameras found: {}", names.join(", ")));
    }

    // First probe the camera's real supported format list so we NEVER pick 1 FPS or unsupported modes
    let mut best_formats: Vec<CameraFormat> = Vec::new();
    if let Ok(mut probe_cam) = Camera::new(idx.clone(), RequestedFormat::new::<RgbFormat>(RequestedFormatType::None)) {
        if let Ok(mut list) = probe_cam.compatible_camera_formats() {
            log_diag(&format!("Compatible formats count: {}", list.len()));
            for f in list.iter().take(12) {
                log_diag(&format!("  avail: {}x{} {:?} @ {}fps", f.resolution().width(), f.resolution().height(), f.format(), f.frame_rate()));
            }
            // Score: strongly prefer fps >= 15, resolution close to 640x480, fast CPU decode (MJPEG/YUYV/NV12)
            list.sort_by_key(|f| {
                let w = f.resolution().width() as i64;
                let h = f.resolution().height() as i64;
                let fps = f.frame_rate() as i64;
                let fps_penalty = if fps >= 24 { 0 } else if fps >= 15 { 200 } else { 100_000 - fps * 1000 };
                let res_penalty = (w - 640).abs() + (h - 480).abs();
                let fmt_penalty = match f.format() {
                    FrameFormat::YUYV => 0,
                    FrameFormat::NV12 => 10,
                    FrameFormat::MJPEG => 20,
                    FrameFormat::RAWRGB | FrameFormat::RAWBGR => 5,
                    FrameFormat::GRAY => 500,
                };
                fps_penalty + res_penalty + fmt_penalty
            });
            best_formats = list.into_iter().take(5).collect();
        }
        drop(probe_cam);
    }

    let mut candidates: Vec<(String, RequestedFormat)> = best_formats
        .into_iter()
        .map(|f| {
            let label = format!("Exact {}x{} {:?} @ {}fps", f.resolution().width(), f.resolution().height(), f.format(), f.frame_rate());
            (label, RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(f)))
        })
        .collect();

    // Safe fallbacks if exact format probe returned empty
    candidates.push(("Closest 640x480 MJPEG 30fps".into(), RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(CameraFormat::new(Resolution::new(640, 480), FrameFormat::MJPEG, 30)))));
    candidates.push(("Camera Default (None)".into(), RequestedFormat::new::<RgbFormat>(RequestedFormatType::None)));

    let mut last_err = String::new();
    for (label, fmt) in candidates {
        match Camera::new(idx.clone(), fmt) {
            Ok(mut cam) => match cam.open_stream() {
                Ok(()) => {
                    log_diag(&format!("Camera {index} opened using '{label}' -> {:?}", cam.camera_format()));
                    return Ok(cam);
                }
                Err(e) => {
                    last_err = format!("{label} open_stream: {e}");
                    log_diag(&format!("Camera {index} {last_err}"));
                }
            },
            Err(e) => {
                last_err = format!("{label} new: {e}");
                log_diag(&format!("Camera {index} {last_err}"));
            }
        }
    }
    Err(if last_err.is_empty() { format!("Unable to open camera {index}") } else { last_err })
}

fn spawn_vision_thread(shared: Arc<Mutex<SharedState>>) {
    thread::spawn(move || {
        log_diag("=== FaceGuard AI Rust v2.0 vision thread starting ===");
        let mut engine = match VisionEngine::new() {
            Ok(e) => {
                log_diag(&format!("VisionEngine loaded OK (hands={})", e.hands_available()));
                e
            }
            Err(err) => {
                log_diag(&format!("VisionEngine FAILED: {err}"));
                let mut st = shared.lock().unwrap();
                st.engine_status = format!("Engine error: {err}");
                st.snapshot.state = PresenceState::CameraUnavailable;
                st.snapshot.reason = err;
                return;
            }
        };

        {
            let mut st = shared.lock().unwrap();
            st.hands_available = engine.hands_available();
            st.engine_status = if engine.hands_available() {
                "Ready (YuNet + SFace + Hand Skeleton 21-joint)".into()
            } else {
                "Ready (YuNet + SFace — hand models missing)".into()
            };
        }

        let mut sm = PresenceStateMachine::new();
        let mut smoother = GestureSmoother::new(3);
        let start = Instant::now();
        let mut cam: Option<Camera> = None;
        let mut current_cam_idx = 0u32;
        let mut last_learn = Instant::now() - Duration::from_secs(10);
        let mut last_hand_check = Instant::now() - Duration::from_secs(10);
        let mut last_hands: Vec<HandDetection> = Vec::new();
        let mut fail_count = 0u32;

        loop {
            let (cfg, gallery_clone, paused, want_frame, capture_now, reload_cam, reset_sm, quit) = {
                let mut st = shared.lock().unwrap();
                let c = st.settings.clone();
                let g = st.gallery.clone();
                let p = st.paused;
                let wf = st.want_camera_frame;
                let cap_now = st.capture_requested;
                st.capture_requested = false;
                let rc = st.reload_camera;
                st.reload_camera = false;
                let rs = st.reset_sm;
                st.reset_sm = false;
                (c, g, p, wf, cap_now, rc, rs, st.should_quit)
            };
            if quit {
                break;
            }
            if reset_sm {
                sm.reset();
            }
            smoother.set_confirm_frames(cfg.gesture_confirm_frames);

            if paused {
                cam = None;
                thread::sleep(Duration::from_millis(200));
                continue;
            }

            if reload_cam || current_cam_idx != cfg.camera_index {
                cam = None;
                current_cam_idx = cfg.camera_index;
            }

            let now = start.elapsed().as_secs_f64();
            if cam.is_none() {
                match open_webcam(current_cam_idx) {
                    Ok(c) => {
                        cam = Some(c);
                    }
                    Err(err) => {
                        let snap = sm.mark_camera_unavailable(now, &cfg, &err);
                        shared.lock().unwrap().snapshot = snap;
                        thread::sleep(Duration::from_millis(1200));
                        continue;
                    }
                }
            }

            let frame_res = cam.as_mut().unwrap().frame();
            let buffer = match frame_res {
                Ok(b) => {
                    fail_count = 0;
                    b
                }
                Err(e) => {
                    fail_count += 1;
                    if fail_count <= 2 {
                        log_diag(&format!("frame() error #{fail_count}: {e}"));
                    }
                    if fail_count >= 6 {
                        cam = None;
                        fail_count = 0;
                        let snap = sm.mark_camera_unavailable(now, &cfg, &format!("Camera stream lost: {e}"));
                        shared.lock().unwrap().snapshot = snap;
                    }
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };

            let img = match buffer.decode_image::<RgbFormat>() {
                Ok(i) => i,
                Err(e) => {
                    log_diag(&format!("decode_image::<RgbFormat> failed (fmt={:?}, res={:?}, len={}): {e}", buffer.source_frame_format(), buffer.resolution(), buffer.buffer().len()));
                    thread::sleep(Duration::from_millis(80));
                    continue;
                }
            };
            let mut rgb = RgbFrame::new(img.width(), img.height(), img.into_raw());
            static LOGGED_FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_FIRST.swap(true, std::sync::atomic::Ordering::Relaxed) {
                log_diag(&format!("First RGB frame decoded OK: {}x{} (fmt={:?})", rgb.width, rgb.height, buffer.source_frame_format()));
            }
            rgb.mirror_horizontal(); // Natural selfie mirror so skeleton matches your left/right!

            // 1. Face detection & recognition
            let detected_faces = engine.detect_faces(&rgb, 0.65);
            let has_tpl = !gallery_clone.is_empty();
            let mut face_overlays = Vec::with_capacity(detected_faces.len());
            let mut best_score = 0.0f32;
            let mut best_idx: Option<usize> = None;
            let mut embeddings: Vec<Option<Vec<f32>>> = Vec::with_capacity(detected_faces.len());

            for (i, f) in detected_faces.iter().enumerate() {
                let emb = if has_tpl || capture_now {
                    engine.embed_face(&rgb, f)
                } else {
                    None
                };
                if has_tpl {
                    if let Some(ref e) = emb {
                        let (fused, _) = gallery_clone.score(e);
                        if fused > best_score {
                            best_score = fused;
                            best_idx = Some(i);
                        }
                    }
                }
                embeddings.push(emb);
            }

            let owner_idx = if has_tpl && best_score >= cfg.confidence_threshold {
                best_idx
            } else {
                None
            };

            let mut unknown_count = 0usize;
            for (i, f) in detected_faces.iter().enumerate() {
                let is_owner = owner_idx == Some(i);
                if !is_owner {
                    unknown_count += 1;
                }
                face_overlays.push(FaceOverlayBox {
                    x: f.bbox[0] / rgb.width as f32,
                    y: f.bbox[1] / rgb.height as f32,
                    w: f.bbox[2] / rgb.width as f32,
                    h: f.bbox[3] / rgb.height as f32,
                    is_owner,
                    score: if is_owner { best_score } else { 0.0 },
                });
            }

            // Quality check for enrollment
            let quality = if detected_faces.len() == 1 {
                assess_face_quality(&rgb, detected_faces[0].bbox)
            } else if detected_faces.is_empty() {
                (false, 0.0, "No face detected — look at camera".into())
            } else {
                (false, 0.0, "Multiple faces — keep only yours in view".into())
            };

            // Enrollment sample capture
            let mut captured_emb: Option<Vec<f32>> = None;
            let mut captured_msg = String::new();
            if capture_now {
                if detected_faces.len() == 1 {
                    if let Some(ref e) = embeddings[0] {
                        captured_emb = Some(e.clone());
                        captured_msg = format!("Captured! Quality: {:.0}%", quality.1);
                    } else {
                        captured_msg = "Failed to extract face features — try again".into();
                    }
                } else {
                    captured_msg = quality.2.clone();
                }
            }

            // Safe anchor-gated adaptive learning
            let mut learned_new = false;
            if cfg.adaptive_learning
                && has_tpl
                && owner_idx.is_some()
                && detected_faces.len() == 1
                && last_learn.elapsed() >= Duration::from_secs(4)
            {
                if let Some(Some(ref emb)) = embeddings.first() {
                    let mut st = shared.lock().unwrap();
                    if st.gallery.maybe_learn(emb, cfg.confidence_threshold) {
                        let _ = st.gallery.save_to_disk();
                        learned_new = true;
                        last_learn = Instant::now();
                    }
                }
            }
            let _ = learned_new;

            // 2. Hand skeleton detection (smart scheduling for Celeron N4020!)
            let run_hands_now = cfg.gestures_enabled
                && engine.hands_available()
                && (want_frame
                    || owner_idx.is_none()
                    || last_hand_check.elapsed() >= Duration::from_millis(500));

            let confirmed_gesture = if run_hands_now {
                last_hands = engine.detect_hands(&rgb);
                last_hand_check = Instant::now();
                let mut raw_g = HandGesture::None;
                for h in &last_hands {
                    if h.gesture == HandGesture::ThumbsDown {
                        raw_g = HandGesture::ThumbsDown;
                        break;
                    }
                    if h.gesture == HandGesture::Peace {
                        raw_g = HandGesture::Peace;
                    }
                }
                smoother.update(raw_g)
            } else if !cfg.gestures_enabled {
                last_hands.clear();
                smoother.update(HandGesture::None)
            } else {
                HandGesture::None
            };

            let summary = FrameFaceSummary {
                total_faces: detected_faces.len(),
                owner_matched: owner_idx.is_some(),
                unknown_count,
                best_score: best_score.max(0.0),
            };
            let snap = sm.step(now, &summary, has_tpl, confirmed_gesture, &cfg);

            // Publish frame & state cleanly
            {
                let mut st = shared.lock().unwrap();
                st.snapshot = snap.clone();
                st.faces = face_overlays;
                st.hands = last_hands.clone();
                st.enroll_quality = quality;
                if let Some(e) = captured_emb {
                    st.captured_samples.push(e);
                }
                if !captured_msg.is_empty() {
                    st.captured_msg = captured_msg;
                }
                if want_frame {
                    // Downscale preview slightly for snappy UI upload
                    let preview = if rgb.width > 480 {
                        let ph = (rgb.height as f32 * (480.0 / rgb.width as f32)).round() as u32;
                        rgb.resize(480, ph.max(120))
                    } else {
                        rgb
                    };
                    st.frame_rgb = Some(preview);
                    st.frame_seq = st.frame_seq.wrapping_add(1);
                }
            }

            // Adaptive CPU-friendly sleep for Celeron N4020
            let sleep_ms = match (cfg.perf_mode, snap.state, want_frame) {
                (_, _, true) => 45,
                (PerfMode::Battery, PresenceState::UserPresent, false) => 380,
                (PerfMode::Battery, _, false) => 200,
                (PerfMode::Balanced, PresenceState::UserPresent, false) => 250,
                (PerfMode::Balanced, _, false) => 120,
                (PerfMode::Responsive, PresenceState::UserPresent, false) => 130,
                (PerfMode::Responsive, _, false) => 75,
            };
            thread::sleep(Duration::from_millis(sleep_ms));
        }
    });
}

fn load_tray_icon() -> Icon {
    let icon_path = VisionEngine::locate_file("icon.png", "assets");
    if let Ok(img) = image::open(icon_path) {
        let rgba = img.resize_exact(32, 32, image::imageops::FilterType::Triangle).to_rgba8();
        if let Ok(ic) = Icon::from_rgba(rgba.into_raw(), 32, 32) {
            return ic;
        }
    }
    let mut fallback = vec![0u8; 16 * 16 * 4];
    for px in fallback.chunks_exact_mut(4) {
        px[0] = 56; px[1] = 189; px[2] = 248; px[3] = 255;
    }
    Icon::from_rgba(fallback, 16, 16).unwrap()
}

struct FaceGuardApp {
    shared: Arc<Mutex<SharedState>>,
    overlay: OverlayController,
    tab: Tab,
    label_input: String,
    cam_tex: Option<TextureHandle>,
    last_frame_seq: u64,
    auto_lock_at: Option<Instant>,
    _hotkey_mgr: Option<GlobalHotKeyManager>,
    _tray: Option<tray_icon::TrayIcon>,
    tray_open_id: Option<tray_icon::menu::MenuId>,
    tray_pause_id: Option<tray_icon::menu::MenuId>,
    tray_preview_id: Option<tray_icon::menu::MenuId>,
    tray_quit_id: Option<tray_icon::menu::MenuId>,
}

impl FaceGuardApp {
    fn new(_cc: &eframe::CreationContext<'_>, shared: Arc<Mutex<SharedState>>) -> Self {
        let label_input = shared.lock().unwrap().gallery.label.clone();

        // Register global emergency hotkey: Ctrl+Alt+Shift+P
        let hotkey_mgr = GlobalHotKeyManager::new().ok();
        if let Some(ref mgr) = hotkey_mgr {
            let hk = HotKey::new(
                Some(Modifiers::CONTROL | Modifiers::ALT | Modifiers::SHIFT),
                Code::KeyP,
            );
            let _ = mgr.register(hk);
        }

        // System tray
        let menu = Menu::new();
        let m_open = MenuItem::new("Open FaceGuard AI", true, None);
        let m_pause = MenuItem::new("Pause / Resume", true, None);
        let m_prev = MenuItem::new("Test Privacy Screen", true, None);
        let m_quit = MenuItem::new("Quit FaceGuard AI", true, None);
        let _ = menu.append_items(&[&m_open, &m_pause, &m_prev, &m_quit]);
        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("FaceGuard AI (Rust)")
            .with_icon(load_tray_icon())
            .build()
            .ok();

        Self {
            shared,
            overlay: OverlayController::spawn(),
            tab: Tab::Monitor,
            label_input,
            cam_tex: None,
            last_frame_seq: 0,
            auto_lock_at: None,
            _hotkey_mgr: hotkey_mgr,
            _tray: tray,
            tray_open_id: Some(m_open.id().clone()),
            tray_pause_id: Some(m_pause.id().clone()),
            tray_preview_id: Some(m_prev.id().clone()),
            tray_quit_id: Some(m_quit.id().clone()),
        }
    }

    fn draw_camera_with_overlays(&self, ui: &mut egui::Ui, size: Vec2, show_skeleton: bool) {
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(10), Color32::from_rgb(7, 11, 22));

        if let Some(ref tex) = self.cam_tex {
            painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Starting camera preview…",
                egui::FontId::proportional(14.0),
                Color32::from_rgb(148, 163, 184),
            );
        }

        let (faces, hands) = {
            let st = self.shared.lock().unwrap();
            (st.faces.clone(), st.hands.clone())
        };

        // Draw face bounding boxes
        for f in &faces {
            let r = Rect::from_min_size(
                Pos2::new(rect.left() + f.x * rect.width(), rect.top() + f.y * rect.height()),
                Vec2::new(f.w * rect.width(), f.h * rect.height()),
            );
            let col = if f.is_owner { Color32::from_rgb(16, 185, 129) } else { Color32::from_rgb(245, 158, 11) };
            painter.rect_stroke(r, CornerRadius::same(6), Stroke::new(2.0_f32, col), egui::StrokeKind::Inside);
            let tag = if f.is_owner { format!("OWNER {:.0}%", f.score * 100.0) } else { "UNKNOWN".into() };
            painter.text(
                Pos2::new(r.left() + 4.0, (r.top() - 14.0).max(rect.top() + 4.0)),
                egui::Align2::LEFT_TOP,
                tag,
                egui::FontId::monospace(11.0),
                col,
            );
        }

        // Draw 21-joint hand skeleton (LINES + color-coded DOTS!)
        if show_skeleton {
            for hand in &hands {
                let pt = |i: usize| -> Pos2 {
                    Pos2::new(
                        rect.left() + hand.landmarks[i][0] * rect.width(),
                        rect.top() + hand.landmarks[i][1] * rect.height(),
                    )
                };

                // Bone lines
                let line_color = match hand.gesture {
                    HandGesture::Peace => Color32::from_rgb(16, 185, 129),
                    HandGesture::ThumbsDown => Color32::from_rgb(239, 68, 68),
                    HandGesture::None => Color32::from_rgba_unmultiplied(56, 189, 248, 220),
                };
                for &(a, b) in HAND_CONNECTIONS {
                    painter.line_segment([pt(a), pt(b)], Stroke::new(2.4_f32, line_color));
                }

                // Joint dots color-coded by finger
                for i in 0..21 {
                    let dot_col = match i {
                        0 => Color32::WHITE,
                        1..=4 => Color32::from_rgb(251, 191, 36),   // Thumb (amber)
                        5..=8 => Color32::from_rgb(56, 189, 248),   // Index (cyan)
                        9..=12 => Color32::from_rgb(16, 185, 129),  // Middle (emerald)
                        13..=16 => Color32::from_rgb(167, 139, 250),// Ring (violet)
                        _ => Color32::from_rgb(244, 114, 182),      // Pinky (pink)
                    };
                    let radius = if i == 0 || matches!(i, 4 | 8 | 12 | 16 | 20) { 5.2 } else { 3.6 };
                    painter.circle_filled(pt(i), radius, dot_col);
                    painter.circle_stroke(pt(i), radius, Stroke::new(1.0_f32, Color32::BLACK));
                }

                // Gesture label above wrist
                let badge_text = if hand.gesture != HandGesture::None {
                    format!("{} ({:.0}%)", hand.gesture.label(), hand.confidence * 100.0)
                } else {
                    format!("Hand mapped ({:.0}%)", hand.confidence * 100.0)
                };
                painter.text(
                    Pos2::new(rect.left() + 10.0, rect.bottom() - 22.0),
                    egui::Align2::LEFT_TOP,
                    badge_text,
                    egui::FontId::monospace(12.5),
                    line_color,
                );
            }
        }
    }
}

impl eframe::App for FaceGuardApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle global emergency hotkey
        if let Ok(ev) = GlobalHotKeyEvent::receiver().try_recv() {
            if ev.state == global_hotkey::HotKeyState::Pressed {
                let mut st = self.shared.lock().unwrap();
                if st.preview_overlay {
                    st.preview_overlay = false;
                } else {
                    st.paused = !st.paused;
                    if !st.paused {
                        st.reset_sm = true;
                    }
                }
            }
        }

        // Handle system tray menu events
        if let Ok(ev) = MenuEvent::receiver().try_recv() {
            if Some(&ev.id) == self.tray_open_id.as_ref() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
            } else if Some(&ev.id) == self.tray_pause_id.as_ref() {
                let mut st = self.shared.lock().unwrap();
                st.paused = !st.paused;
            } else if Some(&ev.id) == self.tray_preview_id.as_ref() {
                let mut st = self.shared.lock().unwrap();
                st.preview_overlay = !st.preview_overlay;
            } else if Some(&ev.id) == self.tray_quit_id.as_ref() {
                self.shared.lock().unwrap().should_quit = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }

        // Sync camera texture if a new frame arrived
        let (cfg, snap, paused, preview_ov, core_n, learned_n, eng_status, hands_avail, hands_now) = {
            let mut st = self.shared.lock().unwrap();
            st.want_camera_frame = matches!(self.tab, Tab::Monitor | Tab::Register);
            if st.frame_seq != self.last_frame_seq {
                if let Some(ref f) = st.frame_rgb {
                    let color_img = ColorImage::from_rgb([f.width as usize, f.height as usize], &f.data);
                    match self.cam_tex {
                        Some(ref mut t) => t.set(color_img, egui::TextureOptions::LINEAR),
                        None => self.cam_tex = Some(ctx.load_texture("cam", color_img, egui::TextureOptions::LINEAR)),
                    }
                    self.last_frame_seq = st.frame_seq;
                }
            }
            (
                st.settings.clone(),
                st.snapshot.clone(),
                st.paused,
                st.preview_overlay,
                st.gallery.core.len(),
                st.gallery.learned.len(),
                st.engine_status.clone(),
                st.hands_available,
                st.hands.clone(),
            )
        };

        // Drive Win32 multi-monitor privacy overlays
        let should_show = (!paused && snap.privacy_active) || preview_ov;
        self.overlay.set_visible(should_show, &cfg);

        // Optional Windows auto-lock after extended absence
        if cfg.auto_lock_enabled && !paused && snap.privacy_active && !preview_ov {
            let start = *self.auto_lock_at.get_or_insert_with(Instant::now);
            if start.elapsed() >= Duration::from_secs(cfg.auto_lock_delay_sec as u64) {
                self.auto_lock_at = None;
                let _ = std::process::Command::new("rundll32.exe").arg("user32.dll,LockWorkStation").spawn();
            }
        } else {
            self.auto_lock_at = None;
        }

        // Theme colors
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(8, 13, 26);
        visuals.window_fill = Color32::from_rgb(12, 19, 36);
        ctx.set_visuals(visuals);

        // Sidebar
        egui::SidePanel::left("sidebar").exact_width(210.0).show(ctx, |ui| {
            ui.add_space(12.0);
            ui.heading(RichText::new("FaceGuard AI").color(Color32::from_rgb(56, 189, 248)).strong());
            ui.label(RichText::new("v2.0 • Native Rust Engine").small().color(Color32::from_rgb(148, 163, 184)));
            ui.add_space(16.0);

            for (t, name) in [
                (Tab::Monitor, "Monitor & Hand View"),
                (Tab::Register, "Face Registration"),
                (Tab::Effects, "Privacy Effects"),
                (Tab::Settings, "Settings"),
            ] {
                if ui.selectable_label(self.tab == t, RichText::new(name).size(14.0)).clicked() {
                    self.tab = t;
                }
                ui.add_space(4.0);
            }

            ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                ui.add_space(10.0);
                ui.label(RichText::new("Ctrl+Alt+Shift+P: Emergency").small().color(Color32::from_rgb(125, 211, 252)));
                ui.label(RichText::new(format!("Gallery: {} core + {} learned", core_n, learned_n)).small().color(Color32::GRAY));
                ui.label(RichText::new(format!("State: {}", if paused { "PAUSED" } else { snap.state.as_code() })).small().strong());
            });
        });

        // Main panel
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                match self.tab {
                    Tab::Monitor => {
                        ui.horizontal(|ui| {
                            ui.heading("Live Presence & Hand Skeleton");
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                                    let mut st = self.shared.lock().unwrap();
                                    st.paused = !st.paused;
                                    if !st.paused { st.reset_sm = true; }
                                }
                                if ui.button(if preview_ov { "Dismiss Preview" } else { "Test Privacy Screen" }).clicked() {
                                    let mut st = self.shared.lock().unwrap();
                                    st.preview_overlay = !st.preview_overlay;
                                }
                            });
                        });
                        ui.label(RichText::new(eng_status).small().color(Color32::from_rgb(148, 163, 184)));
                        ui.add_space(8.0);

                        // Status banner
                        let (badge_col, badge_txt) = if paused {
                            (Color32::GRAY, "PAUSED")
                        } else {
                            match snap.state {
                                PresenceState::UserPresent | PresenceState::RegisteredFaceDetected => (Color32::from_rgb(16, 185, 129), snap.state.as_code()),
                                PresenceState::PrivacyProtectionActive | PresenceState::CameraUnavailable => (Color32::from_rgb(239, 68, 68), snap.state.as_code()),
                                _ => (Color32::from_rgb(245, 158, 11), snap.state.as_code()),
                            }
                        };
                        ui.group(|ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(badge_col, RichText::new(badge_txt).strong().size(16.0));
                                ui.label(&snap.reason);
                            });
                            let pct = if cfg.absence_timeout_sec > 0.0 {
                                (snap.absence_elapsed_sec / cfg.absence_timeout_sec).clamp(0.0, 1.0)
                            } else { 0.0 };
                            ui.add(egui::ProgressBar::new(if snap.privacy_active { 1.0 } else { pct }).text(format!(
                                "Match: {:.0}%  |  Owner: {}  |  Unknown: {}  |  Absence: {:.1}s / {:.1}s",
                                snap.best_score * 100.0,
                                if snap.owner_matched { "Yes" } else { "No" },
                                snap.unknown_count,
                                snap.absence_elapsed_sec,
                                cfg.absence_timeout_sec
                            )));
                        });

                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            self.draw_camera_with_overlays(ui, Vec2::new(480.0, 360.0), cfg.show_skeleton_overlay);
                            ui.vertical(|ui| {
                                ui.strong("Hand Skeleton Mapper (21 Joints)");
                                if !hands_avail {
                                    ui.colored_label(Color32::from_rgb(245, 158, 11), "Hand ONNX models not found in models/.");
                                } else if let Some(h) = hands_now.first() {
                                    let f = &h.fingers;
                                    ui.colored_label(Color32::from_rgb(56, 189, 248), format!("Detected: {} ({:.0}%)", h.gesture.label(), h.confidence * 100.0));
                                    ui.monospace(format!("Thumb : {} ({:.0}°)", if f.thumb_down { "DOWN" } else if f.thumb_ext { "OUT" } else { "IN" }, f.thumb_angle));
                                    ui.monospace(format!("Index : {} ({:.0}°)", if f.index_ext { "UP" } else { "CURL" }, f.index_angle));
                                    ui.monospace(format!("Middle: {} ({:.0}°)", if f.middle_ext { "UP" } else { "CURL" }, f.middle_angle));
                                    ui.monospace(format!("Ring  : {} ({:.0}°)", if f.ring_ext { "UP" } else { "CURL" }, f.ring_angle));
                                    ui.monospace(format!("Pinky : {} ({:.0}°)", if f.pinky_ext { "UP" } else { "CURL" }, f.pinky_angle));
                                    ui.monospace(format!("V-Gap : {:.2}", f.v_spread));
                                } else {
                                    ui.label("Hold your hand in view to see the 21-joint dots & bone lines.");
                                }
                                ui.add_space(10.0);
                                ui.separator();
                                ui.label(RichText::new("✌️ Peace Sign → Owner Present (unlock)").color(Color32::from_rgb(16, 185, 129)));
                                ui.label(RichText::new("👎 Thumbs Down → Privacy ON (lock)").color(Color32::from_rgb(239, 68, 68)));
                                ui.add_space(10.0);
                                ui.strong("Quick Privacy Effect");
                                for eff in [PrivacyEffect::Blur, PrivacyEffect::Pixelate, PrivacyEffect::Black, PrivacyEffect::Custom] {
                                    if ui.selectable_label(cfg.effect == eff, eff.label()).clicked() {
                                        let mut st = self.shared.lock().unwrap();
                                        st.settings.effect = eff;
                                        st.settings.save();
                                        let updated = st.settings.clone();
                                        drop(st);
                                        self.overlay.refresh(&updated);
                                    }
                                }
                            });
                        });
                    }

                    Tab::Register => {
                        ui.heading("Face Registration (8-Sample Expression Gallery)");
                        ui.label("Capture natural expressions & angles. Only DPAPI-encrypted embeddings are stored.");
                        ui.add_space(8.0);
                        let (quality, n_cap, cap_msg) = {
                            let st = self.shared.lock().unwrap();
                            (st.enroll_quality.clone(), st.captured_samples.len(), st.captured_msg.clone())
                        };
                        ui.horizontal(|ui| {
                            self.draw_camera_with_overlays(ui, Vec2::new(440.0, 330.0), cfg.show_skeleton_overlay);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Name:");
                                    ui.text_edit_singleline(&mut self.label_input);
                                });
                                let prompt = ENROLL_STEPS.get(n_cap).copied().unwrap_or("All 8 samples captured — click Save!");
                                ui.colored_label(Color32::from_rgb(56, 189, 248), RichText::new(prompt).strong());
                                ui.label(format!("Quality: {:.0}% — {}", quality.1, quality.2));
                                ui.label(format!("Captured: {} / 8", n_cap));
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    if ui.button("Capture Sample").clicked() {
                                        self.shared.lock().unwrap().capture_requested = true;
                                    }
                                    if ui.button("Reset Samples").clicked() {
                                        let mut st = self.shared.lock().unwrap();
                                        st.captured_samples.clear();
                                        st.captured_msg = "Cleared pending samples.".into();
                                    }
                                });
                                if !cap_msg.is_empty() {
                                    ui.label(RichText::new(cap_msg).small().color(Color32::from_rgb(125, 211, 252)));
                                }
                                ui.add_space(10.0);
                                if ui.add_enabled(n_cap >= 3, egui::Button::new("Save New Encrypted Profile")).clicked() {
                                    let mut st = self.shared.lock().unwrap();
                                    let samples = std::mem::take(&mut st.captured_samples);
                                    st.gallery = FaceGallery::from_samples(self.label_input.clone(), samples);
                                    let _ = st.gallery.save_to_disk();
                                    st.captured_msg = "Saved encrypted profile!".into();
                                    st.reset_sm = true;
                                }
                                if core_n > 0 && n_cap > 0 && ui.button("Add Samples to Existing Profile").clicked() {
                                    let mut st = self.shared.lock().unwrap();
                                    let samples = std::mem::take(&mut st.captured_samples);
                                    st.gallery.append_core(samples);
                                    let _ = st.gallery.save_to_disk();
                                    st.captured_msg = "Added extra expression samples!".into();
                                    st.reset_sm = true;
                                }
                                ui.add_space(12.0);
                                if ui.button(RichText::new("Delete Face Data").color(Color32::from_rgb(248, 113, 113))).clicked() {
                                    let mut st = self.shared.lock().unwrap();
                                    st.gallery.delete_from_disk();
                                    st.captured_samples.clear();
                                    st.captured_msg = "Deleted enrolled face profile.".into();
                                }
                            });
                        });
                    }

                    Tab::Effects => {
                        ui.heading("Privacy Effects (All Connected Monitors)");
                        let mut changed = false;
                        let mut st = self.shared.lock().unwrap();
                        ui.horizontal(|ui| {
                            for eff in [PrivacyEffect::Blur, PrivacyEffect::Pixelate, PrivacyEffect::Black, PrivacyEffect::Custom] {
                                if ui.selectable_label(st.settings.effect == eff, eff.label()).clicked() {
                                    st.settings.effect = eff;
                                    changed = true;
                                }
                            }
                        });
                        ui.add_space(8.0);
                        changed |= ui.add(egui::Slider::new(&mut st.settings.blur_intensity, 6..=64).text("Blur Intensity (px)")).changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.pixel_block_size, 6..=64).text("Pixel Block Size (px)")).changed();
                        changed |= ui.checkbox(&mut st.settings.black_show_hint, "Show subtle unlock hint on Black Screen").changed();
                        ui.separator();
                        ui.strong("Custom Privacy Screen (Effect D)");
                        ui.horizontal(|ui| {
                            ui.label("Image path:");
                            changed |= ui.text_edit_singleline(&mut st.settings.custom_image_path).changed();
                        });
                        changed |= ui.add(egui::Slider::new(&mut st.settings.custom_scrim_opacity, 0.0..=0.9).text("Dark Overlay Opacity")).changed();
                        ui.horizontal(|ui| {
                            ui.label("Message:");
                            changed |= ui.text_edit_singleline(&mut st.settings.custom_message).changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Subtitle:");
                            changed |= ui.text_edit_singleline(&mut st.settings.custom_subtitle).changed();
                        });
                        if changed {
                            st.settings.save();
                            let updated = st.settings.clone();
                            drop(st);
                            self.overlay.refresh(&updated);
                        }
                    }

                    Tab::Settings => {
                        ui.heading("Settings & Celeron Performance Tuning");
                        let mut st = self.shared.lock().unwrap();
                        let mut changed = false;
                        changed |= ui.add(egui::Slider::new(&mut st.settings.absence_timeout_sec, 1.0..=60.0).text("Absence Timeout (sec)")).changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.confirm_frames, 1..=10).text("Owner Confirm Frames")).changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.confidence_threshold, 0.22..=0.70).text("Recognition Threshold")).changed();
                        changed |= ui.checkbox(&mut st.settings.adaptive_learning, "Adaptive learning (safe anchor-gated)").changed();
                        changed |= ui.checkbox(&mut st.settings.gestures_enabled, "Enable hand gestures (✌️ unlock, 👎 privacy ON)").changed();
                        changed |= ui.checkbox(&mut st.settings.show_skeleton_overlay, "Show live 21-joint dots & lines skeleton").changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.peace_hold_sec, 3.0..=60.0).text("Peace Sign Hold (sec)")).changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.gesture_confirm_frames, 1..=6).text("Gesture Confirm Frames")).changed();
                        changed |= ui.checkbox(&mut st.settings.strict_multi_face, "Strict multi-face (off = only act when owner absent)").changed();
                        changed |= ui.checkbox(&mut st.settings.unknown_triggers_privacy, "Immediate unknown-face lock (off = wait absence timer)").changed();
                        changed |= ui.checkbox(&mut st.settings.fail_closed_on_camera_error, "Fail-closed if camera unavailable").changed();
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label("Performance Mode:");
                            for (m, n) in [(PerfMode::Battery, "Battery Saver"), (PerfMode::Balanced, "Balanced"), (PerfMode::Responsive, "Responsive")] {
                                if ui.selectable_label(st.settings.perf_mode == m, n).clicked() {
                                    st.settings.perf_mode = m;
                                    changed = true;
                                }
                            }
                        });
                        if ui.add(egui::Slider::new(&mut st.settings.camera_index, 0..=4).text("Camera Index")).changed() {
                            st.reload_camera = true;
                            changed = true;
                        }
                        changed |= ui.checkbox(&mut st.settings.auto_lock_enabled, "Lock Windows after extended absence").changed();
                        changed |= ui.add(egui::Slider::new(&mut st.settings.auto_lock_delay_sec, 10..=300).text("Auto-Lock Delay (sec)")).changed();
                        if changed {
                            st.settings.save();
                        }
                    }
                }
            });
        });

        ctx.request_repaint_after(Duration::from_millis(60));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.shared.lock().unwrap().should_quit = true;
    }
}

fn main() -> eframe::Result<()> {
    let settings = AppSettings::load();
    let gallery = FaceGallery::load_from_disk();
    let shared = Arc::new(Mutex::new(SharedState::new(settings, gallery)));
    spawn_vision_thread(shared.clone());

    let native_opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([920.0, 620.0])
            .with_min_inner_size([760.0, 500.0])
            .with_title("FaceGuard AI — Native Rust"),
        ..Default::default()
    };

    eframe::run_native(
        "FaceGuard AI",
        native_opts,
        Box::new(move |cc| Ok(Box::new(FaceGuardApp::new(cc, shared.clone())))),
    )
}
