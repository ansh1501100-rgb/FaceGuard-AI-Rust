//! Native Rust ONNX Runtime vision engine:
//!   1. YuNet face detector (bbox + 5 landmarks)
//!   2. SFace 128-d face recognizer (5-point aligned 112x112 crop)
//!   3. MediaPipe BlazePalm detector (192x192, 2016 SSD anchors)
//!   4. MediaPipe HandPose 21-joint skeleton estimator (rotated 224x224 crop -> dots + bone lines)
//!
//! Zero Python, zero OpenCV, zero MediaPipe runtime!

use crate::core::l2_normalize;
use crate::gesture::{analyze_hand, HandDetection};
use crate::img_ops::RgbFrame;
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct FaceDetection {
    /// `[x, y, w, h]` in source frame pixels
    pub bbox: [f32; 4],
    /// `[right_eye, left_eye, nose, right_mouth, left_mouth]` in source frame pixels
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct PalmDetection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub landmarks: [[f32; 2]; 7],
    pub score: f32,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = aa + ab - inter;
    if union > 1e-6 { inter / union } else { 0.0 }
}

fn nms_indices(boxes: &[[f32; 4]], scores: &[f32], score_thresh: f32, nms_thresh: f32, top_k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| scores[i] >= score_thresh).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = Vec::new();
    for i in order {
        if keep.len() >= top_k {
            break;
        }
        let suppressed = keep.iter().any(|&k: &usize| iou(boxes[i], boxes[k]) > nms_thresh);
        if !suppressed {
            keep.push(i);
        }
    }
    keep
}

/// Generate the exact 2,016 SSD anchor centers for BlazePalm 192x192:
/// stride 8 -> 24x24x2 = 1152, stride 16 -> 12x12x6 = 864.
fn generate_palm_anchors() -> Vec<[f32; 2]> {
    let mut anchors = Vec::with_capacity(2016);
    for &(grid, count) in &[(24usize, 2usize), (12usize, 6usize)] {
        for y in 0..grid {
            let cy = (y as f32 + 0.5) / grid as f32;
            for x in 0..grid {
                let cx = (x as f32 + 0.5) / grid as f32;
                for _ in 0..count {
                    anchors.push([cx, cy]);
                }
            }
        }
    }
    anchors
}

pub struct VisionEngine {
    _env: Environment,
    yunet: Session,
    sface: Session,
    palm: Option<Session>,
    hand: Option<Session>,
    palm_anchors: Vec<[f32; 2]>,
}

impl VisionEngine {
    pub fn locate_file(filename: &str, subdir: &str) -> PathBuf {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let candidates = [
            exe_dir.join(subdir).join(filename),
            exe_dir.join(filename),
            PathBuf::from(subdir).join(filename),
            PathBuf::from(filename),
        ];
        for c in candidates {
            if c.exists() {
                return c;
            }
        }
        exe_dir.join(subdir).join(filename)
    }

    pub fn init_ort_runtime() -> Result<Environment, String> {
        let dll = Self::locate_file("onnxruntime.dll", "runtime");
        let env = if dll.exists() {
            ort::init_from(&dll)
                .map_err(|e| format!("Failed to load onnxruntime.dll ({:?}): {}", dll, e))?
                .with_name("FaceGuardAI")
                .build()
                .map_err(|e| format!("ORT env error: {e}"))?
        } else {
            ort::init()
                .with_name("FaceGuardAI")
                .build()
                .map_err(|e| format!("ORT env error: {e}"))?
        };
        Ok(env)
    }

    fn load_session(env: &Environment, path: &Path) -> Result<Session, String> {
        Session::builder(env)
            .map_err(|e| format!("ORT session builder error: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ORT opt error: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| format!("ORT thread error: {e}"))?
            .commit_from_file(path)
            .map_err(|e| format!("Failed loading model {:?}: {}", path, e))
    }

    pub fn new() -> Result<Self, String> {
        let env = Self::init_ort_runtime()?;
        let yunet_path = Self::locate_file("face_detection_yunet_2023mar.onnx", "models");
        let sface_path = Self::locate_file("face_recognition_sface_2021dec.onnx", "models");
        let palm_path = Self::locate_file("palm_detection_mediapipe_2023feb.onnx", "models");
        let hand_path = Self::locate_file("handpose_estimation_mediapipe_2023feb.onnx", "models");

        let yunet = Self::load_session(&env, &yunet_path)?;
        let sface = Self::load_session(&env, &sface_path)?;
        let palm = if palm_path.exists() { Self::load_session(&env, &palm_path).ok() } else { None };
        let hand = if hand_path.exists() { Self::load_session(&env, &hand_path).ok() } else { None };

        for (tag, s) in [
            ("YuNet", Some(&yunet)),
            ("SFace", Some(&sface)),
            ("Palm", palm.as_ref()),
            ("Hand", hand.as_ref()),
        ] {
            if let Some(sess) = s {
                let ins: Vec<String> = sess.inputs().iter().map(|i| format!("{}:{:?}", i.name(), i.dtype())).collect();
                let outs: Vec<String> = sess.outputs().iter().map(|o| format!("{}", o.name())).collect();
                crate::log_diag(&format!("MODEL {tag} inputs=[{}] outputs=[{}]", ins.join(", "), outs.join(", ")));
            }
        }

        Ok(Self {
            _env: env,
            yunet,
            sface,
            palm,
            hand,
            palm_anchors: generate_palm_anchors(),
        })
    }

    pub fn hands_available(&self) -> bool {
        self.palm.is_some() && self.hand.is_some()
    }

    /// Detect faces with YuNet (looks up outputs by exact name & adapts to fixed model input shape).
    pub fn detect_faces(&mut self, frame: &RgbFrame, score_thresh: f32) -> Vec<FaceDetection> {
        // Check if YuNet ONNX specifies a fixed HxW (e.g., 640x640 vs dynamic 320x320)
        let (in_w, in_h) = match self.yunet.inputs()[0].dtype().tensor_shape() {
            Some(shape) if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 => (shape[3] as usize, shape[2] as usize),
            _ => (320usize, 320usize),
        };
        let resized = frame.resize(in_w as u32, in_h as u32);
        let sx = frame.width as f32 / in_w as f32;
        let sy = frame.height as f32 / in_h as f32;

        // YuNet expects NCHW float32 in BGR order [0..255]
        let mut input = Array4::<f32>::zeros((1, 3, in_h, in_w));
        for y in 0..in_h {
            for x in 0..in_w {
                let p = (y * in_w + x) * 3;
                input[[0, 0, y, x]] = resized.data[p + 2] as f32; // B
                input[[0, 1, y, x]] = resized.data[p + 1] as f32; // G
                input[[0, 2, y, x]] = resized.data[p] as f32;     // R
            }
        }

        let input_name = self.yunet.inputs()[0].name().to_string();
        let tensor = match TensorRef::from_array_view(&input) {
            Ok(t) => t,
            Err(e) => {
                crate::log_diag(&format!("YuNet tensor err: {e}"));
                return Vec::new();
            }
        };
        let outputs = match self.yunet.run(ort::inputs![input_name => tensor]) {
            Ok(o) => o,
            Err(e) => {
                static LOG_YERR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !LOG_YERR.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::log_diag(&format!("YuNet run err (shape={in_w}x{in_h}): {e}"));
                }
                return Vec::new();
            }
        };

        let mut raw_boxes = Vec::new();
        let mut raw_scores = Vec::new();
        let mut raw_kps = Vec::new();
        let mut max_seen = 0.0f32;

        for &stride in &[8usize, 16, 32] {
            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let (Some(cls_v), Some(obj_v), Some(bbox_v), Some(kps_v)) = (
                outputs.get(&cls_name),
                outputs.get(&obj_name),
                outputs.get(&bbox_name),
                outputs.get(&kps_name),
            ) else {
                continue;
            };

            let Ok((_, cls_data)) = cls_v.try_extract_tensor::<f32>() else { continue };
            let Ok((_, obj_data)) = obj_v.try_extract_tensor::<f32>() else { continue };
            let Ok((_, bbox_data)) = bbox_v.try_extract_tensor::<f32>() else { continue };
            let Ok((_, kps_data)) = kps_v.try_extract_tensor::<f32>() else { continue };

            let cols = in_w / stride;
            let rows = in_h / stride;
            let sf = stride as f32;

            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    if idx >= cls_data.len() || idx >= obj_data.len() {
                        continue;
                    }
                    let cls = cls_data[idx].clamp(0.0, 1.0);
                    let obj = obj_data[idx].clamp(0.0, 1.0);
                    let score = (cls * obj).sqrt();
                    if score > max_seen {
                        max_seen = score;
                    }
                    if score < score_thresh {
                        continue;
                    }

                    let b = idx * 4;
                    let cx = (c as f32 + bbox_data[b]) * sf;
                    let cy = (r as f32 + bbox_data[b + 1]) * sf;
                    let w = bbox_data[b + 2].exp() * sf;
                    let h = bbox_data[b + 3].exp() * sf;
                    let x1 = (cx - w * 0.5) * sx;
                    let y1 = (cy - h * 0.5) * sy;
                    let x2 = (cx + w * 0.5) * sx;
                    let y2 = (cy + h * 0.5) * sy;

                    let k = idx * 10;
                    let mut lms = [[0.0f32; 2]; 5];
                    for m in 0..5 {
                        lms[m] = [
                            (c as f32 + kps_data[k + m * 2]) * sf * sx,
                            (r as f32 + kps_data[k + m * 2 + 1]) * sf * sy,
                        ];
                    }
                    raw_boxes.push([x1, y1, x2, y2]);
                    raw_scores.push(score);
                    raw_kps.push(lms);
                }
            }
        }

        let keep = nms_indices(&raw_boxes, &raw_scores, score_thresh, 0.30, 20);
        static LOG_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
            crate::log_diag(&format!("YuNet frame check: in={in_w}x{in_h}, max_score={max_seen:.3}, raw={}, kept={}", raw_boxes.len(), keep.len()));
        }

        keep.into_iter()
            .map(|i| {
                let b = raw_boxes[i];
                FaceDetection {
                    bbox: [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                    landmarks: raw_kps[i],
                    score: raw_scores[i],
                }
            })
            .collect()
    }

    /// Extract a normalized 128-d SFace embedding from a detected face.
    pub fn embed_face(&mut self, frame: &RgbFrame, face: &FaceDetection) -> Option<Vec<f32>> {
        let aligned = frame.align_face_112(&face.landmarks);
        // OpenCV SFace ONNX expects NCHW float32 in BGR order [0..255]
        let mut input = Array4::<f32>::zeros((1, 3, 112, 112));
        for y in 0..112 {
            for x in 0..112 {
                let p = (y * 112 + x) * 3;
                input[[0, 0, y, x]] = aligned.data[p + 2] as f32; // B
                input[[0, 1, y, x]] = aligned.data[p + 1] as f32; // G
                input[[0, 2, y, x]] = aligned.data[p] as f32;     // R
            }
        }
        let input_name = self.sface.inputs()[0].name().to_string();
        let tensor = TensorRef::from_array_view(&input).ok()?;
        let outputs = match self.sface.run(ort::inputs![input_name => tensor]) {
            Ok(o) => o,
            Err(e) => {
                crate::log_diag(&format!("SFace run err: {e}"));
                return None;
            }
        };
        let (_, feat) = outputs[0].try_extract_tensor::<f32>().ok()?;
        if feat.len() < 64 {
            return None;
        }
        Some(l2_normalize(feat))
    }

    /// Detect palms (Stage 1) and run 21-joint hand skeleton regression (Stage 2).
    pub fn detect_hands(&mut self, frame: &RgbFrame) -> Vec<HandDetection> {
        let palms = self.detect_palms(frame, 0.50);
        let mut results = Vec::new();
        for palm in palms.into_iter().take(2) {
            if let Some(hand) = self.estimate_hand_pose(frame, &palm, 0.55) {
                results.push(hand);
            }
        }
        results
    }

    fn detect_palms(&mut self, frame: &RgbFrame, score_thresh: f32) -> Vec<PalmDetection> {
        let Some(ref mut palm_sess) = self.palm else { return Vec::new(); };
        const IN: u32 = 192;
        let (lb, scale, pad_l, pad_t) = frame.letterbox_square(IN);
        let inv_scale = 1.0 / scale.max(1e-6);

        // NHWC RGB float32 in [0..1]
        let mut input = Array4::<f32>::zeros((1, IN as usize, IN as usize, 3));
        for y in 0..IN as usize {
            for x in 0..IN as usize {
                let p = (y * IN as usize + x) * 3;
                input[[0, y, x, 0]] = lb.data[p] as f32 / 255.0;
                input[[0, y, x, 1]] = lb.data[p + 1] as f32 / 255.0;
                input[[0, y, x, 2]] = lb.data[p + 2] as f32 / 255.0;
            }
        }

        let input_name = palm_sess.inputs()[0].name().to_string();
        let Ok(tensor) = TensorRef::from_array_view(&input) else { return Vec::new(); };
        let Ok(outputs) = palm_sess.run(ort::inputs![input_name => tensor]) else { return Vec::new(); };
        if outputs.len() < 2 {
            return Vec::new();
        }

        // Identify regressors [1, 2016, 18] vs classificators [1, 2016, 1] robustly
        let (s0, d0) = match outputs[0].try_extract_tensor::<f32>() { Ok(v) => v, Err(_) => return Vec::new() };
        let (s1, d1) = match outputs[1].try_extract_tensor::<f32>() { Ok(v) => v, Err(_) => return Vec::new() };
        let (reg_data, cls_data) = if s0.last().copied().unwrap_or(0) >= 18 {
            (d0, d1)
        } else {
            let _ = s1;
            (d1, d0)
        };

        let mut boxes = Vec::new();
        let mut scores = Vec::new();
        let mut lms_all = Vec::new();
        let in_f = IN as f32;

        for (i, anchor) in self.palm_anchors.iter().enumerate() {
            if i >= cls_data.len() || i * 18 + 17 >= reg_data.len() {
                break;
            }
            let score = sigmoid(cls_data[i].clamp(-20.0, 20.0));
            if score < score_thresh {
                continue;
            }
            let r = i * 18;
            let cx = (reg_data[r] / in_f + anchor[0]) * in_f;
            let cy = (reg_data[r + 1] / in_f + anchor[1]) * in_f;
            let bw = reg_data[r + 2];
            let bh = reg_data[r + 3];

            let x1 = ((cx - bw * 0.5) - pad_l) * inv_scale;
            let y1 = ((cy - bh * 0.5) - pad_t) * inv_scale;
            let x2 = ((cx + bw * 0.5) - pad_l) * inv_scale;
            let y2 = ((cy + bh * 0.5) - pad_t) * inv_scale;

            let mut lms = [[0.0f32; 2]; 7];
            for k in 0..7 {
                let lx = ((reg_data[r + 4 + k * 2] / in_f + anchor[0]) * in_f - pad_l) * inv_scale;
                let ly = ((reg_data[r + 4 + k * 2 + 1] / in_f + anchor[1]) * in_f - pad_t) * inv_scale;
                lms[k] = [lx, ly];
            }

            boxes.push([x1, y1, x2, y2]);
            scores.push(score);
            lms_all.push(lms);
        }

        let keep = nms_indices(&boxes, &scores, score_thresh, 0.30, 4);
        keep.into_iter()
            .map(|i| PalmDetection {
                x1: boxes[i][0],
                y1: boxes[i][1],
                x2: boxes[i][2],
                y2: boxes[i][3],
                landmarks: lms_all[i],
                score: scores[i],
            })
            .collect()
    }

    fn estimate_hand_pose(&mut self, frame: &RgbFrame, palm: &PalmDetection, conf_thresh: f32) -> Option<HandDetection> {
        let hand_sess = self.hand.as_mut()?;
        const IN: u32 = 224;

        // Compute upright rotation from wrist (0) -> middle finger MCP (2)
        let p0 = palm.landmarks[0];
        let p2 = palm.landmarks[2];
        let angle = (p2[1] - p0[1]).atan2(p2[0] - p0[0]) + std::f32::consts::FRAC_PI_2;

        // Palm center + MediaPipe box shift [0, -0.4] along upright axis & enlarge factor 2.8
        let mut cx = (palm.x1 + palm.x2) * 0.5;
        let mut cy = (palm.y1 + palm.y2) * 0.5;
        let box_size = (palm.x2 - palm.x1).abs().max((palm.y2 - palm.y1).abs()).max(20.0);
        let shift_up = 0.42 * box_size;
        // Local upright "up" vector `(0, -1)` rotated by `angle` -> `(sin(angle), -cos(angle))`
        cx += angle.sin() * shift_up;
        cy -= angle.cos() * shift_up;
        let crop_size = box_size * 2.85;

        let crop = frame.warp_rotated_square(cx, cy, crop_size, angle, IN);
        let mut input = Array4::<f32>::zeros((1, IN as usize, IN as usize, 3));
        for y in 0..IN as usize {
            for x in 0..IN as usize {
                let p = (y * IN as usize + x) * 3;
                input[[0, y, x, 0]] = crop.data[p] as f32 / 255.0;
                input[[0, y, x, 1]] = crop.data[p + 1] as f32 / 255.0;
                input[[0, y, x, 2]] = crop.data[p + 2] as f32 / 255.0;
            }
        }

        let input_name = hand_sess.inputs()[0].name().to_string();
        let tensor = TensorRef::from_array_view(&input).ok()?;
        let outputs = hand_sess.run(ort::inputs![input_name => tensor]).ok()?;
        if outputs.len() < 2 {
            return None;
        }

        let (_, lm_raw) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let (_, conf_raw) = outputs[1].try_extract_tensor::<f32>().ok()?;
        let conf = *conf_raw.first().unwrap_or(&0.0);
        if conf < conf_thresh || lm_raw.len() < 63 {
            return None;
        }

        // Map 21 landmarks from rotated 224x224 crop back into normalized [0..1] frame coords
        let half = IN as f32 * 0.5;
        let scale = crop_size / IN as f32;
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let fw = frame.width as f32;
        let fh = frame.height as f32;

        let mut lms = [[0.0f32; 3]; 21];
        for i in 0..21 {
            let dx = (lm_raw[i * 3] - half) * scale;
            let dy = (lm_raw[i * 3 + 1] - half) * scale;
            let dz = lm_raw[i * 3 + 2] * scale;
            let fx = cx + cos_a * dx - sin_a * dy;
            let fy = cy + sin_a * dx + cos_a * dy;
            lms[i] = [fx / fw, fy / fh, dz / fw];
        }

        let (gesture, fingers) = analyze_hand(&lms);
        Some(HandDetection {
            landmarks: lms,
            confidence: conf,
            gesture,
            fingers,
        })
    }
}
