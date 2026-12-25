//! Native Win32 multi-monitor privacy overlay controller (~0 MB browser RAM!).
//! Enumerates all connected displays, captures live screen pixels with BitBlt,
//! applies fast Rust Blur / Pixelation / Black / Custom Image + Privacy Message.

use crate::img_ops::{blur_bgra_in_place, pixelate_bgra_in_place};
use crate::settings::{AppSettings, PrivacyEffect};
use std::sync::{Arc, Mutex};
use std::thread;
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject,
    DrawTextW, EnumDisplayMonitors, GetDC, GetDIBits, ReleaseDC, SelectObject, SetBkMode,
    SetTextColor, StretchDIBits, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, DT_CENTER,
    DT_SINGLELINE, DT_VCENTER, HDC, HMONITOR, PAINTSTRUCT, SRCCOPY, TRANSPARENT,
    CreateFontW, CreateSolidBrush, FillRect, FW_BOLD, FW_NORMAL, DEFAULT_CHARSET,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    PostQuitMessage, RegisterClassW, SetWindowPos, ShowWindow, TranslateMessage,
    HWND_TOPMOST, MSG, SWP_NOACTIVATE, SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNA, WM_DESTROY,
    WM_ERASEBKGND, WM_PAINT, WNDCLASSW, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};

#[derive(Clone)]
struct OverlayBitmap {
    width: i32,
    height: i32,
    bgra: Vec<u8>,
    message: String,
    subtitle: String,
    show_text: bool,
}

#[derive(Clone)]
struct SharedOverlayState {
    visible: bool,
    bitmaps: Vec<(RECT, OverlayBitmap)>,
}

static OVERLAY_STATE: std::sync::OnceLock<Arc<Mutex<SharedOverlayState>>> = std::sync::OnceLock::new();

fn state_ref() -> Arc<Mutex<SharedOverlayState>> {
    OVERLAY_STATE
        .get_or_init(|| Arc::new(Mutex::new(SharedOverlayState { visible: false, bitmaps: Vec::new() })))
        .clone()
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe extern "system" fn monitor_enum_cb(_hmon: HMONITOR, _hdc: HDC, lprect: *mut RECT, lparam: LPARAM) -> i32 {
    let list = &mut *(lparam as *mut Vec<RECT>);
    if !lprect.is_null() {
        list.push(*lprect);
    }
    1
}

pub fn enumerate_monitors() -> Vec<RECT> {
    let mut rects: Vec<RECT> = Vec::new();
    unsafe {
        EnumDisplayMonitors(
            std::ptr::null_mut(),
            std::ptr::null(),
            Some(monitor_enum_cb),
            &mut rects as *mut _ as LPARAM,
        );
    }
    if rects.is_empty() {
        rects.push(RECT { left: 0, top: 0, right: 1366, bottom: 768 });
    }
    rects
}

fn capture_and_stylize_monitor(rect: RECT, cfg: &AppSettings) -> OverlayBitmap {
    let w = (rect.right - rect.left).max(1);
    let h = (rect.bottom - rect.top).max(1);

    // Downscale capture slightly for blur/pixelate speed on Celeron N4020
    let (cw, ch) = match cfg.effect {
        PrivacyEffect::Blur | PrivacyEffect::Pixelate => ((w / 2).max(160), (h / 2).max(90)),
        PrivacyEffect::Black | PrivacyEffect::Custom => (1, 1),
    };

    let mut bgra = vec![0u8; (cw * ch * 4) as usize];
    let mut show_text = true;
    let mut msg = cfg.custom_message.clone();
    let mut sub = cfg.custom_subtitle.clone();

    match cfg.effect {
        PrivacyEffect::Black => {
            show_text = cfg.black_show_hint;
            if show_text {
                msg.clear();
                sub = "FaceGuard AI — Look at the camera or show peace sign to unlock".into();
            }
        }
        PrivacyEffect::Blur | PrivacyEffect::Pixelate => {
            unsafe {
                let screen_dc = GetDC(std::ptr::null_mut());
                let mem_dc = CreateCompatibleDC(screen_dc);
                let bmp = CreateCompatibleBitmap(screen_dc, cw, ch);
                let old = SelectObject(mem_dc, bmp as _);
                BitBlt(mem_dc, 0, 0, cw, ch, screen_dc, rect.left, rect.top, SRCCOPY);

                let mut bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: cw,
                        biHeight: -ch, // top-down
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB,
                        biSizeImage: 0,
                        biXPelsPerMeter: 0,
                        biYPelsPerMeter: 0,
                        biClrUsed: 0,
                        biClrImportant: 0,
                    },
                    bmiColors: [windows_sys::Win32::Graphics::Gdi::RGBQUAD {
                        rgbBlue: 0,
                        rgbGreen: 0,
                        rgbRed: 0,
                        rgbReserved: 0,
                    }],
                };
                GetDIBits(mem_dc, bmp, 0, ch as u32, bgra.as_mut_ptr() as _, &mut bmi, DIB_RGB_COLORS);
                SelectObject(mem_dc, old);
                DeleteObject(bmp as _);
                DeleteDC(mem_dc);
                ReleaseDC(std::ptr::null_mut(), screen_dc);
            }
            if cfg.effect == PrivacyEffect::Blur {
                blur_bgra_in_place(&mut bgra, cw as usize, ch as usize, (cfg.blur_intensity as usize / 2).max(4));
            } else {
                pixelate_bgra_in_place(&mut bgra, cw as usize, ch as usize, (cfg.pixel_block_size as usize / 2).max(5));
            }
            // Subtle dark tint for clear legibility
            for px in bgra.chunks_exact_mut(4) {
                px[0] = (px[0] as u16 * 155 / 255) as u8;
                px[1] = (px[1] as u16 * 155 / 255) as u8;
                px[2] = (px[2] as u16 * 155 / 255) as u8;
                px[3] = 255;
            }
            msg = "Screen Concealed".into();
            sub = "FaceGuard AI will restore when you return (or show peace sign)".into();
        }
        PrivacyEffect::Custom => {
            if !cfg.custom_image_path.is_empty() {
                if let Ok(img) = image::open(&cfg.custom_image_path) {
                    let resized = img.resize_to_fill(w as u32, h as u32, image::imageops::FilterType::Triangle).to_rgba8();
                    let scrim = (1.0 - cfg.custom_scrim_opacity.clamp(0.0, 0.9)).max(0.0);
                    let mut out = vec![0u8; (w * h * 4) as usize];
                    for (dst, src) in out.chunks_exact_mut(4).zip(resized.chunks_exact(4)) {
                        dst[0] = (src[2] as f32 * scrim) as u8; // B
                        dst[1] = (src[1] as f32 * scrim) as u8; // G
                        dst[2] = (src[0] as f32 * scrim) as u8; // R
                        dst[3] = 255;
                    }
                    return OverlayBitmap { width: w, height: h, bgra: out, message: msg, subtitle: sub, show_text: true };
                }
            }
            // Dark navy gradient fallback
            let mut out = vec![0u8; 4 * 4 * 4];
            for px in out.chunks_exact_mut(4) {
                px[0] = 34; px[1] = 18; px[2] = 10; px[3] = 255;
            }
            return OverlayBitmap { width: 4, height: 4, bgra: out, message: msg, subtitle: sub, show_text: true };
        }
    }

    OverlayBitmap { width: cw, height: ch, bgra, message: msg, subtitle: sub, show_text }
}

unsafe extern "system" fn overlay_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_ERASEBKGND => 1,
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            let mut rc: RECT = std::mem::zeroed();
            windows_sys::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut rc);
            let dst_w = rc.right - rc.left;
            let dst_h = rc.bottom - rc.top;

            let idx = windows_sys::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(hwnd, windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA) as usize;
            let data = {
                let st = state_ref();
                let guard = st.lock().unwrap();
                guard.bitmaps.get(idx).map(|(_, b)| b.clone())
            };

            if let Some(bmp) = data {
                if bmp.width == 1 && bmp.height == 1 {
                    let brush = CreateSolidBrush(0x00000000 as COLORREF);
                    FillRect(hdc, &rc, brush);
                    DeleteObject(brush as _);
                } else {
                    let bmi = BITMAPINFO {
                        bmiHeader: BITMAPINFOHEADER {
                            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                            biWidth: bmp.width,
                            biHeight: -bmp.height,
                            biPlanes: 1,
                            biBitCount: 32,
                            biCompression: BI_RGB,
                            biSizeImage: 0,
                            biXPelsPerMeter: 0,
                            biYPelsPerMeter: 0,
                            biClrUsed: 0,
                            biClrImportant: 0,
                        },
                        bmiColors: [windows_sys::Win32::Graphics::Gdi::RGBQUAD {
                        rgbBlue: 0,
                        rgbGreen: 0,
                        rgbRed: 0,
                        rgbReserved: 0,
                    }],
                    };
                    StretchDIBits(
                        hdc, 0, 0, dst_w, dst_h,
                        0, 0, bmp.width, bmp.height,
                        bmp.bgra.as_ptr() as _,
                        &bmi, DIB_RGB_COLORS, SRCCOPY,
                    );
                }

                if bmp.show_text {
                    SetBkMode(hdc, TRANSPARENT as i32);
                    SetTextColor(hdc, 0x00F8FAFC as COLORREF);
                    let font_name = wide("Segoe UI");
                    if !bmp.message.is_empty() {
                        let font = CreateFontW(34, 0, 0, 0, FW_BOLD as i32, 0, 0, 0, DEFAULT_CHARSET as u32, 0, 0, 0, 0, font_name.as_ptr());
                        let old = SelectObject(hdc, font as _);
                        let mut text_rc = RECT { left: 20, top: dst_h / 2 - 48, right: dst_w - 20, bottom: dst_h / 2 + 8 };
                        let mut t = wide(&bmp.message);
                        DrawTextW(hdc, t.as_mut_ptr(), -1, &mut text_rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                        SelectObject(hdc, old);
                        DeleteObject(font as _);
                    }
                    if !bmp.subtitle.is_empty() {
                        SetTextColor(hdc, 0x00CBD5E1 as COLORREF);
                        let font = CreateFontW(18, 0, 0, 0, FW_NORMAL as i32, 0, 0, 0, DEFAULT_CHARSET as u32, 0, 0, 0, 0, font_name.as_ptr());
                        let old = SelectObject(hdc, font as _);
                        let mut sub_rc = RECT { left: 20, top: dst_h / 2 + 6, right: dst_w - 20, bottom: dst_h / 2 + 46 };
                        let mut t = wide(&bmp.subtitle);
                        DrawTextW(hdc, t.as_mut_ptr(), -1, &mut sub_rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                        SelectObject(hdc, old);
                        DeleteObject(font as _);
                    }
                }
            }
            windows_sys::Win32::Graphics::Gdi::EndPaint(hwnd, &ps);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

pub enum OverlayCmd {
    Show(AppSettings),
    Hide,
    Shutdown,
}

pub struct OverlayController {
    tx: std::sync::mpsc::Sender<OverlayCmd>,
    visible: bool,
}

impl OverlayController {
    pub fn spawn() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<OverlayCmd>();
        thread::spawn(move || unsafe {
            let hinst = GetModuleHandleW(std::ptr::null());
            let class_name = wide("FaceGuardOverlayClass");
            let wc = WNDCLASSW {
                style: 0,
                lpfnWndProc: Some(overlay_wnd_proc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                hIcon: std::ptr::null_mut(),
                hCursor: std::ptr::null_mut(),
                hbrBackground: std::ptr::null_mut(),
                lpszMenuName: std::ptr::null(),
                lpszClassName: class_name.as_ptr(),
            };
            RegisterClassW(&wc);

            let mut hwnds: Vec<HWND> = Vec::new();
            let st = state_ref();

            let create_windows = |rects: &[RECT], out: &mut Vec<HWND>| {
                for h in out.drain(..) {
                    DestroyWindow(h);
                }
                for (i, r) in rects.iter().enumerate() {
                    let h = CreateWindowExW(
                        WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
                        class_name.as_ptr(),
                        wide("FaceGuard Overlay").as_ptr(),
                        WS_POPUP,
                        r.left, r.top, r.right - r.left, r.bottom - r.top,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        hinst,
                        std::ptr::null(),
                    );
                    windows_sys::Win32::UI::WindowsAndMessaging::SetWindowLongPtrW(
                        h,
                        windows_sys::Win32::UI::WindowsAndMessaging::GWLP_USERDATA,
                        i as isize,
                    );
                    out.push(h);
                }
            };

            loop {
                while let Ok(cmd) = rx.try_recv() {
                    match cmd {
                        OverlayCmd::Show(cfg) => {
                            let rects = enumerate_monitors();
                            let bitmaps: Vec<(RECT, OverlayBitmap)> = rects
                                .iter()
                                .map(|&r| (r, capture_and_stylize_monitor(r, &cfg)))
                                .collect();
                            {
                                let mut guard = st.lock().unwrap();
                                guard.visible = true;
                                guard.bitmaps = bitmaps;
                            }
                            if hwnds.len() != rects.len() {
                                create_windows(&rects, &mut hwnds);
                            }
                            for (h, r) in hwnds.iter().zip(rects.iter()) {
                                SetWindowPos(
                                    *h, HWND_TOPMOST,
                                    r.left, r.top, r.right - r.left, r.bottom - r.top,
                                    SWP_SHOWWINDOW | SWP_NOACTIVATE,
                                );
                                ShowWindow(*h, SW_SHOWNA);
                                windows_sys::Win32::Graphics::Gdi::InvalidateRect(*h, std::ptr::null(), 0);
                            }
                        }
                        OverlayCmd::Hide => {
                            {
                                let mut guard = st.lock().unwrap();
                                guard.visible = false;
                            }
                            for h in &hwnds {
                                ShowWindow(*h, SW_HIDE);
                            }
                        }
                        OverlayCmd::Shutdown => {
                            for h in hwnds.drain(..) {
                                DestroyWindow(h);
                            }
                            return;
                        }
                    }
                }

                // Pump Win32 messages non-blockingly so overlays paint immediately
                let mut msg: MSG = std::mem::zeroed();
                while windows_sys::Win32::UI::WindowsAndMessaging::PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, windows_sys::Win32::UI::WindowsAndMessaging::PM_REMOVE) != 0 {
                    if msg.message == windows_sys::Win32::UI::WindowsAndMessaging::WM_QUIT {
                        return;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                thread::sleep(std::time::Duration::from_millis(16));
            }
        });

        Self { tx, visible: false }
    }

    pub fn set_visible(&mut self, show: bool, cfg: &AppSettings) {
        if show && !self.visible {
            self.visible = true;
            let _ = self.tx.send(OverlayCmd::Show(cfg.clone()));
        } else if !show && self.visible {
            self.visible = false;
            let _ = self.tx.send(OverlayCmd::Hide);
        }
    }

    pub fn refresh(&mut self, cfg: &AppSettings) {
        if self.visible {
            let _ = self.tx.send(OverlayCmd::Show(cfg.clone()));
        }
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }
}

impl Drop for OverlayController {
    fn drop(&mut self) {
        let _ = self.tx.send(OverlayCmd::Shutdown);
    }
}
