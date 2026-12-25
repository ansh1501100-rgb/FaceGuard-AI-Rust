use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrivacyEffect {
    Blur,
    Pixelate,
    Black,
    Custom,
}

impl PrivacyEffect {
    pub fn label(self) -> &'static str {
        match self {
            PrivacyEffect::Blur => "Blur",
            PrivacyEffect::Pixelate => "Pixelation",
            PrivacyEffect::Black => "Black Screen",
            PrivacyEffect::Custom => "Custom Screen",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerfMode {
    Battery,
    Balanced,
    Responsive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub effect: PrivacyEffect,
    pub blur_intensity: u32,
    pub pixel_block_size: u32,
    pub black_show_hint: bool,
    pub custom_image_path: String,
    pub custom_scrim_opacity: f32,
    pub custom_message: String,
    pub custom_subtitle: String,
    pub custom_show_clock: bool,

    pub absence_timeout_sec: f32,
    pub confirm_frames: u32,
    pub confidence_threshold: f32,
    pub adaptive_learning: bool,
    pub strict_multi_face: bool,
    pub unknown_triggers_privacy: bool,
    pub fail_closed_on_camera_error: bool,

    pub gestures_enabled: bool,
    pub peace_hold_sec: f32,
    pub gesture_confirm_frames: u32,

    pub camera_index: u32,
    pub perf_mode: PerfMode,
    pub auto_lock_enabled: bool,
    pub auto_lock_delay_sec: u32,
    pub minimize_to_tray: bool,
    pub show_skeleton_overlay: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            effect: PrivacyEffect::Blur,
            blur_intensity: 26,
            pixel_block_size: 22,
            black_show_hint: true,
            custom_image_path: String::new(),
            custom_scrim_opacity: 0.45,
            custom_message: "Screen Protected by FaceGuard AI".into(),
            custom_subtitle: "Look at the camera or show ✌️ peace sign to unlock".into(),
            custom_show_clock: true,

            absence_timeout_sec: 5.0,
            confirm_frames: 3,
            confidence_threshold: 0.36,
            adaptive_learning: true,
            strict_multi_face: false,       // Owner-priority default!
            unknown_triggers_privacy: false, // Only act when owner is NOT in front of camera
            fail_closed_on_camera_error: true,

            gestures_enabled: true,
            peace_hold_sec: 12.0,
            gesture_confirm_frames: 3,

            camera_index: 0,
            perf_mode: PerfMode::Balanced,
            auto_lock_enabled: false,
            auto_lock_delay_sec: 60,
            minimize_to_tray: true,
            show_skeleton_overlay: true,
        }
    }
}

pub fn app_data_dir() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("FaceGuard AI");
    let _ = fs::create_dir_all(&dir);
    dir
}

impl AppSettings {
    pub fn load() -> Self {
        let path = app_data_dir().join("settings_rs.json");
        fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<AppSettings>(&s).ok())
            .unwrap_or_default()
            .sanitized()
    }

    pub fn sanitized(mut self) -> Self {
        self.blur_intensity = self.blur_intensity.clamp(6, 64);
        self.pixel_block_size = self.pixel_block_size.clamp(6, 64);
        self.custom_scrim_opacity = self.custom_scrim_opacity.clamp(0.0, 0.9);
        self.absence_timeout_sec = self.absence_timeout_sec.clamp(1.0, 120.0);
        self.confirm_frames = self.confirm_frames.clamp(1, 12);
        self.confidence_threshold = self.confidence_threshold.clamp(0.22, 0.75);
        self.peace_hold_sec = self.peace_hold_sec.clamp(3.0, 120.0);
        self.gesture_confirm_frames = self.gesture_confirm_frames.clamp(1, 8);
        self.auto_lock_delay_sec = self.auto_lock_delay_sec.clamp(10, 600);
        self
    }

    pub fn save(&self) {
        let path = app_data_dir().join("settings_rs.json");
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }
}
