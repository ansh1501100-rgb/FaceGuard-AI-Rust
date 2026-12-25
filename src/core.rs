//! Pure Rust FaceGuard AI core:
//!   - Multi-expression FaceGallery with immutable core anchors + safe adaptive learned memory
//!   - Owner-priority 8-state hysteresis PresenceStateMachine with gesture overrides

use crate::dpapi::{load_encrypted_json, save_encrypted_json};
use crate::gesture::HandGesture;
use crate::settings::{app_data_dir, AppSettings};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

pub const MAX_CORE_SAMPLES: usize = 16;
pub const MAX_LEARNED_SAMPLES: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresenceState {
    Initializing,
    NoFaceDetected,
    UnknownFace,
    RegisteredFaceDetected,
    UserPresent,
    UserAbsent,
    PrivacyProtectionActive,
    CameraUnavailable,
}

impl PresenceState {
    pub fn as_code(self) -> &'static str {
        match self {
            PresenceState::Initializing => "INITIALIZING",
            PresenceState::NoFaceDetected => "NO_FACE_DETECTED",
            PresenceState::UnknownFace => "UNKNOWN_FACE",
            PresenceState::RegisteredFaceDetected => "REGISTERED_FACE_DETECTED",
            PresenceState::UserPresent => "USER_PRESENT",
            PresenceState::UserAbsent => "USER_ABSENT",
            PresenceState::PrivacyProtectionActive => "PRIVACY_PROTECTION_ACTIVE",
            PresenceState::CameraUnavailable => "CAMERA_UNAVAILABLE",
        }
    }

    pub fn all() -> &'static [PresenceState] {
        &[
            PresenceState::Initializing,
            PresenceState::NoFaceDetected,
            PresenceState::UnknownFace,
            PresenceState::RegisteredFaceDetected,
            PresenceState::UserPresent,
            PresenceState::UserAbsent,
            PresenceState::PrivacyProtectionActive,
            PresenceState::CameraUnavailable,
        ]
    }
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-12 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return -1.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceGallery {
    pub label: String,
    pub core: Vec<Vec<f32>>,
    pub learned: Vec<Vec<f32>>,
    pub consistency: f32,
    #[serde(skip)]
    centroid: Vec<f32>,
}

impl FaceGallery {
    pub fn empty() -> Self {
        Self {
            label: "Owner".into(),
            core: Vec::new(),
            learned: Vec::new(),
            consistency: 0.0,
            centroid: Vec::new(),
        }
    }

    pub fn from_samples(label: String, samples: Vec<Vec<f32>>) -> Self {
        let core: Vec<Vec<f32>> = samples
            .into_iter()
            .filter(|s| s.len() >= 64)
            .take(MAX_CORE_SAMPLES)
            .map(|s| l2_normalize(&s))
            .collect();
        let mut g = Self {
            label: if label.trim().is_empty() { "Owner".into() } else { label.trim().to_string() },
            core,
            learned: Vec::new(),
            consistency: 0.0,
            centroid: Vec::new(),
        };
        g.rebuild();
        g
    }

    pub fn append_core(&mut self, samples: Vec<Vec<f32>>) {
        for s in samples.into_iter().filter(|s| s.len() >= 64) {
            self.core.push(l2_normalize(&s));
        }
        if self.core.len() > MAX_CORE_SAMPLES {
            let drain = self.core.len() - MAX_CORE_SAMPLES;
            self.core.drain(0..drain);
        }
        self.rebuild();
    }

    pub fn rebuild(&mut self) {
        if self.core.is_empty() {
            self.centroid.clear();
            self.consistency = 0.0;
            return;
        }
        let dim = self.core[0].len();
        let mut sum = vec![0.0f32; dim];
        for v in &self.core {
            if v.len() == dim {
                for i in 0..dim {
                    sum[i] += v[i];
                }
            }
        }
        self.centroid = l2_normalize(&sum);
        let sim_sum: f32 = self.core.iter().map(|v| dot(v, &self.centroid)).sum();
        self.consistency = sim_sum / (self.core.len() as f32);
    }

    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Returns `(fused_score, max_core_score)` resilient to expression & pose changes.
    pub fn score(&self, embedding: &[f32]) -> (f32, f32) {
        if self.core.is_empty() {
            return (-1.0, -1.0);
        }
        let emb = l2_normalize(embedding);
        let max_core = self
            .core
            .iter()
            .map(|v| dot(&emb, v))
            .fold(-1.0f32, f32::max);
        let cent_sim = if self.centroid.is_empty() {
            max_core
        } else {
            dot(&emb, &self.centroid)
        };
        let max_learned = self
            .learned
            .iter()
            .map(|v| dot(&emb, v))
            .fold(-1.0f32, f32::max);

        let blended = 0.40 * cent_sim + 0.60 * max_core;
        let fused = blended.max(max_core).max(max_learned * 0.96);
        (fused, max_core)
    }

    /// Safely store diverse high-confidence owner appearances anchored strictly to `core`.
    pub fn maybe_learn(&mut self, embedding: &[f32], threshold: f32) -> bool {
        if self.core.is_empty() {
            return false;
        }
        let emb = l2_normalize(embedding);
        let (_, max_core) = self.score(&emb);
        let learn_gate = (threshold + 0.14).max(0.52);
        if max_core < learn_gate {
            return false;
        }
        let closest = self
            .core
            .iter()
            .chain(self.learned.iter())
            .map(|v| dot(&emb, v))
            .fold(-1.0f32, f32::max);
        if (1.0 - closest) < 0.06 {
            return false;
        }
        if self.learned.len() >= MAX_LEARNED_SAMPLES {
            self.learned.remove(0);
        }
        self.learned.push(emb);
        true
    }

    fn path() -> PathBuf {
        app_data_dir().join("owner_gallery_rs.enc")
    }

    pub fn load_from_disk() -> Self {
        if let Some(mut g) = load_encrypted_json::<FaceGallery>(&Self::path()) {
            g.rebuild();
            return g;
        }
        Self::empty()
    }

    pub fn save_to_disk(&self) -> Result<(), String> {
        save_encrypted_json(&Self::path(), self)
    }

    pub fn delete_from_disk(&mut self) {
        let _ = fs::remove_file(Self::path());
        *self = Self::empty();
    }
}

#[derive(Debug, Clone, Default)]
pub struct FrameFaceSummary {
    pub total_faces: usize,
    pub owner_matched: bool,
    pub unknown_count: usize,
    pub best_score: f32,
}

#[derive(Debug, Clone)]
pub struct StateSnapshot {
    pub state: PresenceState,
    pub privacy_active: bool,
    pub absence_elapsed_sec: f32,
    pub absence_remaining_sec: f32,
    pub owner_streak: u32,
    pub total_faces: usize,
    pub owner_matched: bool,
    pub unknown_count: usize,
    pub best_score: f32,
    pub active_gesture: HandGesture,
    pub peace_hold_remaining_sec: f32,
    pub gesture_locked: bool,
    pub reason: String,
}

pub struct PresenceStateMachine {
    pub state: PresenceState,
    owner_streak: u32,
    absence_started_at: Option<f64>,
    unknown_started_at: Option<f64>,
    privacy_active: bool,
    manual_gesture_lock: bool,
    peace_hold_until: Option<f64>,
    last_reason: String,
}

impl PresenceStateMachine {
    pub fn new() -> Self {
        Self {
            state: PresenceState::Initializing,
            owner_streak: 0,
            absence_started_at: None,
            unknown_started_at: None,
            privacy_active: false,
            manual_gesture_lock: false,
            peace_hold_until: None,
            last_reason: "Starting FaceGuard AI…".into(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn snap(&self, now: f64, s: &FrameFaceSummary, cfg: &AppSettings, gesture: HandGesture) -> StateSnapshot {
        let abs_elapsed = self.absence_started_at.map(|t| (now - t).max(0.0) as f32).unwrap_or(0.0);
        let abs_rem = if self.absence_started_at.is_some() {
            (cfg.absence_timeout_sec - abs_elapsed).max(0.0)
        } else {
            cfg.absence_timeout_sec
        };
        let peace_rem = self
            .peace_hold_until
            .map(|t| (t - now).max(0.0) as f32)
            .unwrap_or(0.0);

        StateSnapshot {
            state: self.state,
            privacy_active: self.privacy_active,
            absence_elapsed_sec: abs_elapsed,
            absence_remaining_sec: abs_rem,
            owner_streak: self.owner_streak,
            total_faces: s.total_faces,
            owner_matched: s.owner_matched,
            unknown_count: s.unknown_count,
            best_score: s.best_score,
            active_gesture: gesture,
            peace_hold_remaining_sec: peace_rem,
            gesture_locked: self.manual_gesture_lock,
            reason: self.last_reason.clone(),
        }
    }

    pub fn mark_camera_unavailable(&mut self, now: f64, cfg: &AppSettings, reason: &str) -> StateSnapshot {
        self.state = PresenceState::CameraUnavailable;
        self.owner_streak = 0;
        self.last_reason = reason.to_string();
        if cfg.fail_closed_on_camera_error {
            self.privacy_active = true;
        }
        self.snap(now, &FrameFaceSummary::default(), cfg, HandGesture::None)
    }

    pub fn step(
        &mut self,
        now: f64,
        summary: &FrameFaceSummary,
        has_template: bool,
        gesture: HandGesture,
        cfg: &AppSettings,
    ) -> StateSnapshot {
        let g = if cfg.gestures_enabled { gesture } else { HandGesture::None };

        // --- Hand gesture overrides (work even when face is obstructed!) ---
        if cfg.gestures_enabled {
            if g == HandGesture::ThumbsDown {
                self.manual_gesture_lock = true;
                self.peace_hold_until = None;
                self.owner_streak = 0;
                self.privacy_active = true;
                self.state = PresenceState::PrivacyProtectionActive;
                self.last_reason = "Thumbs down 👎 — privacy turned ON".into();
                return self.snap(now, summary, cfg, g);
            }
            if g == HandGesture::Peace {
                self.manual_gesture_lock = false;
                self.absence_started_at = None;
                self.unknown_started_at = None;
                self.peace_hold_until = Some(now + cfg.peace_hold_sec.max(3.0) as f64);
                self.privacy_active = false;
                self.state = PresenceState::UserPresent;
                self.last_reason = "Peace sign ✌️ recognized — owner present override".into();
                return self.snap(now, summary, cfg, g);
            }
        }

        if self.manual_gesture_lock {
            self.privacy_active = true;
            self.state = PresenceState::PrivacyProtectionActive;
            self.last_reason = "Locked by thumbs down 👎 — show peace sign ✌️ to unlock".into();
            return self.snap(now, summary, cfg, g);
        }

        if !has_template {
            self.owner_streak = 0;
            self.absence_started_at = None;
            self.privacy_active = false;
            self.state = if summary.total_faces == 0 {
                PresenceState::NoFaceDetected
            } else {
                PresenceState::UnknownFace
            };
            self.last_reason = "Enroll your face to enable automatic protection".into();
            return self.snap(now, summary, cfg, g);
        }

        let onlooker_threat = cfg.strict_multi_face
            && cfg.unknown_triggers_privacy
            && summary.owner_matched
            && summary.unknown_count > 0;

        // Owner IS in front of camera -> stay unlocked!
        if summary.owner_matched && !onlooker_threat {
            self.absence_started_at = None;
            self.unknown_started_at = None;
            self.peace_hold_until = None;
            self.owner_streak += 1;

            if self.owner_streak >= cfg.confirm_frames.max(1) {
                self.state = PresenceState::UserPresent;
                self.privacy_active = false;
                self.last_reason = if summary.unknown_count > 0 {
                    "Owner verified (others nearby — unlocked)".into()
                } else {
                    "Registered owner verified".into()
                };
            } else {
                self.state = PresenceState::RegisteredFaceDetected;
                self.last_reason = format!("Verifying owner ({}/{})", self.owner_streak, cfg.confirm_frames);
            }
            return self.snap(now, summary, cfg, g);
        }

        // Peace-sign hold keeps screen unlocked when face is covered/obstructed
        if let Some(until) = self.peace_hold_until {
            if now < until {
                self.absence_started_at = None;
                self.privacy_active = false;
                self.state = PresenceState::UserPresent;
                self.last_reason = format!("Owner present via ✌️ peace sign ({:.0}s hold)", until - now);
                return self.snap(now, summary, cfg, g);
            } else {
                self.peace_hold_until = None;
            }
        }

        self.owner_streak = 0;

        // Owner NOT matched — unknown face present
        if summary.total_faces > 0 && (summary.unknown_count > 0 || onlooker_threat) {
            let abs_start = *self.absence_started_at.get_or_insert(now);
            let unk_start = *self.unknown_started_at.get_or_insert(now);
            let abs_elapsed = (now - abs_start) as f32;
            let unk_elapsed = (now - unk_start) as f32;

            if cfg.unknown_triggers_privacy && unk_elapsed >= 1.5 {
                self.state = PresenceState::PrivacyProtectionActive;
                self.privacy_active = true;
                self.last_reason = "Unrecognized face — privacy ON".into();
            } else if abs_elapsed >= cfg.absence_timeout_sec {
                self.state = PresenceState::PrivacyProtectionActive;
                self.privacy_active = true;
                self.last_reason = "Owner absent — privacy screen active".into();
            } else {
                self.state = PresenceState::UnknownFace;
                self.last_reason = "Owner not matched — show ✌️ if face is obstructed".into();
            }
            return self.snap(now, summary, cfg, g);
        }

        // No face detected
        self.unknown_started_at = None;
        let abs_start = *self.absence_started_at.get_or_insert(now);
        let abs_elapsed = (now - abs_start) as f32;

        if self.privacy_active || abs_elapsed >= cfg.absence_timeout_sec {
            self.state = PresenceState::PrivacyProtectionActive;
            self.privacy_active = true;
            self.last_reason = "Owner absent — show face or ✌️ peace sign to unlock".into();
        } else if abs_elapsed >= (cfg.absence_timeout_sec * 0.4).min(1.2) {
            self.state = PresenceState::UserAbsent;
            self.last_reason = "Owner stepped away — countdown active".into();
        } else {
            self.state = PresenceState::NoFaceDetected;
            self.last_reason = "No face in view — show ✌️ if obstructed".into();
        }

        self.snap(now, summary, cfg, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut v = Vec::with_capacity(128);
        for _ in 0..128 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = ((s >> 33) as f32) / (u32::MAX as f32) - 0.25;
            v.push(x);
        }
        l2_normalize(&v)
    }

    #[test]
    fn gallery_handles_expression_variation_and_blocks_drift() {
        let neutral = unit(1);
        let smile: Vec<f32> = l2_normalize(
            &neutral.iter().zip(unit(2)).map(|(a, b)| 0.72 * a + 0.69 * b).collect::<Vec<_>>()
        );
        let mut g = FaceGallery::from_samples("Ansh".into(), vec![neutral.clone(), smile.clone()]);
        assert_eq!(g.core.len(), 2);
        let (s, _) = g.score(&smile);
        assert!(s > 0.99);

        // Stranger rejected by adaptive learning
        assert!(!g.maybe_learn(&unit(999), 0.36));
        assert!(g.learned.is_empty());

        // Authentic varied owner pose accepted once
        let pose: Vec<f32> = l2_normalize(
            &neutral.iter().zip(unit(3)).map(|(a, b)| 0.85 * a + 0.52 * b).collect::<Vec<_>>()
        );
        assert!(g.maybe_learn(&pose, 0.36));
        assert!(!g.maybe_learn(&pose, 0.36));
    }

    #[test]
    fn state_machine_owner_priority_and_gestures() {
        let mut sm = PresenceStateMachine::new();
        let cfg = AppSettings::default();
        let empty = FrameFaceSummary::default();

        sm.step(1.0, &empty, true, HandGesture::None, &cfg);
        let priv_snap = sm.step(7.0, &empty, true, HandGesture::None, &cfg);
        assert!(priv_snap.privacy_active);

        // Peace sign unlocks even with no face
        let peace = sm.step(7.5, &empty, true, HandGesture::Peace, &cfg);
        assert!(!peace.privacy_active);
        assert_eq!(peace.state, PresenceState::UserPresent);

        // Thumbs down immediately locks privacy ON
        let down = sm.step(8.0, &empty, true, HandGesture::ThumbsDown, &cfg);
        assert!(down.privacy_active);
        assert!(down.gesture_locked);

        // Even owner face stays locked until peace sign
        let owner = FrameFaceSummary { total_faces: 1, owner_matched: true, unknown_count: 0, best_score: 0.8 };
        let still_locked = sm.step(9.0, &owner, true, HandGesture::None, &cfg);
        assert!(still_locked.privacy_active);

        let unlocked = sm.step(9.5, &owner, true, HandGesture::Peace, &cfg);
        assert!(!unlocked.privacy_active);
        assert!(!unlocked.gesture_locked);
    }
}
