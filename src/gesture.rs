//! Hand skeleton topology + orientation-invariant angle/ratio gesture classifier.
//! Supports LIVE visualization (21 joint dots + bone connections + per-finger readout).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandGesture {
    None,
    Peace,
    ThumbsDown,
}

impl HandGesture {
    pub fn label(self) -> &'static str {
        match self {
            HandGesture::None => "None",
            HandGesture::Peace => "PEACE ✌️",
            HandGesture::ThumbsDown => "THUMBS DOWN 👎",
        }
    }
}

/// Standard 21-joint MediaPipe bone connections (wrist -> each finger chain + palm arch).
pub const HAND_CONNECTIONS: &[(usize, usize)] = &[
    // Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    // Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    // Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    // Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    // Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    // Knuckle palm bridge
    (5, 9), (9, 13), (13, 17),
];

#[derive(Debug, Clone, Copy, Default)]
pub struct FingerState {
    pub thumb_ext: bool,
    pub thumb_down: bool,
    pub index_ext: bool,
    pub middle_ext: bool,
    pub ring_ext: bool,
    pub pinky_ext: bool,
    pub index_angle: f32,
    pub middle_angle: f32,
    pub ring_angle: f32,
    pub pinky_angle: f32,
    pub thumb_angle: f32,
    pub v_spread: f32,
}

#[derive(Debug, Clone)]
pub struct HandDetection {
    /// Normalized [0..1] `(x, y, z)` coordinates in the display frame (y increases downward).
    pub landmarks: [[f32; 3]; 21],
    pub confidence: f32,
    pub gesture: HandGesture,
    pub fingers: FingerState,
}

#[inline]
fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

/// Interior angle at joint `b` (degrees, 0..180) formed by segments `a->b` and `c->b`.
#[inline]
fn joint_angle_deg(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let bax = a[0] - b[0];
    let bay = a[1] - b[1];
    let bcx = c[0] - b[0];
    let bcy = c[1] - b[1];
    let na = (bax * bax + bay * bay).sqrt();
    let nc = (bcx * bcx + bcy * bcy).sqrt();
    if na < 1e-6 || nc < 1e-6 {
        return 0.0;
    }
    let cos = ((bax * bcx + bay * bcy) / (na * nc)).clamp(-1.0, 1.0);
    cos.acos().to_degrees()
}

pub fn analyze_hand(lm: &[[f32; 3]; 21]) -> (HandGesture, FingerState) {
    let wrist = lm[0];
    let palm = dist2(wrist, lm[9]).max(dist2(lm[5], lm[17])).max(1e-4);

    // Combine angle straightness AND wrist-to-tip distance ratio for rock-solid classification
    let finger_ext = |mcp: usize, pip: usize, dip: usize, tip: usize| -> (bool, f32) {
        let ang_pip = joint_angle_deg(lm[mcp], lm[pip], lm[dip]);
        let ang_dip = joint_angle_deg(lm[pip], lm[dip], lm[tip]);
        let avg_ang = 0.6 * ang_pip + 0.4 * ang_dip;
        let tip_d = dist2(wrist, lm[tip]);
        let pip_d = dist2(wrist, lm[pip]);
        let extended = avg_ang > 142.0 && tip_d > pip_d * 1.10;
        (extended, avg_ang)
    };

    let (index_ext, index_angle) = finger_ext(5, 6, 7, 8);
    let (middle_ext, middle_angle) = finger_ext(9, 10, 11, 12);
    let (ring_ext, ring_angle) = finger_ext(13, 14, 15, 16);
    let (pinky_ext, pinky_angle) = finger_ext(17, 18, 19, 20);

    // Curled checks are slightly more forgiving than strict NOT-extended
    let is_curled = |mcp: usize, pip: usize, tip: usize, angle: f32| -> bool {
        angle < 125.0 || dist2(wrist, lm[tip]) < dist2(wrist, lm[pip]) * 1.12 || dist2(lm[mcp], lm[tip]) < palm * 0.58
    };
    let index_curled = is_curled(5, 6, 8, index_angle);
    let middle_curled = is_curled(9, 10, 12, middle_angle);
    let ring_curled = is_curled(13, 14, 16, ring_angle);
    let pinky_curled = is_curled(17, 18, 20, pinky_angle);

    // Thumb metrics: measure shaft straightness at IP joint (2 -> 3 -> 4), NOT CMC bend!
    let thumb_angle = joint_angle_deg(lm[2], lm[3], lm[4]);
    let thumb_out_dist = dist2(lm[4], lm[5]);
    let thumb_ext = thumb_angle > 135.0 && thumb_out_dist > palm * 0.34;

    // Thumb pointing DOWN in normalized image coordinates (+y is DOWN)
    let dy_thumb = lm[4][1] - lm[2][1];
    let dx_thumb = (lm[4][0] - lm[2][0]).abs();
    let thumb_down = thumb_ext
        && lm[4][1] > lm[3][1]
        && dy_thumb > palm * 0.24
        && dy_thumb > dx_thumb * 0.72;

    let v_spread = dist2(lm[8], lm[12]) / palm;

    let fingers = FingerState {
        thumb_ext,
        thumb_down,
        index_ext,
        middle_ext,
        ring_ext,
        pinky_ext,
        index_angle,
        middle_angle,
        ring_angle,
        pinky_angle,
        thumb_angle,
        v_spread,
    };

    // PEACE (✌️): index + middle straight in a V, ring + pinky curled
    let gesture = if index_ext && middle_ext && ring_curled && pinky_curled && v_spread > 0.20 {
        HandGesture::Peace
    } else if thumb_down && index_curled && middle_curled && ring_curled && pinky_curled {
        HandGesture::ThumbsDown
    } else {
        HandGesture::None
    };

    (gesture, fingers)
}

pub struct GestureSmoother {
    confirm_frames: u32,
    last: HandGesture,
    streak: u32,
}

impl GestureSmoother {
    pub fn new(confirm_frames: u32) -> Self {
        Self {
            confirm_frames: confirm_frames.max(1),
            last: HandGesture::None,
            streak: 0,
        }
    }

    pub fn set_confirm_frames(&mut self, frames: u32) {
        self.confirm_frames = frames.max(1);
    }

    pub fn update(&mut self, raw: HandGesture) -> HandGesture {
        if raw == HandGesture::None {
            self.last = HandGesture::None;
            self.streak = 0;
            return HandGesture::None;
        }
        if raw == self.last {
            self.streak += 1;
        } else {
            self.last = raw;
            self.streak = 1;
        }
        if self.streak >= self.confirm_frames {
            raw
        } else {
            HandGesture::None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_hand(kind: &str) -> [[f32; 3]; 21] {
        let mut p = [[0.5, 0.7, 0.0]; 21];
        p[0] = [0.50, 0.80, 0.0];
        p[1] = [0.42, 0.73, 0.0];
        p[2] = [0.37, 0.65, 0.0];
        p[5] = [0.43, 0.60, 0.0];
        p[9] = [0.50, 0.60, 0.0];
        p[13] = [0.56, 0.61, 0.0];
        p[17] = [0.62, 0.64, 0.0];

        match kind {
            "peace" => {
                p[3] = [0.45, 0.62, 0.0];
                p[4] = [0.49, 0.60, 0.0];
                // Index straight up-left
                p[6] = [0.41, 0.49, 0.0];
                p[7] = [0.39, 0.40, 0.0];
                p[8] = [0.37, 0.31, 0.0];
                // Middle straight up-right
                p[10] = [0.52, 0.48, 0.0];
                p[11] = [0.54, 0.39, 0.0];
                p[12] = [0.56, 0.30, 0.0];
                // Ring & pinky curled
                p[14] = [0.56, 0.56, 0.0];
                p[15] = [0.56, 0.64, 0.0];
                p[16] = [0.55, 0.69, 0.0];
                p[18] = [0.62, 0.59, 0.0];
                p[19] = [0.61, 0.66, 0.0];
                p[20] = [0.60, 0.71, 0.0];
            }
            "thumbs_down" => {
                p[2] = [0.40, 0.68, 0.0];
                p[3] = [0.38, 0.78, 0.0];
                p[4] = [0.37, 0.90, 0.0];
                for &(mcp, pip, dip, tip) in &[(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)] {
                    let [mx, my, _] = p[mcp];
                    p[pip] = [mx + 0.01, my + 0.02, 0.0];
                    p[dip] = [mx, my + 0.06, 0.0];
                    p[tip] = [mx, my + 0.10, 0.0];
                }
            }
            _ => {
                // Open palm
                p[3] = [0.31, 0.57, 0.0];
                p[4] = [0.27, 0.50, 0.0];
                for &(mcp, pip, dip, tip) in &[(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)] {
                    let [mx, my, _] = p[mcp];
                    p[pip] = [mx, my - 0.10, 0.0];
                    p[dip] = [mx, my - 0.18, 0.0];
                    p[tip] = [mx, my - 0.25, 0.0];
                }
            }
        }
        p
    }

    #[test]
    fn recognizes_peace_and_thumbs_down_and_ignores_open_palm() {
        assert_eq!(analyze_hand(&synth_hand("peace")).0, HandGesture::Peace);
        assert_eq!(analyze_hand(&synth_hand("thumbs_down")).0, HandGesture::ThumbsDown);
        assert_eq!(analyze_hand(&synth_hand("open")).0, HandGesture::None);
    }

    #[test]
    fn smoother_requires_consecutive_frames() {
        let mut s = GestureSmoother::new(3);
        assert_eq!(s.update(HandGesture::Peace), HandGesture::None);
        assert_eq!(s.update(HandGesture::Peace), HandGesture::None);
        assert_eq!(s.update(HandGesture::Peace), HandGesture::Peace);
        assert_eq!(s.update(HandGesture::None), HandGesture::None);
    }
}
