//! Pure Rust fast image processing helpers (zero OpenCV dependency!):
//!   - RGB frame buffer with zero-bloat bilinear resize & letterbox
//!   - 5-point Umeyama similarity transform alignment (for SFace 112x112)
//!   - Affine rotate/crop (for MediaPipe HandPose 224x224)
//!   - Fast multi-pass separable box blur & mosaic pixelation (for privacy overlays)
//!   - Enrollment quality assessment (brightness, sharpness, centering)

#[derive(Debug, Clone)]
pub struct RgbFrame {
    pub width: u32,
    pub height: u32,
    /// Packed RGB u8 bytes, length = width * height * 3
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Self {
        Self { width, height, data }
    }

    pub fn mirror_horizontal(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        for y in 0..h {
            let row = y * w * 3;
            for x in 0..(w / 2) {
                let l = row + x * 3;
                let r = row + (w - 1 - x) * 3;
                self.data.swap(l, r);
                self.data.swap(l + 1, r + 1);
                self.data.swap(l + 2, r + 2);
            }
        }
    }

    #[inline]
    pub fn sample_bilinear(&self, fx: f32, fy: f32) -> [f32; 3] {
        let w = self.width as i32;
        let h = self.height as i32;
        if fx < -0.5 || fy < -0.5 || fx > (w as f32) - 0.5 || fy > (h as f32) - 0.5 {
            return [0.0, 0.0, 0.0];
        }
        let cx = fx.clamp(0.0, (w - 1) as f32);
        let cy = fy.clamp(0.0, (h - 1) as f32);
        let x0 = cx.floor() as i32;
        let y0 = cy.floor() as i32;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let dx = cx - x0 as f32;
        let dy = cy - y0 as f32;

        let idx = |x: i32, y: i32| -> usize { ((y * w + x) * 3) as usize };
        let p00 = idx(x0, y0);
        let p10 = idx(x1, y0);
        let p01 = idx(x0, y1);
        let p11 = idx(x1, y1);

        let w00 = (1.0 - dx) * (1.0 - dy);
        let w10 = dx * (1.0 - dy);
        let w01 = (1.0 - dx) * dy;
        let w11 = dx * dy;

        [
            self.data[p00] as f32 * w00 + self.data[p10] as f32 * w10 + self.data[p01] as f32 * w01 + self.data[p11] as f32 * w11,
            self.data[p00 + 1] as f32 * w00 + self.data[p10 + 1] as f32 * w10 + self.data[p01 + 1] as f32 * w01 + self.data[p11 + 1] as f32 * w11,
            self.data[p00 + 2] as f32 * w00 + self.data[p10 + 2] as f32 * w10 + self.data[p01 + 2] as f32 * w01 + self.data[p11 + 2] as f32 * w11,
        ]
    }

    pub fn resize(&self, dst_w: u32, dst_h: u32) -> RgbFrame {
        let mut out = vec![0u8; (dst_w * dst_h * 3) as usize];
        let sx = self.width as f32 / dst_w as f32;
        let sy = self.height as f32 / dst_h as f32;
        for y in 0..dst_h {
            let fy = (y as f32 + 0.5) * sy - 0.5;
            for x in 0..dst_w {
                let fx = (x as f32 + 0.5) * sx - 0.5;
                let p = self.sample_bilinear(fx, fy);
                let o = ((y * dst_w + x) * 3) as usize;
                out[o] = p[0].clamp(0.0, 255.0) as u8;
                out[o + 1] = p[1].clamp(0.0, 255.0) as u8;
                out[o + 2] = p[2].clamp(0.0, 255.0) as u8;
            }
        }
        RgbFrame::new(dst_w, dst_h, out)
    }

    /// Resize keeping aspect ratio and pad with black to `(target, target)`.
    /// Returns `(letterboxed_frame, scale, pad_left, pad_top)`.
    pub fn letterbox_square(&self, target: u32) -> (RgbFrame, f32, f32, f32) {
        let scale = (target as f32 / self.width as f32).min(target as f32 / self.height as f32);
        let new_w = ((self.width as f32 * scale).round() as u32).clamp(1, target);
        let new_h = ((self.height as f32 * scale).round() as u32).clamp(1, target);
        let pad_left = ((target - new_w) / 2) as f32;
        let pad_top = ((target - new_h) / 2) as f32;

        let resized = self.resize(new_w, new_h);
        let mut canvas = vec![0u8; (target * target * 3) as usize];
        let pl = pad_left as u32;
        let pt = pad_top as u32;
        for y in 0..new_h {
            let src_row = (y * new_w * 3) as usize;
            let dst_row = (((y + pt) * target + pl) * 3) as usize;
            canvas[dst_row..dst_row + (new_w * 3) as usize]
                .copy_from_slice(&resized.data[src_row..src_row + (new_w * 3) as usize]);
        }
        (RgbFrame::new(target, target, canvas), scale, pad_left, pad_top)
    }

    /// Warp an oriented square crop centered at `(cx, cy)` with side `crop_size`
    /// rotated by `angle_rad` into a `(out_size, out_size)` RGB image.
    /// Used for MediaPipe HandPose 224x224 aligned input.
    pub fn warp_rotated_square(&self, cx: f32, cy: f32, crop_size: f32, angle_rad: f32, out_size: u32) -> RgbFrame {
        let mut out = vec![0u8; (out_size * out_size * 3) as usize];
        let half_out = out_size as f32 * 0.5;
        let scale = crop_size / out_size as f32;
        let cos_a = angle_rad.cos();
        let sin_a = angle_rad.sin();

        for y in 0..out_size {
            let dy = (y as f32 + 0.5 - half_out) * scale;
            for x in 0..out_size {
                let dx = (x as f32 + 0.5 - half_out) * scale;
                let sx = cx + cos_a * dx - sin_a * dy;
                let sy = cy + sin_a * dx + cos_a * dy;
                let p = self.sample_bilinear(sx, sy);
                let o = ((y * out_size + x) * 3) as usize;
                out[o] = p[0].clamp(0.0, 255.0) as u8;
                out[o + 1] = p[1].clamp(0.0, 255.0) as u8;
                out[o + 2] = p[2].clamp(0.0, 255.0) as u8;
            }
        }
        RgbFrame::new(out_size, out_size, out)
    }

    /// Align a face to the standard ArcFace/SFace 112x112 5-point template via
    /// exact closed-form 2D similarity transform (least-squares rotation + scale + translation).
    pub fn align_face_112(&self, src_pts: &[[f32; 2]; 5]) -> RgbFrame {
        // Canonical SFace / ArcFace 112x112 destination landmarks:
        // [right_eye, left_eye, nose_tip, right_mouth, left_mouth]
        const DST: [[f32; 2]; 5] = [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ];

        let mut sx_mean = 0.0f32;
        let mut sy_mean = 0.0f32;
        let mut dx_mean = 0.0f32;
        let mut dy_mean = 0.0f32;
        for i in 0..5 {
            sx_mean += src_pts[i][0] * 0.2;
            sy_mean += src_pts[i][1] * 0.2;
            dx_mean += DST[i][0] * 0.2;
            dy_mean += DST[i][1] * 0.2;
        }

        // Solve dst -> src similarity transform directly so sampling is inverse-mapped cleanly!
        let mut denom = 0.0f32;
        let mut num_a = 0.0f32;
        let mut num_b = 0.0f32;
        for i in 0..5 {
            let ux = DST[i][0] - dx_mean;
            let uy = DST[i][1] - dy_mean;
            let vx = src_pts[i][0] - sx_mean;
            let vy = src_pts[i][1] - sy_mean;
            denom += ux * ux + uy * uy;
            num_a += ux * vx + uy * vy;
            num_b += ux * vy - uy * vx;
        }
        let a = if denom > 1e-6 { num_a / denom } else { 1.0 };
        let b = if denom > 1e-6 { num_b / denom } else { 0.0 };

        let mut out = vec![0u8; 112 * 112 * 3];
        for y in 0..112 {
            let uy = y as f32 - dy_mean;
            for x in 0..112 {
                let ux = x as f32 - dx_mean;
                let sx = sx_mean + a * ux - b * uy;
                let sy = sy_mean + b * ux + a * uy;
                let p = self.sample_bilinear(sx, sy);
                let o = ((y * 112 + x) * 3) as usize;
                out[o] = p[0].clamp(0.0, 255.0) as u8;
                out[o + 1] = p[1].clamp(0.0, 255.0) as u8;
                out[o + 2] = p[2].clamp(0.0, 255.0) as u8;
            }
        }
        RgbFrame::new(112, 112, out)
    }
}

/// Fast BGRA separable box blur (3 passes approximates Gaussian blur) for Win32 privacy overlay.
pub fn blur_bgra_in_place(buf: &mut [u8], width: usize, height: usize, radius: usize) {
    if width == 0 || height == 0 || radius == 0 {
        return;
    }
    let r = radius.min(48);
    let mut temp = vec![0u8; buf.len()];
    let div = (r * 2 + 1) as u32;

    for _pass in 0..2 {
        // Horizontal pass
        for y in 0..height {
            let row = y * width * 4;
            let mut sb = 0u32;
            let mut sg = 0u32;
            let mut sr = 0u32;
            for i in 0..=r {
                let p = row + i.min(width - 1) * 4;
                sb += buf[p] as u32;
                sg += buf[p + 1] as u32;
                sr += buf[p + 2] as u32;
            }
            for _ in 0..r {
                let p = row;
                sb += buf[p] as u32;
                sg += buf[p + 1] as u32;
                sr += buf[p + 2] as u32;
            }
            for x in 0..width {
                let o = row + x * 4;
                temp[o] = (sb / div) as u8;
                temp[o + 1] = (sg / div) as u8;
                temp[o + 2] = (sr / div) as u8;
                temp[o + 3] = 255;

                let add_x = (x + r + 1).min(width - 1);
                let sub_x = x.saturating_sub(r);
                let pa = row + add_x * 4;
                let ps = row + sub_x * 4;
                sb = sb + buf[pa] as u32 - buf[ps] as u32;
                sg = sg + buf[pa + 1] as u32 - buf[ps + 1] as u32;
                sr = sr + buf[pa + 2] as u32 - buf[ps + 2] as u32;
            }
        }
        // Vertical pass
        for x in 0..width {
            let mut sb = 0u32;
            let mut sg = 0u32;
            let mut sr = 0u32;
            for i in 0..=r {
                let p = (i.min(height - 1) * width + x) * 4;
                sb += temp[p] as u32;
                sg += temp[p + 1] as u32;
                sr += temp[p + 2] as u32;
            }
            for _ in 0..r {
                let p = x * 4;
                sb += temp[p] as u32;
                sg += temp[p + 1] as u32;
                sr += temp[p + 2] as u32;
            }
            for y in 0..height {
                let o = (y * width + x) * 4;
                buf[o] = (sb / div) as u8;
                buf[o + 1] = (sg / div) as u8;
                buf[o + 2] = (sr / div) as u8;
                buf[o + 3] = 255;

                let add_y = (y + r + 1).min(height - 1);
                let sub_y = y.saturating_sub(r);
                let pa = (add_y * width + x) * 4;
                let ps = (sub_y * width + x) * 4;
                sb = sb + temp[pa] as u32 - temp[ps] as u32;
                sg = sg + temp[pa + 1] as u32 - temp[ps + 1] as u32;
                sr = sr + temp[pa + 2] as u32 - temp[ps + 2] as u32;
            }
        }
    }
}

/// Fast BGRA mosaic pixelation for Win32 privacy overlay.
pub fn pixelate_bgra_in_place(buf: &mut [u8], width: usize, height: usize, block: usize) {
    let b = block.max(4);
    let mut by = 0;
    while by < height {
        let y_end = (by + b).min(height);
        let mut bx = 0;
        while bx < width {
            let x_end = (bx + b).min(width);
            let mut sb = 0u64;
            let mut sg = 0u64;
            let mut sr = 0u64;
            let mut cnt = 0u64;
            for y in by..y_end {
                let row = y * width * 4;
                for x in bx..x_end {
                    let p = row + x * 4;
                    sb += buf[p] as u64;
                    sg += buf[p + 1] as u64;
                    sr += buf[p + 2] as u64;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let ab = (sb / cnt) as u8;
                let ag = (sg / cnt) as u8;
                let ar = (sr / cnt) as u8;
                for y in by..y_end {
                    let row = y * width * 4;
                    for x in bx..x_end {
                        let p = row + x * 4;
                        buf[p] = ab;
                        buf[p + 1] = ag;
                        buf[p + 2] = ar;
                        buf[p + 3] = 255;
                    }
                }
            }
            bx += b;
        }
        by += b;
    }
}

/// Assess brightness, sharpness, framing, and size for enrollment sample guidance.
pub fn assess_face_quality(frame: &RgbFrame, box_xywh: [f32; 4]) -> (bool, f32, String) {
    let [x, y, w, h] = box_xywh;
    let fw = frame.width as f32;
    let fh = frame.height as f32;
    let cx = (x + w * 0.5) / fw.max(1.0);
    let cy = (y + h * 0.5) / fh.max(1.0);
    let size_ratio = (w / fw.max(1.0)).min(h / fh.max(1.0));

    let x0 = (x.max(0.0) as u32).min(frame.width.saturating_sub(1));
    let y0 = (y.max(0.0) as u32).min(frame.height.saturating_sub(1));
    let x1 = ((x + w).max(0.0) as u32).min(frame.width);
    let y1 = ((y + h).max(0.0) as u32).min(frame.height);

    let mut lum_sum = 0.0f64;
    let mut grad_sum = 0.0f64;
    let mut count = 0u64;
    let step = 2u32;
    let mut py = y0;
    while py + step < y1 {
        let mut px = x0;
        while px + step < x1 {
            let p = ((py * frame.width + px) * 3) as usize;
            let pr = ((py * frame.width + px + step) * 3) as usize;
            let pd = (((py + step) * frame.width + px) * 3) as usize;
            let l = 0.299 * frame.data[p] as f64 + 0.587 * frame.data[p + 1] as f64 + 0.114 * frame.data[p + 2] as f64;
            let lr = 0.299 * frame.data[pr] as f64 + 0.587 * frame.data[pr + 1] as f64 + 0.114 * frame.data[pr + 2] as f64;
            let ld = 0.299 * frame.data[pd] as f64 + 0.587 * frame.data[pd + 1] as f64 + 0.114 * frame.data[pd + 2] as f64;
            lum_sum += l;
            grad_sum += (l - lr).abs() + (l - ld).abs();
            count += 1;
            px += step;
        }
        py += step;
    }

    if count == 0 {
        return (false, 0.0, "Move face inside frame".into());
    }
    let brightness = (lum_sum / count as f64) as f32;
    let sharpness = (grad_sum / count as f64) as f32;

    let mut score = 100.0f32;
    let mut hint: Option<&str> = None;
    if size_ratio < 0.16 {
        hint.get_or_insert("Move closer to the camera");
        score -= (0.20 - size_ratio) * 200.0;
    } else if size_ratio > 0.78 {
        hint.get_or_insert("Move slightly back");
    }
    if !(0.22..=0.78).contains(&cx) || !(0.18..=0.82).contains(&cy) {
        hint.get_or_insert("Center your face in the frame");
        score -= 12.0;
    }
    if brightness < 52.0 {
        hint.get_or_insert("Add more front lighting");
        score -= (52.0 - brightness) * 0.9;
    } else if brightness > 225.0 {
        hint.get_or_insert("Reduce harsh glare");
        score -= 15.0;
    }
    if sharpness < 6.0 {
        hint.get_or_insert("Hold steady (image is blurry)");
        score -= (8.0 - sharpness) * 4.0;
    }

    let ok = hint.is_none();
    (ok, score.clamp(0.0, 100.0), hint.unwrap_or("Great sample — ready!").into())
}
