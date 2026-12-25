# FaceGuard AI (Rust)

Native **Rust** v2.0 rewrite of FaceGuard AI — an ultra-low-RAM Windows webcam presence guard with live hand skeleton gesture detection, DPAPI-encrypted face enrollment storage, system tray integration, and global hotkeys.

## Download (Windows x64)

Portable release with `FaceGuard-AI.exe`, ONNX models, runtime DLLs, and assets included:

1. Go to the **[Latest Release](https://github.com/ansh1501100-rgb/FaceGuard-AI-Rust/releases/latest)** (or click **[Direct Download: `FaceGuard-AI-Rust-v2.0.0-win-x64.zip`](https://github.com/ansh1501100-rgb/FaceGuard-AI-Rust/releases/latest/download/FaceGuard-AI-Rust-v2.0.0-win-x64.zip)**, ~50 MB).
2. Right-click the ZIP → **Extract All...** (keep all extracted folders next to the `.exe`).
3. Run **`FaceGuard-AI.exe`** and follow the quick face-enrollment guide.
4. If Windows SmartScreen warns about an unrecognized app, click **More info** → **Run anyway**.

## Key Features

- **Native Performance & Ultra-Low Memory**: Built with `eframe` / `egui`, `nokhwa` (MSMF camera capture), `ort` (dynamic ONNX Runtime), and native `windows-sys` Win32 APIs.
- **Multi-Expression Owner Face Gallery (`src/core.rs`)**: Guided enrollment steps, image quality checks, cosine similarity matching, and an 8-state hysteresis presence state machine.
- **Live Hand Skeleton & Gesture Control (`src/gesture.rs`)**: Real-time palm/hand-landmark detection and smoothed gesture classification.
- **Encrypted Local Storage (`src/dpapi.rs`, `src/settings.rs`)**: Windows DPAPI protection for sensitive enrollment data; zero cloud dependency.
- **Native Overlay & System Tray (`src/overlay.rs`, `src/main.rs`)**: Borderless privacy shield overlay, performance modes, and global hotkey toggles.

## Project Structure

- `src/main.rs` — App lifecycle, GUI, webcam thread, tray icon, and global hotkeys
- `src/core.rs` — Face gallery and hysteresis presence state machine
- `src/vision.rs` — ONNX Runtime inference engine (YuNet, SFace, MediaPipe hand models)
- `src/gesture.rs` — Hand skeleton connections and gesture smoothing
- `src/img_ops.rs` — RGB frame processing and face quality checks
- `src/overlay.rs` — Native Windows privacy overlay controller
- `src/dpapi.rs` — Windows DPAPI encryption helpers
- `src/settings.rs` — App settings, performance modes, and privacy effects
- `assets/` — Application and tray icons

## Build & Run

1. Place the ONNX models in `models/` and `onnxruntime.dll` / `onnxruntime_providers_shared.dll` in `runtime/`:
   - `face_detection_yunet_2023mar.onnx`
   - `face_recognition_sface_2021dec.onnx`
   - `palm_detection_mediapipe_2023feb.onnx`
   - `handpose_estimation_mediapipe_2023feb.onnx`
2. Build in release mode:
   ```powershell
   cargo build --release
   ```

## License

[MIT](./LICENSE)
