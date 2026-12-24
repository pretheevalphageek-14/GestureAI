# GestureAI v1.0.0 — User & Developer Guide

## 1. Overview
GestureAI is a local-first, dual-hand computer vision, custom gesture learning, desktop control, and Indian Sign Language (ISL) workspace powered by MediaPipe, OpenCV, scikit-learn, FastAPI, and React.

## 2. Running GestureAI
### From Source (Development)
```powershell
.\venv\Scripts\python.exe desktop_launcher.py
```
Or run the API + built Command Center UI directly:
```powershell
.\venv\Scripts\uvicorn.exe src.api.server:app --host 127.0.0.1 --port 8000
```

### Packaging for Windows 10/11
1. Build the standalone executable (`dist\GestureAI\GestureAI.exe`):
   ```powershell
   .\venv\Scripts\pip.exe install pyinstaller
   .\packaging\build_exe.ps1
   ```
2. Build the Windows Installer (`dist\installer\GestureAI-Setup-1.0.0.exe`) with Inno Setup 6:
   Compile `packaging\GestureAI_Installer.iss`.

## 3. Feature Guides & Limitations
- **Live Gesture Recognition:** Tracks left and right hands independently (21 landmarks each, 42 total) with static, dynamic, and combined two-hand classification.
- **Custom Gesture Studio & Models:** Create single-hand or dual-hand gestures, record webcam samples, train Random Forest / SVM / KNN models, inspect confusion matrices, and activate models live.
- **Gesture OS (Safety-First):** Disabled by default on startup. Requires explicit user activation (`Enable Gesture OS`). Includes instant **Emergency Stop**, cursor smoothing, click/drag/scroll, volume/brightness/media, and allowlisted window shortcuts.
- **ISL Sign Language Translator:** Recognizes registered ISL alphabet (`C, I, L, O, U, V` geometric), numbers, curated words, and optionally the **Sanket ISL Transformer (`v0.4.0`, 262 isolated signs)** when the verified `transformer-frame-step6-seed2.pt` checkpoint (SHA-256 `2109ffc69c0c33a18360d094ebd3b03686a907d24f3f0d58040879c6ba2648e7`) is placed in `models/pretrained/isl_sanket/`.
  - *Model Limitations (Module 10):* Isolated sign recognition is **not** continuous sentence translation or automatic grammar translation. The Sanket model supports only 262 isolated INCLUDE classes, has no built-in unknown class (uncertainty is handled via confidence thresholding), is not signer-independent across all regional styles, and requires visible shoulders for normalization.
- **AI Intelligence & Automation:** Opt-in threshold adaptation (explicit user confirmation required), multi-step gesture sequence workflows (allowlisted actions only), and CPU latency benchmarking.
- **Cinematic Themes:** Switch live between **SnowLine**, **Mazea**, **Pinea**, and **Obsidian Core** with custom accent overrides, `Reduced Motion`, and `Static Fallback Background`.

## 4. Privacy, Backups & Diagnostics
- **100% Local Processing:** Webcam frames are processed locally and never uploaded automatically.
- **Data Storage:** In development mode, data resides in `datasets/` and `models/`. In packaged Windows builds, user data is stored in `%LOCALAPPDATA%\GestureAI\`.
- **Backup & Diagnostics:** Use **Settings → Privacy & Local Storage** to verify SQLite integrity (`WAL` + `PRAGMA integrity_check`), create checksummed `.zip` backups, or export sanitized diagnostic reports.
