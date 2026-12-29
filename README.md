# GestureAI

**GestureAI** is a dual-hand real-time computer vision, gesture recognition, custom ML studio, hands-free desktop control, and Indian Sign Language (ISL) platform with a multi-theme Command Center UI.

## Architecture
- **Phase 1 — Vision Engine (`src/camera/`, `src/vision/`, `src/tracking/`):** Dual-hand MediaPipe 0.10.21 tracking (42 landmarks) and OpenCV visualization.
- **Phase 2 — Intelligent Gesture Recognition (`src/recognition/`):** Finger state detection, intelligent finger counting, palm orientation, static/dynamic/two-hand gestures, unified classification, and temporal smoothing.
- **Phase 3 — Custom Gesture Studio (`src/custom_gestures/`):** SQLite-backed gesture definitions, dual-hand webcam sample recording, dataset labeling, preprocessing, model training (Random Forest, SVM, KNN), evaluation, and SHA-256-verified model registry.
- **Phase 4 — Gesture OS (`src/gesture_os/`):** Safety-gated OS interaction (disabled on startup, Emergency Stop, virtual mouse, click, drag, scroll, volume, brightness, media, virtual keyboard, window control, calibration).
- **Phase 5 — ISL Recognition (`src/isl/`):** Registered ISL alphabet, numbers, static/dynamic/two-hand signs, sign-to-text buffer, sentence builder, and offline Windows SAPI TTS.
- **Phase 6 & 7 — Command Center & Intelligence (`src/dashboard/`, `src/api/`, `src/intelligence/`, `frontend/`):** FastAPI + React/TypeScript/Tailwind v4 dashboard with **SnowLine**, **Mazea**, **Pinea**, and **Obsidian** themes, opt-in adaptive learning, two-hand spatial intelligence, and safe multi-step automation.
- **Phase 8 — Production Hardening (`src/platform/`, `packaging/`):** Runtime path resolution (`%LOCALAPPDATA%\GestureAI`), ZipSlip-guarded backup/restore, SQLite WAL + integrity checks, rotating logs, sanitized diagnostics, desktop launcher, PyInstaller spec, and Inno Setup Windows installer.

## Quick Start
```powershell
# Launch Desktop Command Center
.\venv\Scripts\python.exe desktop_launcher.py

# Run Full Automated Test Suite
.\venv\Scripts\python.exe -m unittest discover -s tests -q
```

See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for packaging, installer, and troubleshooting details.

## Pretrained ISL Alphabet Model 1

GestureAI includes the verified ISL-Vision A–Z checkpoint at
`models/pretrained/isl/`. Install its runtime with
`.\venv\Scripts\python.exe -m pip install -r requirements.txt`, launch the
Command Center with `.\venv\Scripts\python.exe desktop_launcher.py`, enter ISL
mode, and choose **Load A–Z model**. The camera integration uses the existing
dual-hand MediaPipe tracker and displays the model status, stable prediction,
confidence, and inference latency in the ISL workspace.

The adapter follows the upstream 127-value contract: two-hand flag, Left then
Right hand landmarks (21 x/y/z points each), `-1` for an absent hand, and the
upstream StandardScaler. It returns `UNKNOWN` for no hands or confidence below
0.55 and waits for three consistent results before displaying a letter. See
`models/pretrained/isl/README.txt` for checkpoint source, architecture, and
checksums.


## Holo Desk Environment

### Setup & Dependencies
- **Python**: `pip install -r requirements.txt` (includes `sounddevice`, `vosk`, `psutil`, `nvidia-ml-py`).
- **Frontend**: `cd frontend && npm install && npm run build` (includes `react-globe.gl` and `three`).
- **Vosk Offline Model**: Download a Vosk English model (e.g. `vosk-model-small-en-us-0.15`) and extract it to `models/vosk-model-small-en-us-0.15/`.
- **City Cameras**: Edit `config/cameras.json` with public embeddable YouTube live stream URLs (`https://www.youtube.com/embed/...`) for `istanbul`, `helsinki`, and `tokyo`.
- **Microphone Permissions**: Enable Windows microphone access for Python/desktop apps; toggle **Mic On / Off** explicitly in the Holo Desk HUD.
- **GPU Monitoring**: Uses `nvidia-ml-py` (`pynvml`). If no NVIDIA GPU or driver is present, GPU monitoring degrades gracefully to `N/A`.

### Supported Gestures & Voice Commands
- **1-Hand Pinch**: Grab and drag floating holographic windows.
- **2-Hand Pinch**: Resize the active holographic window.
- **Swipe Left/Right**: Close the active holographic window.
- **Double Clap**: Wakes Holo Desk when Mic is enabled.
- **Voice Commands (when awake)**: `"Open cameras in Istanbul"`, `"Open cameras in Helsinki"`, `"Open cameras in Tokyo"`, `"Show globe"`, `"Close all"`.
