# GestureAI

**GestureAI** is a modular, real-time dual-hand computer vision, intelligent gesture recognition, custom gesture learning, and hands-free Gesture OS platform built with Python 3.12, OpenCV, MediaPipe 0.10.21, NumPy 1.26.4, and Scikit-learn.

## Completed Phases

### Phase 1 — Vision Engine
- [x] **Module 1–5:** Project Initialization, Camera Engine, Dual-Hand Detection (`max_num_hands=2`), Landmark Extraction (`42` landmarks), and Real-Time Visualization (`src/camera/`, `src/vision/`, `src/tracking/`, `src/utils/`).

### Phase 2 — Intelligent Dual-Hand Gesture Recognition Engine
- [x] **Module 1–8:** Finger State Detection, Intelligent Finger Counting (`0–10`), Hand Orientation & Palm Analysis, Static & Dynamic Gesture Recognition, Two-Hand Combined Recognition, Unified Classifier, and Prediction Smoothing (`src/recognition/`).

### Phase 3 — Custom Gesture Studio & Learning System
- [x] **Module 1–10:** Custom Gesture Creation, Webcam Recording Studio, Dataset Collection & Labeling, Preprocessing, Model Training (RF/SVM/KNN), Evaluation, Model Registry, Real-Time Custom Inference, and Safe Action Assignment (`src/custom_gestures/`).

### Phase 4 — Gesture OS
- [x] **Module 1–14:** Gesture OS Core, Virtual Mouse, Click System, Drag & Drop, Scrolling, Volume Control, Brightness Control, Media Controls, Virtual Keyboard, Application & Window Control, Two-Hand Advanced Shortcuts, Calibration & Personalization, Safety & Permissions, and Unified `GestureOSEngine` (`src/gesture_os/`).

## Controls in Live Mode (`python main.py`)
- **`O`**: Toggle Gesture OS (`DISABLED` ↔ `ACTIVE`)
- **`X`**: Emergency Stop (immediately halts OS actions & releases held drag inputs)
- **`Q` / `ESC`**: Quit cleanly

## Setup & Running

1. **Activate virtual environment (Windows PowerShell):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run GestureAI:**
   ```powershell
   python main.py
   ```

4. **Run the full automated test suite:**
   ```powershell
   python -m unittest discover -s tests -q
   ```
