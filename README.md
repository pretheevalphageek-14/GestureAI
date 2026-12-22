# GestureAI

**GestureAI** is a modular, real-time dual-hand computer vision and intelligent gesture recognition system built with Python 3.12, OpenCV, MediaPipe 0.10.21, and NumPy 1.26.4.

## Project Vision

GestureAI recognizes and tracks **both hands simultaneously** (21 landmarks per hand, 42 total) as the foundation for:
- Real-time dual-hand tracking (Phase 1)
- Intelligent finger, orientation, static, dynamic, and two-hand combined gesture recognition (Phase 2)
- Custom gesture studio, Gesture OS desktop control, sign language recognition, and desktop dashboard (Phases 3–6)

## Completed Phases

### Phase 1 — Vision Engine
- [x] **Module 1:** Project Initialization
- [x] **Module 2:** Camera Engine (`src/camera/camera.py`)
- [x] **Module 3:** Dual-Hand Detection (`src/vision/hand_detector.py`, `max_num_hands=2`)
- [x] **Module 4:** Landmark Extraction (`src/tracking/landmark_tracker.py`, 42 landmarks)
- [x] **Module 5:** Real-Time Visualization (`src/vision/visualizer.py`, `src/utils/fps_counter.py`)

### Phase 2 — Intelligent Dual-Hand Gesture Recognition Engine
- [x] **Module 1:** Finger State Detection (`src/recognition/finger_detector.py`)
- [x] **Module 2:** Intelligent Finger Counting (`src/recognition/finger_counter.py`, `0–5` per hand, `0–10` combined)
- [x] **Module 3:** Hand Orientation & Palm Analysis (`src/recognition/orientation_detector.py`)
- [x] **Module 4:** Static Gesture Recognition (`src/recognition/static_gesture.py`, 13 built-in + custom rules)
- [x] **Module 5:** Dynamic Gesture Recognition (`src/recognition/dynamic_gesture.py`, swipes, wave, circles, pinch-and-release, approach/away, move-and-hold)
- [x] **Module 6:** Two-Hand Combined Gesture Recognition (`src/recognition/two_hand_gesture.py`)
- [x] **Module 7:** Unified Gesture Classification Engine (`src/recognition/gesture_classifier.py`)
- [x] **Module 8:** Prediction Smoothing & Stability Engine (`src/recognition/prediction_smoother.py`)

## Setup & Running

1. **Activate virtual environment (Windows PowerShell):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the live Dual-Hand Gesture Recognition Engine:**
   ```powershell
   python main.py
   ```
   *(Press `Q` or `ESC` to exit.)*

4. **Run the automated test suite:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
