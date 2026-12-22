# GestureAI

**GestureAI** is a modular, real-time dual-hand computer vision, intelligent gesture recognition, and custom gesture learning platform built with Python 3.12, OpenCV, MediaPipe 0.10.21, NumPy 1.26.4, and Scikit-learn.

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
- [x] **Module 4:** Static Gesture Recognition (`src/recognition/static_gesture.py`)
- [x] **Module 5:** Dynamic Gesture Recognition (`src/recognition/dynamic_gesture.py`)
- [x] **Module 6:** Two-Hand Combined Gesture Recognition (`src/recognition/two_hand_gesture.py`)
- [x] **Module 7:** Unified Gesture Classification Engine (`src/recognition/gesture_classifier.py`)
- [x] **Module 8:** Prediction Smoothing & Stability Engine (`src/recognition/prediction_smoother.py`)

### Phase 3 — Custom Gesture Studio & Learning System
- [x] **Module 1:** Custom Gesture Creation (`src/custom_gestures/gesture_manager.py`)
- [x] **Module 2:** Gesture Recording Studio (`src/custom_gestures/gesture_recorder.py`)
- [x] **Module 3:** Dataset Collection Engine (`src/custom_gestures/dataset_collector.py`)
- [x] **Module 4:** Dataset Labeling & Management (`src/custom_gestures/dataset_labeler.py`)
- [x] **Module 5:** Dataset Preprocessing Engine (`src/custom_gestures/preprocessing.py`)
- [x] **Module 6:** Custom Model Training Engine (`src/custom_gestures/model_trainer.py`)
- [x] **Module 7:** Model Evaluation Engine (`src/custom_gestures/model_evaluator.py`)
- [x] **Module 8:** Model Management System (`src/custom_gestures/model_registry.py`)
- [x] **Module 9:** Custom Gesture Recognition (`src/custom_gestures/custom_recognizer.py`)
- [x] **Module 10:** Custom Action Assignment (`src/custom_gestures/action_manager.py`)

## Data & Privacy
- Webcam frames and recordings are processed **locally**.
- Metadata (gesture definitions, sample index, annotation history, model registry, action bindings) is stored in `datasets/gestureai_studio.db`.
- Sample landmark arrays are stored locally in `datasets/<dataset_name>/samples/*.npz` and trained models in `models/*.joblib` (git-ignored).

## Setup & Running

1. **Activate virtual environment (Windows PowerShell):**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the live Dual-Hand Gesture Engine:**
   ```powershell
   python main.py
   ```
   *(Press `Q` or `ESC` to exit.)*

4. **Run the automated test suite:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
