# GestureAI

**GestureAI** is a modular, real-time dual-hand computer vision, intelligent gesture recognition, custom gesture learning, hands-free Gesture OS, and Indian Sign Language (ISL) recognition & translation platform built with Python 3.12, OpenCV, MediaPipe 0.10.21, NumPy 1.26.4, and Scikit-learn.

## Completed Phases

- **Phase 1 — Vision Engine (`src/camera/`, `src/vision/`, `src/tracking/`, `src/utils/`):** Dual-hand tracking (`max_num_hands=2`, 42 landmarks), FPS counter, and OpenCV HUD.
- **Phase 2 — Intelligent Gesture Recognition (`src/recognition/`):** Finger state detection, 0–10 counting, orientation/palm analysis, 13+ static gestures, dynamic trajectories, two-hand combined gestures, unified classifier, and prediction smoothing.
- **Phase 3 — Custom Gesture Studio (`src/custom_gestures/`):** Custom gesture creation, webcam recording studio, `.npz` + SQLite datasets, labeling, preprocessing, RF/SVM/KNN training, evaluation, SHA-256 verified model registry, real-time custom inference, and safe action bindings.
- **Phase 4 — Gesture OS (`src/gesture_os/`):** Dispatcher core, virtual mouse, click/drag/scroll, volume/brightness/media, virtual keyboard, window controls, two-hand shortcuts, user profiles, and safety/permissions.
- **Phase 5 — Indian Sign Language (ISL) Recognition & Translation (`src/isl/`):**
  - Core ISL registry & feature extractor (`isl_architecture.py`)
  - ISL Alphabet (`alphabet_recognizer.py`: single-hand static `C, I, L, O, U, V` + trained ML hooks for the 18 two-hand letters & dynamic `J, Z`)
  - ISL Numbers `0–10` & sequences (`number_recognizer.py`)
  - Static, Dynamic (segmentation + DTW + ML), and Two-Hand ISL signs (`static_sign_recognizer.py`, `dynamic_sign_recognizer.py`, `two_hand_sign_recognizer.py`)
  - Sign-to-Text buffer (`sign_to_text.py`), Pause-segmented Sentence Builder (`sentence_builder.py`), Offline Windows SAPI Text-to-Speech (`tts_engine.py`), ISL Dataset & Trainer (`isl_dataset.py`, `isl_trainer.py`), Real-Time Interface (`translation_interface.py`), and Evaluator (`isl_evaluator.py`).

## ISL Dataset References & Scope Limitations
- **ISLRTC (Indian Sign Language Research and Training Centre, New Delhi):** Authoritative reference for standard two-hand and single-hand ISL fingerspelling and vocabulary (`islrtc.nic.in`).
- **INCLUDE Dataset (Sridhar et al., ACM MM 2020, CC-BY 4.0):** 4,287 videos across 263 dynamic ISL word/phrase signs.
- **Scope & Limitations:**
  - Built-in geometric rules cover single-hand alphabet letters (`C, I, L, O, U, V`), numbers (`0–10`), and baseline static/dynamic/two-hand words.
  - The 18 two-hand ISL letters and dynamic letters (`J, Z`) require training on recorded/verified ISL datasets via `ISLDatasetManager` + `ISLModelTrainer`.
  - Hand-only MediaPipe tracking does not capture facial/non-manual ISL grammatical markers, and `SentenceBuilder` produces confirmed sign-gloss sequences rather than full natural-language grammar translation.

## Live Controls (`python main.py`)
- **`I`**: Toggle ISL Translation Mode (`ON` / `OFF`)
- **`C`** *(in ISL Mode)*: Confirm & speak current sentence via offline TTS
- **`O`** *(when ISL Mode is OFF)*: Toggle Gesture OS (`DISABLED` ↔ `ACTIVE`)
- **`X`**: Emergency Stop | **`R`**: Reset Emergency Stop | **`Q` / `ESC`**: Quit

## Setup & Running
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Run the full automated test suite:
```powershell
python -m unittest discover -s tests -q
```
