# GestureAI

**GestureAI** is a modular, real-time dual-hand computer vision and gesture recognition system built with Python, OpenCV, MediaPipe, and NumPy.

## Project Vision

GestureAI is designed to recognize and track **both hands simultaneously** (21 landmarks per hand, 42 total) as the foundation for:
- Real-time dual-hand tracking
- Static & dynamic gesture recognition
- Custom gesture creation and training
- Gesture-based desktop control
- Sign language recognition and translation
- Two-hand combined gestures and desktop dashboard

## Current Status: Phase 1 — Vision Engine

- [x] **Module 1:** Project Initialization
- [ ] **Module 2:** Camera Engine
- [ ] **Module 3:** Dual-Hand Detection
- [ ] **Module 4:** Landmark Extraction
- [ ] **Module 5:** Real-Time Visualization
- [ ] **Module 6:** Testing and Optimization

## Project Structure

```text
GestureAI/
├── config/
│   ├── __init__.py
│   └── settings.py
├── src/
│   ├── __init__.py
│   ├── camera/
│   │   └── __init__.py
│   ├── vision/
│   │   └── __init__.py
│   ├── tracking/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
├── tests/
│   └── __init__.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup & Installation

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Verify installation:**
   ```powershell
   python main.py
   ```
