# SiFRA × SafeRoute AI

**Forward-Facing Dashcam Safety Analysis & Intelligent Alert System**

SafeRoute AI analyzes forward-facing dashcam footage using real computer vision and machine learning to detect collision risks, sudden braking, pedestrian/cyclist/animal hazards, windshield rain, and road obstructions—delivering prioritized driver suggestions, a 0–100 safety score, HD annotated MP4 exports, and downloadable PDF safety reports.

## Key Capabilities

- **Dashcam-Only Computer Vision**: Pretrained OpenCV DNN **YOLOv4-tiny** (`models/yolov4-tiny.cfg` + `models/yolov4-tiny.weights`) detecting cars, trucks, buses, motorcycles/scooters, bicycles, pedestrians, animals, and traffic infrastructure.
- **Multi-Object Tracking & State Estimation**: ByteTrack-style two-stage IoU + 4-state `cv2.KalmanFilter` tracker with stationary vs. moving vehicle classification and scooter/bike rider self-overlap suppression.
- **Collision, Braking & Hazard Detection**:
  - Vehicle-to-vehicle Kalman trajectory convergence & forward monocular looming TTC (`Collision Risk`)
  - `Sudden Braking` (validated against genuine prior motion), `Overspeeding`, `Rash Driving`, `Tailgating`, `Dangerous Lane Change`, `Wrong-Way Driving`
  - `Pedestrian Hazard`, `Animal Hazard`, and `Road Obstruction / Surface Hazard`
  - **Windshield Raindrop Recognition** (`Light Rain` / `Heavy Rain`) with clear-sky building-window and nighttime headlight filtering
  - **Nighttime CLAHE Contrast Enhancement** for low-light dashcam scenes
- **Unsupervised ML Trajectory Anomaly Scoring**: `scikit-learn` `IsolationForest` (with MAD z-score fallback).
- **Interactive Web & Mobile UI**:
  - `/` — Interactive **SiFRA 3D Cube** landing page with **About the App**, **Why This App**, **Who Needs It?**, and **Future Scope** (GPS + Google Maps Roads API roadmap).
  - `/demo` — Mobile-responsive Dashcam AI Analysis workspace with 60fps interpolated overlays, fullscreen overlay support, Driver Suggestions, Categorized Alert Squares, Possible Collisions timeline, HD Annotated MP4 download, PDF report export, and storage cleanup controls.

## Quick Start (Local)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_backend.py
```

Open:
- **3D Cube Frontend**: `http://127.0.0.1:8000/`
- **Dashcam AI Demo**: `http://127.0.0.1:8000/demo`

*(Set `$env:SAFEROUTE_PORT="8001"` and `$env:SAFEROUTE_HOST="0.0.0.0"` to use another port or allow LAN/mobile access.)*

## Deploying on Render

A `render.yaml` blueprint is included:
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Environment Variable**: `PYTHON_VERSION=3.11.9`

## Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -q
```
