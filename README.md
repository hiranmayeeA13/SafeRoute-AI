# SafeRoute AI 🛡️

**Predictive Road Safety & Intelligent Mobility Assistant**

*Prototype for Maruti Suzuki Innovation × IIT Bombay E-Summit × I Hack Ideathon*

---

## 🎯 Project Vision

SafeRoute AI answers four critical questions for every driver:

1. **Is the driver behaving safely?** — Real-time fatigue & distraction monitoring
2. **Are there hazards ahead?** — Road hazard detection (pedestrians, vehicles, obstacles)
3. **How risky is the current situation?** — Multi-signal risk fusion engine
4. **What action should the driver take?** — Context-aware preventive alerts & safe route recommendations

**Core Innovation:** Not just detection — **predictive, context-aware risk intelligence** that fuses driver behavior, vehicle dynamics, road hazards, and environmental conditions into a single explainable safety score with natural-language explanations.

---

## 🏗️ Architecture

```
┌─────────────────┐   ┌──────────────────┐   ┌────────────────────┐
│  Driver Monitor │   │ Hazard Detector  │   │ Telemetry Simulator│
│  (MediaPipe)    │   │ (YOLO/OpenCV)    │   │ (Scenario Engine)  │
└────────┬────────┘   └────────┬─────────┘   └─────────┬──────────┘
         │                     │                       │
         ▼                     ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RISK ENGINE (Core)                           │
│  • Driver Fatigue (25%)    • Vehicle Behavior (25%)            │
│  • Driver Distraction (20%) • Road Hazards (20%)               │
│  • Traffic/Environment (10%)                                    │
│  → Explainable weighted scoring with renormalization           │
│  → Natural-language risk explanations                          │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
┌────────────────┐ ┌───────────────┐ ┌────────────────┐
│ Alert Manager  │ │ Route Engine  │ │ Trip Storage   │
│ • Cooldowns    │ │ • Safety Score│ │ • SQLite       │
│ • Severity     │ │ • Comparison  │ │ • CSV/JSON     │
└────────────────┘ └───────────────┘ └────────────────┘
```

---

## ✨ Features

| Module | Capability |
|--------|------------|
| **Driver Monitoring** | Eye Aspect Ratio (EAR), gaze tracking, head pose — drowsiness & distraction detection with temporal smoothing |
| **Hazard Detection** | YOLO-based object detection (person, bicycle, motorcycle, car, bus, truck, traffic signs, potholes) with severity scoring |
| **Telemetry** | Speed, acceleration, braking, steering, GPS — 9 realistic driving scenarios + manual override |
| **Risk Engine** | 5-signal fusion, configurable weights, explainable output, EMA smoothing |
| **Alerts** | 4 severity levels, category-based cooldowns, natural-language messages |
| **Route Planner** | Safety-first route comparison (not just shortest), transparent trade-off explanations |
| **Trip Analytics** | Persistent SQLite storage, risk trends, exportable CSV/JSON reports |
| **Demo Scenario** | "Urban Hazard Prevention — Hyderabad" — 10-step automated demo in 75 seconds |

---

## 🚀 Quick Start (Windows PowerShell)

### Prerequisites
- **Python 3.10+** (tested on 3.11)
- **Git** (for cloning)
- **Webcam** (optional — demo mode works without)

### Installation

```powershell
# 1. Clone/navigate to project
cd D:\SafeRoute AI

# 2. Create virtual environment
python -m venv venv
venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Download YOLO model for real hazard detection
# Create models directory and place:
# - yolov4-tiny.cfg
# - yolov4-tiny.weights
# See: https://github.com/AlexeyAB/darknet/releases/tag/yolov4

# 5. Run pre-flight check
python scripts/preflight_check.py

# 6. Launch application
python -m streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 🎮 Running the Demo

### Automated Demo (75 seconds)
1. Open the **Overview Dashboard**
2. Click **"▶️ Run Demo"** in the sidebar
3. Watch the 10-step scenario unfold:
   - Normal driving → Traffic builds → Pedestrian detected → Driver distracted → Speeding → **Critical risk** → Alert → Braking → Risk drops → **Safe route recommended**

### Step-Through Mode (for Q&A)
- Click **"⏭️ Next Frame"** on Hazard Detection page to manually advance
- Pause at any step to explain the risk fusion logic

### Manual Exploration
- **Telemetry Simulator**: Select scenarios (Sudden Braking, Sharp Turning, etc.) or enable **Manual Control** to set exact values
- **Driver Monitoring**: Toggle camera or demo mode, adjust detection thresholds
- **Route Planner**: Compare Hyderabad routes or generic set, see why safest ≠ shortest

---

## ⚙️ Configuration

All thresholds and weights are in `config/settings.py` — **no hardcoded values**:

```python
# Risk Engine Weights (must sum to 1.0)
weight_driver_fatigue: 0.25
weight_driver_distraction: 0.20
weight_vehicle_behavior: 0.25
weight_road_hazard: 0.20
weight_traffic_env: 0.10

# Risk Level Thresholds
risk_low_max: 24      # 0-24
risk_moderate_max: 49 # 25-49
risk_high_max: 74     # 50-74
# 75-100 = Critical

# Driver Monitoring
ear_threshold: 0.20              # EAR below this = eyes closed
ear_consecutive_frames: 30       # 30 frames @ 20fps = 1.5s
gaze_threshold_degrees: 30.0     # Max gaze deviation

# Alert Cooldowns (seconds)
cooldown_seconds:
  fatigue: 15
  distraction: 10
  hazard: 12
  high_risk: 15
```

---

## 📁 Project Structure

```
saferoute_ai/
├── app.py                      # Main Streamlit entry point
├── requirements.txt            # Pinned dependencies
├── README.md                   # This file
├── config/
│   └── settings.py             # All configurable parameters
├── core/
│   ├── schemas.py              # Pydantic data contracts
│   ├── risk_engine.py          # Multi-signal risk fusion
│   ├── alert_manager.py        # Alert generation & cooldowns
│   ├── route_engine.py         # Safety-first route comparison
│   └── safety_scoring.py       # Trip-level safety metrics
├── modules/
│   ├── driver_monitor.py       # MediaPipe face landmarks
│   ├── hazard_detector.py      # YOLO/OpenCV detection
│   └── telemetry.py            # Scenario-based simulation
├── database/
│   ├── models.py               # SQLAlchemy models
│   └── db.py                   # Database operations
├── pages/
│   ├── dashboard.py            # Overview with risk gauge
│   ├── driver_monitoring.py    # Camera feed + metrics
│   ├── hazard_detection.py     # Upload/demo detection
│   ├── telemetry_simulator.py  # Scenario control + charts
│   ├── route_planner.py        # Route comparison + map
│   └── trip_analytics.py       # History + exports
├── utils/
│   ├── validators.py           # Input validation helpers
│   └── report_export.py        # CSV/JSON export
├── data/
│   ├── demo_scenario.json      # 10-step Hyderabad demo
│   └── sample_routes.json      # Route definitions
├── assets/
│   └── styles.css              # Dark automotive theme
├── scripts/
│   └── preflight_check.py      # Pre-demo verification
└── tests/
    ├── test_risk_engine.py     # Risk calculation tests
    ├── test_alert_manager.py   # Alert/cooldown tests
    └── test_route_engine.py    # Route comparison tests
```

---

## 🧪 Running Tests

```powershell
# Run all tests
python -m pytest tests/ -v

# Run specific test module
python -m pytest tests/test_risk_engine.py -v
python -m pytest tests/test_alert_manager.py -v
python -m pytest tests/test_route_engine.py -v

# With coverage
python -m pytest tests/ --cov=core --cov=modules --cov-report=term-missing
```

**Expected:** All 30+ tests pass covering:
- Risk score calculation (boundaries, missing signals, renormalization)
- Alert cooldown logic
- Route recommendation (safety > distance)
- Trip safety scoring

---

## 🎬 Demo Day Checklist

Run **5 minutes before pitch**:

```powershell
python scripts/preflight_check.py
```

**Verify:**
- ✅ Python 3.10+
- ✅ All dependencies installed
- ✅ Camera detected (or demo mode ready)
- ✅ Database writable
- ✅ Port 8501 free
- ✅ Data files present
- ✅ Risk engine calculates correctly

**Cold start target:** < 15 seconds from `streamlit run` to usable dashboard

---

## 📋 Limitations (Prototype Scope)

| Area | Limitation | Mitigation |
|------|------------|------------|
| **Hazard Detection** | Requires YOLO model files for real detection; uses simulation without | Clearly labeled "SIMULATED" badges on all simulated detections |
| **Driver Monitoring** | MediaPipe Face Mesh runs on CPU (~15-20 FPS on laptop); not medical-grade | Disclaimer on every page: "Prototype — Not a certified safety device" |
| **Routing** | No live OSRM/GraphHopper integration; uses static simulated routes | Labeled "SIMULATED"; architecture supports live routing plug-in |
| **Audio Alerts** | May not work in all environments (browser autoplay policies) | Visual alerts primary; audio optional with mute toggle |
| **GPS/Map** | Simulated coordinates; no real map matching | Folium map shows geometry only |
| **Night/Weather** | Limited environmental sensing | Configurable visibility/road condition sliders |

---

## 🔮 Future Potential

- **V2X Integration** — Vehicle-to-everything communication for cooperative awareness
- **Edge Deployment** — TensorRT/ONNX optimization for embedded automotive platforms
- **Fleet Analytics** — Multi-vehicle dashboard for commercial fleet safety
- **Insurance Integration** — Usage-based insurance scoring from trip data
- **ADAS Fusion** — Combine with radar/lidar for L2+ autonomy support

---

## 📄 License & Attribution

Prototype for **Maruti Suzuki Innovation × IIT Bombay E-Summit × I Hack**  
Grand Finale: **12 December 2026**

Built with: Streamlit, MediaPipe, OpenCV, Plotly, SQLAlchemy, Pydantic

---

## 🤝 Team

**SafeRoute AI** — Senior Full-Stack AI Engineer, Computer Vision Engineer, Product Designer, Technical Architect

*Designed, implemented, and demonstrated in a single development cycle for the ideathon.*