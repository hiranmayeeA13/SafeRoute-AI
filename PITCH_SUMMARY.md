# SafeRoute AI — One-Page Pitch Summary
*For Maruti Suzuki Innovation × IIT Bombay E-Summit × I Hack — Grand Finale, 12 Dec 2026*

---

## 🎯 The Problem

**Indian urban mobility kills 1.5L people/year.** Conventional navigation optimizes for *time & distance*. Driver monitoring systems (DMS) react *after* fatigue/distraction occurs. **No system fuses driver state, vehicle dynamics, road hazards, and environment into preventive risk intelligence.**

---

## 💡 The Solution: SafeRoute AI

> **"Not a detector. A decision engine."**

SafeRoute AI is a **predictive road safety assistant** that continuously answers:
1. **Is the driver safe?** → MediaPipe face landmarks (EAR, gaze, head pose) with temporal logic
2. **Are there hazards ahead?** → YOLO detection (pedestrians, 2/3/4-wheelers, potholes, signs)
3. **How risky is THIS moment?** → **5-signal fusion engine** (configurable weights, explainable)
4. **What should the driver do NOW?** → Context-aware alerts + safety-first route recommendations

---

## 🧠 Core Innovation: Multi-Signal Risk Fusion

| Signal | Weight | What It Measures |
|--------|--------|------------------|
| Driver Fatigue | 25% | EAR rolling avg, sustained closure >1.5s |
| Driver Distraction | 20% | Gaze deviation >30°, head yaw/pitch thresholds |
| Vehicle Behavior | 25% | Speeding, hard braking (>4 m/s²), sharp turns (>2.5 m/s² lateral) |
| Road Hazards | 20% | Severity × confidence × proximity × vulnerability (pedestrians=1.3×) |
| Traffic/Environment | 10% | Density, visibility, road condition, ambient light |

**Output:** Risk Score 0–100 → **Low / Moderate / High / Critical** + **Natural-language explanation**  
*"Critical: Pedestrian 8m ahead + driver distracted (gaze 40°) + speeding 55 km/h in 50 zone"*

**Key differentiators:**
- **Renormalization** — missing signals don't silently drag score down
- **No double-counting** — hard braking ≠ traffic risk
- **Deterministic** — identical inputs = identical score (no LLM hallucination)
- **Confidence-aware** — low-confidence signals downweighted automatically

---

## 🛡️ Preventive, Not Reactive

| Conventional DMS | SafeRoute AI |
|------------------|--------------|
| "Eyes closed 3s" → Beep | "Fatigue rising (EAR 0.22→0.18), traffic dense, pedestrian crossing in 200m → **Reduce speed now**" |
| "Phone detected" → Warning | "Distraction + hazard + speeding = **Critical fusion risk** → **Brake immediately, Route B saves 60% hazard exposure**" |
| Post-trip report | **Real-time risk trend** + **actionable intervention** |

---

## 🗺️ Safety-First Routing (Not Shortest Path)

```
Route A (Current): 12.5 km, 22 min, 3 hazards, Safety 35/100
Route B (Recommended): 16.2 km, 26 min, 0 hazards, Safety 85/100
→ "4 minutes slower, 60% less hazard exposure, avoids school zone & unprotected crossings"
```

**Transparent trade-offs, not black-box recommendations.**

---

## 🏙️ Live Demo: "Urban Hazard Prevention — Hyderabad"

**75-second automated scenario, 10 stages:**
1. Normal driving (Low risk)
2. Traffic builds (Low)
3. Pedestrian crossing detected (Moderate)
4. **Driver distraction begins** (High)
5. **Speed exceeds 50 km/h** (High)
6. **Risk fusion → Critical** (75+)
7. **Critical alert: "Brake now — pedestrian + distraction + speeding"**
8. Driver brakes, attention restored (High → Moderate)
9. Risk drops
10. **Route B recommended — 4 min slower, 60% safer**

**Step-through mode for Q&A:** Pause at any fusion point to show *exactly which signals contributed what weight*.

---

## 🏗️ Technical Architecture (Production-Ready Patterns)

- **Modular, testable**: Core logic (`core/`) decoupled from UI (`pages/`) via Pydantic contracts
- **Config-driven**: Every threshold in `config/settings.py` — zero hardcoded magic numbers
- **Graceful degradation**: Camera missing → demo mode; YOLO missing → simulation; all labeled
- **Persistent storage**: SQLite trips survive restart; CSV/JSON exports use real data
- **Test coverage**: 30+ pytest cases (risk boundaries, cooldowns, route logic, renormalization)
- **Pre-flight script**: `python scripts/preflight_check.py` — one-command demo readiness

**Stack:** Python 3.11, Streamlit, MediaPipe, OpenCV/YOLO, Plotly, SQLAlchemy, Pydantic  
**Runs on:** Standard Windows laptop, no GPU, no internet required

---

## 📊 Business & Social Impact

| Metric | Value |
|--------|-------|
| Target market | OEM ADAS (Maruti Suzuki), Fleet operators, Insurance UBI, Ride-hailing |
| Differentiation | **Only system fusing 5 risk signals into preventive explainable decisions** |
| Regulatory alignment | AIS-184 (DMS), AIS-185 (ADAS), upcoming Bharat NCAP safety assist |
| Social ROI | Every 1% fatigue-related crash reduction = ~1,500 lives/year in India |

---

## 🚀 Ask & Next Steps

| Phase | Timeline | Deliverable |
|-------|----------|-------------|
| **Ideathon Prototype** | **Now** | Working demo, tested, documented |
| **Maruti Suzuki PoC** | Q1 2027 | Vehicle-integrated DMS + V2X hook |
| **Fleet Pilot** | Q2 2027 | 50-vehicle commercial fleet trial |
| **Production** | 2028 | AIS-184 certified, OEM-ready |

**We're not building a better DMS. We're building the risk brain that makes every safety system smarter.**

---

## 🏁 Why This Wins

1. **Real fusion, not feature checklist** — weights, renormalization, confidence, explanations
2. **Demo is honest** — every simulation labeled, every limitation documented
3. **Architecture scales** — modular, tested, config-driven, production patterns
4. **Judges see the logic** — step-through mode shows *exactly why* risk went Critical
5. **Maruti-relevant** — Indian urban context (Hyderabad), two-wheeler/pedestrian focus, cost-aware CPU-only stack

---

*SafeRoute AI — Predictive Road Safety & Intelligent Mobility Assistant*  
**Prototype complete. Demo ready. Future funded.**