#!/usr/bin/env python
"""Pre-flight Check Script for SafeRoute AI Demo.

Run this script before the live demonstration to verify all systems are operational.
"""
import sys
import os
import subprocess
import importlib
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")

def print_check(name, status, details=""):
    status_icon = "✅" if status else "❌"
    print(f"  {status_icon} {name}")
    if details:
        print(f"      {details}")

def check_python_version():
    """Check Python version compatibility."""
    version = sys.version_info
    ok = version.major == 3 and version.minor >= 10
    print_check(f"Python {version.major}.{version.minor}.{version.micro}", ok,
                "Requires Python 3.10+" if not ok else "")
    return ok

def check_dependencies():
    """Check required Python packages."""
    import_map = {
        "opencv-python": "cv2",
        "pillow": "PIL",
    }
    required = [
        ("streamlit", "1.28.0"),
        ("opencv-python", "4.8.0"),
        ("mediapipe", "0.10.0"),
        ("numpy", "1.24.0"),
        ("pandas", "2.0.0"),
        ("plotly", "5.15.0"),
        ("pydantic", "2.0.0"),
        ("sqlalchemy", "2.0.0"),
        ("pillow", "10.0.0"),
    ]

    all_ok = True
    for package, min_version in required:
        try:
            mod_name = import_map.get(package, package.replace("-", "_"))
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", "unknown")
            print_check(f"{package} ({version})", True)
        except ImportError:
            print_check(f"{package} (>= {min_version})", False, "NOT INSTALLED")
            all_ok = False
    return all_ok

def check_camera():
    """Check camera availability."""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            ok = ret and frame is not None
            print_check("Webcam (index 0)", ok,
                       f"Resolution: {frame.shape[1]}x{frame.shape[0]}" if ok else "Cannot read frames")
        else:
            print_check("Webcam (index 0)", False, "No camera found or access denied")
            ok = False
    except Exception as e:
        print_check("Webcam check", False, f"Error: {e}")
        ok = False
    return ok

def check_model_files():
    """Check for YOLO model files."""
    model_dir = PROJECT_ROOT / "models"
    model_files = [
        "yolov4-tiny.cfg",
        "yolov4-tiny.weights",
        "yolov3-tiny.cfg",
        "yolov3-tiny.weights",
    ]

    found = []
    for f in model_files:
        path = model_dir / f
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            found.append(f"{f} ({size_mb:.1f} MB)")

    if found:
        print_check("YOLO Model Files", True, f"Found: {', '.join(found)}")
        return True
    else:
        print_check("YOLO Model Files", False,
                   "Not found - will use simulation mode. Place models in models/ directory")
        return True  # Not critical for demo

def check_database():
    """Check database writability."""
    try:
        from database.db import DatabaseManager
        from core.schemas import TripSummary
        db = DatabaseManager("data/test_preflight.db")
        # Test write
        trip = db.create_trip()
        summary = TripSummary(
            trip_id=trip.id,
            start_time=trip.start_time,
            end_time=datetime.utcnow(),
            duration_seconds=10.0,
            distance_km=0.5,
            avg_speed_kmh=45.0,
            max_speed_kmh=55.0,
            total_hazards=0,
            total_alerts=0,
            overall_safety_score=85.0
        )
        db.end_trip(trip.id, summary)
        # Dispose engine before deleting file on Windows
        db.engine.dispose()
        # Cleanup
        try:
            if os.path.exists("data/test_preflight.db"):
                os.remove("data/test_preflight.db")
        except Exception:
            pass
        print_check("Database (SQLite)", True, f"Path: data/saferoute.db")
        return True
    except Exception as e:
        print_check("Database (SQLite)", False, f"Error: {e}")
        return False

def check_port():
    """Check if Streamlit port is available."""
    import socket
    port = 8501
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex(('localhost', port))
    sock.close()
    ok = result != 0
    print_check(f"Port {port} (Streamlit)", ok,
               "Available" if ok else "IN USE - another Streamlit instance running?")
    return ok

def check_data_files():
    """Check required data files exist."""
    data_files = [
        "data/demo_scenario.json",
        "data/sample_routes.json",
    ]
    all_ok = True
    for f in data_files:
        path = PROJECT_ROOT / f
        exists = path.exists()
        print_check(f"Data file: {f}", exists,
                   "Found" if exists else "MISSING")
        if not exists:
            all_ok = False
    return all_ok

def check_assets():
    """Check CSS assets."""
    css_path = PROJECT_ROOT / "assets" / "styles.css"
    exists = css_path.exists()
    print_check("Stylesheet (styles.css)", exists,
               "Found" if exists else "MISSING - UI will use defaults")
    return exists

def run_quick_test():
    """Run a quick functional test."""
    try:
        # Test risk engine
        from core.risk_engine import RiskEngine
        from core.schemas import DriverSignal, VehicleSignal, SignalSource

        engine = RiskEngine()
        driver = DriverSignal(fatigue_score=50, distraction_score=30, confidence=0.9,
                              timestamp=datetime.now(), source=SignalSource.DRIVER_MONITOR)
        vehicle = VehicleSignal(speed_kmh=60, acceleration_ms2=0, braking_intensity=0,
                                steering_intensity=0, lateral_accel_ms2=0,
                                timestamp=datetime.now(), source=SignalSource.TELEMETRY,
                                confidence=1.0)

        result = engine.calculate_risk(driver_signal=driver, vehicle_signal=vehicle)

        ok = 0 <= result.overall_score <= 100
        print_check("Risk Engine Calculation", ok, f"Score: {result.overall_score:.1f}")
        return ok
    except Exception as e:
        print_check("Risk Engine Calculation", False, f"Error: {e}")
        return False

def main():
    """Run all pre-flight checks."""
    print(f"\n🛡️ SafeRoute AI - Pre-flight Check")
    print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Project: {PROJECT_ROOT}")

    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Camera", check_camera),
        ("Model Files", check_model_files),
        ("Database", check_database),
        ("Port 8501", check_port),
        ("Data Files", check_data_files),
        ("Assets", check_assets),
        ("Quick Functional Test", run_quick_test),
    ]

    results = []
    for name, check_func in checks:
        print_header(name)
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print_check(name, False, f"Exception: {e}")
            results.append((name, False))

    # Summary
    print_header("SUMMARY")
    passed = sum(1 for _, r in results if r)
    total = len(results)

    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {status}: {name}")

    print(f"\n  Result: {passed}/{total} checks passed")

    if passed == total:
        print("\n  🎉 All systems go! Ready for demo.")
        return 0
    else:
        print(f"\n  ⚠️  {total - passed} issue(s) found. Review before demo.")
        return 1

if __name__ == "__main__":
    sys.exit(main())