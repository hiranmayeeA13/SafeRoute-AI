"""Launcher for the integrated SiFRA 3D Cube × SafeRoute AI FastAPI server."""
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    host = os.getenv("SAFEROUTE_HOST", "127.0.0.1")
    port = int(os.getenv("SAFEROUTE_PORT", "8000"))
    print(f"Starting SiFRA × SafeRoute AI on http://{host}:{port}")
    print(f"  - 3D Cube Frontend: http://{host}:{port}/")
    print(f"  - SafeRoute AI Demo: http://{host}:{port}/demo")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)
