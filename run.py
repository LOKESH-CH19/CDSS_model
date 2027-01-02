"""
Convenience entry point to run the backend:
python run.py
"""
import os
import sys
import subprocess
from pathlib import Path

if __name__ == "__main__":
    print("Launching Adaptive Multimodal CDSS backend via Python 3.11...")
    uvicorn_args = ["-m", "uvicorn", "backend.app.main:app", "--reload", "--port", "8000"]
    py311_path = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe"
    if py311_path.exists():
        subprocess.run([str(py311_path), *uvicorn_args])
    else:
        res = subprocess.run(["py", "-3.11", *uvicorn_args])
        if res.returncode != 0:
            subprocess.run([sys.executable, *uvicorn_args])
