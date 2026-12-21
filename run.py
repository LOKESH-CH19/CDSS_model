"""
Convenience entry point to run the backend:
python run.py
"""
import sys
import subprocess

if __name__ == "__main__":
    print("Launching Adaptive Multimodal CDSS backend via Python 3.11...")
    cmd = [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--reload", "--port", "8000"]
    try:
        subprocess.run(["py", "-3.11", "-m", "uvicorn", "backend.app.main:app", "--reload", "--port", "8000"])
    except Exception:
        subprocess.run(cmd)
