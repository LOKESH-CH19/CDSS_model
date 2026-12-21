@echo off
echo ========================================================
echo Starting Adaptive Multimodal CDSS Backend (FastAPI)
echo URL: http://localhost:8000
echo Docs: http://localhost:8000/docs
echo ========================================================
py -3.11 -m uvicorn backend.app.main:app --reload --port 8000
