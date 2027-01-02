@echo off
echo ========================================================
echo Starting Adaptive Multimodal CDSS Backend (FastAPI)
echo URL: http://localhost:8000
echo Docs: http://localhost:8000/docs
echo ========================================================
set "PY311=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%PY311%" (
    "%PY311%" -m uvicorn backend.app.main:app --reload --port 8000
) else (
    py -3.11 -m uvicorn backend.app.main:app --reload --port 8000
)
