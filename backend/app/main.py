"""
FastAPI Application Entry Point.
Initializes lifespan events, database tables, CORS middleware, and API routers.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import settings
from backend.app.db import Base, engine
from backend.app.routers import assessments, auth, blood_report, ecg, model_info, patients, risk
from backend.app.services.inference import ModelManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # Load ML models into singleton
    ModelManager.get_instance()
    yield
    # Shutdown
    await engine.dispose()


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "Adaptive Multimodal Clinical Decision Support Framework for Cardiovascular Risk Assessment. "
        "Integrates structured patient vitals, blood report OCR, and ECG signal analysis with "
        "adaptive attention-weighted missing-modality fusion and confidence calibration."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware (uses explicit origins from settings for safe credentialed JWT requests)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(auth.router)
app.include_router(patients.router)
app.include_router(assessments.router)
app.include_router(blood_report.router)
app.include_router(ecg.router)
app.include_router(risk.router)
app.include_router(model_info.router)


@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.PROJECT_NAME} API",
        "docs_url": "/docs",
        "health_check": "/health",
        "model_info": "/model/info",
    }
