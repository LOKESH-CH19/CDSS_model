"""
Backend application configuration and environment settings.
"""
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    PROJECT_NAME: str = "Adaptive Multimodal CDSS"
    ENV: str = "development"
    DEBUG: bool = True
    
    # JWT & Auth
    SECRET_KEY: str = "cdss-dev-only-secret-change-in-production-env"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440  # 24 hours
    
    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./cdss.db"
    
    # CORS (explicit origins required when allow_credentials=True)
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:5174,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:5174,http://127.0.0.1:3000"
    
    # Storage
    UPLOAD_DIR: str = str(REPO_ROOT / "backend" / "uploads")
    
    # ML Models directory
    MODELS_DIR: str = str(REPO_ROOT / "models")
    
    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
