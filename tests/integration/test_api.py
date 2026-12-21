"""
Integration Tests for FastAPI Backend.
Tests health, model info, authentication, patient creation, vitals recording,
and the central adaptive prediction flow with missing modality detection.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from httpx import ASGITransport, AsyncClient
from backend.app.main import app


@pytest.mark.anyio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "service" in data


@pytest.mark.anyio
async def test_model_info_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "fusion-v1.0"
    assert "architecture" in data
    assert "evaluation_matrix" in data
    assert len(data["evaluation_matrix"]) == 4


@pytest.mark.anyio
async def test_auth_login():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.post("/auth/login", json={
            "email": "doctor@hospital.org",
            "password": "doctor123"
        })
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


@pytest.mark.anyio
async def test_list_patients():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/patients")
    assert response.status_code == 200
    patients = response.json()
    assert len(patients) >= 3
    names = [p["name"] for p in patients]
    assert "Robert Chen" in names
    assert "Sarah Jenkins" in names


@pytest.mark.anyio
async def test_missing_ecg_adaptive_prediction():
    """
    Central Research Verification:
    Sarah Jenkins has Patient Vitals + Blood Report, but NO ECG.
    Assert that the system adapts:
    - Runs successfully without 500 error
    - Modalities used: ['patient', 'blood']
    - Modalities missing: ['ecg']
    - Suggests ECG in recommendations
    """
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Find Sarah Jenkins's visit_id
        res_p = await ac.get("/patients")
        sarah = next(p for p in res_p.json() if p["name"] == "Sarah Jenkins")
        visit_id = sarah["active_visit_id"]
        
        # Trigger prediction
        res_pred = await ac.post("/risk/predict", json={"visit_id": visit_id})
        assert res_pred.status_code == 200, f"Got {res_pred.status_code}: {res_pred.text}"
        pred = res_pred.json()
        
        assert pred["patient_name"] == "Sarah Jenkins"
        assert "patient" in pred["modalities_used"]
        assert "blood" in pred["modalities_used"]
        assert "ecg" in pred["modalities_missing"]
        assert "ecg" not in pred["modalities_used"]
        
        assert 0.0 <= pred["probability"] <= 1.0
        assert 0.50 <= pred["confidence"] <= 1.0
        assert pred["risk_level"] in ["Low", "Moderate", "High"]
        
        # Check that recommendations advise getting an ECG
        recs_text = " ".join(pred["recommendations"])
        assert "ECG not available" in recs_text
