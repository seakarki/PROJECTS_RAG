
from fastapi.testclient import TestClient

from src.rag.api.app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_api_rejects_request_without_api_key():
    response = client.post("/api/v1/ingestion")

    assert response.status_code in (401, 403)
