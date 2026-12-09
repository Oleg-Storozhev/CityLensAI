from fastapi.testclient import TestClient

from citylens.api import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"message": "Healthy"}
