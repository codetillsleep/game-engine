"""Baseline health and RFC 9457 error contract tests."""

from fastapi.testclient import TestClient

from api.main import app


def test_health_endpoint() -> None:
    """GET /v1/health returns 200 with status ok."""
    client = TestClient(app)
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_not_found_returns_rfc9457_problem_details() -> None:
    """Unknown routes return application/problem+json per RFC 9457."""
    client = TestClient(app)
    response = client.get("/v1/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert body["status"] == 404
    assert body["title"] == "Not Found"
    assert body["instance"] == "/v1/does-not-exist"
