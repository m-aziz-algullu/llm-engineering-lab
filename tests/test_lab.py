import pytest
from fastapi.testclient import TestClient

from app import evaluation, refunds
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("ENABLE_PAID_CALLS", "0")
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_context():
    report = client.post("/search", json={}).json()
    assert report["before"] > report["after"]
    assert "30 derecede" in report["context"]["source"]
    assert client.post("/tokens", json={}).json()["count"] == 16


def test_paid_disabled():
    assert client.post("/refund").status_code == 403


def test_retry(monkeypatch):
    monkeypatch.setattr(
        refunds, "ask", lambda *args, **kwargs: {"answer": '{"id":"F42","amount":600}'}
    )
    assert refunds.review()["status"] == "valid_proposal"
    assert refunds.review(True)["status"] == "manual_review"


def test_risk(monkeypatch):
    monkeypatch.setattr(
        evaluation, "ask", lambda *args: dict(answer="iptal", ms=1, peakUSD=0)
    )
    assert evaluation.evaluate("mock", False)["risk"] == 120


def test_benchmark():
    results = client.post("/benchmark").json()
    assert len(results) == 2
    assert all(row["total"] == 100 for row in results)


def test_home_and_embedding():
    assert "Bir soru" in client.get("/").text
    assert client.get("/docs").status_code == 200
    assert len(client.post("/embedding", json={}).json()["vector"]) == 384
    assert client.post("/tokens", json={"text": ""}).status_code == 422


def test_provider_without_network(monkeypatch, tmp_path):
    import httpx

    from app import provider

    def fake_response(url, **kwargs):
        usage = {
            "prompt_cache_hit_tokens": 768,
            "prompt_cache_miss_tokens": 253,
            "completion_tokens": 2,
        }
        payload = {"usage": usage, "choices": [{"message": {"content": "K359"}}]}
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr(provider.httpx, "post", fake_response)
    monkeypatch.setattr(provider, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    monkeypatch.setenv("ENABLE_PAID_CALLS", "1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock")
    row = provider.ask("Liste", "Ürün 59?")
    assert row["answer"] == "K359"
    assert row["peakUSD"] == pytest.approx(0.000082908)
    assert (tmp_path / "results" / "python.jsonl").exists()
