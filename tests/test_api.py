"""End-to-end API test with the real trained models (skipped if they have not been trained yet)."""
import pytest
from fastapi.testclient import TestClient

from src.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "svm_char.joblib").exists(),
                                reason="run python -m src.baselines first")


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as c:  # `with` runs the lifespan (model loading)
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["svm"] is True


def test_classify_fields(client):
    r = client.post("/classify", json={"text": "bhai tu chutiya hai @someone"}).json()
    assert set(r) >= {"label", "p_toxic", "path", "cmi", "highlights", "latency_ms"}
    assert r["label"] in (0, 1) and 0 <= r["p_toxic"] <= 1 and r["path"] in ("fast", "slow")
    assert all("@" not in h["word"] for h in r["highlights"])  # usernames never shown


def test_empty_text_rejected(client):
    assert client.post("/classify", json={"text": ""}).status_code == 422


def test_batch_and_stats(client):
    r = client.post("/classify/batch", json={"texts": ["nice video", "gandu saala", "क्या बात है"]}).json()
    assert len(r["results"]) == 3
    s = client.get("/stats").json()
    assert s["count"] >= 3 and s["p50_ms"] is not None


def test_explain(client):
    r = client.post("/explain", json={"text": "tu kamina hai yaar"}).json()
    assert r["weights"] and {"word", "weight"} <= set(r["weights"][0])


def test_websocket_broadcast(client):
    with client.websocket_connect("/ws/chat") as a, client.websocket_connect("/ws/chat") as b:
        a.send_json({"user": "tester", "text": "hello @realname kya haal"})
        for ws in (a, b):  # both clients receive the classified message
            msg = ws.receive_json()
            assert msg["user"] == "tester" and "@realname" not in msg["text"]
            assert msg["result"]["label"] in (0, 1)
