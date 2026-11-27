"""Real-time Hinglish toxicity moderator API.

Run:  uvicorn app.main:app --port 8000      then open http://localhost:8000
Endpoints: POST /classify, POST /classify/batch, POST /explain, WS /ws/chat, GET /stats, GET /health
Models are loaded once at startup (lifespan). ONNX inference runs in a threadpool so the event loop
is never blocked. If the MuRIL ONNX model is not present the service runs SVM-only and says so in /health.
"""
import json
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.cascade import route
from src.cmi import LID_ONNX_DIR, LanguageTagger, cmi_bucket, message_cmi
from src.config import ROOT, load_config, path
from src.data_prep import mask_mentions
from src.export_onnx import OnnxClassifier

STATIC = Path(__file__).parent / "static"
MAX_CHARS = 1000
M = {}  # models and state, filled at startup


# ---------- explainability ----------

def svm_weights(pipeline) -> dict:
    """One weight per char n-gram: the LinearSVC coefficients averaged over the calibration folds."""
    vec, calibrated = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    coef = np.mean([c.estimator.coef_[0] for c in calibrated.calibrated_classifiers_], axis=0)
    return {"vocab": vec.vocabulary_, "coef": coef, "idf": vec.idf_, "analyzer": vec.build_analyzer()}


def svm_highlights(text: str, normalizer, w: dict, top_k: int = 8) -> list[dict]:
    """Score of a word = sum of (tf-idf value x SVM weight) of the char n-grams inside that word.
    An n-gram that occurs in several words is split equally between them, so the word scores add up
    to the SVM decision value (minus the bias)."""
    words = normalizer(text).split()
    word_ngrams = [w["analyzer"](word) for word in words]
    counts = {}
    for grams in word_ngrams:
        for g in grams:
            counts[g] = counts.get(g, 0) + 1
    # the document vector: sublinear tf * idf, L2-normalised (same as TfidfVectorizer)
    raw = {g: (1 + np.log(c)) * w["idf"][w["vocab"][g]] for g, c in counts.items() if g in w["vocab"]}
    norm = np.sqrt(sum(v * v for v in raw.values())) or 1.0
    scores = []
    for word, grams in zip(words, word_ngrams):
        s = sum(raw[g] / norm * w["coef"][w["vocab"][g]] / counts[g] for g in grams if g in raw)
        scores.append({"word": word, "score": round(float(s), 4)})
    top = sorted(scores, key=lambda d: -abs(d["score"]))[:top_k]
    keep = {id(d) for d in top}
    return [d for d in scores if id(d) in keep]  # keep sentence order


# ---------- classification ----------

def record(path_name: str, latency_ms: float) -> None:
    s = M["stats"]
    s["count"] += 1
    s["fast"] += path_name == "fast"
    s["latencies"].append(latency_ms)


async def classify_text(text: str) -> dict:
    start = time.perf_counter()
    p = float(M["svm"].predict_proba([text])[0, 1])
    decision = route(p, M["t_low"], M["t_high"]) if M["slow"] else ("toxic" if p >= 0.5 else "clean")
    if decision == "slow":
        p = float((await run_in_threadpool(M["slow"].predict_proba, [text]))[0])
        label, path_name = int(p >= 0.5), "slow"
    else:
        label, path_name = int(decision == "toxic"), "fast"
    latency_ms = (time.perf_counter() - start) * 1000
    record(path_name, latency_ms)

    highlights = svm_highlights(text, M["normalizer"], M["weights"])
    cmi, cmi_ms = None, None
    if M["tagger"]:
        t0 = time.perf_counter()
        cmi = round((await run_in_threadpool(message_cmi, [M["normalizer"](text)], M["tagger"]))[0], 2)
        cmi_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {"label": label, "label_name": "toxic" if label else "clean", "p_toxic": round(p, 4), "path": path_name,
            "cmi": cmi, "cmi_bucket": cmi_bucket(cmi) if cmi is not None else None, "highlights": highlights,
            "latency_ms": round(latency_ms, 2), "cmi_ms": cmi_ms}


# ---------- app ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    M["cfg"] = cfg
    M["svm"] = joblib.load(path(cfg, "svm_model"))
    M["normalizer"] = M["svm"].named_steps["tfidf"].preprocessor  # exactly the normalizer the SVM was trained with
    M["weights"] = svm_weights(M["svm"])
    int8_dir = path(cfg, "onnx_int8_dir")
    M["slow"] = OnnxClassifier(int8_dir, cfg["muril"]["max_len"]) if (int8_dir / "model.onnx").exists() else None
    cascade_file = ROOT / "models" / "cascade.json"
    thresholds = json.loads(cascade_file.read_text()) if cascade_file.exists() else {"t_low": None, "t_high": None}
    if M["slow"] and thresholds["t_low"] is None:
        raise RuntimeError("MuRIL ONNX found but models/cascade.json missing - run python -m src.cascade")
    M["t_low"], M["t_high"] = thresholds["t_low"], thresholds["t_high"]
    M["tagger"] = LanguageTagger() if LID_ONNX_DIR.exists() else None
    M["stats"] = {"count": 0, "fast": 0, "latencies": deque(maxlen=10000)}
    M["sockets"] = set()
    yield
    M.clear()


app = FastAPI(title="Hinglish toxicity moderator", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class Batch(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "svm": True, "slow_model": M["slow"] is not None, "cmi": M["tagger"] is not None,
            "mode": "cascade" if M["slow"] else "svm-only (MuRIL ONNX not found)",
            "t_low": M["t_low"], "t_high": M["t_high"]}


@app.post("/classify")
async def classify(msg: Message):
    return await classify_text(msg.text)


@app.post("/classify/batch")
async def classify_batch(batch: Batch):
    """Batched cascade: the SVM scores everything at once, the slow model sees only the uncertain ones."""
    texts = [t[:MAX_CHARS] for t in batch.texts]
    start = time.perf_counter()
    p = M["svm"].predict_proba(texts)[:, 1]
    routes = [route(x, M["t_low"], M["t_high"]) if M["slow"] else ("toxic" if x >= 0.5 else "clean") for x in p]
    slow_idx = [i for i, r in enumerate(routes) if r == "slow"]
    if slow_idx:
        p_slow = await run_in_threadpool(M["slow"].predict_proba, [texts[i] for i in slow_idx])
        p[slow_idx] = p_slow
    total_ms = (time.perf_counter() - start) * 1000
    results = []
    for i, text in enumerate(texts):
        path_name = "slow" if routes[i] == "slow" else "fast"
        label = int(p[i] >= 0.5) if path_name == "slow" else int(routes[i] == "toxic")
        record(path_name, total_ms / len(texts))
        results.append({"label": label, "p_toxic": round(float(p[i]), 4), "path": path_name,
                        "highlights": svm_highlights(text, M["normalizer"], M["weights"])})
    return {"results": results, "latency_ms": round(total_ms, 2)}


@app.post("/explain")
async def explain(msg: Message):
    """LIME on the slow model (falls back to the SVM if MuRIL is not loaded). Slow: hundreds of model calls."""
    from lime.lime_text import LimeTextExplainer
    model_name = "muril_onnx_int8" if M["slow"] else "svm_char"

    def predict(texts):
        p = M["slow"].predict_proba(list(texts)) if M["slow"] else M["svm"].predict_proba(list(texts))[:, 1]
        return np.column_stack([1 - p, p])

    text = M["normalizer"](msg.text)  # LIME removes words, so explain the normalized words
    start = time.perf_counter()
    explainer = LimeTextExplainer(class_names=["clean", "toxic"], split_expression=r"\s+", bow=False,
                                  random_state=M["cfg"]["seed"])
    exp = await run_in_threadpool(explainer.explain_instance, text, predict, num_features=10,
                                  num_samples=M["cfg"]["api"]["lime_samples"])
    return {"model": model_name, "normalized_text": text,
            "weights": [{"word": w, "weight": round(float(s), 4)} for w, s in exp.as_list()],
            "latency_ms": round((time.perf_counter() - start) * 1000, 1)}


@app.get("/stats")
async def stats():
    s = M["stats"]
    lat = np.array(s["latencies"]) if s["latencies"] else None
    return {"count": s["count"], "fast_path_share": round(s["fast"] / s["count"], 4) if s["count"] else None,
            "p50_ms": round(float(np.percentile(lat, 50)), 2) if lat is not None else None,
            "p95_ms": round(float(np.percentile(lat, 95)), 2) if lat is not None else None,
            "mode": "cascade" if M["slow"] else "svm-only"}


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    """Every message is classified and broadcast (with its verdict) to everyone in the chat."""
    await ws.accept()
    M["sockets"].add(ws)
    try:
        while True:
            data = await ws.receive_json()
            text = str(data.get("text", ""))[:MAX_CHARS].strip()
            if not text:
                continue
            result = await classify_text(text)
            out = {"user": str(data.get("user", "anon"))[:30], "text": mask_mentions(text), "result": result}
            for client in list(M["sockets"]):
                try:
                    await client.send_json(out)
                except Exception:
                    M["sockets"].discard(client)
    except WebSocketDisconnect:
        pass
    finally:
        M["sockets"].discard(ws)
