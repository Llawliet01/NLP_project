import yaml

from app.main import svm_highlights, svm_weights
from src.baselines import make_svm
from src.config import ROOT


def test_word_scores_add_up_to_svm_decision():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg["baselines"]["svm"]["min_df"] = 1
    cfg["baselines"]["svm"]["calibration_cv"] = 2
    texts = ["tu chutiya hai", "bahut accha video bhai", "gandu saala", "nice song", "kamina insaan", "love you bro"] * 3
    labels = [1, 0, 1, 0, 1, 0] * 3
    pipe = make_svm(1.0, cfg, spelling_map={}).fit(texts, labels)
    w = svm_weights(pipe)
    text = "bhai tu chutiya hai"
    hl = svm_highlights(text, pipe.named_steps["tfidf"].preprocessor, w, top_k=100)
    x = pipe.named_steps["tfidf"].transform([text]).toarray()[0]
    decision_without_bias = float(x @ w["coef"])
    # word scores are rounded to 4 decimals, so allow a tiny difference
    assert abs(sum(h["score"] for h in hl) - decision_without_bias) < 1e-3
    assert max(hl, key=lambda h: h["score"])["word"] == "chutiya"
