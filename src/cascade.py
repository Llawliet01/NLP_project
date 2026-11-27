"""Cascade: the cheap calibrated SVM answers confident messages, MuRIL (ONNX int8) answers the rest.

    p = SVM p(toxic)
    p <= t_low   -> clean  (fast path)
    p >= t_high  -> toxic  (fast path)
    otherwise    -> MuRIL decides (slow path)

Run:  python -m src.cascade
Sweeps t_low x t_high on VAL, picks the pair with the highest fast-path share whose macro-F1 is within
`max_f1_drop` of MuRIL alone, then applies that pair to test / unseen posts.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import ROOT, load_config, path

PRED_DIR = ROOT / "models" / "predictions"
SLOW_MODEL = "muril_int8"  # the model that is actually served


def route(p_svm: float, t_low: float, t_high: float) -> str:
    """'clean' / 'toxic' on the fast path, 'slow' when the SVM is unsure."""
    if p_svm <= t_low:
        return "clean"
    if p_svm >= t_high:
        return "toxic"
    return "slow"


def cascade_predict(p_svm: np.ndarray, p_slow: np.ndarray, t_low: float, t_high: float):
    """Vectorised cascade. Returns (pred, p_final, is_fast)."""
    fast_clean, fast_toxic = p_svm <= t_low, p_svm >= t_high
    is_fast = fast_clean | fast_toxic
    p_final = np.where(is_fast, p_svm, p_slow)
    pred = np.where(fast_toxic, 1, np.where(fast_clean, 0, (p_slow >= 0.5).astype(int)))
    return pred, p_final, is_fast


def frange(start, stop, step):
    return [round(x, 2) for x in np.arange(start, stop + step / 2, step)]


def sweep(y, p_svm, p_slow, lows, highs) -> pd.DataFrame:
    rows = []
    for lo in lows:
        for hi in highs:
            pred, _, fast = cascade_predict(p_svm, p_slow, lo, hi)
            rows.append({"t_low": lo, "t_high": hi, "macro_f1": f1_score(y, pred, average="macro"),
                         "fast_share": fast.mean()})
    return pd.DataFrame(rows)


def choose(results: pd.DataFrame, slow_f1: float, max_drop: float) -> pd.Series:
    ok = results[results["macro_f1"] >= slow_f1 - max_drop]
    if ok.empty:  # nothing within tolerance: fall back to the best F1
        return results.sort_values(["macro_f1", "fast_share"], ascending=False).iloc[0]
    return ok.sort_values(["fast_share", "macro_f1"], ascending=False).iloc[0]


def merged(split: str) -> pd.DataFrame:
    svm = pd.read_csv(PRED_DIR / f"svm_char_{split}.csv")
    slow = pd.read_csv(PRED_DIR / f"{SLOW_MODEL}_{split}.csv")
    return svm.merge(slow[["id", "p_toxic"]], on="id", suffixes=("_svm", "_slow"))


def plot(results, chosen, slow_f1, svm_f1, max_drop, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # imported here so the API (which uses route()) needs no matplotlib
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(results["fast_share"], results["macro_f1"], s=14, color="#7f7f7f", label="(t_low, t_high) pairs")
    ax.scatter([chosen["fast_share"]], [chosen["macro_f1"]], s=80, color="#d62728", zorder=3,
               label=f"chosen t_low={chosen['t_low']}, t_high={chosen['t_high']}")
    ax.axhline(slow_f1, color="#1f77b4", label="MuRIL int8 alone")
    ax.axhline(slow_f1 - max_drop, color="#1f77b4", ls="--", label=f"MuRIL - {max_drop * 100:.0f} point")
    ax.axhline(svm_f1, color="#2ca02c", ls=":", label="SVM alone")
    ax.set_xlabel("fast-path share (answered by SVM only)")
    ax.set_ylabel("val macro-F1")
    ax.set_title("Cascade threshold sweep (val)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    from src.evaluate import time_per_message, write_table
    from src.export_onnx import OnnxClassifier, upsert_latency
    cfg = load_config()
    c = cfg["cascade"]
    if not (PRED_DIR / f"{SLOW_MODEL}_val.csv").exists():
        raise SystemExit("MuRIL ONNX int8 predictions missing - run python -m src.export_onnx first.")
    val = merged("val")
    slow_f1 = f1_score(val["label"], (val["p_toxic_slow"] >= 0.5).astype(int), average="macro")
    svm_f1 = f1_score(val["label"], (val["p_toxic_svm"] >= 0.5).astype(int), average="macro")
    results = sweep(val["label"], val["p_toxic_svm"].values, val["p_toxic_slow"].values,
                    frange(*c["t_low"]), frange(*c["t_high"]))
    chosen = choose(results, slow_f1, c["max_f1_drop"])
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(ROOT / "report" / "cascade_sweep.csv", index=False)
    plot(results, chosen, slow_f1, svm_f1, c["max_f1_drop"], ROOT / "report" / "figures" / "cascade_sweep.png")
    thresholds = {"t_low": float(chosen["t_low"]), "t_high": float(chosen["t_high"]),
                  "val_macro_f1": round(float(chosen["macro_f1"]), 4), "val_fast_share": round(float(chosen["fast_share"]), 4),
                  "val_muril_int8_macro_f1": round(slow_f1, 4), "val_svm_macro_f1": round(svm_f1, 4)}
    (ROOT / "models" / "cascade.json").write_text(json.dumps(thresholds, indent=1))
    print("chosen:", thresholds)

    rows = []
    for split in ["val", "test", "test_unseen_posts"]:
        m = merged(split)
        pred, p_final, fast = cascade_predict(m["p_toxic_svm"].values, m["p_toxic_slow"].values,
                                              thresholds["t_low"], thresholds["t_high"])
        pd.DataFrame({"id": m["id"], "label": m["label"], "p_toxic": p_final, "pred": pred, "fast": fast}) \
            .to_csv(PRED_DIR / f"cascade_{split}.csv", index=False)
        rows.append({"split": split, "cascade_macro_f1": round(f1_score(m["label"], pred, average="macro"), 4),
                     "fast_share": round(fast.mean(), 4)})
    write_table(pd.DataFrame(rows), "cascade_results", "Cascade with chosen thresholds",
                f"t_low={thresholds['t_low']}, t_high={thresholds['t_high']} (chosen on val)")

    # end-to-end latency of the real cascade, one message at a time
    svm = joblib.load(path(cfg, "svm_model"))
    slow = OnnxClassifier(path(cfg, "onnx_int8_dir"), cfg["muril"]["max_len"])
    texts = pd.read_csv(path(cfg, "splits_dir") / "val.csv", keep_default_na=False)["text"] \
        .sample(cfg["onnx"]["latency_samples"], random_state=cfg["seed"]).tolist()
    fast_count = [0]

    def classify(t):
        if route(svm.predict_proba([t])[0, 1], thresholds["t_low"], thresholds["t_high"]) == "slow":
            slow.predict_proba([t])
        else:
            fast_count[0] += 1

    lat = time_per_message(classify, texts, warmup=0)
    upsert_latency([{"model": "Cascade (SVM -> MuRIL int8)", **lat, "fast_share": round(fast_count[0] / len(texts), 4)}])
    print("cascade latency:", lat, "fast share in timed sample:", fast_count[0] / len(texts))


if __name__ == "__main__":
    main()
