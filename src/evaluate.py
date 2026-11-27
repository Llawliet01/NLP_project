"""Write all evaluation tables (CSV + Markdown) and figures to report/.

Run:  python -m src.evaluate
Reads predictions from models/predictions/<model>_<split>.csv (written by baselines.py, export_onnx.py,
cascade.py, or copied from the Colab notebook) and only reports models whose files exist.
Missing models are listed as PENDING - no number is ever filled in by hand.

Tables
 1 model_comparison      test: macro-F1, per-class P/R, PR-AUC
 2 per_source            test macro-F1 per source + the unseen-posts test set
 3 per_cmi_bucket        test macro-F1 per CMI bucket
 4 latency               p50/p95 ms per model + cascade, fast-path share
 5 error_analysis/       50 val errors per model for hand annotation (usernames masked)
 6 ablations             (val) from baselines.py
 7 source_prediction     can a classifier tell TRAC from Indo-HateSpeech by text alone?
Figures: figures/reliability_svm.png  (+ figures/cascade_sweep.png from cascade.py)
"""
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

from src.config import ROOT, load_config, path
from src.data_prep import mask_mentions
from src.normalize import Normalizer

PRED_DIR = ROOT / "models" / "predictions"
# every model the report is supposed to contain, in display order
MODELS = {
    "lexicon": "Profanity lexicon",
    "nb_word": "Word 1-2g TF-IDF + ComplementNB",
    "svm_char": "Char 2-5g TF-IDF + LinearSVC (calibrated)",
    "muril_seeds": "MuRIL fine-tuned (mean +- std over 3 seeds)",
    "hingroberta": "HingRoBERTa fine-tuned",
    # PyTorch fp32 vs ONNX fp32 vs int8 are compared on val in table 5; on test only the served int8 model is shown
    "muril_int8": "MuRIL best seed, ONNX int8 (served)",
    "cascade": "Cascade: SVM -> MuRIL ONNX int8",
}
PENDING = "PENDING - run notebooks/train_muril_colab.ipynb, then src.export_onnx / src.cascade"


# ---------- helpers ----------

def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, name: str, title: str, note: str = "") -> None:
    out = ROOT / "report"
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(f"## {title}\n\n{note + chr(10) + chr(10) if note else ''}{to_markdown(df)}",
                                    encoding="utf-8")
    print(f"\n## {title}\n{to_markdown(df)}")


def load_pred(model: str, split: str) -> pd.DataFrame | None:
    f = PRED_DIR / f"{model}_{split}.csv"
    return pd.read_csv(f) if f.exists() else None


def seed_files(split: str) -> list[pd.DataFrame]:
    return [pd.read_csv(f) for f in sorted(PRED_DIR.glob(f"muril_seed*_{split}.csv"))]


def metrics(y, pred, score=None) -> dict:
    p, r, _, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    out = {"macro_f1": round(f1_score(y, pred, average="macro"), 4),
           "P_clean": round(p[0], 4), "R_clean": round(r[0], 4), "P_toxic": round(p[1], 4), "R_toxic": round(r[1], 4)}
    out["PR_AUC_toxic"] = round(average_precision_score(y, score), 4) if score is not None else None
    return out


def time_per_message(predict_one, texts, warmup: int = 10) -> dict:
    """Wall-clock latency of classifying one message at a time (batch size 1), in ms."""
    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for t in texts:
        start = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": round(float(np.percentile(times, 50)), 3), "p95_ms": round(float(np.percentile(times, 95)), 3),
            "n_messages": len(texts)}


# ---------- tables ----------

def table_model_comparison(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, name in MODELS.items():
        if key == "muril_seeds":
            preds = seed_files("test")
            if preds:
                f1s = [f1_score(p["label"], p["pred"], average="macro") for p in preds]
                rows.append({"model": name, "macro_f1": f"{np.mean(f1s):.4f} +- {np.std(f1s):.4f} (n={len(f1s)})"})
                continue
        else:
            p = load_pred(key, "test")
            if p is not None:
                rows.append({"model": name, **metrics(p["label"], p["pred"], p["p_toxic"])})
                continue
        rows.append({"model": name, "macro_f1": PENDING})
    return pd.DataFrame(rows)


def table_per_source(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, name in MODELS.items():
        if key == "muril_seeds":
            continue
        p, u = load_pred(key, "test"), load_pred(key, "test_unseen_posts")
        if p is None:
            rows.append({"model": name, "trac": PENDING})
            continue
        m = test[["id", "source"]].merge(p, on="id")
        row = {"model": name}
        for src, g in m.groupby("source"):
            row[src] = round(f1_score(g["label"], g["pred"], average="macro"), 4)
        row["all_test"] = round(f1_score(m["label"], m["pred"], average="macro"), 4)
        if u is not None:
            row["unseen_posts"] = round(f1_score(u["label"], u["pred"], average="macro"), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def table_per_cmi(test: pd.DataFrame, cmi: pd.DataFrame | None) -> pd.DataFrame:
    if cmi is None:
        return pd.DataFrame([{"note": "data/processed/cmi.csv missing - run python -m src.cmi --splits"}])
    t = test[["id"]].merge(cmi[cmi["split"] == "test"], on="id")
    counts = t["cmi_bucket"].value_counts()
    rows = [{"model": "n messages", **{b: int(counts.get(b, 0)) for b in ["low", "medium", "high"]}}]
    for key, name in MODELS.items():
        p = load_pred(key, "test") if key != "muril_seeds" else None
        if p is None:
            if key != "muril_seeds":
                rows.append({"model": name, "low": PENDING})
            continue
        m = t.merge(p, on="id")
        rows.append({"model": name, **{b: round(f1_score(g["label"], g["pred"], average="macro"), 4)
                                       for b, g in m.groupby("cmi_bucket")}})
    return pd.DataFrame(rows)[["model", "low", "medium", "high"]]


def table_latency(cfg, val: pd.DataFrame) -> pd.DataFrame:
    texts = val["text"].sample(cfg["onnx"]["latency_samples"], random_state=cfg["seed"]).tolist()
    rows = []
    for key in ["nb_word", "svm_char"]:
        model_file = path(cfg, "svm_model" if key == "svm_char" else "nb_model")
        model = joblib.load(model_file)
        rows.append({"model": MODELS[key], **time_per_message(lambda t: model.predict_proba([t]), texts)})
    other = ROOT / "report" / "latency_transformers.csv"  # written by export_onnx.py and cascade.py
    if other.exists():
        rows += pd.read_csv(other).to_dict("records")
    else:
        rows.append({"model": "MuRIL PyTorch / ONNX fp32 / ONNX int8 / cascade", "p50_ms": PENDING})
    return pd.DataFrame(rows)


def error_analysis(splits: dict, n: int = 50, seed: int = 42) -> None:
    out = ROOT / "report" / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    val = splits["val"]
    for key in MODELS:
        p = load_pred(key, "val")
        if p is None:
            continue
        m = val[["id", "text", "source", "script", "orig_label"]].merge(p, on="id")
        err = m[m["label"] != m["pred"]]
        sample = err.sample(min(n, len(err)), random_state=seed).copy()
        sample["text"] = sample["text"].map(mask_mentions)  # usernames are never shown
        sample["error_type"] = np.where(sample["label"] == 1, "FN (missed toxic)", "FP (false alarm)")
        sample["category"] = ""  # fill by hand: slur-missing / sarcasm / spelling / context / label-noise / ...
        sample["notes"] = ""
        cols = ["id", "source", "script", "orig_label", "label", "pred", "p_toxic", "error_type", "text", "category", "notes"]
        sample[cols].to_csv(out / f"{key}_val_errors.csv", index=False, encoding="utf-8")
        print(f"error template {key}: {len(sample)} of {len(err)} val errors -> {out / (key + '_val_errors.csv')}")


def source_prediction_check(train: pd.DataFrame, val: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Train a char n-gram classifier to predict `source` from text alone. High scores mean the sources have
    a distinct style, so a toxicity model could partly learn 'which dataset is this' instead of toxicity."""
    rows = []
    for subset, tr, va in [("all messages", train, val),
                           ("clean only (label 0)", train[train.label == 0], val[val.label == 0]),
                           ("toxic only (label 1)", train[train.label == 1], val[val.label == 1])]:
        clf = Pipeline([("tfidf", TfidfVectorizer(preprocessor=Normalizer({}), analyzer="char_wb", ngram_range=(2, 4),
                                                  min_df=2, sublinear_tf=True, max_features=200000)),
                        ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))])
        clf.fit(tr["text"], tr["source"])
        pred = clf.predict(va["text"])
        majority = va["source"].value_counts(normalize=True).iloc[0]
        rows.append({"subset": subset, "n_val": len(va), "source_macro_f1": round(f1_score(va["source"], pred, average="macro"), 4),
                     "accuracy": round((pred == va["source"]).mean(), 4), "majority_baseline_acc": round(majority, 4)})
    return pd.DataFrame(rows)


def reliability_plot(splits: dict) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    rows = []
    for split, color in [("val", "#1f77b4"), ("test", "#d62728")]:
        p = load_pred("svm_char", split)
        frac, mean_p = calibration_curve(p["label"], p["p_toxic"], n_bins=10, strategy="uniform")
        ax.plot(mean_p, frac, "o-", color=color, label=split)
        bins = np.minimum((p["p_toxic"] * 10).astype(int), 9)
        ece = sum((bins == b).mean() * abs(p["label"][bins == b].mean() - p["p_toxic"][bins == b].mean())
                  for b in range(10) if (bins == b).any())
        rows.append({"split": split, "brier": round(brier_score_loss(p["label"], p["p_toxic"]), 4), "ECE_10bins": round(ece, 4)})
    ax.set_xlabel("mean predicted p(toxic)")
    ax.set_ylabel("fraction actually toxic")
    ax.set_title("Reliability: calibrated char SVM")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / "reliability_svm.png", dpi=150)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    (ROOT / "report" / "figures").mkdir(parents=True, exist_ok=True)
    splits = {s: pd.read_csv(path(cfg, "splits_dir") / f"{s}.csv", keep_default_na=False, dtype={"post_id": str})
              for s in ["train", "val", "test", "test_unseen_posts"]}
    cmi_file = ROOT / "data" / "processed" / "cmi.csv"
    cmi = pd.read_csv(cmi_file) if cmi_file.exists() else None
    test = splits["test"]

    write_table(table_model_comparison(test), "1_model_comparison", "1. Model comparison (test set)",
                "Macro-F1 is the headline metric. PR-AUC uses p(toxic); for the lexicon the score is the hit count.")
    write_table(table_per_source(test), "2_per_source", "2. Macro-F1 per source (test) and on unseen posts",
                f"Unseen posts = Indo-HateSpeech posts {sorted(splits['test_unseen_posts']['post_id'].unique(), key=int)}"
                " held out entirely before splitting.")
    write_table(table_per_cmi(test, cmi), "3_per_cmi_bucket", "3. Macro-F1 per CMI bucket (test)",
                "CMI buckets: low 0-10, medium 10-30, high >30.")
    write_table(table_latency(cfg, splits["val"]), "4_latency", "4. Latency per message (CPU, batch size 1)",
                "Measured on this machine; fast-path share is in the cascade row.")
    error_analysis(splits, seed=cfg["seed"])
    abl = ROOT / "report" / "ablations.csv"
    if abl.exists():
        write_table(pd.read_csv(abl), "6_ablations", "6. Ablations (val set, SVM with C fixed from the main run)")
    write_table(source_prediction_check(splits["train"], splits["val"], cfg["seed"]), "7_source_prediction",
                "7. Source-prediction check (val)",
                "Char 2-4g TF-IDF + logistic regression predicting the dataset (trac vs indo_hatespeech) from text.")
    write_table(reliability_plot(splits), "calibration_svm", "Calibration of the char SVM",
                "Figure: figures/reliability_svm.png")


if __name__ == "__main__":
    main()
