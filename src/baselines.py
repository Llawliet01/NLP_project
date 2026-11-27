"""Traditional models: profanity lexicon, word TF-IDF + ComplementNB, char TF-IDF + calibrated LinearSVC.

Run:  python -m src.baselines
- Hyperparameters are tuned on VAL only (macro-F1); test is only predicted, never used to choose.
- Saves models/svm_char.joblib (one sklearn Pipeline) and models/nb_word.joblib
- Saves predictions to models/predictions/<model>_<split>.csv (id, label, p_toxic, pred)
- Saves ablation results (on val) to report/ablations.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import ROOT, load_config, path, set_seed
from src.normalize import Normalizer, normalize

SPLITS = ["train", "val", "test", "test_unseen_posts"]
PRED_DIR = ROOT / "models" / "predictions"


def load_splits(cfg: dict) -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(path(cfg, "splits_dir") / f"{s}.csv", keep_default_na=False, dtype={"post_id": str})
            for s in SPLITS}


# ---------- lexicon baseline ----------

def load_lexicon(file: Path) -> set[str]:
    words = set()
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.add(normalize(line, use_spelling_map=False))
    return words


def lexicon_hits(text: str, lexicon: set[str]) -> int:
    return sum(tok in lexicon for tok in normalize(text).split())


# ---------- learned models ----------

def make_nb(alpha: float, cfg: dict, spelling_map=None) -> Pipeline:
    c = cfg["baselines"]["nb"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=Normalizer(spelling_map), analyzer="word", token_pattern=r"\S+",
                                  ngram_range=tuple(c["ngram_range"]), min_df=c["min_df"], sublinear_tf=True)),
        ("clf", ComplementNB(alpha=alpha)),
    ])


def make_svm(C: float, cfg: dict, spelling_map=None, analyzer: str = "char_wb", seed: int = 42) -> Pipeline:
    c = cfg["baselines"]["svm"]
    if analyzer == "char_wb":
        vec = TfidfVectorizer(preprocessor=Normalizer(spelling_map), analyzer="char_wb",
                              ngram_range=tuple(c["ngram_range"]), min_df=c["min_df"],
                              max_features=c["max_features"], sublinear_tf=True)
    else:  # word 1-2 grams, used for the char-vs-word ablation
        vec = TfidfVectorizer(preprocessor=Normalizer(spelling_map), analyzer="word", token_pattern=r"\S+",
                              ngram_range=(1, 2), min_df=c["min_df"], sublinear_tf=True)
    svc = LinearSVC(C=C, class_weight="balanced", random_state=seed)
    return Pipeline([("tfidf", vec), ("clf", CalibratedClassifierCV(svc, method="sigmoid", cv=c["calibration_cv"]))])


def macro_f1(y, pred) -> float:
    return f1_score(y, pred, average="macro")


def tune(make, grid, train, val, name):
    """Fit one model per grid value on train, pick the best by val macro-F1."""
    best = None
    for value in grid:
        model = make(value).fit(train["text"], train["label"])
        f1 = macro_f1(val["label"], model.predict(val["text"]))
        print(f"  {name} {value}: val macro-F1 {f1:.4f}")
        if best is None or f1 > best[1]:
            best = (value, f1, model)
    return best


def save_predictions(name: str, splits: dict, scores: dict, preds: dict) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for s in scores:
        pd.DataFrame({"id": splits[s]["id"], "label": splits[s]["label"], "p_toxic": scores[s],
                      "pred": preds[s]}).to_csv(PRED_DIR / f"{name}_{s}.csv", index=False)


def with_cag(df: pd.DataFrame, cag_label: int) -> pd.DataFrame:
    df = df.copy()
    df.loc[(df["source"] == "trac") & (df["orig_label"] == "CAG"), "label"] = cag_label
    return df


def per_source_f1(df: pd.DataFrame, pred) -> dict:
    df = df.assign(pred=pred)
    return {src: round(macro_f1(g["label"], g["pred"]), 4) for src, g in df.groupby("source")}


def run_ablations(cfg, splits, best_C):
    """All ablations are measured on VAL with the C chosen in the main run (C is not re-tuned)."""
    from src.spelling_candidates import propose  # unreviewed candidates, only used as an upper bound
    train, val = splits["train"], splits["val"]
    rows = []

    def add(name, model, tr, va):
        if model is not None:
            model.fit(tr["text"], tr["label"])
            pred = model.predict(va["text"])
        else:
            pred = None
        rows.append({"ablation": name, "val_macro_f1": round(macro_f1(va["label"], pred), 4),
                     **{f"f1_{k}": v for k, v in per_source_f1(va, pred).items()},
                     "val_toxic_share": round(va["label"].mean(), 4)})
        print(f"  {name}: {rows[-1]}")

    current_map = dict(json.loads(path(cfg, "spelling_map").read_text(encoding="utf-8")))
    seed = cfg["seed"]
    add("main: char_wb 2-5 SVM, CAG->1, reviewed spelling map "
        f"({len(current_map)} entries)", make_svm(best_C, cfg, current_map, seed=seed), train, val)
    add("CAG->0 (TRAC covert aggression counted as clean)", make_svm(best_C, cfg, current_map, seed=seed),
        with_cag(train, 0), with_cag(val, 0))
    add("no spelling normalization", make_svm(best_C, cfg, {}, seed=seed), train, val)
    sc = cfg["spelling"]
    cand = propose(train["text"], sc["min_count"], sc["max_edit_distance"], sc["min_token_len"])
    unreviewed = dict(zip(cand["variant"], cand["canonical"])) if len(cand) else {}
    add(f"ALL proposed spelling candidates, UNREVIEWED ({len(unreviewed)} pairs)",
        make_svm(best_C, cfg, unreviewed, seed=seed), train, val)
    add("word 1-2-gram SVM instead of char_wb 2-5", make_svm(best_C, cfg, current_map, analyzer="word", seed=seed),
        train, val)
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    splits = load_splits(cfg)
    train, val = splits["train"], splits["val"]
    print({s: len(d) for s, d in splits.items()})

    # 1) lexicon baseline: toxic if any lexicon word appears; score = number of hits
    lexicon = load_lexicon(path(cfg, "lexicon"))
    hits = {s: splits[s]["text"].map(lambda t: lexicon_hits(t, lexicon)) for s in SPLITS}
    save_predictions("lexicon", splits, hits, {s: (hits[s] > 0).astype(int) for s in SPLITS})
    print(f"lexicon ({len(lexicon)} words): val macro-F1 {macro_f1(val['label'], hits['val'] > 0):.4f}")

    # 2) word TF-IDF + ComplementNB
    alpha, f1, nb = tune(lambda a: make_nb(a, cfg), cfg["baselines"]["nb"]["alpha_grid"], train, val, "NB alpha")
    joblib.dump(nb, path(cfg, "nb_model"))
    save_predictions("nb_word", splits, {s: nb.predict_proba(splits[s]["text"])[:, 1] for s in SPLITS},
                     {s: nb.predict(splits[s]["text"]) for s in SPLITS})

    # 3) char_wb TF-IDF + LinearSVC, calibrated with sigmoid (Platt) scaling
    C, svm_f1, svm = tune(lambda c: make_svm(c, cfg, seed=cfg["seed"]), cfg["baselines"]["svm"]["C_grid"],
                          train, val, "SVM C")
    joblib.dump(svm, path(cfg, "svm_model"))
    save_predictions("svm_char", splits, {s: svm.predict_proba(splits[s]["text"])[:, 1] for s in SPLITS},
                     {s: svm.predict(splits[s]["text"]) for s in SPLITS})
    chosen = {"nb_alpha": alpha, "nb_val_macro_f1": round(f1, 4), "svm_C": C, "svm_val_macro_f1": round(svm_f1, 4)}
    (ROOT / "models" / "baselines_chosen.json").write_text(json.dumps(chosen, indent=1))
    print("chosen:", chosen)

    print("ablations (val):")
    abl = run_ablations(cfg, splits, C)
    path(cfg, "report_dir").mkdir(exist_ok=True)
    abl.to_csv(path(cfg, "report_dir") / "ablations.csv", index=False)


if __name__ == "__main__":
    main()
