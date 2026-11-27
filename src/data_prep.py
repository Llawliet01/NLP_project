"""Load the raw datasets, map labels to binary, clean, transliterate, deduplicate and split.

Run:  python -m src.data_prep
Writes data/processed/all.csv and data/splits/{train,val,test,test_unseen_posts}.csv
"""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, path, set_seed
from src.normalize import MENTION, normalize, transliterate

COLUMNS = ["id", "text", "text_original", "label", "orig_label", "source", "script", "post_id"]
LETTER = re.compile(r"[A-Za-zऀ-ॿ]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")


# ---------- small helpers (tested in tests/) ----------

def clean_label(raw) -> str:
    """Indo-HateSpeech labels look like 'HS0' including the quote characters: strip them."""
    return str(raw).strip().strip("'\"").strip()


def map_label(orig_label: str, mapping: dict) -> int:
    if orig_label not in mapping:
        raise ValueError(f"Unknown label {orig_label!r}; expected one of {list(mapping)}")
    return int(mapping[orig_label])


def mask_mentions(text: str) -> str:
    return MENTION.sub("<user>", text)


def has_letters(text: str) -> bool:
    """True if text still has Latin or Devanagari letters once <user> placeholders are removed."""
    return bool(LETTER.search(text.replace("<user>", "")))


def script_of(text: str) -> str:
    dev, lat = bool(DEVANAGARI.search(text)), bool(LATIN.search(text.replace("<user>", "")))
    if dev and lat:
        return "mixed"
    return "devanagari" if dev else "roman"


def dedup_key(text: str) -> str:
    # Spelling map is NOT used here, so editing the map never changes which rows exist or the splits.
    return normalize(text, use_spelling_map=False)


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Collapse rows with the same normalized text (within and across sources).

    Binary label = majority vote over the duplicates; exact ties are dropped.
    The kept row is the first row (in input order) that has the majority label.
    """
    df = df.copy()
    df["_key"] = df["text"].map(dedup_key)
    df = df[df["_key"] != ""]
    stats = {"rows_in": len(df)}
    votes = df.groupby("_key")["label"].agg(["sum", "count"])
    votes["conflict"] = (votes["sum"] > 0) & (votes["sum"] < votes["count"])
    votes["tie"] = votes["sum"] * 2 == votes["count"]
    votes["majority"] = (votes["sum"] * 2 > votes["count"]).astype(int)
    stats["conflicting_texts"] = int(votes["conflict"].sum())
    stats["ties_dropped"] = int(votes["tie"].sum())
    df = df.join(votes[["majority", "tie"]], on="_key")
    df = df[~df["tie"] & (df["label"] == df["majority"])]
    df = df.drop_duplicates("_key", keep="first")
    stats["rows_out"] = len(df)
    return df.drop(columns=["_key", "majority", "tie"]), stats


# ---------- loaders ----------

def finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Shared cleaning for every source: mask mentions, drop empty rows, transliterate."""
    df = df.dropna(subset=["text_original"]).copy()
    df["text_original"] = df["text_original"].astype(str).map(mask_mentions).str.strip()
    df = df[df["text_original"].map(has_letters)]
    df["text"] = df["text_original"].map(transliterate)
    df["script"] = df["text_original"].map(script_of)
    df["source"] = source
    return df[COLUMNS]


def load_trac(cfg: dict) -> pd.DataFrame:
    parts = []
    for key in ["trac_train", "trac_dev"]:
        # no header row; columns are id, text, label
        parts.append(pd.read_csv(path(cfg, key), header=None, names=["id", "text_original", "orig_label"],
                                 encoding="utf-8", keep_default_na=False, dtype=str))
    df = pd.concat(parts, ignore_index=True)
    df["text_original"] = df["text_original"].replace("", None)
    df["orig_label"] = df["orig_label"].str.strip()
    df["label"] = df["orig_label"].map(lambda l: map_label(l, cfg["data"]["labels"]["trac"]))
    df["post_id"] = ""
    return finish(df, "trac")


def load_indo_hatespeech(cfg: dict) -> pd.DataFrame:
    raw = pd.read_excel(path(cfg, "indo_hatespeech"), engine="openpyxl")
    df = pd.DataFrame({
        "id": [f"ihs_{i}" for i in range(len(raw))],
        "text_original": raw["Comment"],
        "orig_label": raw["Label"].map(clean_label),
        "post_id": raw["Post ID"].map(lambda x: "" if pd.isna(x) else str(int(x))),
        "view_source": raw["(view source)"],  # per-post URL; not used as a feature
    })
    df["label"] = df["orig_label"].map(lambda l: map_label(l, cfg["data"]["labels"]["indo_hatespeech"]))
    return finish(df, "indo_hatespeech")


def load_hasoc(cfg: dict) -> pd.DataFrame:
    """HASOC 2021 ICHCL (train only). Drop-in source; NOT tested because the zip is password-protected.

    Expected layout: <hasoc_dir>/<topic>/<tweet_id>/data.json and labels.json, labels HOF/NONE.
    data.json holds the source tweet with nested comments/replies; labels.json maps tweet_id -> label.
    """
    rows = []
    for labels_file in Path(path(cfg, "hasoc_dir")).glob("*/*/labels.json"):
        labels = json.loads(labels_file.read_text(encoding="utf-8"))
        data = json.loads((labels_file.parent / "data.json").read_text(encoding="utf-8"))
        stack = data if isinstance(data, list) else [data]
        while stack:  # walk tweet -> comments -> replies
            item = stack.pop()
            if isinstance(item, dict):
                tid = str(item.get("tweet_id", ""))
                if tid in labels and item.get("tweet"):
                    rows.append({"id": f"hasoc_{tid}", "text_original": item["tweet"],
                                 "orig_label": str(labels[tid]).strip(), "post_id": labels_file.parent.name})
                stack.extend(v for v in item.values() if isinstance(v, (list, dict)))
            elif isinstance(item, list):
                stack.extend(item)
    df = pd.DataFrame(rows, columns=["id", "text_original", "orig_label", "post_id"])
    df["label"] = df["orig_label"].map(lambda l: map_label(l, cfg["data"]["labels"]["hasoc"]))
    return finish(df, "hasoc")


# ---------- splits ----------

def choose_holdout_posts(df: pd.DataFrame, n_posts: int, min_rows: int, seed: int) -> list[str]:
    ihs = df[df["source"] == "indo_hatespeech"]
    sizes = ihs["post_id"].value_counts()
    candidates = sorted(sizes[sizes >= min_rows].index, key=int)
    return sorted(pd.Series(candidates).sample(n_posts, random_state=seed).tolist(), key=int)


def make_splits(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    seed = cfg["seed"]
    posts = choose_holdout_posts(df, cfg["data"]["holdout_posts"], cfg["data"]["holdout_min_rows"], seed)
    is_holdout = (df["source"] == "indo_hatespeech") & df["post_id"].isin(posts)
    unseen, rest = df[is_holdout], df[~is_holdout]
    strata = rest["source"] + "_" + rest["label"].astype(str)
    s = cfg["data"]["split"]
    train, tmp = train_test_split(rest, train_size=s["train"], stratify=strata, random_state=seed)
    tmp_strata = tmp["source"] + "_" + tmp["label"].astype(str)
    val, test = train_test_split(tmp, test_size=s["test"] / (s["val"] + s["test"]),
                                 stratify=tmp_strata, random_state=seed)
    return {"train": train, "val": val, "test": test, "test_unseen_posts": unseen}


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    sources = [load_trac(cfg), load_indo_hatespeech(cfg)]
    if cfg["data"]["use_hasoc"]:
        sources.append(load_hasoc(cfg))
    for s in sources:
        print(f"{s['source'].iat[0]}: {len(s)} rows after cleaning, label counts {s['label'].value_counts().to_dict()}")
    df, stats = deduplicate(pd.concat(sources, ignore_index=True))
    print("dedup:", stats)
    out = path(cfg, "processed")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print("per source after dedup:\n", df.groupby("source")["label"].agg(["count", "mean"]).round(4))

    splits = make_splits(df, cfg)
    split_dir = path(cfg, "splits_dir")
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(split_dir / f"{name}.csv", index=False, encoding="utf-8")
        by_src = part.groupby("source")["label"].agg(["count", "mean"]).round(3).to_dict("index")
        print(f"{name}: {len(part)} rows {by_src}")
    print("held-out posts:", sorted(splits["test_unseen_posts"]["post_id"].unique(), key=int))


if __name__ == "__main__":
    main()
