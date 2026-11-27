"""Propose spelling-variant groups for YOU to hand-check. Nothing is auto-accepted.

Step 1 (propose):  python -m src.spelling_candidates
    -> data/spelling_candidates.csv with an empty `accept` column.
Step 2 (you):      put 1 in `accept` for every variant -> canonical pair that is truly the same word.
Step 3 (build):    python -m src.spelling_candidates --build-map
    -> data/spelling_map.json containing only the accepted pairs.

How candidates are found: tokens from the TRAIN split only (so val/test never influence the map) are
grouped by their consonant skeleton (vowels removed, doubled letters collapsed, e.g. "bhai", "bhaii",
"bahi" -> "bh"); inside a group each token within edit distance <= 2 of the most frequent token is
proposed as a variant of it.
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import pandas as pd

from src.config import load_config, path
from src.normalize import normalize

VOWELS = re.compile(r"[aeiou]")
DOUBLE = re.compile(r"(.)\1+")
TOKEN = re.compile(r"^[a-z]+$")


def skeleton(token: str) -> str:
    """Consonant skeleton: drop vowels, collapse doubled letters. 'pyaar' -> 'pyr'."""
    return DOUBLE.sub(r"\1", VOWELS.sub("", token))


def edit_distance(a: str, b: str) -> int:
    """Plain Levenshtein distance (insert / delete / substitute, each cost 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def propose(texts, min_count: int, max_dist: int, min_len: int) -> pd.DataFrame:
    counts = Counter(tok for t in texts for tok in normalize(t, use_spelling_map=False).split())
    groups = defaultdict(list)
    for tok, c in counts.items():
        if c >= min_count and len(tok) >= min_len and TOKEN.match(tok):
            sk = skeleton(tok)
            if len(sk) >= 2:  # skeletons of 0-1 letters group unrelated words
                groups[sk].append(tok)
    rows = []
    for sk, toks in groups.items():
        if len(toks) < 2:
            continue
        toks.sort(key=lambda t: (-counts[t], t))
        canonical = toks[0]
        for v in toks[1:]:
            d = edit_distance(v, canonical)
            if d <= max_dist:
                rows.append({"skeleton": sk, "canonical": canonical, "canonical_count": counts[canonical],
                             "variant": v, "variant_count": counts[v], "edit_distance": d, "accept": ""})
    df = pd.DataFrame(rows)
    return df.sort_values(["canonical_count", "variant_count"], ascending=False) if len(df) else df


def build_map(candidates: pd.DataFrame) -> dict:
    accepted = candidates[candidates["accept"].astype(str).str.strip().isin(["1", "1.0", "yes", "y", "true"])]
    return dict(zip(accepted["variant"], accepted["canonical"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-map", action="store_true", help="build spelling_map.json from accepted rows")
    args = ap.parse_args()
    cfg = load_config()
    cand_path, map_path = path(cfg, "spelling_candidates"), path(cfg, "spelling_map")
    if args.build_map:
        mapping = build_map(pd.read_csv(cand_path, keep_default_na=False))
        map_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {len(mapping)} accepted pairs to {map_path}")
        return
    train = pd.read_csv(path(cfg, "splits_dir") / "train.csv", keep_default_na=False)
    sc = cfg["spelling"]
    df = propose(train["text"], sc["min_count"], sc["max_edit_distance"], sc["min_token_len"])
    df.to_csv(cand_path, index=False, encoding="utf-8")
    print(f"{len(df)} candidate pairs in {df['skeleton'].nunique() if len(df) else 0} groups -> {cand_path}")
    print(df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
