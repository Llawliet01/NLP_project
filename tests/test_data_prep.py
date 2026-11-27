import pandas as pd
import pytest

from src.data_prep import clean_label, deduplicate, has_letters, map_label, mask_mentions, script_of

TRAC = {"OAG": 1, "CAG": 1, "NAG": 0}
IHS = {"HS0": 0, "HS1": 1, "HSN": 1}


def test_quoted_labels_are_stripped():
    # the xlsx stores labels with literal quotes, e.g. 'HS0'
    assert clean_label("'HS0'") == "HS0"
    assert clean_label(" 'HSN' ") == "HSN"
    assert clean_label('"\'HS1\'"') == "HS1"


def test_label_mapping():
    assert [map_label(l, TRAC) for l in ["OAG", "CAG", "NAG"]] == [1, 1, 0]
    assert [map_label(clean_label(l), IHS) for l in ["'HS0'", "'HS1'", "'HSN'"]] == [0, 1, 1]


def test_cag_ablation_mapping():
    assert map_label("CAG", {**TRAC, "CAG": 0}) == 0


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        map_label("'HS0'", IHS)  # forgot to strip quotes -> must fail loudly


def test_mentions_and_letters():
    assert mask_mentions("@a.b_1 hi @c") == "<user> hi <user>"
    assert not has_letters("<user> <user> 😂😂")
    assert has_letters("<user> bhai")
    assert has_letters("जय")


def test_script_of():
    assert script_of("जय हो") == "devanagari"
    assert script_of("jai ho") == "roman"
    assert script_of("jai हो") == "mixed"
    assert script_of("<user> जय") == "devanagari"


def _df(rows):
    return pd.DataFrame(rows, columns=["id", "text", "label", "source"])


def test_dedup_exact_and_normalized():
    df = _df([("1", "Bhai Kya", 1, "trac"), ("2", "bhai kya!!!".replace("!!!", ""), 1, "indo"),
              ("3", "other", 0, "trac")])
    out, stats = deduplicate(df)
    assert len(out) == 2 and stats["conflicting_texts"] == 0
    assert out.iloc[0]["id"] == "1"  # first occurrence is kept (cross-source too)


def test_dedup_majority_and_tie():
    df = _df([("1", "abc", 1, "s"), ("2", "ABC", 0, "s"), ("3", "abc", 1, "s"),   # 2 vs 1 -> toxic
              ("4", "xyz", 1, "s"), ("5", "xyz", 0, "s")])                         # tie -> dropped
    out, stats = deduplicate(df)
    assert out["id"].tolist() == ["1"]
    assert out.iloc[0]["label"] == 1
    assert stats == {"rows_in": 5, "conflicting_texts": 2, "ties_dropped": 1, "rows_out": 1}
