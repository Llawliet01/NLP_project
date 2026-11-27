"""The ONE text normalizer used in training, evaluation and the API.

Steps (in this order):
 1. Unicode NFKC
 2. Devanagari runs -> Roman (ITRANS, then simplified to look like typed Hinglish)
 3. lowercase
 4. URLs -> <url>, @mentions -> <user>, '#' removed (word kept), numbers -> <num>
 5. 3+ repeated characters -> 2  ("bhaiiii" -> "bhaii")
 6. emoji -> text tags  ("😂" -> ":face_with_tears_of_joy:")
 7. spelling-variant map from data/spelling_map.json (word level)
Profanity is never removed or masked.
"""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import emoji
from indic_transliteration import sanscript

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPELLING_MAP = ROOT / "data" / "spelling_map.json"

DEVANAGARI_RUN = re.compile(r"[ऀ-ॿ]+")
URL = re.compile(r"(https?://\S+|www\.\S+)")
MENTION = re.compile(r"@[\w.]+")
HASHTAG = re.compile(r"#(\w+)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
REPEAT = re.compile(r"(.)\1{2,}")
WORD = re.compile(r"[a-z]+")
SPACES = re.compile(r"\s+")


def _itrans_word_to_hinglish(word: str) -> str:
    """Make one ITRANS word look more like how people type Hindi in Roman script."""
    for src, dst in [(".N", "n"), (".n", "n"), ("M", "n"), ("~N", "n"), ("~n", "n"),
                     (".h", ""), ("R^i", "ri"), ("RRi", "ri"), (".D", "d"), (".a", "")]:
        word = word.replace(src, dst)
    # Final schwa deletion: Hindi drops the inherent 'a' at the end of a word.
    # In ITRANS the inherent vowel is lowercase 'a' and long aa is 'A', so we can tell them apart.
    if len(word) > 2 and word.endswith("a") and word[-2] not in "aeiouAEIOU":
        word = word[:-1]
    word = word.lower()
    return re.sub(r"[^a-z0-9]", "", word)


def transliterate(text: str) -> str:
    """Convert every Devanagari run in `text` to Roman; Roman text is left untouched."""
    text = re.sub("[।॥]", " . ", text)  # danda = full stop
    def convert(match):
        itrans = sanscript.transliterate(match.group(0), sanscript.DEVANAGARI, sanscript.ITRANS)
        return _itrans_word_to_hinglish(itrans)
    return DEVANAGARI_RUN.sub(convert, text)


@lru_cache(maxsize=4)
def load_spelling_map(path: str = str(DEFAULT_SPELLING_MAP)) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def normalize(text: str, use_spelling_map: bool = True, spelling_map: dict | None = None) -> str:
    """spelling_map=None means: use data/spelling_map.json. use_spelling_map=False skips step 7."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = transliterate(text)
    text = text.lower()
    text = URL.sub(" <url> ", text)
    text = MENTION.sub(" <user> ", text)
    text = HASHTAG.sub(r"\1", text)
    text = NUMBER.sub(" <num> ", text)
    text = REPEAT.sub(r"\1\1", text)
    text = emoji.demojize(text, delimiters=(" :", ": "))
    if use_spelling_map:
        mapping = load_spelling_map() if spelling_map is None else spelling_map
        if mapping:
            text = WORD.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
    return SPACES.sub(" ", text).strip()


class Normalizer:
    """normalize() with the spelling map frozen in. Used as the preprocessor inside saved sklearn
    pipelines, so a saved model behaves the same even if data/spelling_map.json is edited later."""

    def __init__(self, spelling_map: dict | None = None):
        self.spelling_map = dict(load_spelling_map() if spelling_map is None else spelling_map)

    def __call__(self, text: str) -> str:
        return normalize(text, spelling_map=self.spelling_map)
