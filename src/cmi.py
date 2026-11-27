"""Code-Mixing Index (CMI) per message, using token-level language ID from l3cube-pune/hing-bert-lid.

CMI = 100 * (1 - max_lang_count / (n - u)),  and CMI = 0 when n == u
  n = number of tokens, u = language-independent tokens (punctuation, <num>, <user>, <url>, emoji tags)
  max_lang_count = tokens of the most frequent language
Buckets: low 0-10, medium 10-30, high > 30.

The LID model is exported once to ONNX (needs torch, dev machine only):
    python -m src.cmi --export
and then always run with onnxruntime, so the Docker serving image needs no torch.
Compute and cache CMI for every split:
    python -m src.cmi --splits      -> data/processed/cmi.csv
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path
from src.normalize import normalize

LID_ONNX_DIR = ROOT / "models" / "hing-lid-onnx"
PLACEHOLDERS = {"<num>", "<user>", "<url>"}
EMOJI_TAG = re.compile(r"^:[\w\-&']+:$")
HAS_LETTER = re.compile(r"[a-z]")


def is_language_independent(token: str) -> bool:
    return token in PLACEHOLDERS or bool(EMOJI_TAG.match(token)) or not HAS_LETTER.search(token)


def cmi_from_tags(tags: list[str], independent: list[bool]) -> float:
    """tags[i] is the language of token i (ignored where independent[i] is True)."""
    n, u = len(tags), sum(independent)
    if n == u:
        return 0.0
    counts = {}
    for tag, ind in zip(tags, independent):
        if not ind:
            counts[tag] = counts.get(tag, 0) + 1
    return 100.0 * (1 - max(counts.values()) / (n - u))


def cmi_bucket(cmi: float) -> str:
    if cmi <= 10:
        return "low"
    return "medium" if cmi <= 30 else "high"


def export_lid(model_name: str, out_dir: Path = LID_ONNX_DIR) -> None:
    from optimum.onnxruntime import ORTModelForTokenClassification
    from transformers import AutoTokenizer
    ORTModelForTokenClassification.from_pretrained(model_name, export=True).save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(model_name).save_pretrained(out_dir)
    print("exported LID model to", out_dir)


class LanguageTagger:
    """Word-level language tags with the ONNX HingBERT-LID model (no torch needed)."""

    def __init__(self, model_dir: Path = LID_ONNX_DIR, max_len: int = 128):
        import json
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        onnx_file = next(Path(model_dir).glob("*.onnx"))
        self.session = ort.InferenceSession(str(onnx_file), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        id2label = json.loads((Path(model_dir) / "config.json").read_text())["id2label"]
        self.id2label = {int(k): v for k, v in id2label.items()}
        self.max_len = max_len

    def tag(self, word_lists: list[list[str]]) -> list[list[str | None]]:
        """Returns one tag per word (None for words cut off by truncation)."""
        enc = self.tokenizer(word_lists, is_split_into_words=True, truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="np")
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
        pred = self.session.run(None, feeds)[0].argmax(-1)
        out = []
        for b, words in enumerate(word_lists):
            tags = [None] * len(words)
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and tags[w] is None:  # label of the first sub-token
                    tags[w] = self.id2label[int(pred[b, pos])]
            out.append(tags)
        return out


def message_cmi(normalized_texts: list[str], tagger: LanguageTagger, batch_size: int = 64) -> list[float]:
    results = []
    for start in range(0, len(normalized_texts), batch_size):
        batch = [t.split() or ["<empty>"] for t in normalized_texts[start:start + batch_size]]
        lid_input = [[w for w in words if not is_language_independent(w)] or ["."] for words in batch]
        lid_tags = tagger.tag(lid_input)
        for words, inp, tags in zip(batch, lid_input, lid_tags):
            lang_tags = iter(tags)
            all_tags, independent = [], []
            for w in words:
                if is_language_independent(w):
                    all_tags.append("UNIV"), independent.append(True)
                else:
                    t = next(lang_tags)
                    all_tags.append(t), independent.append(t is None)  # truncated words are ignored
            results.append(cmi_from_tags(all_tags, independent))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--splits", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if args.export:
        export_lid(cfg["cmi"]["lid_model"])
    if args.splits:
        tagger = LanguageTagger()
        frames = []
        for name in cfg["cmi"]["splits"]:
            df = pd.read_csv(path(cfg, "splits_dir") / f"{name}.csv", keep_default_na=False)
            df["cmi"] = message_cmi([normalize(t) for t in df["text"]], tagger, cfg["cmi"]["batch_size"])
            df["cmi_bucket"] = df["cmi"].map(cmi_bucket)
            df["split"] = name
            frames.append(df[["id", "split", "cmi", "cmi_bucket"]])
            print(name, df["cmi_bucket"].value_counts().to_dict(), "mean CMI", round(df["cmi"].mean(), 2))
        out = ROOT / "data" / "processed" / "cmi.csv"
        pd.concat(frames).to_csv(out, index=False)
        print("wrote", out)


if __name__ == "__main__":
    main()
