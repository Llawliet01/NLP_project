"""Export the fine-tuned MuRIL to ONNX, quantize it to int8, and compare fp32 PyTorch / ONNX fp32 / ONNX int8.

Run (after putting the Colab model in models/muril-best/):  python -m src.export_onnx
- models/muril-onnx/       ONNX fp32 (exported with optimum)
- models/muril-onnx-int8/  ONNX with dynamic int8 quantization (onnxruntime.quantization)
- models/predictions/muril_{pt,onnx,int8}_{val,test,test_unseen_posts}.csv
- report/5_onnx_comparison.{csv,md}  val macro-F1, CPU latency, file size
`OnnxClassifier` is also what the API and the cascade use; it needs only onnxruntime + a tokenizer (no torch).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import ROOT, load_config, path
from src.normalize import Normalizer

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
                   "config.json", "temperature.json", "spelling_map.json"]


def load_temperature(model_dir: Path) -> float:
    f = Path(model_dir) / "temperature.json"
    return float(json.loads(f.read_text())["temperature"]) if f.exists() else 1.0


def model_spelling_map(model_dir: Path) -> dict | None:
    """The Colab notebook saves the spelling map it trained with; use exactly that one."""
    f = Path(model_dir) / "spelling_map.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def softmax_toxic(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


class OnnxClassifier:
    """p(toxic) from an ONNX sequence-classification model, with temperature scaling. No torch needed."""

    def __init__(self, model_dir: Path, max_len: int = 128, threads: int = 2):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.temperature = load_temperature(model_dir)
        self.normalize = Normalizer(model_spelling_map(model_dir))
        self.max_len = max_len

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        texts = [self.normalize(t) for t in texts]
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in texts])  # similar lengths together = less padding
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = self.tokenizer([texts[i] for i in idx], truncation=True, max_length=self.max_len,
                                 padding=True, return_tensors="np")
            feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
            logits = self.session.run(None, feeds)[0]
            out[idx] = softmax_toxic(logits, self.temperature)
        return out


class TorchClassifier:
    """Same interface, plain PyTorch fp32 - only for the comparison (dev machine)."""

    def __init__(self, model_dir: Path, max_len: int = 128, threads: int = 2):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.temperature = load_temperature(model_dir)
        self.normalize = Normalizer(model_spelling_map(model_dir))
        self.max_len = max_len

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        texts = [self.normalize(t) for t in texts]
        out = np.zeros(len(texts))
        order = np.argsort([len(t) for t in texts])
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                idx = order[start:start + batch_size]
                enc = self.tokenizer([texts[i] for i in idx], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt")
                logits = self.model(**enc).logits.numpy()
                out[idx] = softmax_toxic(logits, self.temperature)
        return out


def copy_side_files(src: Path, dst: Path) -> None:
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copy(src / name, dst / name)


def export_fp32(src: Path, dst: Path) -> None:
    # main_export writes model.onnx straight into dst (ORTModel.save_pretrained re-reads the ~950 MB file from a
    # temp folder, which failed on Windows with OSError 22)
    from optimum.exporters.onnx import main_export
    main_export(str(src), output=str(dst), task="text-classification")
    copy_side_files(src, dst)


def quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic int8 quantization: weights stored as int8, activations quantized on the fly at run time.

    Measured on 500 val messages (fp32 macro-F1 0.8776):
      plain quantize_dynamic                         -> 0.407  (model collapses)
      per_channel + reduce_range                     -> 0.845
      ... + FFN output projections kept in fp32       -> 0.877
    The FFN output layers receive GELU activations with large outliers; squeezing them into 8 bits destroys the
    small values. So those 12 MatMuls (and the tiny pooler/classifier head) stay fp32; the rest is int8.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    dst.mkdir(parents=True, exist_ok=True)
    graph = onnx.load(str(src / "model.onnx"), load_external_data=False).graph
    keep_fp32 = [n.name for n in graph.node if n.op_type in ("MatMul", "Gemm") and (
        ("output/dense" in n.name and "attention" not in n.name) or "pooler" in n.name or "classifier" in n.name)]
    quantize_dynamic(str(src / "model.onnx"), str(dst / "model.onnx"), weight_type=QuantType.QInt8,
                     per_channel=True, reduce_range=True, nodes_to_exclude=keep_fp32)
    copy_side_files(src, dst)


def size_mb(model_dir: Path) -> float:
    return round(sum(f.stat().st_size for f in Path(model_dir).glob("*.onnx*")) / 1e6, 1) \
        or round(sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors")) / 1e6, 1)


def upsert_latency(rows: list[dict]) -> None:
    """Keep report/latency_transformers.csv as one row per model name."""
    f = ROOT / "report" / "latency_transformers.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["model"])
    new = pd.DataFrame(rows)
    pd.concat([old[~old["model"].isin(new["model"])], new]).to_csv(f, index=False)


def main():
    import argparse
    from src.evaluate import time_per_message, write_table
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["muril_pt", "muril_onnx", "muril_int8"],
                    help="which models to (re)evaluate; other rows of the comparison table are kept")
    ap.add_argument("--requantize", action="store_true", help="rebuild the int8 model even if it exists")
    ap.add_argument("--latency-only", action="store_true",
                    help="re-time the models (e.g. on an idle CPU) and reuse the saved val predictions")
    args = ap.parse_args()
    cfg = load_config()
    src, fp32_dir, int8_dir = path(cfg, "muril_dir"), path(cfg, "onnx_dir"), path(cfg, "onnx_int8_dir")
    if not (src / "config.json").exists():
        raise SystemExit(f"{src} has no model yet - run notebooks/train_muril_colab.ipynb and copy the best model here.")
    max_len = cfg["muril"]["max_len"]
    if not (fp32_dir / "model.onnx").exists():
        export_fp32(src, fp32_dir)
    if args.requantize or not (int8_dir / "model.onnx").exists():
        quantize_int8(fp32_dir, int8_dir)

    splits = {s: pd.read_csv(path(cfg, "splits_dir") / f"{s}.csv", keep_default_na=False)
              for s in ["val", "test", "test_unseen_posts"]}
    latency_texts = splits["val"]["text"].sample(cfg["onnx"]["latency_samples"], random_state=cfg["seed"]).tolist()
    rows, lat_rows = [], []
    # The comparison only needs val. The int8 model is the one that is served (and used by the cascade),
    # so only it is also run on test and unseen posts - this saves ~40 min of CPU time on a laptop.
    for key, name, load, model_dir, split_names in [
        ("muril_pt", "MuRIL PyTorch fp32", TorchClassifier, src, ["val"]),
        ("muril_onnx", "MuRIL ONNX fp32", OnnxClassifier, fp32_dir, ["val"]),
        ("muril_int8", "MuRIL ONNX int8", OnnxClassifier, int8_dir, ["val", "test", "test_unseen_posts"]),
    ]:
        if key not in args.models:
            continue
        model = load(model_dir, max_len)  # one model in memory at a time
        if args.latency_only:
            saved = pd.read_csv(ROOT / "models" / "predictions" / f"{key}_val.csv")
            val_f1 = f1_score(saved["label"], saved["pred"], average="macro")
            split_names = []
        for split in split_names:
            df = splits[split]
            p = model.predict_proba(df["text"].tolist())
            pd.DataFrame({"id": df["id"], "label": df["label"], "p_toxic": p, "pred": (p >= 0.5).astype(int)}) \
                .to_csv(ROOT / "models" / "predictions" / f"{key}_{split}.csv", index=False)
            if split == "val":
                val_f1 = f1_score(df["label"], (p >= 0.5).astype(int), average="macro")
        lat = time_per_message(lambda t: model.predict_proba([t]), latency_texts)
        lat_rows.append({"model": name, **lat})
        rows.append({"model": name, "val_macro_f1": round(val_f1, 4), **lat, "size_mb": size_mb(model_dir)})
        print(rows[-1], flush=True)
        del model
    upsert_latency(lat_rows)
    table = ROOT / "report" / "5_onnx_comparison.csv"
    old = pd.read_csv(table) if table.exists() else pd.DataFrame(columns=["model"])
    new = pd.DataFrame(rows)
    merged = pd.concat([old[~old["model"].isin(new["model"])], new])
    order = ["MuRIL PyTorch fp32", "MuRIL ONNX fp32", "MuRIL ONNX int8"]
    merged = merged.set_index("model").reindex([m for m in order if m in set(merged["model"])]).reset_index()
    write_table(merged, "5_onnx_comparison", "5. PyTorch vs ONNX fp32 vs ONNX int8 (val, CPU, batch 1, 2 threads)",
                "int8 = dynamic quantization, per-channel, reduce_range, FFN output projections + head kept fp32 "
                "(see quantize_int8). Plain quantize_dynamic collapsed to val macro-F1 0.4108 on this model.")


if __name__ == "__main__":
    main()
