## 5. PyTorch vs ONNX fp32 vs ONNX int8 (val, CPU, batch 1, 2 threads)

int8 = dynamic quantization, per-channel, reduce_range, FFN output projections + head kept fp32 (see quantize_int8). Plain quantize_dynamic collapsed to val macro-F1 0.4108 on this model.

| model | val_macro_f1 | p50_ms | p95_ms | n_messages | size_mb |
|---|---|---|---|---|---|
| MuRIL PyTorch fp32 | 0.8703 | 100.928 | 174.367 | 300 | 950.3 |
| MuRIL ONNX fp32 | 0.8703 | 52.126 | 148.785 | 300 | 950.4 |
| MuRIL ONNX int8 | 0.866 | 30.046 | 85.428 | 300 | 323.6 |
