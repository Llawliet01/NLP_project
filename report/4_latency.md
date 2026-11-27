## 4. Latency per message (CPU, batch size 1)

Measured on this machine; fast-path share is in the cascade row.

| model | p50_ms | p95_ms | n_messages | fast_share |
|---|---|---|---|---|
| Word 1-2g TF-IDF + ComplementNB | 4.323 | 5.488 | 300.0 |  |
| Char 2-5g TF-IDF + LinearSVC (calibrated) | 11.96 | 13.735 | 300.0 |  |
| MuRIL PyTorch fp32 | 100.928 | 174.367 | 300.0 |  |
| MuRIL ONNX fp32 | 52.126 | 148.785 | 300.0 |  |
| MuRIL ONNX int8 | 30.046 | 85.428 | 300.0 |  |
| Cascade (SVM -> MuRIL int8) | 11.819 | 21.687 | 300.0 | 0.9633 |
