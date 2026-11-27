## 3. Macro-F1 per CMI bucket (test)

CMI buckets: low 0-10, medium 10-30, high >30.

| model | low | medium | high |
|---|---|---|---|
| n messages | 2451.0 | 3660.0 | 2681.0 |
| Profanity lexicon | 0.5702 | 0.5069 | 0.5804 |
| Word 1-2g TF-IDF + ComplementNB | 0.8163 | 0.7693 | 0.7691 |
| Char 2-5g TF-IDF + LinearSVC (calibrated) | 0.8664 | 0.8419 | 0.8368 |
| HingRoBERTa fine-tuned | 0.8826 | 0.865 | 0.8682 |
| MuRIL best seed, ONNX int8 (served) | 0.8639 | 0.8535 | 0.858 |
| Cascade: SVM -> MuRIL ONNX int8 | 0.8682 | 0.8427 | 0.845 |
