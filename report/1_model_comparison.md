## 1. Model comparison (test set)

Macro-F1 is the headline metric. PR-AUC uses p(toxic); for the lexicon the score is the hit count.

| model | macro_f1 | P_clean | R_clean | P_toxic | R_toxic | PR_AUC_toxic |
|---|---|---|---|---|---|---|
| Profanity lexicon | 0.5484 | 0.6588 | 0.9806 | 0.8585 | 0.1882 | 0.4757 |
| Word 1-2g TF-IDF + ComplementNB | 0.7884 | 0.8624 | 0.794 | 0.7078 | 0.7976 | 0.8386 |
| Char 2-5g TF-IDF + LinearSVC (calibrated) | 0.8508 | 0.8783 | 0.8957 | 0.8279 | 0.8017 | 0.8979 |
| MuRIL fine-tuned (mean +- std over 3 seeds) | 0.8627 +- 0.0041 (n=3) |  |  |  |  |  |
| HingRoBERTa fine-tuned | 0.8744 | 0.9213 | 0.8793 | 0.8202 | 0.88 | 0.9267 |
| MuRIL best seed, ONNX int8 (served) | 0.8615 | 0.9053 | 0.8765 | 0.8121 | 0.8534 | 0.9053 |
| Cascade: SVM -> MuRIL ONNX int8 | 0.8539 | 0.8816 | 0.8966 | 0.8302 | 0.8076 | 0.899 |
