## 7. Source-prediction check (val)

Char 2-4g TF-IDF + logistic regression predicting the dataset (trac vs indo_hatespeech) from text.

| subset | n_val | source_macro_f1 | accuracy | majority_baseline_acc |
|---|---|---|---|---|
| all messages | 8792 | 0.8765 | 0.9014 | 0.754 |
| clean only (label 0) | 5409 | 0.7686 | 0.9114 | 0.9275 |
| toxic only (label 1) | 3383 | 0.9208 | 0.9211 | 0.5235 |
