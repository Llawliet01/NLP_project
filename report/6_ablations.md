## 6. Ablations (val set, SVM with C fixed from the main run)

| ablation | val_macro_f1 | f1_indo_hatespeech | f1_trac | val_toxic_share |
|---|---|---|---|---|
| main: char_wb 2-5 SVM, CAG->1, reviewed spelling map (0 entries) | 0.8559 | 0.8641 | 0.664 | 0.3848 |
| CAG->0 (TRAC covert aggression counted as clean) | 0.8183 | 0.8752 | 0.6732 | 0.2847 |
| no spelling normalization | 0.8559 | 0.8641 | 0.664 | 0.3848 |
| ALL proposed spelling candidates, UNREVIEWED (3552 pairs) | 0.84 | 0.8395 | 0.6625 | 0.3848 |
| word 1-2-gram SVM instead of char_wb 2-5 | 0.8473 | 0.8455 | 0.6666 | 0.3848 |
