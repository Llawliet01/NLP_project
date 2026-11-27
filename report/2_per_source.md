## 2. Macro-F1 per source (test) and on unseen posts

Unseen posts = Indo-HateSpeech posts ['2', '3', '21', '23'] held out entirely before splitting.

| model | indo_hatespeech | trac | all_test | unseen_posts |
|---|---|---|---|---|
| Profanity lexicon | 0.6412 | 0.2718 | 0.5484 | 0.6391 |
| Word 1-2g TF-IDF + ComplementNB | 0.7251 | 0.6686 | 0.7884 | 0.626 |
| Char 2-5g TF-IDF + LinearSVC (calibrated) | 0.8484 | 0.6869 | 0.8508 | 0.8009 |
| HingRoBERTa fine-tuned | 0.8675 | 0.7257 | 0.8744 | 0.7786 |
| MuRIL best seed, ONNX int8 (served) | 0.8613 | 0.6921 | 0.8615 | 0.7917 |
| Cascade: SVM -> MuRIL ONNX int8 | 0.8564 | 0.6777 | 0.8539 | 0.807 |
