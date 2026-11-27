# Real-time Hinglish Toxicity Moderator

Classifies each chat message in Hindi-English code-mixed text (Roman or Devanagari) as **toxic (1)** or **clean (0)**
in real time, explains the decision, and keeps latency low with a **cascade**:

```
message ─► normalize() ─► char n-gram SVM (calibrated) ──► p ≤ t_low  → clean   (fast path)
                                                      ├─► p ≥ t_high → toxic   (fast path)
                                                      └─► otherwise  → MuRIL ONNX int8 (slow path)
```

It combines **traditional NLP** (normalisation, transliteration, spelling-variant mining, char n-gram TF-IDF, linear
SVM, Platt calibration, code-mixing index) with **transformer NLP** (fine-tuned MuRIL / HingRoBERTa, temperature
scaling, ONNX export, int8 quantisation, LIME). It is served with FastAPI + WebSocket, has a chat demo page, and is
packaged with Docker (no torch in the serving image).

Detailed explanations of every design choice, alternatives, and viva questions are in [LEARNING.md](LEARNING.md).

---

## Results

All numbers below were produced by the code in this repo (`python -m src.evaluate` writes them to `report/`).
Macro-F1 is the headline metric; plain accuracy is never used as the headline because the classes are imbalanced.

**Test set** (8,792 messages; plus 8,599 messages from 4 Indo-HateSpeech posts never seen in training):

| Model | Macro-F1 | PR-AUC (toxic) | Unseen posts | p50 / p95 latency |
|---|---|---|---|---|
| Profanity lexicon | 0.548 | 0.476 | 0.639 | – |
| Word TF-IDF + ComplementNB | 0.788 | 0.839 | 0.626 | 4.3 / 5.5 ms |
| Char TF-IDF + calibrated LinearSVC | 0.851 | 0.898 | 0.801 | 12.0 / 13.7 ms |
| MuRIL, 3 seeds | 0.863 ± 0.004 | – | – | – |
| HingRoBERTa | **0.874** | **0.927** | 0.779 | – |
| MuRIL ONNX int8 (served slow path) | 0.862 | 0.905 | 0.792 | 30.0 / 85.4 ms |
| **Cascade (SVM → MuRIL int8)** | 0.854 | 0.899 | **0.807** | **11.8 / 21.7 ms** |

- Cascade thresholds chosen on val: **t_low 0.45, t_high 0.55**; **95.5% of test messages** take the fast path.
- MuRIL: PyTorch fp32 101 ms → ONNX fp32 52 ms (identical F1) → ONNX int8 30 ms (−0.4 F1 points, 324 MB vs 950 MB).
  Plain dynamic int8 collapsed (val F1 0.41); per-channel + reduce_range with the FFN output layers kept fp32 fixed it.
- Per source, every model is far weaker on TRAC (best 0.726) than on Indo-HateSpeech (best 0.868).
- A classifier predicts the *source* from text with macro-F1 0.877 — the datasets differ strongly in style.
- Latencies: one message at a time, 2 threads, laptop CPU (Intel i5-1135G7). Load test: 33.6 req/s with 8 clients.

Full tables: `report/1_model_comparison.md` … `report/7_source_prediction.md`, `report/5_onnx_comparison.md`,
`report/cascade_results.md`; figures in `report/figures/`.

---

## Setup

Python **3.11**.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r requirements.txt
```

### Datasets (not included in the repo)

The datasets are **not** committed (`data/raw/` is in `.gitignore`). Download them yourself and place them like this:

| Dataset | Where to get it | Put it at |
|---|---|---|
| TRAC-1 (Hindi, Facebook) | TRAC-1 shared task data (Kumar et al., 2018), files `agr_hi_train.csv`, `agr_hi_dev.csv` | `data/raw/trac/` |
| Indo-HateSpeech | Mendeley Data, "Indo-HateSpeech" dataset (CC BY 4.0), file `Indo-HateSpeech_Dataset.xlsx` | `data/raw/indo_hatespeech/` |
| HASOC 2021 ICHCL (optional) | HASOC 2021 organisers (password-protected zip). Extract so that threads are at `data/raw/hasoc/data/train/<topic>/<tweet_id>/{data.json,labels.json}`, then set `data.use_hasoc: true` in `config.yaml` | `data/raw/hasoc/` |

The data contains real usernames. The pipeline replaces every `@mention` with `<user>` before anything is saved,
and no report, notebook or demo shows usernames.

## How to run everything

All paths and hyperparameters are in `config.yaml`; the seed is fixed (42).

```bash
python -m src.data_prep                 # 1. load, clean, transliterate, dedup, split  -> data/splits/
python -m src.cmi --export              # 2. export HingBERT-LID to ONNX (once)
python -m src.cmi --splits              #    CMI for val/test/unseen -> data/processed/cmi.csv
python -m src.spelling_candidates       # 3. propose spelling variants -> data/spelling_candidates.csv
#    hand-check: put 1 in the `accept` column, then:
python -m src.spelling_candidates --build-map
python -m src.baselines                 # 4. lexicon, NB, calibrated char SVM + ablations
#  5. run notebooks/train_muril_colab.ipynb on Colab (T4), copy models/muril-best/ and the prediction CSVs back
python -m src.export_onnx               # 6. ONNX fp32 + int8, PyTorch vs ONNX comparison
python -m src.cascade                   # 7. threshold sweep on val, cascade predictions and latency
python -m src.evaluate                  # 8. all report tables + figures -> report/
python -m nbconvert --to notebook --execute --inplace notebooks/eda.ipynb   # EDA
pytest                                  # tests
```

### API and demo

```bash
uvicorn app.main:app --port 8000        # then open http://localhost:8000
python -m app.load_test --n 500 --concurrency 8
```

| Endpoint | What it does |
|---|---|
| `POST /classify` `{"text": ...}` | `{label, p_toxic, path, cmi, highlights, latency_ms}` (+ `cmi_ms`) |
| `POST /classify/batch` `{"texts": [...]}` | batched cascade: SVM on all, MuRIL only on the uncertain ones |
| `POST /explain` `{"text": ...}` | LIME word weights on the slow model (takes seconds) |
| `WS /ws/chat` | send `{"user", "text"}`; every client receives the classified message |
| `GET /stats` | count, fast-path share, p50/p95 latency |
| `GET /health` | status and which models are loaded |

If `models/muril-onnx-int8/` is missing, the API runs SVM-only and `/health` says so.

### Docker

Build after the pipeline has produced `models/` (the image copies `svm_char.joblib`, `cascade.json`,
`muril-onnx-int8/` and `hing-lid-onnx/`; it installs `requirements-serve.txt`, which has **no torch**):

```bash
docker compose up --build              # http://localhost:8000, HEALTHCHECK on /health
```

## Repository layout

```
config.yaml            all paths + hyperparameters
src/normalize.py       the ONE normalize() (training, evaluation, Colab, API)
src/data_prep.py       loaders (TRAC, Indo-HateSpeech, HASOC stub), labels, cleaning, dedup, splits
src/spelling_candidates.py   spelling-variant proposals for manual review
src/cmi.py             HingBERT-LID (ONNX) language tags + Code-Mixing Index
src/baselines.py       lexicon, word NB, calibrated char SVM, ablations
src/export_onnx.py     ONNX export, int8 quantisation, PyTorch vs ONNX comparison, OnnxClassifier
src/cascade.py         cascade rule, threshold sweep, cascade latency
src/evaluate.py        all report tables and figures
app/main.py            FastAPI service;  app/static/index.html  demo;  app/load_test.py
notebooks/eda.ipynb    exploratory analysis;  notebooks/train_muril_colab.ipynb  fine-tuning on Colab
tests/                 pytest
report/                generated tables (CSV + Markdown) and figures
```

## Limitations

- The two sources differ in platform, year, topic and label definition (TRAC labels *aggression*); models partly
  learn source style (see the source-prediction check). Results are therefore always reported per source.
- Mapping TRAC's covert aggression (CAG) to toxic is a judgement call; the CAG→0 ablation shows its effect.
- Devanagari→Roman transliteration is rule-based (e.g. `बात` → `bat`), and the language-ID model was trained on Roman
  Hinglish, so CMI on transliterated text is approximate.
- The spelling-variant map is empty until candidates are reviewed by hand; the profanity lexicon is a small starter list.
- HingRoBERTa scored best but MuRIL is deployed (as specified); only the best MuRIL seed is exported.
- Every `/classify` also runs the CMI model, which dominates end-to-end latency under load.
- Latency numbers come from a single laptop CPU. The Docker image was written but not built/tested on this machine.
- HASOC 2021 is not used (password-protected archive); its loader is untested.
