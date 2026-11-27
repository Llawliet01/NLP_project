# LEARNING.md — what was built, why, and how to defend it

Every number in this file was produced by running the code in this repo. Where a number comes from a
specific script, the script is named so you can re-run it.

---

## Phase 1 — Data: loading, labels, cleaning, transliteration, dedup, splits, EDA

### What was built
- `src/data_prep.py` loads TRAC-1 Hindi and Indo-HateSpeech, maps labels to binary, cleans, transliterates,
  deduplicates and splits. A HASOC 2021 loader (`load_hasoc`) exists but is switched off (`data.use_hasoc: false`)
  because the zip is password-protected; it was never run.
- `notebooks/eda.ipynb` — class balance per source, splits, script share, lengths, MuRIL token lengths, top tokens,
  the source-prediction check, CMI per source.

### What the raw data looked like (inspected before writing loaders)
| | TRAC-1 Hindi | Indo-HateSpeech |
|---|---|---|
| Rows | 15,001 (train 12,000 + dev 3,001), no header | 77,926, one sheet |
| Labels | OAG 6,073 / CAG 6,115 / NAG 2,813 | `'HS0'` 64,194 / `'HS1'` 11,034 / `'HSN'` 2,698 (with literal quotes) |
| Devanagari | 26% of rows contain Devanagari | 11% |
| Problems | 1 empty text | 1,360 empty comments, ~13k rows with no letters (emoji / mention only), 9% contain @mentions |

### Pipeline, step by step
1. **Label mapping** (configurable in `config.yaml`): TRAC OAG→1, CAG→1, NAG→0; Indo-HateSpeech HS0→0, HS1→1, HSN→1.
   The quotes in `'HS0'` are stripped by `clean_label()`; an unknown label raises an error instead of silently
   becoming 0. `orig_label` is kept so HSN and CAG can be analysed separately.
2. **Cleaning**: drop empty texts, replace `@mentions` with `<user>` (privacy), drop rows with no Latin/Devanagari
   letters left.
3. **Transliteration**: Devanagari words → Roman (`transliterate()` in `src/normalize.py`, ITRANS + simplification).
   `text_original` keeps the original script.
4. **Dedup across sources** on the normalized text (without the spelling map, so editing the map never changes the
   splits). Duplicates with different labels → majority vote; exact ties dropped.
   Result: 76,075 rows in → **67,212** out; 109 texts had conflicting labels, 56 ties dropped.
5. **Unseen-posts holdout**: 4 whole Indo-HateSpeech posts (chosen at random with seed 42 among posts with ≥ 300 rows)
   are removed **before** the main split → posts 2, 3, 21, 23 = 8,599 messages, 19.4% toxic.
6. **Main split** 70/15/15, stratified on source + label: train 41,029 / val 8,792 / test 8,792.

| After dedup | Messages | Toxic share |
|---|---|---|
| TRAC | 14,414 | 81.9% |
| Indo-HateSpeech | 52,798 | 23.5% |

**Difference from the original spec:** the spec expected ~49k Indo-HateSpeech rows and ~183 conflicts. Applying the
written rules gives ~53k rows and far fewer conflicts; the toxic share (~24%) matches. The rules were followed
exactly; the expected numbers probably came from a different way of counting.

### Why these choices
- **Binary labels**: a moderator needs one decision (remove / keep). Keeping `orig_label` lets you still study CAG/HSN.
- **CAG→1 is configurable**: covert aggression is the most debatable label; the ablation in Phase 3 measures its effect.
- **Mask mentions early**: usernames never reach the splits, models, reports or demo.
- **Dedup across sources**: otherwise the same text could be in train and test → inflated scores (leakage).
- **Hold out whole posts**: comments under one post share topic and vocabulary. A random split puts siblings in
  train and test, which is easier than real life. Unseen posts measure generalisation to new conversations.
- **Stratify on source + label**: every split keeps the same mix, so per-source scores are comparable.

### Alternatives
- Keep 3 classes (OAG/CAG/NAG) or a separate HSN class; weighted label merging instead of majority vote;
  near-duplicate detection (MinHash) instead of exact dedup; grouping by post for the whole split (GroupKFold).

### Viva questions
1. **Why dedup on normalized text and not raw text?** "Bhaiii!!" and "bhaii" are the same message; leaving both
   lets one sit in train and the other in test, which leaks the answer.
2. **Why hold out whole posts?** Comments under one post are correlated; random splits overestimate performance on new
   posts. Our MuRIL drops from 0.87 (test) to 0.78 (unseen posts) — exactly this effect.
3. **Why is TRAC 82% toxic?** Because CAG (covert aggression) is mapped to toxic; with CAG→0 it falls a lot.
   That is why everything is reported per source.
4. **What happens to Devanagari text?** It is transliterated to Roman so one model sees one script; the original is
   kept in `text_original`.
5. **How do you guarantee test was never used for tuning?** Splits are fixed by seed and written to files once;
   every tuning script (baselines, cascade sweep, temperature, seed choice) reads only `val`.

---

## Phase 2 — normalize(), spelling candidates, language ID + CMI, tests

### What was built
- `src/normalize.py` — the **one** `normalize()` used in training, evaluation, the Colab notebook and the API.
  Steps: NFKC → Devanagari→Roman → lowercase → URLs `<url>`, mentions `<user>`, `#` removed, numbers `<num>` →
  3+ repeated characters → 2 → emoji → `:text_tags:` → spelling map. Profanity is never removed.
  `Normalizer` freezes the spelling map inside each saved model so editing the JSON later cannot silently change it.
- `src/spelling_candidates.py` — proposes variant groups for **you** to hand-check; nothing is auto-accepted.
  On train: **3,552** candidate pairs in 1,035 groups → `data/spelling_candidates.csv`.
- `src/cmi.py` — word-level language ID with `l3cube-pune/hing-bert-lid` (labels EN / HI), exported to ONNX so the
  server needs no torch; CMI per message and buckets.
- Tests: `tests/test_normalize.py`, `tests/test_cmi.py`, `tests/test_data_prep.py`, `tests/test_cascade.py`.

### How the pieces work
- **Transliteration**: ITRANS gives `kyA`, `bAta`, `hai.n`. We map nasal marks to `n`, delete the final inherent
  `a` (Hindi schwa deletion: `jaya` → `jay`), lowercase, drop symbols. `क्या बात है` → `kya bat hai`.
  *Known limitation*: long `aa` becomes `a`, so `बात` → `bat` (not the usual `baat`), and the LID model then tags
  `bat` as English.
- **Spelling candidates**: consonant skeleton (drop vowels, collapse doubles: `bhai`, `bhaii`, `bahi` → `bh`), then
  edit distance ≤ 2 to the most frequent token of the group. The very first group shows why a human must check:
  it proposes `bhai` (brother) → `bhi` (also). Accept rows by putting `1` in `accept`, then
  `python -m src.spelling_candidates --build-map`.
- **CMI** (Das & Gambäck): `CMI = 100 × (1 − max_lang / (n − u))`, 0 when every token is language-independent
  (`<user>`, `<url>`, `<num>`, emoji tags, punctuation). Examples from the real model:
  `yeh movie bahut accha hai` → 20.0; `this movie is really good` → 0; `bhai this movie is bahut bekaar yaar` → 42.9.
  Buckets: low 0–10, medium 10–30, high > 30. Words cut off by the 128-token limit are ignored.

### Why these choices
- **One normalize()**: if training and serving normalise differently, the model sees different text in production
  (training/serving skew) and silently gets worse.
- **Keep profanity**: it is the strongest toxicity signal; masking it would blind the models.
- **Placeholders** for URLs/users/numbers: they carry no meaning individually and inflate the vocabulary.
- **Collapse repeats to 2, not 1**: keeps a hint of emphasis (`bhaii`) while merging `bhaiiii`, `bhaiiiiii`.
- **Emoji → text**: 😂 or 🖕 carry tone; as text tags the n-gram models can use them.
- **Human-checked spelling map**: automatic merges are noisy (see `bhai`/`bhi`); Phase 3 measures the damage.

### Alternatives
- Indic-trans neural transliteration (learned, closer to how people type); character-level LID or a dictionary LID;
  other code-mixing measures (M-index, I-index); learning spelling variants with word embeddings (fastText neighbours).

### Viva questions
1. **Why is normalize() in one file and imported everywhere?** To avoid training/serving skew; the Colab notebook even
   uploads the same file.
2. **What is CMI and what does 0 mean?** How mixed a message is; 0 = one language only (or no language words at all).
3. **Why ONNX for the LID model?** So the Docker image needs only onnxruntime, not torch (a much smaller dependency).
4. **Why not auto-accept the spelling groups?** Edit distance merges different words (`bhai`→`bhi`); measured in the
   ablation, the unreviewed map lowers val macro-F1 from 0.856 to 0.840.
5. **Is normalize() idempotent and why does it matter?** Yes (tested): the explainers normalise already-normalised
   text again, so it must not change.

---

## Phase 3 — Traditional baselines, calibration, first evaluation, ablations

### What was built (`src/baselines.py`)
1. **Profanity lexicon** (`data/lexicon.txt`, 48 starter words): toxic if any word matches.
2. **Word 1–2-gram TF-IDF + ComplementNB**, alpha tuned on val.
3. **Char_wb 2–5-gram TF-IDF + LinearSVC(class_weight='balanced')** wrapped in
   `CalibratedClassifierCV(method='sigmoid', cv=5)`, C tuned on val; saved as one joblib Pipeline
   (`models/svm_char.joblib`) with the normalizer inside.

### Validation results (tuning)
| Model | Grid | Chosen | Val macro-F1 |
|---|---|---|---|
| Lexicon | – | – | 0.5427 |
| ComplementNB | alpha 0.1, 0.3, 1, 3, 10 | alpha = 3 | 0.8000 |
| Char SVM | C 0.1, 0.3, 1, 3, 10 | C = 1 | **0.8559** |

The first grid stopped at C = 1 and alpha = 1 (edge of the grid), so both grids were widened; the best values are now
inside the grid, which is the sign that tuning is finished.

Char SVM on val per source: Indo-HateSpeech 0.864, TRAC 0.664 — TRAC is much harder.

### Ablations (val, SVM with C = 1 fixed)
| Setting | Val macro-F1 | Indo-HS | TRAC |
|---|---|---|---|
| Main (char_wb 2–5, CAG→1, reviewed spelling map = 0 entries) | 0.8559 | 0.8641 | 0.6640 |
| CAG→0 | 0.8183 | 0.8752 | 0.6732 |
| No spelling normalisation | 0.8559 | 0.8641 | 0.6640 |
| All 3,552 proposed spelling pairs, unreviewed | 0.8400 | 0.8395 | 0.6625 |
| Word 1–2-gram SVM | 0.8473 | 0.8455 | 0.6666 |

How to read it:
- **CAG→0** changes the labels themselves, so the overall number is not directly comparable; per source, both sources
  get slightly easier when covert aggression is called clean.
- **No spelling map = main** because the reviewed map is still empty — re-run after you accept pairs.
- **Unreviewed map hurts** (−1.6 points): wrong merges destroy information. This justifies manual review.
- **Char beats word n-grams** (+0.9 points): characters survive spelling variation (`bhenchod`/`bhnchod`).

### Why these choices
- **Lexicon** = the "what would a simple filter do" floor (0.54). It shows why learning is needed.
- **ComplementNB** = classic, very fast text baseline that handles class imbalance better than MultinomialNB.
- **char_wb n-grams**: Hinglish has no standard spelling; sub-word pieces match across variants.
- **class_weight='balanced'**: toxic is the minority in Indo-HateSpeech; without weights the SVM leans to "clean".
- **Calibration (Platt/sigmoid)**: an SVM outputs a distance, not a probability. The cascade compares p(toxic) with
  thresholds, so probabilities must mean something (0.9 ≈ toxic 90% of the time). The reliability plot checks this.
- **Macro-F1, not accuracy**: with 76% clean messages in Indo-HS, "always clean" gets 76% accuracy but is useless.

### Alternatives
- Logistic regression (calibrated by nature); isotonic calibration (needs more data); word + char feature union;
  threshold tuning on val instead of 0.5.

### Viva questions
1. **Why char_wb and not char?** `char_wb` only builds n-grams inside word boundaries (padded with spaces), so
   n-grams do not mix the end of one word with the start of the next; fewer, cleaner features.
2. **What does CalibratedClassifierCV do?** Trains the SVM on 4/5 of train, fits a sigmoid mapping scores →
   probabilities on the remaining 1/5, 5 times, and averages.
3. **Why tune only on val?** Choosing anything with test makes the test score optimistic; test must stay unseen.
4. **Why is TRAC so much harder?** Its labels are about aggression (incl. covert), often without slurs; much of it is
   political argument, and it is mostly toxic so the clean class is small.
5. **What does the unreviewed-spelling ablation show?** Automatic normalisation can hurt; a human in the loop matters.

---

## Phase 4 — Fine-tuning MuRIL and HingRoBERTa on Colab

### What was built
`notebooks/train_muril_colab.ipynb` (run on a free T4 by you). It loads the prepared splits and the project's own
`normalize.py`; no data prep is repeated. Settings: max_len 128 (EDA: 95th percentile of MuRIL token length is 66,
128 covers 98.8% of training messages), lr 2e-5, batch 32, up to 4 epochs, early stopping on val macro-F1
(patience 1), fp16, class-weighted cross-entropy, temperature scaling on val logits. MuRIL with seeds 42/43/44,
HingRoBERTa with seed 42.

### Results (from the prediction files downloaded from Colab)
| Run | Temperature | Val macro-F1 | Test macro-F1 | Unseen posts |
|---|---|---|---|---|
| MuRIL seed 42 | 1.529 | **0.8703** | 0.8685 | 0.7843 |
| MuRIL seed 43 | 1.249 | 0.8624 | 0.8603 | 0.7660 |
| MuRIL seed 44 | – | 0.8617 | 0.8593 | 0.7696 |
| HingRoBERTa | – | 0.8794 | 0.8744 | 0.7786 |

Seed 42 was chosen as `muril-best` **by val**. Loading it on the laptop reproduced Colab's predictions
(200/200 identical labels, max probability difference 0.0009 — fp16 on Colab vs fp32 locally).

### Why these choices
- **MuRIL**: BERT pre-trained by Google on 17 Indian languages *including transliterated (Roman) text* — exactly our
  input. **HingRoBERTa**: RoBERTa further pre-trained on Hinglish tweets by L3Cube — a strong code-mixed baseline.
- **Weighted cross-entropy**: same reason as class_weight in the SVM.
- **Early stopping on val macro-F1**: stops when the model starts to overfit (seed 43 stopped after epoch 3).
- **3 seeds**: fine-tuning is noisy; mean ± std tells you whether a difference between models is real.
  Here the MuRIL seeds span 0.8617–0.8703 on val, so differences under ~1 point are within noise.
- **Temperature scaling**: one number T divides the logits so probabilities are calibrated (T > 1 = the model was
  over-confident). It does not change which class wins, only how confident it says it is — needed for LIME and
  for honest p(toxic) in the API.

### Alternatives
- Larger models (XLM-R large), LoRA/adapters, longer training, focal loss, ensembling the 3 seeds.

### Viva questions
1. **Why fine-tune instead of using embeddings + SVM?** Fine-tuning adapts every layer to the task; frozen embeddings
   usually lose several F1 points.
2. **Why does HingRoBERTa beat MuRIL here?** It was pre-trained specifically on Roman Hinglish social-media text,
   which matches our data more closely than MuRIL's broader corpus. (The spec deploys MuRIL; choosing HingRoBERTa
   would be equally valid because it was compared on val.)
3. **What is temperature scaling?** Dividing logits by a learned T > 0 fitted on val to minimise NLL; calibration
   without changing predictions.
4. **Why is unseen-posts F1 so much lower (~0.77–0.78)?** New posts bring new topics and names the model never saw;
   this is the more realistic number.
5. **Why max_len 128 when the 95th percentile is 66?** 128 still covers 98.8% of messages and dynamic padding means
   short messages are not padded to 128, so the extra cost is only paid by long messages.

---

## Phase 5 — Cascade threshold sweep, ONNX export, int8 quantisation, latency

### What was built
- `src/export_onnx.py` — exports MuRIL to ONNX with optimum (`main_export`), quantises it to int8 with
  onnxruntime (`quantize_dynamic`), compares PyTorch fp32 / ONNX fp32 / ONNX int8 on **val** (macro-F1, CPU
  latency per message, file size). `OnnxClassifier` (onnxruntime + tokenizer, no torch) is what the API uses.
- `src/cascade.py` — `route()` (the rule), a vectorised `cascade_predict()`, the threshold sweep on val, the plot
  `report/figures/cascade_sweep.png`, chosen thresholds in `models/cascade.json`, and end-to-end cascade latency.

### ONNX and int8 (val, CPU, batch size 1, 2 threads)
| Model | Val macro-F1 | p50 ms | p95 ms | Size |
|---|---|---|---|---|
| MuRIL PyTorch fp32 | 0.8703 | 100.9 | 174.4 | 950 MB |
| MuRIL ONNX fp32 | 0.8703 | 52.1 | 148.8 | 950 MB |
| MuRIL ONNX int8 | 0.8660 | 30.0 | 85.4 | 324 MB |

ONNX fp32 gives *identical* predictions to PyTorch and is ~2× faster; int8 loses 0.4 macro-F1 points, is ~3.4×
faster than PyTorch and ~3× smaller. (300 val messages, one at a time, 2 threads, idle laptop CPU i5-1135G7.)

**What went wrong first, and the fix (good viva material).** Plain `quantize_dynamic(..., QInt8)` produced a model
with val macro-F1 **0.4108** — it predicted almost everything as one class. Testing variants on 500 val messages
(fp32 0.8776 on that sample):

| int8 variant | macro-F1 (500 val msgs) | size |
|---|---|---|
| plain dynamic int8 | 0.407 | 238 MB |
| only MatMuls quantised | 0.412 | 694 MB |
| per-channel + reduce_range | 0.845 | 239 MB |
| per-channel + reduce_range, FFN output projections + head kept fp32 | **0.877** | 324 MB |

Why: `reduce_range` uses 7-bit weights so the int8 × uint8 products cannot overflow (saturate) in the CPU's integer
instructions; per-channel gives every output neuron its own scale. The remaining loss came from the 12 FFN
"output" layers: their input is the GELU activation, which has a few very large outliers. With one 8-bit scale per
tensor, the outliers force a huge step size and the many small values all round to 0. Keeping those 12 layers in
fp32 fixes it; the rest of the network stays int8.

### Cascade sweep (val)
- Sweep: t_low 0.05–0.45, t_high 0.55–0.95, step 0.05 (81 pairs). Rule: highest fast-path share whose macro-F1 is
  within 1 point of MuRIL int8 alone (0.866 → floor 0.856).
- Chosen: **t_low = 0.45, t_high = 0.55** → fast-path share **95.4%**, val macro-F1 **0.8642**.
- Honest reading: the char SVM alone already scores 0.8559 on val, just 1 point under MuRIL, so the rule picks the
  narrowest uncertainty band in the grid. Only ~5% of messages (the ones the SVM is really unsure about,
  0.45 < p < 0.55) reach MuRIL. The chosen pair sits at the inner edge of the grid; a finer grid could narrow it
  further.

| Split | Cascade macro-F1 | Fast-path share | MuRIL int8 alone | SVM alone |
|---|---|---|---|---|
| val | 0.8642 | 95.4% | 0.8660 | 0.8559 |
| test | 0.8539 | 95.5% | 0.8615 | 0.8508 |
| unseen posts | 0.8070 | 95.1% | 0.7917 | 0.8009 |

Latency per message (same machine): SVM alone p50 12.0 ms; MuRIL int8 alone p50 30.0 / p95 85.4 ms;
**cascade p50 11.8 / p95 21.7 ms** (96% fast path in the timed sample). So the cascade keeps the SVM's speed, cuts the
p95 by 4× compared with MuRIL int8, and on test loses 0.8 macro-F1 points against MuRIL int8.
Surprise worth discussing: on **unseen posts** the cascade (0.807) and even the SVM (0.801) beat MuRIL (0.792) —
the transformer fits the topics of the training posts more tightly.

### Why these choices
- **Cascade**: most chat messages are obviously fine or obviously abusive; paying 50+ ms of transformer time for
  them is waste. Calibration makes "p ≤ 0.45" mean the same thing on every message, so thresholds are meaningful.
- **Choose on val with a tolerance**: we trade at most 1 macro-F1 point for speed; the rule is fixed *before*
  looking at test.
- **ONNX**: one portable graph file; onnxruntime applies graph optimisations and runs without torch.
- **Dynamic int8**: no calibration data needed (activations are scaled on the fly), 3× smaller file, faster MatMuls.

### Alternatives
- Static quantisation with a calibration set; distillation into a small student model (DistilBERT-style);
  a confidence-based cascade on MuRIL's own entropy; choosing thresholds with a cost function (ms vs F1).

### Viva questions
1. **Why does the cascade need a calibrated SVM?** Thresholds on p(toxic) only mean something if p is a real
   probability; raw SVM margins are on an arbitrary scale.
2. **Why is ONNX fp32 faster than PyTorch with identical F1?** Same maths, but onnxruntime fuses operators
   (e.g. attention, LayerNorm + add) and has lower per-call overhead; nothing is approximated.
3. **Why did plain int8 collapse?** Integer saturation and activation outliers (GELU outputs feeding the FFN output
   layer); fixed by reduce_range + per-channel and keeping those 12 layers in fp32.
4. **What is the fast-path share?** The fraction of messages answered by the SVM without calling MuRIL (95.4% val).
5. **What would you change if MuRIL were much better than the SVM?** The 1-point rule would force a wider band
   (lower t_low, higher t_high), so more messages go to MuRIL; the sweep handles that automatically.

---

## Phase 6 — FastAPI service, explainability, demo, Docker, load test

### What was built
- `app/main.py` — FastAPI with a **lifespan** that loads the SVM, the MuRIL int8 ONNX model, the HingBERT-LID ONNX
  model and the cascade thresholds once at startup. ONNX calls run in a threadpool (`run_in_threadpool`) so the async
  event loop keeps serving other requests.
  Endpoints: `POST /classify`, `POST /classify/batch`, `POST /explain`, `WS /ws/chat`, `GET /stats`, `GET /health`.
  Without `models/muril-onnx-int8/` it runs SVM-only and `/health` says so.
- **Fast-path highlights from the SVM's own weights**: for every word, sum (tf-idf value × SVM weight) over the
  char n-grams inside that word; n-grams shared by several words are split equally. The word scores add up exactly
  to the SVM decision value minus the bias (tested in `tests/test_highlights.py`).
  Example from the running API: `teri maa ki <user> chutiya saala` → `chutiya` +2.43, `saala` +1.44.
- **Slow-path explanation with LIME** on the ONNX model, only via `/explain` (≈ 9 s for 300 perturbed samples on this
  laptop — far too slow for every message, which is why it is a separate endpoint).
- `app/static/index.html` — one page: WebSocket chat, toxic/clean badge, p(toxic), fast/slow tag with ms, highlighted
  words, CMI, "Explain" button, live stats panel.
- `Dockerfile` (python:3.11-slim, `requirements-serve.txt` without torch, HEALTHCHECK on `/health`, non-root user) and
  `docker-compose.yml`. `app/load_test.py` sends val messages with N concurrent clients.

### Load test (`python -m app.load_test --n 500 --concurrency 8`, server and client on the same laptop)
500 requests, 8 concurrent clients: **33.6 requests/s**; server-side classification p50 16.5 ms / p95 23.9 ms with
95.8% fast path; client-side round trip p50 190 ms / p95 497 ms. The gap is mostly the CMI language-ID model
(a second BERT, ~40–50 ms per message) that every `/classify` also runs, plus 8 clients queueing for 4 CPU cores.
If speed mattered more than the CMI field, CMI could be made optional or computed asynchronously.

### Docker
The Dockerfile and docker-compose.yml are written but the image was **not built or run** on this laptop (skipped
by decision to save time). Build with `docker compose up --build` after the pipeline has produced `models/`.

### Why these choices
- **Load once (lifespan)**: loading a 324 MB model per request would take seconds.
- **Threadpool for ONNX**: inference is CPU-bound and blocking; inside `async def` it would freeze all connections.
- **WebSocket**: a chat needs server push to every client; HTTP polling would add latency and load.
- **Two explanation methods**: SVM weights are exact and free (fast path); LIME is model-agnostic but needs hundreds
  of model calls (slow path, on demand only).
- **CMI in the response** is computed with a second ONNX model (HingBERT-LID), reported separately as `cmi_ms` so
  `latency_ms` stays the classification latency the cascade is designed to minimise.
- **Privacy**: `@mentions` are masked before broadcasting; highlights use normalised words where mentions are `<user>`.

### Alternatives
- SHAP or Integrated Gradients instead of LIME; gRPC instead of HTTP; batching requests across users (dynamic
  batching) for higher throughput; Redis pub/sub for multi-instance WebSocket broadcast.

### Viva questions
1. **Why `run_in_threadpool`?** So a 50 ms CPU-bound ONNX call does not block the asyncio event loop.
2. **How are fast-path highlights computed and why are they faithful?** They decompose the SVM's own linear score
   word by word, so they sum to the decision value — not an approximation like LIME.
3. **Why is LIME not run on every message?** It perturbs the text hundreds of times and calls the model each time
   (seconds per message).
4. **Why no torch in the Docker image?** Serving only needs onnxruntime + a tokenizer; torch is large and unused.
5. **What does the HEALTHCHECK do?** Docker calls `/health` every 30 s and marks the container unhealthy if it fails,
   so an orchestrator can restart it.

---

## Phase 7 — Final evaluation, README, this file

### What was built
`src/evaluate.py` writes every table as CSV + Markdown into `report/` (tables 1–7, calibration) plus
`report/figures/reliability_svm.png`; `src/cascade.py` writes `report/figures/cascade_sweep.png`.
Error-analysis templates (50 val errors per model, usernames masked, empty `category` / `notes` columns for you to
fill) are in `report/error_analysis/`.

### Final results (test set unless stated)
| Model | Macro-F1 | PR-AUC | Unseen posts | p50 latency |
|---|---|---|---|---|
| Profanity lexicon (48 words) | 0.5484 | 0.4757 | 0.6391 | – |
| Word TF-IDF + ComplementNB | 0.7884 | 0.8386 | 0.6260 | 4.3 ms |
| Char TF-IDF + calibrated LinearSVC | 0.8508 | 0.8979 | 0.8009 | 12.0 ms |
| MuRIL (3 seeds, mean ± std) | 0.8627 ± 0.0041 | – | – | – |
| HingRoBERTa | **0.8744** | **0.9267** | 0.7786 | not exported |
| MuRIL best seed, ONNX int8 (served) | 0.8615 | 0.9053 | 0.7917 | 30.0 ms |
| **Cascade SVM → MuRIL int8** | 0.8539 | 0.8990 | **0.8070** | **11.8 ms** |

Per source (test): every model is much worse on TRAC (best: HingRoBERTa 0.726) than on Indo-HateSpeech
(best: HingRoBERTa 0.868). Per CMI bucket (test: 2,451 low / 3,660 medium / 2,681 high): all learned models are
1–3 points better on low-CMI (mostly one language) messages than on medium/high-CMI ones.

**Source-prediction check (val):** a char n-gram classifier tells TRAC from Indo-HateSpeech with macro-F1 0.877
(accuracy 0.90 vs 0.75 for always guessing the larger source). Among *toxic* messages only it reaches macro-F1
0.921 — TRAC aggression and Instagram abuse look very different. Among clean messages it is weaker (macro-F1 0.769,
accuracy below the majority guess). Because TRAC is 82% toxic, a model can partly learn "Facebook-2018 style →
toxic". This is why every result is reported per source and why the unseen-posts set matters.

**Calibration of the SVM:** ECE 0.023 (val and test), Brier 0.097 / 0.100 — p(toxic) can be trusted, which the
cascade relies on.

### Limitations (also in the README)
- Two very different sources with different label definitions; models partly learn source style.
- TRAC labels aggression, not toxicity; mapping CAG→toxic is a judgement call (ablation shows its effect).
- Transliteration is rule-based (`बात` → `bat`), and the LID model is trained on Roman Hinglish only.
- The spelling map is empty until you review the candidates; the lexicon is a 48-word starter list.
- Only one MuRIL seed was exported; HingRoBERTa scored higher but the spec deploys MuRIL.
- Latencies are from one laptop CPU; numbers change with hardware and thread count.
- HASOC is not used (password-protected); the loader is untested.

### Viva questions
1. **Which model would you deploy and why?** The cascade: within 1 point of MuRIL on test, ~2.5× faster median and
   ~4× faster p95 than MuRIL int8, and best on unseen posts.
2. **Why report PR-AUC as well as macro-F1?** PR-AUC measures ranking quality across all thresholds and focuses on
   the toxic class; macro-F1 is the decision at one threshold. Both are robust to imbalance, unlike accuracy.
3. **What does the source-prediction check tell you?** The datasets are separable by style, so high scores could
   partly be dataset detection; per-source and unseen-post results guard against fooling ourselves.
4. **Why is TRAC so much harder for every model?** Aggression without slurs, political sarcasm, label subjectivity
   (CAG), and only ~18% clean messages.
5. **What would you do next?** Review the spelling map and lexicon, annotate the error templates, try HingRoBERTa as
   the slow model, distil a smaller transformer, and collect more non-TRAC clean data.
