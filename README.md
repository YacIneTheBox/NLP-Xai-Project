# Detecting Fake News with NLP & Explainable AI

This project compares short political statements (**LIAR**) and full news articles (**WELFake**) from classical TF-IDF baselines up to GloVe BiLSTM and fine-tuned DistilBERT models, then audits model behavior with LIME and ELI5.

Every binary model uses the unified polarity **`0 = real`, `1 = fake`** and fixed random seed **`SEED = 42`**. On WELFake, Kaggle's description reverses the labels, whereas inspecting the articles shows Reuters wire stories carry label `0`. Binary LIAR maps `pants-fire`, `false`, and `barely-true` to `1`, and `half-true`, `mostly-true`, and `true` to `0`.

## Team Ownership

| Member | Tasks | Scope | Key files |
| --- | --- | --- | --- |
| **M1** | A1-A3 | EDA, leakage and artifact audit, preprocessing ablation, frozen splits, TF-IDF baselines | `a.ipynb`, `data/`, `models/*.joblib` |
| **M2** | A4-A5, XAI contract | Vocab/OOV and GloVe BiLSTM, long-doc strategies (`>512` tokens), fp16 DistilBERT, `predict_proba` interface | `src/data_loader.py`, `src/embeddings.py`, `src/bilstm_model.py`, `src/long_docs.py`, `src/transformer_model.py`, `src/models_neural.py`, `src/run_m2_experiments.py`, `results/m2_*` |
| **M3** | A6-A7, B1 | Unified metrics, GloVe mean-pooling MLP, robustness perturbations, multi-seed LIME stability | `src/evaluate.py`, `src/static_embeddings.py`, `src/robustness.py`, `src/explain_lime.py`, `results/p3_*`, `results/lime/` |
| **M4** | B3, XAI audit | ELI5 analyses (`show_weights`, cross-model, `show_prediction`, word and char `TextExplainer` with fidelity scores, `PermutationImportance` on `credit-history`, cross-dataset comparison) and final XAI notebook | Final ELI5 audit & repo integration |

## Repository Structure

```text
.
├── a.ipynb                     # M1: EDA, preprocessing ablation, TF-IDF baselines (A1-A3)
├── data/                       # Frozen official splits tracked via M1/M3 branches
├── Datasets/                   # Raw datasets (local only, gitignored)
├── embeddings/                 # Pretrained glove.6B.100d.txt (local only, gitignored)
├── models/
│   ├── *.joblib                # Classical M1/M3 pipelines (tracked on M1/M3 branches)
│   └── <model_name>/           # Heavy M2 PyTorch/HF checkpoints (gitignored)
├── results/
│   ├── m2_evaluation.csv       # M2 test metrics on official splits (12 binary metrics)
│   ├── m2_robustness.csv       # M2 robustness under 4 perturbations
│   ├── m2_test_predictions.csv # M2 per-sample predicted probabilities on test splits
│   ├── m2_benchmarks.json      # Training time, VRAM, inference ms/doc, ablation, XAI check
│   ├── p3_*.csv                # M3 evaluation, robustness, and GloVe-MLP results
│   └── lime/                   # M3 LIME HTML reports, summary.csv, words.csv, notes
├── src/                        # Shared data, neural models, evaluation, robustness, LIME
└── requirements.txt
```

## Datasets, Official Splits & Known Pitfalls

| Dataset | Type | Official splits (train / val / test) | Key findings |
| --- | --- | --- | --- |
| **LIAR** | Political statements (~18 words) | `10,269 / 1,284 / 1,283` | Parse TSV files with `csv.QUOTE_NONE` to handle unclosed quotes. The 5 `credit-history` columns count the current statement in 99-100% of rows; a Random Forest using only those 5 counters reaches `0.7093` Macro-F1 without reading text, so main models train in text-only mode. |
| **WELFake** | Full news articles | `49,646 / 6,206 / 6,206` (`62,058` unique from `72,134` raw) | Deduplicated before splitting. `51.4%` exceed 512 DistilBERT subword tokens. Strong collection artifacts appear: `(Reuters)` in `60.7%` of real vs `0.0%` of fake articles, `Featured image` (`20.0%`), `VIDEO` (`16.2%`), and uppercase titles (`43%` vs `1%`). |

Neural scripts preserve original casing and punctuation so BiLSTM and Transformer models can use stylistic signals and ELI5 character-level audits remain intact.

## Setup

Python `3.11+` is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PyTorch installs a CPU-only wheel on a CUDA machine, install the matching CUDA wheel:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Optional assets:

- **Re-run M1 preprocessing ablation (`a.ipynb`)**: install `nltk` and `spacy`.
- **Re-train A4 BiLSTM or M3 GloVe-MLP**: place `glove.6B.100d.txt` in `embeddings/glove.6B.100d.txt`.
- **Load M2 neural checkpoints without retraining**: extract `m2_models_for_m4.zip` at the repository root (`unzip m2_models_for_m4.zip`). This restores `models/liar_bilstm/`, `models/liar_distilbert/`, and `models/welfake_distilbert_head_tail/`.

## Reproduction Commands

### M1: Data, Ablation & Classical Baselines (A1-A3)

```bash
jupyter notebook a.ipynb
```

### M2: Deep Learning Suite (A4-A5)

Run the full M2 suite on the frozen M1 splits (defaults to a stratified 3,000-article train subset for the WELFake DistilBERT long-document ablation; pass `--welfake-train 0` for the full split):

```bash
python src/run_m2_experiments.py
```

Individual M2 module checks:

```bash
python src/embeddings.py
python src/long_docs.py
python src/bilstm_model.py
python src/transformer_model.py
```

### Shared XAI Inference Contract

Both neural wrappers expose `predict_proba(texts) -> np.ndarray` returning `float32` probabilities of shape `(N, num_classes)` ordered as `[P(real), P(fake)]`, compatible with `lime.lime_text.LimeTextExplainer` and `eli5.lime.TextExplainer`:

```python
from src.models_neural import BiLSTMClassifier, TransformerClassifier

liar_bilstm = BiLSTMClassifier.load("models/liar_bilstm")
liar_distilbert = TransformerClassifier.load("models/liar_distilbert")
welfake_distilbert = TransformerClassifier.load("models/welfake_distilbert_head_tail")

probs = liar_distilbert.predict_proba(["Some news claim..."])  # shape (1, 2)
```

### M3: Unified Evaluation, Robustness & LIME (A6-A7, B1)

Once the M3 branch (`origin/marie`) is merged:

```bash
python -m src.evaluate
python -m src.static_embeddings
python -m src.robustness
python -m src.explain_lime
```

## Results on Official Splits (`SEED = 42`)

M2 timings below come from an `NVIDIA GeForce RTX 3070 Laptop GPU` (see `results/m2_benchmarks.json`).

### LIAR Binary (`1,283` test statements)

| Model | Source | Macro-F1 | ROC-AUC | Train time | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `liar_svm` | M1/M3 | 0.5991 | 0.6614 | - | Word TF-IDF + Linear SVM |
| `liar_lr` | M1/M3 | 0.6001 | 0.6602 | - | Word TF-IDF + LogReg |
| `liar_char_lr` | M1/M3 | 0.6054 | 0.6635 | - | Char TF-IDF + LogReg |
| `liar_glove_mlp` | M3 | 0.6082 | 0.6550 | - | Mean GloVe 6B 100d + MLP (`1.82%` OOV) |
| `liar_bilstm_frozen` | M2 | 0.6100 | 0.6528 | 10.3 s | `236,546` trainable params |
| `liar_bilstm` | M2 | 0.6159 | 0.6587 | 6.5 s | Fine-tuned GloVe (`933,146` trainable params) |
| `liar_distilbert` | M2 | **0.6422** | **0.6812** | 44.3 s | fp16, `1,496` MB peak VRAM |

For reference, the leaked `credit-history` Random Forest baseline hits `0.7093` Macro-F1 without text. On **LIAR 6-class**, fine-tuned BiLSTM reaches `0.2553` Macro-F1 (`6.6 s`) and DistilBERT reaches `0.2689` (`42.8 s`).

### WELFake Binary (`6,206` test articles)

| Model / Strategy | Source | Macro-F1 | ROC-AUC | Train time | Inference / doc |
| --- | --- | ---: | ---: | ---: | ---: |
| `welfake_glove_mlp` | M3 | 0.9278 | 0.9808 | - | - |
| `welfake_svm` | M1/M3 | 0.9829 | 0.9984 | - | - |
| `welfake_lr` | M1/M3 | 0.9831 | 0.9984 | - | - |
| `welfake_bilstm_frozen` | M2 | 0.9821 | 0.9987 | 56.7 s | 0.22 ms |
| `welfake_bilstm` | M2 | **0.9868** | **0.9993** | 56.8 s | 0.23 ms |
| `welfake_distilbert` (`head`, 3k train) | M2 | 0.9814 | - | 67.9 s | 3.00 ms |
| `welfake_distilbert` (`head_tail`, 3k train) | M2 | 0.9807 | 0.9986 | 68.1 s | 3.19 ms |
| `welfake_distilbert` (`chunking`, 3k train) | M2 | 0.9683 | - | 146.9 s | 5.72 ms |

`chunking` expands 3,000 training articles into 6,766 chunks, more than doubling runtime while copying the article label onto noisy middle chunks. `head_tail` preserves both the lead and conclusion in a single 512-token pass.

### Robustness & XAI Highlights

- **Source-mark removal on WELFake (`no_source_marks`)**: stripping markers such as `Reuters`, `New York Times`, `Getty`, and `Featured image` drops `welfake_bilstm` from `0.9868` to `0.8729` (`-0.1139`, `11.5%` flips), while `welfake_distilbert` (`head_tail`) drops from `0.9807` to `0.9357` (`-0.0450`, `4.62%` flips). `welfake_lr` shifts from `0.9831` to `0.9795` (`-0.0036`).
- **LIME stability on `liar_lr` (M3 B1)**: over 10 test sentences and 5 seeds, LIME recovers `5.7 / 6` exact `coef * tfidf` words at `2,000` samples, with mean top-5 Jaccard stability of `0.98` (`2,000` samples) vs `0.96` (`500` samples).
- **ELI5 contract check on `liar_distilbert` (M2)**: 200 perturbations run in `0.08 s` with surrogate `score = 0.9822` and `mean_KL_divergence = 0.0127` (`0.31 s` with LIME).
