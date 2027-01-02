# Fake News Detection with NLP and Explainable AI

Group project for the NLP and Explainable AI courses (PGE4 INI).

We train fake news classifiers on short political statements (**LIAR**) and full news articles (**WELFake**), progressing from TF-IDF baselines to GloVe BiLSTM and fine-tuned DistilBERT models. We then audit them with LIME and ELI5 to test whether high scores reflect veracity or dataset shortcuts (source names, punctuation, speaker).

## Team and Repository Layout

| Member | Tasks | Scope | Key files |
| --- | --- | --- | --- |
| **M1** | A1-A3 | EDA, leakage and artifact checks, preprocessing ablation, frozen splits, TF-IDF baselines, cross-dataset test | `a.ipynb`, `data/`, `models/*.joblib` |
| **M2** | A4-A5, XAI contract | Vocab/OOV and GloVe BiLSTM, long-doc strategies (`>512` tokens), fp16 DistilBERT, `predict_proba` interface | `src/data_loader.py`, `src/embeddings.py`, `src/bilstm_model.py`, `src/long_docs.py`, `src/transformer_model.py`, `src/models_neural.py`, `src/run_m2_experiments.py`, `results/m2_*` |
| **M3** | A6-A7, B1 | Unified metrics, averaged GloVe MLP, robustness perturbations, 30-error analysis, cost/ethics discussion, multi-seed LIME | `src/evaluate.py`, `src/static_embeddings.py`, `src/robustness.py`, `src/explain_lime.py`, `notebooks/02_error_analysis_and_discussion.ipynb`, `results/p3_*`, `results/lime/` |
| **M4** | B3, XAI audit | ELI5 analyses (`show_weights`, cross-model, `show_prediction`, word and char `TextExplainer`, `PermutationImportance` on `credit-history`, cross-dataset) and final XAI notebook | `notebooks/03_xai_eli5.ipynb`, `results/b3/`, `README.md`, `requirements.txt` |

```text
.
├── a.ipynb                     # M1: EDA, preprocessing ablation, classical models, cross-dataset test
├── data/                       # Frozen official splits used by all scripts
├── Datasets/                   # Raw datasets (local only, gitignored)
├── embeddings/                 # Pretrained glove.6B.100d.txt (local only, gitignored)
├── models/
│   ├── *.joblib                # Classical M1/M3 pipelines (tracked in git)
│   └── <model_name>/           # Heavy M2 PyTorch/HF checkpoints (gitignored)
├── notebooks/
│   ├── 02_error_analysis_and_discussion.ipynb  # M3: A6 30-error analysis and A7 cost/limits/ethics
│   └── 03_xai_eli5.ipynb                       # M4: B3 ELI5 audit and shortcut masking
├── results/
│   ├── b3/                     # M4 ELI5 global, local, black-box, leakage, and shortcut-masking tables
│   ├── m2_*.csv / .json        # M2 metrics, robustness, test predictions, benchmarks
│   ├── p3_*.csv                # M3 evaluation, robustness, and GloVe-MLP results
│   └── lime/                   # M3 LIME HTML reports, summary.csv, words.csv, notes
├── src/                        # Shared loaders, neural models, evaluation, robustness, LIME
└── requirements.txt
```

## Data and Pitfalls

- **LIAR**: `10,269 / 1,284 / 1,283` official train/val/test splits (~12,800 short political statements with metadata, parsed with `csv.QUOTE_NONE` to handle unclosed quotes). Binary label: `pants-fire`, `false`, and `barely-true` map to `1` (fake); `half-true`, `mostly-true`, and `true` map to `0` (real).
- **WELFake**: `72,134` raw rows reduced to `62,058` unique articles after deduplicating before the 80/10/10 split (`49,646 / 6,206 / 6,206`), with `51.4%` exceeding 512 DistilBERT subword tokens. Kaggle's description reverses the labels, while inspecting the articles shows `(Reuters)` appears in `60.7%` of label `0` rows vs `0.0%` of label `1` rows.

Every file uses **`0 = real`, `1 = fake`** and fixed seed **`SEED = 42`**. Official frozen splits live in `data/`. Raw data files (`Datasets/LIAR/*.tsv` and `Datasets/WELFake_Dataset.csv`, needed only to regenerate `data/` from `a.ipynb`) stay local and gitignored.

## Installation

Python `3.11` or newer is recommended.

```bash
git clone https://github.com/YacIneTheBox/NLP-Xai-Project.git
cd NLP-Xai-Project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If PyTorch installs a CPU-only wheel on a CUDA machine, install the CUDA wheel explicitly:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

- **GloVe embeddings** (for `src.static_embeddings` and retraining A4 BiLSTM): download `glove.6B.zip` from https://huggingface.co/stanfordnlp/glove and place `glove.6B.100d.txt` in `embeddings/`.
- **Classical models**: the files in `models/*.joblib` were saved with `scikit-learn==1.9.1`; keep this version to load them.
- **Pretrained M2 neural checkpoints**: extract `m2_models_for_m4.zip` at the repository root (`unzip m2_models_for_m4.zip`) to restore `models/liar_bilstm/`, `models/liar_distilbert/`, and `models/welfake_distilbert_head_tail/` without retraining.

## How to Run

Run all commands from the root of the repository.

| Command | What it does |
| --- | --- |
| `jupyter notebook a.ipynb` | Data exploration, preprocessing ablation, classical models, cross-dataset test. Creates `data/` and `models/*.joblib` (~15 minutes on CPU) |
| `python -m src.evaluate` | Metrics of the classical models on the test sets |
| `python -m src.static_embeddings` | MLP on averaged GloVe vectors (needs GloVe) |
| `python -m src.robustness` | Typos, negation, paraphrase, source names removed |
| `python -m src.explain_lime` | LIME on 10 LIAR statements, compared with the exact weights |
| `jupyter notebook notebooks/02_error_analysis_and_discussion.ipynb` | A6 qualitative analysis of 30 shared errors and A7 cost/performance, limits, and ethics discussion |
| `jupyter notebook notebooks/03_xai_eli5.ipynb` | B3, ELI5: global weights, local explanations, TextExplainer on DistilBERT, metadata, cross-dataset, shortcut masking (about 4 minutes on a laptop; needs `models/liar_distilbert/`, not in git). Tables in `results/b3/` |
| `python -m src.run_m2_experiments` | BiLSTM and DistilBERT suite (needs GloVe and a GPU; defaults to `--welfake-train 3000` for DistilBERT long-doc ablation, pass `--welfake-train 0` for the full split) |

Scripts write outputs into `results/`.

### Shared XAI Inference Contract

Both neural wrappers expose `predict_proba(texts) -> np.ndarray` returning `float32` probabilities of shape `(N, num_classes)` ordered as `[P(real), P(fake)]`, compatible with `lime.lime_text.LimeTextExplainer` and `eli5.lime.TextExplainer`:

```python
from src.models_neural import BiLSTMClassifier, TransformerClassifier

liar_bilstm = BiLSTMClassifier.load("models/liar_bilstm")
liar_distilbert = TransformerClassifier.load("models/liar_distilbert")
welfake_distilbert = TransformerClassifier.load("models/welfake_distilbert_head_tail")

probs = liar_distilbert.predict_proba(["Some news claim..."])  # shape (1, 2)
```

## Main Results

Macro-F1 on the official test sets (`SEED = 42`, text only; M2 timings recorded on an `NVIDIA GeForce RTX 3070 Laptop GPU`):

| Model | LIAR Macro-F1 (ROC-AUC) | WELFake Macro-F1 (ROC-AUC) | Notes |
| --- | ---: | ---: | --- |
| Majority class | 0.362 (-) | 0.355 (-) | Trivial baseline (M1) |
| TF-IDF + linear SVM | 0.5991 (0.6614) | 0.9829 (0.9984) | Word TF-IDF (M1/M3) |
| TF-IDF + Logistic Regression | 0.6001 (0.6602) | 0.9831 (0.9984) | Word TF-IDF (M1/M3) |
| TF-IDF characters + Logistic Regression | 0.6054 (0.6635) | - | Char n-grams (M1/M3) |
| Averaged GloVe + MLP | 0.6082 (0.6550) | 0.9278 (0.9808) | Mean GloVe 6B 100d (M3) |
| GloVe + BiLSTM (frozen) | 0.6100 (0.6528) | 0.9821 (0.9987) | 10.3 s LIAR / 56.7 s WELFake (M2) |
| GloVe + BiLSTM (fine-tuned) | 0.6159 (0.6587) | **0.9868** (**0.9993**) | 6.5 s LIAR / 56.8 s WELFake (M2) |
| DistilBERT (fp16) | **0.6422** (**0.6812**) | 0.9807 (0.9986) | 44.3 s LIAR; WELFake uses 3,000 train articles with `head_tail` (M2) |

**WELFake DistilBERT long-doc ablation** (3,000 train articles, evaluated on all 6,206 test articles):

| Strategy | Test Macro-F1 | Train time | Inference / doc |
| --- | ---: | ---: | ---: |
| `head` | 0.9814 | 67.9 s | 3.00 ms |
| `head_tail` (128 + 382 tokens) | 0.9807 | 68.1 s | 3.19 ms |
| `chunking` (stride 256, max 6) | 0.9683 | 146.9 s | 5.72 ms |

On **LIAR 6-class**, fine-tuned BiLSTM reaches `0.2553` Macro-F1 (`6.6 s`) and DistilBERT reaches `0.2689` (`42.8 s`).

Adding speaker, party, and subject metadata raises LIAR Logistic Regression from `0.600` to `0.631`. The `credit-history` columns alone reach `0.709` without reading text, but they already count the current statement (data leakage), so main models remain text-only.

**Cross-dataset** (`TF-IDF + Logistic Regression`, Macro-F1):

| Trained on | Tested on LIAR | Tested on WELFake |
| --- | ---: | ---: |
| LIAR | 0.600 | 0.487 |
| WELFake | 0.461 | 0.983 |

Key findings:

- Very high WELFake scores do not generalize across datasets (`0.983 -> 0.461`).
- Source-mark removal on WELFake (`no_source_marks`) drops `welfake_bilstm` from `0.9868` to `0.8729` (`-0.1139`, `11.5%` flips) and `welfake_distilbert` (`head_tail`) from `0.9807` to `0.9357` (`-0.0450`, `4.62%` flips). `welfake_lr` moves from `0.9831` to `0.9795` (`-0.0036`).
- On LIAR, text alone stays limited, with DistilBERT reaching `0.6422`.
- LIME (10 LIAR statements, 5 seeds) finds `5.7 / 6` exact `coef * tfidf` words at `2,000` samples and keeps `4.9 / 5` top words (mean Jaccard `0.98`) vs `4.8 / 5` (Jaccard `0.96`) at `500` samples.
- ELI5 `TextExplainer` contract check on `liar_distilbert` runs `200` perturbations in `0.08 s` with `score = 0.9822` and `mean_KL_divergence = 0.0127` (`0.31 s` with LIME).
- ELI5 (B3): none of the 120 strongest linear features is about veracity. On WELFake, 27 of the top 40 are traces of the source, and removing the punctuation makes the Logistic Regression call 27% of the real articles fake.
- The LIAR and WELFake weights are not related on their shared words (Spearman 0.01), which is consistent with the cross-dataset drop.
- TextExplainer on DistilBERT is faithful but not stable: 2.2 of the top 5 features are kept over 5 seeds.
