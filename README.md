# Fake news detection with NLP and XAI

Group project, NLP and Explainable AI courses (PGE4 INI).

We train several fake news classifiers, from TF-IDF to DistilBERT, and we check if they really detect fake news or only shortcuts of the datasets (source names, punctuation, who is speaking).

## Data

- LIAR: about 12800 short political statements with metadata. We use a binary label: pants-fire, false and barely-true are fake, the 3 others are real. We keep the official splits.
- WELFake: about 62000 news articles after removing the duplicates, split 80 / 10 / 10.

In all the files 1 = fake and 0 = real. The seed is always 42. The raw data is in `Datasets.zip` and the splits used by everybody are in `data/`.

## Installation

Python 3.11 or newer.

```bash
git clone https://github.com/YacIneTheBox/NLP-Xai-Project.git
cd NLP-Xai-Project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The models with static embeddings also need GloVe: download `glove.6B.zip` from https://huggingface.co/stanfordnlp/glove and put `glove.6B.100d.txt` in a folder named `embeddings/`.

The files in `models/` were saved with scikit-learn 1.9.1, so keep this version to load them.

## How to run

Run everything from the root of the repo.

| Command | What it does |
|---|---|
| `jupyter notebook a.ipynb` | Data exploration, preprocessing ablation, classical models, cross-dataset test. Creates `data/` and `models/` (about 15 minutes on CPU) |
| `python -m src.evaluate` | Metrics of the classical models on the test sets |
| `python -m src.static_embeddings` | MLP on averaged GloVe vectors (needs GloVe) |
| `python -m src.robustness` | Typos, negation, paraphrase, source names removed |
| `python -m src.explain_lime` | LIME on 10 LIAR statements, compared with the exact weights |
| `python -m src.run_m2_experiments` | BiLSTM and DistilBERT (needs GloVe and a GPU) |

The scripts write their results in `results/`.

## Main results

Macro-F1 on the test sets, text only:

| Model | LIAR | WELFake |
|---|---|---|
| Majority class | 0.362 | 0.355 |
| TF-IDF + Logistic Regression | 0.600 | 0.983 |
| TF-IDF + linear SVM | 0.599 | 0.983 |
| TF-IDF characters + Logistic Regression | 0.605 | - |
| Averaged GloVe + MLP | 0.608 | 0.928 |
| GloVe + BiLSTM | 0.616 | 0.987 |
| DistilBERT | 0.642 | 0.981 |

On WELFake, DistilBERT is trained on 3000 articles only (first 128 and last 382 tokens of each article).

With the speaker, the party and the subject, the Logistic Regression goes from 0.600 to 0.631 on LIAR. The credit history columns alone give 0.709 without reading the text, but they already count the current statement, so we don't use this score.

Cross-dataset, TF-IDF + Logistic Regression:

| Trained on | Tested on LIAR | Tested on WELFake |
|---|---|---|
| LIAR | 0.600 | 0.487 |
| WELFake | 0.461 | 0.983 |

What we learn from it:

- The very high scores on WELFake don't generalize to another dataset.
- A part of them comes from the sources: when we remove names like "Reuters", the BiLSTM goes from 0.987 to 0.873 and DistilBERT from 0.981 to 0.936. The Logistic Regression only loses 0.004.
- On LIAR the text alone is not enough, even DistilBERT stays at 0.64.
- LIME finds on average 5.7 of the 6 most important words of the Logistic Regression, and it is stable when we change the seed (4.9 of the top 5 words are kept).
