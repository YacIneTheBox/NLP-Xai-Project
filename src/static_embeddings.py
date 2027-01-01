"""P3 - Static embeddings: MLP on averaged GloVe vectors.

Put glove.6B.100d.txt in embeddings/, then: python -m src.static_embeddings
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from src.embeddings import build_vocab, load_pretrained_embeddings, tokenize
from src.evaluate import load_test, metrics

GLOVE, DIM = Path("embeddings/glove.6B.100d.txt"), 100


def mean_vectors(texts, vocab, matrix) -> np.ndarray:
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        ids = [vocab[t] for t in tokenize(text) if t in vocab]
        if ids:
            out[i] = matrix[ids].mean(axis=0)
    return out


def main() -> None:
    if not GLOVE.exists():
        raise SystemExit(f"Missing file: {GLOVE}")
    rows = []
    for dataset, file, column, label in [("liar", "liar_train.csv", "statement", "fake"),
                                         ("welfake", "welfake_train.csv.gz", "content", "label")]:
        train = pd.read_csv(f"data/{file}")
        x_train = train[column].fillna("").astype(str)
        vocab = build_vocab(x_train, min_freq=2, max_size=20000)
        matrix, oov = load_pretrained_embeddings(GLOVE, vocab, dim=DIM)
        clf = MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True,
                            max_iter=200, random_state=42).fit(mean_vectors(x_train, vocab, matrix), train[label])
        x_test, y_test = load_test(dataset)
        x_vec = mean_vectors(x_test, vocab, matrix)
        pred, scores = clf.predict(x_vec), clf.predict_proba(x_vec)[:, 1]
        rows.append({"dataset": dataset, "oov_rate": oov, **metrics(y_test, pred, scores)})
        joblib.dump({"vocab": vocab, "matrix": matrix, "clf": clf}, f"models/{dataset}_glove_mlp.joblib")
    table = pd.DataFrame(rows).round(4)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/p3_static_embeddings.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
