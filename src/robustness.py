"""P3 - Perturbation tests on classical and A4 (MLP) models. Usage: python -m src.robustness

Run src.static_embeddings first to include the MLP models.
"""
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluate import MODELS, load_model, load_test, metrics
from src.static_embeddings import mean_vectors

SOURCES = r"\(?Reuters\)?|(?:The )?New York Times|Breitbart|21st Century Wire|Featured image|Getty(?: Images)?|pic\.twitter\S+"
AUXILIARIES = r"\b(is|are|was|were|has|have|had|will|would|can|could|should|does|did|do)\b"
SYNONYMS = {
    "said": "stated", "says": "states", "show": "reveal", "new": "recent", "big": "large",
    "many": "numerous", "people": "individuals", "president": "leader", "bill": "legislation",
    "percent": "per cent", "more": "additional", "tax": "levy", "jobs": "positions",
    "government": "administration", "state": "region", "money": "funds", "report": "account",
}


def typos(text: str, rate: float = 0.1) -> str:
    """Swap two inner letters in about `rate` of the words longer than 3 letters."""
    rng = random.Random(f"42-{text}")
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.randrange(1, len(w) - 2)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def negation(text: str) -> str:
    """Remove the first "not", otherwise add one after the first auxiliary verb."""
    new, n = re.subn(r"\bnot\b ?", "", text, count=1)
    return new if n else re.sub(AUXILIARIES, r"\1 not", text, count=1)


def paraphrase(text: str) -> str:
    """Light paraphrase: replace frequent words with a synonym."""
    return re.sub(r"\b[A-Za-z]+\b", lambda m: SYNONYMS.get(m[0].lower(), m[0]), text)


PERTURBATIONS = {
    "typos": typos,
    "negation": negation,
    "paraphrase": paraphrase,
    "no_source_marks": lambda t: re.sub(SOURCES, " ", t),
}


def predictors():
    for name in MODELS:
        yield name, name.split("_")[0], load_model(name).predict
    for dataset in ("liar", "welfake"):
        path = Path(f"models/{dataset}_glove_mlp.joblib")
        if not path.exists():
            print(f"Skipped: {path} is missing")
            continue
        m = joblib.load(path)
        yield f"{dataset}_glove_mlp", dataset, lambda texts, m=m: m["clf"].predict(
            mean_vectors(texts, m["vocab"], m["matrix"]))


def main() -> None:
    rows = []
    for name, dataset, predict in predictors():
        texts, y = load_test(dataset)
        original = predict(texts)
        base = metrics(y, original)["macro_f1"]
        rows.append({"model": name, "test": "original", "macro_f1": base, "delta": 0.0,
                     "flip_rate": 0.0, "texts_changed": 0.0})
        for perturbation, change in PERTURBATIONS.items():
            new_texts = texts.map(change)
            pred = predict(new_texts)
            f1 = metrics(y, pred)["macro_f1"]
            rows.append({"model": name, "test": perturbation, "macro_f1": f1, "delta": f1 - base,
                         "flip_rate": float(np.mean(pred != original)),
                         "texts_changed": float(np.mean(new_texts != texts))})
    table = pd.DataFrame(rows).round(4)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/p3_robustness.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
