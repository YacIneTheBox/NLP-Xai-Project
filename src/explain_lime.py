"""P3 - B1: LIME on TF-IDF + Logistic Regression (LIAR). Usage: python -m src.explain_lime"""
from pathlib import Path

import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer

from src.evaluate import load_model, load_test

SEEDS = [0, 1, 2, 3, 4]
SAMPLES = [2000, 500]
OUT = Path("results/lime")


def pick_examples(texts, y) -> list[int]:
    """10 test sentences (seed 42): 5 correct (3 fake, 2 real), 5 errors (2 fake, 3 real)."""
    pred = model.predict(texts)
    long_enough = texts.str.split().str.len().to_numpy() >= 10
    rng = np.random.default_rng(42)
    picked = []
    for truth, guess, n in [(1, 1, 3), (0, 0, 2), (1, 0, 2), (0, 1, 3)]:
        pool = np.where(long_enough & (np.asarray(y) == truth) & (pred == guess))[0]
        picked += rng.choice(pool, n, replace=False).tolist()
    return picked


def lime_run(text: str, seed: int, num_samples: int):
    explainer = LimeTextExplainer(class_names=["real", "fake"], random_state=seed)
    return explainer.explain_instance(text, model.predict_proba, num_features=6,
                                      num_samples=num_samples)


def exact_top(text: str, k: int = 6) -> list[tuple[str, float]]:
    """Exact contribution of each word: coefficient x TF-IDF value."""
    vec, clf = model.named_steps["vec"], model.named_steps["clf"]
    row = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    contrib = [(names[j], float(v * clf.coef_[0, j])) for j, v in zip(row.col, row.data)]
    return sorted(contrib, key=lambda c: -abs(c[1]))[:k]


def mean_jaccard(sets) -> float:
    return float(np.mean([len(a & b) / len(a | b)
                          for i, a in enumerate(sets) for b in sets[i + 1:]]))


model = load_model("liar_lr")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    texts, y = load_test("liar")
    words, summary = [], []
    for n, i in enumerate(pick_examples(texts, y), 1):
        text = texts.iloc[i]
        pred = int(model.predict([text])[0])
        row = {"example": n, "index": i, "true": int(y.iloc[i]), "pred": pred, "text": text}
        exact = exact_top(text)
        words += [{"example": n, "method": "exact", "word": w, "weight": v} for w, v in exact]
        for num_samples in SAMPLES:
            tops = []
            for seed in SEEDS:
                exp = lime_run(text, seed, num_samples)
                tops.append({w.lower() for w, _ in exp.as_list()[:5]})
                if seed == 0:
                    words += [{"example": n, "method": f"lime_{num_samples}", "word": w,
                               "weight": float(v)} for w, v in exp.as_list()]
                    if num_samples == 2000:
                        exp.save_to_file(OUT / f"example_{n:02d}.html")
                        overlap = {w.lower() for w, _ in exp.as_list()} & {w for w, _ in exact}
                        row["lime_vs_exact_top6"] = len(overlap)
            row[f"words_kept_5seeds_{num_samples}"] = len(set.intersection(*tops))
            row[f"jaccard_{num_samples}"] = round(mean_jaccard(tops), 3)
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(words).round(5).to_csv(OUT / "words.csv", index=False)
    print(table.drop(columns="text").to_string(index=False))
    print(table.mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
