"""P3 - Common evaluation. Usage: python -m src.evaluate"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

MODELS = ["liar_lr", "liar_svm", "liar_char_lr", "welfake_lr", "welfake_svm"]


def load_test(dataset: str) -> tuple[pd.Series, pd.Series]:
    """Return (texts, labels) of the test split. 0 = real, 1 = fake."""
    if dataset == "liar":
        df = pd.read_csv("data/liar_test.csv")
        return df["statement"].fillna("").astype(str), df["fake"].astype(int)
    df = pd.read_csv("data/welfake_test.csv.gz")
    return df["content"].fillna("").astype(str), df["label"].astype(int)


def load_model(name: str):
    return joblib.load(f"models/{name}.joblib")


def metrics(y_true, y_pred, scores=None) -> dict:
    """Shared metrics (binary, 1 = fake). `scores` = probability or decision score of class 1."""
    f1_real, f1_fake = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision_score(y_true, y_pred, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, zero_division=0),
        "f1_real": f1_real,
        "f1_fake": f1_fake,
        "macro_f1": (f1_real + f1_fake) / 2,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if scores is not None:
        out["roc_auc"] = roc_auc_score(y_true, scores)
        out["pr_auc"] = average_precision_score(y_true, scores)
    return out


def class1_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def main() -> None:
    rows = []
    for name in MODELS:
        dataset = name.split("_")[0]
        texts, y = load_test(dataset)
        model = load_model(name)
        rows.append({"model": name, "dataset": dataset,
                     **metrics(y, model.predict(texts), class1_scores(model, texts))})
    table = pd.DataFrame(rows).round(4)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/p3_evaluation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
