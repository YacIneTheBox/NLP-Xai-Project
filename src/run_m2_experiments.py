"""Run all Member 2 experiments on M1 official splits and export M3/M4 deliverables."""

import argparse
import gc
import json
from pathlib import Path
import random
import re
import sys
import time

from eli5.lime import TextExplainer
from lime.lime_text import LimeTextExplainer
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import SEED, load_liar, load_welfake
from src.models_neural import BiLSTMClassifier, TransformerClassifier

GLOVE_PATH = "embeddings/glove.6B.100d.txt"
RESULTS_DIR = Path("results")

# Exact perturbation definitions matching M3 (origin/marie:src/robustness.py).
SOURCES = r"\(?Reuters\)?|(?:The )?New York Times|Breitbart|21st Century Wire|Featured image|Getty(?: Images)?|pic\.twitter\S+"
AUXILIARIES = r"\b(is|are|was|were|has|have|had|will|would|can|could|should|does|did|do)\b"
SYNONYMS = {
    "said": "stated", "says": "states", "show": "reveal", "new": "recent", "big": "large",
    "many": "numerous", "people": "individuals", "president": "leader", "bill": "legislation",
    "percent": "per cent", "more": "additional", "tax": "levy", "jobs": "positions",
    "government": "administration", "state": "region", "money": "funds", "report": "account",
}


def _typos(text: str, rate: float = 0.1) -> str:
    rng = random.Random(f"42-{text}")
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.randrange(1, len(w) - 2)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def _negation(text: str) -> str:
    new, n = re.subn(r"\bnot\b ?", "", text, count=1)
    return new if n else re.sub(AUXILIARIES, r"\1 not", text, count=1)


PERTURBATIONS = {
    "typos": _typos,
    "negation": _negation,
    "paraphrase": lambda t: re.sub(r"\b[A-Za-z]+\b", lambda m: SYNONYMS.get(m[0].lower(), m[0]), t),
    "no_source_marks": lambda t: re.sub(SOURCES, " ", t),
}


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _subset(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    if n <= 0 or n >= len(df):
        return df.reset_index(drop=True)
    part, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return part.reset_index(drop=True)


def _binary_metrics(y_true, probs: np.ndarray) -> dict:
    """Identical 12 binary metrics to M3 (origin/marie:src/evaluate.py)."""
    y_pred = np.argmax(probs, axis=1)
    scores = probs[:, 1]
    f1_real, f1_fake = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_real": float(f1_real),
        "f1_fake": float(f1_fake),
        "macro_f1": float((f1_real + f1_fake) / 2),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def _eval_timed(clf, texts, y_true) -> tuple[np.ndarray, float, float]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs = clf.predict_proba(texts)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_per_doc = 1000.0 * (time.perf_counter() - t0) / max(1, len(texts))
    macro_f1 = float(f1_score(y_true, np.argmax(probs, axis=1), average="macro", zero_division=0))
    return probs, macro_f1, float(ms_per_doc)


def _run_robustness(model_name: str, clf, texts: pd.Series, y_true, base_probs: np.ndarray) -> list[dict]:
    orig_pred = np.argmax(base_probs, axis=1)
    base_f1 = _binary_metrics(y_true, base_probs)["macro_f1"]
    rows = [{"model": model_name, "test": "original", "macro_f1": base_f1,
             "delta": 0.0, "flip_rate": 0.0, "texts_changed": 0.0}]
    for pert_name, fn in PERTURBATIONS.items():
        new_texts = texts.map(fn)
        probs = clf.predict_proba(new_texts)
        pred = np.argmax(probs, axis=1)
        f1 = _binary_metrics(y_true, probs)["macro_f1"]
        rows.append({
            "model": model_name, "test": pert_name, "macro_f1": f1,
            "delta": f1 - base_f1,
            "flip_rate": float(np.mean(pred != orig_pred)),
            "texts_changed": float(np.mean(new_texts != texts)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Member 2 suite on official M1 splits.")
    parser.add_argument("--welfake-train", type=int, default=3000,
                        help="Stratified WELFake train subset for DistilBERT ablation (0 = full split).")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eval_rows, rob_rows, pred_frames = [], [], []
    results: dict = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": SEED,
        "liar_binary": {},
        "liar_6class": {},
        "welfake_binary": {},
        "welfake_ablation": {},
        "xai_check": {},
    }

    # ── 1. LIAR Binary (official 10,269 / 1,284 / 1,283) ──────────────────────
    print("=== Experiment 1: LIAR Binary (official split) ===")
    tr, va, te = load_liar(binary=True)
    liar_preds = pd.DataFrame({"dataset": "liar", "index": np.arange(len(te)), "y_true": te["label"].to_numpy()})

    for name, freeze in (("liar_bilstm_frozen", True), ("liar_bilstm", False)):
        clf = BiLSTMClassifier(num_classes=2, freeze=freeze, epochs=8, seed=SEED)
        info = clf.fit(tr["text"], tr["label"], va["text"], va["label"], glove_path=GLOVE_PATH)
        probs, test_f1, inf_ms = _eval_timed(clf, te["text"], te["label"])
        eval_rows.append({"model": name, "dataset": "liar", **_binary_metrics(te["label"], probs)})
        info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
        results["liar_binary"][name] = info
        print(f"  {name:20s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s")
        if not freeze:
            liar_preds["bilstm_prob_fake"] = probs[:, 1]
            clf.save("models/liar_bilstm")
            rob_rows.extend(_run_robustness(name, clf, te["text"], te["label"], probs))
        del clf
        _cleanup()

    distil_l = TransformerClassifier(num_classes=2, max_len=128, batch_size=32, epochs=3, fp16=True, seed=SEED)
    info = distil_l.fit(tr["text"], tr["label"], va["text"], va["label"])
    probs, test_f1, inf_ms = _eval_timed(distil_l, te["text"], te["label"])
    eval_rows.append({"model": "liar_distilbert", "dataset": "liar", **_binary_metrics(te["label"], probs)})
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_binary"]["liar_distilbert"] = info
    liar_preds["distilbert_prob_fake"] = probs[:, 1]
    distil_l.save("models/liar_distilbert")
    rob_rows.extend(_run_robustness("liar_distilbert", distil_l, te["text"], te["label"], probs))
    print(f"  {'liar_distilbert':20s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB")
    del distil_l
    _cleanup()
    pred_frames.append(liar_preds)

    # ── 2. LIAR 6-Class (official 10,269 / 1,284 / 1,283) ─────────────────────
    print("\n=== Experiment 2: LIAR 6-Class (official split) ===")
    tr6, va6, te6 = load_liar(binary=False)
    bi6 = BiLSTMClassifier(num_classes=6, freeze=False, epochs=8, seed=SEED)
    info = bi6.fit(tr6["text"], tr6["label"], va6["text"], va6["label"], glove_path=GLOVE_PATH)
    _, test_f1, inf_ms = _eval_timed(bi6, te6["text"], te6["label"])
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_6class"]["bilstm_finetuned"] = info
    print(f"  {'bilstm_finetuned':20s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s")
    del bi6
    _cleanup()

    di6 = TransformerClassifier(num_classes=6, max_len=128, batch_size=32, epochs=3, fp16=True, seed=SEED)
    info = di6.fit(tr6["text"], tr6["label"], va6["text"], va6["label"])
    _, test_f1, inf_ms = _eval_timed(di6, te6["text"], te6["label"])
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_6class"]["distilbert"] = info
    print(f"  {'distilbert':20s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB")
    del di6
    _cleanup()

    # ── 3. WELFake Full BiLSTM (official 49,646 / 6,206 / 6,206) ──────────────
    print("\n=== Experiment 3: WELFake Full BiLSTM (official split) ===")
    w_tr, w_va, w_te = load_welfake()
    results["welfake_official_sizes"] = {"train": len(w_tr), "val": len(w_va), "test": len(w_te)}
    wf_preds = pd.DataFrame({"dataset": "welfake", "index": np.arange(len(w_te)), "y_true": w_te["label"].to_numpy()})

    for name, freeze in (("welfake_bilstm_frozen", True), ("welfake_bilstm", False)):
        clf = BiLSTMClassifier(num_classes=2, max_len=256, batch_size=128, freeze=freeze, epochs=5, seed=SEED)
        info = clf.fit(w_tr["text"], w_tr["label"], w_va["text"], w_va["label"], glove_path=GLOVE_PATH)
        probs, test_f1, inf_ms = _eval_timed(clf, w_te["text"], w_te["label"])
        eval_rows.append({"model": name, "dataset": "welfake", **_binary_metrics(w_te["label"], probs)})
        info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
        results["welfake_binary"][name] = info
        print(f"  {name:22s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s")
        if not freeze:
            wf_preds["bilstm_prob_fake"] = probs[:, 1]
            clf.save("models/welfake_bilstm")
            rob_rows.extend(_run_robustness(name, clf, w_te["text"], w_te["label"], probs))
        del clf
        _cleanup()

    # ── 4. WELFake DistilBERT Long-Doc Ablation (eval on ALL 6,206 test docs) ─
    print("\n=== Experiment 4: WELFake DistilBERT Long-Doc Ablation ===")
    wt_sub = _subset(w_tr, args.welfake_train)
    wv_sub = _subset(w_va, 0 if args.welfake_train == 0 else 1000)
    results["welfake_distilbert_train_sizes"] = {"train": len(wt_sub), "val": len(wv_sub), "test": len(w_te)}
    print(f"  Sizes: train={len(wt_sub)}, val={len(wv_sub)}, test={len(w_te)}")

    for strat in ("head", "head_tail", "chunking"):
        clf_w = TransformerClassifier(strategy=strat, max_len=512, batch_size=16, epochs=2, fp16=True, seed=SEED)
        info = clf_w.fit(wt_sub["text"], wt_sub["label"], wv_sub["text"], wv_sub["label"])
        probs, test_f1, inf_ms = _eval_timed(clf_w, w_te["text"], w_te["label"])
        info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
        results["welfake_ablation"][strat] = info
        print(
            f"  {strat:10s} | chunks={info['num_train_chunks']:4d} | val={info['best_val_f1']:.4f} | "
            f"test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB | {inf_ms:.2f}ms/doc"
        )
        if strat == "head_tail":
            eval_rows.append({"model": "welfake_distilbert", "dataset": "welfake", **_binary_metrics(w_te["label"], probs)})
            wf_preds["distilbert_prob_fake"] = probs[:, 1]
            clf_w.save("models/welfake_distilbert_head_tail")
            rob_rows.extend(_run_robustness("welfake_distilbert", clf_w, w_te["text"], w_te["label"], probs))
        del clf_w
        _cleanup()
    pred_frames.append(wf_preds)

    # ── 5. XAI Contract Check (reloaded LIAR DistilBERT) ──────────────────────
    print("\n=== Experiment 5: XAI Contract Check (DistilBERT) ===")
    reloaded = TransformerClassifier.load("models/liar_distilbert")
    sample_text = te["text"].iloc[0]
    t0 = time.perf_counter()
    lime_exp = LimeTextExplainer(class_names=["real", "fake"], random_state=SEED).explain_instance(
        sample_text, reloaded.predict_proba, num_features=6, num_samples=200
    )
    lime_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    eli5_te = TextExplainer(random_state=SEED, n_samples=200)
    eli5_te.fit(sample_text, reloaded.predict_proba)
    eli5_exp = eli5_te.explain_prediction(target_names=["real", "fake"])
    eli5_sec = time.perf_counter() - t0
    assert len(lime_exp.as_list()) > 0 and eli5_exp is not None
    results["xai_check"] = {
        "model": "models/liar_distilbert", "lime_samples": 200, "lime_time_sec": float(lime_sec),
        "lime_top_features": [(w, float(v)) for w, v in lime_exp.as_list()[:5]],
        "eli5_samples": 200, "eli5_time_sec": float(eli5_sec),
        "eli5_score": float(eli5_te.metrics_["score"]),
        "eli5_mean_kl_divergence": float(eli5_te.metrics_["mean_KL_divergence"]),
    }
    print(f"  LIME OK ({lime_sec:.2f}s) | ELI5 OK ({eli5_sec:.2f}s) | score={eli5_te.metrics_['score']:.4f} | KL={eli5_te.metrics_['mean_KL_divergence']:.4f}")

    # Export all 4 deliverables
    pd.DataFrame(eval_rows).round(4).to_csv(RESULTS_DIR / "m2_evaluation.csv", index=False)
    pd.DataFrame(rob_rows).round(4).to_csv(RESULTS_DIR / "m2_robustness.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(RESULTS_DIR / "m2_test_predictions.csv", index=False)
    (RESULTS_DIR / "m2_benchmarks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved m2_evaluation.csv, m2_robustness.csv, m2_test_predictions.csv, m2_benchmarks.json")


if __name__ == "__main__":
    main()
