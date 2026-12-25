"""Run all Member 2 experiments (A4, A5, long-doc ablation, XAI check) and save JSON."""

import argparse
import gc
import json
from pathlib import Path
import sys
import time

from eli5.lime import TextExplainer
from lime.lime_text import LimeTextExplainer
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import SEED, load_liar, load_welfake
from src.models_neural import BiLSTMClassifier, TransformerClassifier

GLOVE_PATH = "embeddings/glove.6B.100d.txt"
RESULTS_PATH = Path("results/m2_benchmarks.json")


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _subset(df, n: int, seed: int = SEED):
    if n <= 0 or n >= len(df):
        return df.reset_index(drop=True)
    part, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return part.reset_index(drop=True)


def _eval_and_time(clf, texts, labels) -> tuple[float, float]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs = clf.predict_proba(texts)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_per_doc = 1000.0 * (time.perf_counter() - t0) / max(1, len(texts))
    f1 = float(f1_score(labels, np.argmax(probs, axis=1), average="macro", zero_division=0))
    return f1, float(ms_per_doc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Member 2 benchmark suite.")
    parser.add_argument("--welfake-train", type=int, default=3000,
                        help="Stratified WELFake train subset size (0 = full split).")
    args = parser.parse_args()

    results: dict = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": SEED,
        "liar_binary": {},
        "liar_6class": {},
        "welfake_ablation": {},
        "xai_check": {},
    }

    # ── 1. LIAR Binary (full official split: 10,269 / 1,284 / 1,283) ──────────
    print("=== Experiment 1: LIAR Binary ===")
    tr, va, te = load_liar(binary=True)
    for key, freeze in (("bilstm_frozen", True), ("bilstm_finetuned", False)):
        clf = BiLSTMClassifier(num_classes=2, freeze=freeze, epochs=8, seed=SEED)
        info = clf.fit(tr["text"], tr["label"], va["text"], va["label"], glove_path=GLOVE_PATH)
        test_f1, inf_ms = _eval_and_time(clf, te["text"], te["label"])
        info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
        results["liar_binary"][key] = info
        print(f"  {key:18s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s")
        if not freeze:
            clf.save("models/liar_bilstm")
            reloaded = BiLSTMClassifier.load("models/liar_bilstm")
            assert np.allclose(clf.predict_proba(te["text"].iloc[:5]), reloaded.predict_proba(te["text"].iloc[:5]), atol=1e-5)
        del clf
        _cleanup()

    distil_bin = TransformerClassifier(num_classes=2, max_len=128, batch_size=32, epochs=3, fp16=True, seed=SEED)
    info = distil_bin.fit(tr["text"], tr["label"], va["text"], va["label"])
    test_f1, inf_ms = _eval_and_time(distil_bin, te["text"], te["label"])
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_binary"]["distilbert"] = info
    print(f"  {'distilbert':18s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB")
    distil_bin.save("models/liar_distilbert")
    reloaded_tr = TransformerClassifier.load("models/liar_distilbert")
    assert np.allclose(distil_bin.predict_proba(te["text"].iloc[:5]), reloaded_tr.predict_proba(te["text"].iloc[:5]), atol=1e-4)
    del distil_bin, reloaded_tr
    _cleanup()

    # ── 2. LIAR 6-Class (full official split: 10,269 / 1,284 / 1,283) ─────────
    print("\n=== Experiment 2: LIAR 6-Class ===")
    tr6, va6, te6 = load_liar(binary=False)
    bilstm6 = BiLSTMClassifier(num_classes=6, freeze=False, epochs=8, seed=SEED)
    info = bilstm6.fit(tr6["text"], tr6["label"], va6["text"], va6["label"], glove_path=GLOVE_PATH)
    test_f1, inf_ms = _eval_and_time(bilstm6, te6["text"], te6["label"])
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_6class"]["bilstm_finetuned"] = info
    print(f"  {'bilstm_finetuned':18s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s")
    del bilstm6
    _cleanup()

    distil6 = TransformerClassifier(num_classes=6, max_len=128, batch_size=32, epochs=3, fp16=True, seed=SEED)
    info = distil6.fit(tr6["text"], tr6["label"], va6["text"], va6["label"])
    test_f1, inf_ms = _eval_and_time(distil6, te6["text"], te6["label"])
    info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
    results["liar_6class"]["distilbert"] = info
    print(f"  {'distilbert':18s} | val={info['best_val_f1']:.4f} | test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB")
    del distil6
    _cleanup()

    # ── 3. WELFake Long-Document Ablation (head vs head_tail vs chunking) ─────
    print("\n=== Experiment 3: WELFake Long-Document Ablation ===")
    w_tr, w_va, w_te = load_welfake()
    w_tr = _subset(w_tr, args.welfake_train)
    w_va = _subset(w_va, 0 if args.welfake_train == 0 else max(250, args.welfake_train // 4))
    w_te = _subset(w_te, 0 if args.welfake_train == 0 else max(500, args.welfake_train // 2))
    results["welfake_subset"] = {"train": len(w_tr), "val": len(w_va), "test": len(w_te)}
    print(f"  WELFake split sizes: train={len(w_tr)}, val={len(w_va)}, test={len(w_te)}")

    for strat in ("head", "head_tail", "chunking"):
        clf_w = TransformerClassifier(strategy=strat, max_len=512, batch_size=16, epochs=2, fp16=True, seed=SEED)
        info = clf_w.fit(w_tr["text"], w_tr["label"], w_va["text"], w_va["label"])
        test_f1, inf_ms = _eval_and_time(clf_w, w_te["text"], w_te["label"])
        info.update({"test_f1": test_f1, "inference_ms_per_doc": inf_ms})
        results["welfake_ablation"][strat] = info
        print(
            f"  {strat:10s} | chunks={info['num_train_chunks']:4d} | val={info['best_val_f1']:.4f} | "
            f"test={test_f1:.4f} | {info['train_time_sec']:.1f}s | vram={info['peak_vram_mb']:.0f}MB | {inf_ms:.2f}ms/doc"
        )
        if strat == "head_tail":
            clf_w.save("models/welfake_distilbert_head_tail")
        del clf_w
        _cleanup()

    # ── 4. XAI Contract Verification (LIME & ELI5 on reloaded DistilBERT) ─────
    print("\n=== Experiment 4: XAI Contract Check (DistilBERT) ===")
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
        "model": "models/liar_distilbert",
        "lime_samples": 200,
        "lime_time_sec": float(lime_sec),
        "lime_top_features": [(w, float(v)) for w, v in lime_exp.as_list()[:5]],
        "eli5_samples": 200,
        "eli5_time_sec": float(eli5_sec),
        "eli5_score": float(eli5_te.metrics_["score"]),
        "eli5_mean_kl_divergence": float(eli5_te.metrics_["mean_KL_divergence"]),
    }
    print(f"  LIME OK ({lime_sec:.2f}s) | ELI5 OK ({eli5_sec:.2f}s) | score={eli5_te.metrics_['score']:.4f} | KL={eli5_te.metrics_['mean_KL_divergence']:.4f}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
