"""Simple fine-tuned Transformer classifier for Task A5 (Mini-Step 5)."""

import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from src.long_docs import encode_dataset_texts, load_hf_tokenizer


def load_hf_model(model_name: str, num_classes: int):
    """Load a HuggingFace classifier from local cache first to avoid offline delays."""
    try:
        return AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_classes, local_files_only=True
        )
    except (OSError, ValueError):
        return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)


def pad_transformer_batch(sequences: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad token-ID lists to the longest item in the batch and build attention_mask."""
    max_len = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    for row, seq in enumerate(sequences):
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, : len(seq)] = 1
    return input_ids, attention_mask


class TransformerClassifier:
    """Fine-tuned Transformer wrapper with long-doc handling and fast XAI predict_proba."""

    def __init__(self, model_name: str = "distilbert-base-uncased", num_classes: int = 2,
                 strategy: str = "head_tail", max_len: int = 512, head_len: int = 128,
                 stride: int = 256, max_chunks: int = 6, lr: float = 2e-5,
                 batch_size: int = 16, epochs: int = 3, patience: int = 2,
                 fp16: bool = True, seed: int = 42) -> None:
        self.model_name, self.num_classes, self.strategy = model_name, num_classes, strategy
        self.max_len, self.head_len, self.stride, self.max_chunks = max_len, head_len, stride, max_chunks
        self.lr, self.batch_size, self.epochs, self.patience = lr, batch_size, epochs, patience
        self.fp16, self.seed = fp16, seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(fp16 and self.device.type == "cuda")
        self.tokenizer, self.model = None, None

    def _pad_id(self) -> int:
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return int(self.tokenizer.pad_token_id or 0)

    def fit(self, train_texts, train_labels, val_texts, val_labels) -> dict[str, float | int]:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.reset_peak_memory_stats(self.device)

        start = time.perf_counter()
        self.tokenizer = load_hf_tokenizer(self.model_name)
        pad_id = self._pad_id()
        self.model = load_hf_model(self.model_name, self.num_classes).to(self.device)

        train_list, val_list = list(train_texts), list(val_texts)
        train_chunks, doc_ids = encode_dataset_texts(
            train_list, self.tokenizer, strategy=self.strategy, max_len=self.max_len,
            head_len=self.head_len, stride=self.stride, max_chunks=self.max_chunks,
        )
        y_src = np.asarray(train_labels, dtype=np.int64)
        y_chunks = y_src[np.asarray(doc_ids, dtype=np.int64)]

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        total_steps = max(1, math.ceil(len(train_chunks) / self.batch_size) * self.epochs)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)
        rng = np.random.default_rng(self.seed)

        best_f1, best_ep, best_state, stale = -1.0, 0, None, 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            order = rng.permutation(len(train_chunks))
            for i in range(0, len(order), self.batch_size):
                idx = order[i : i + self.batch_size]
                ids, mask = pad_transformer_batch([train_chunks[j] for j in idx], pad_id)
                ids, mask = ids.to(self.device), mask.to(self.device)
                labels = torch.tensor(y_chunks[idx], device=self.device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                    loss = criterion(self.model(input_ids=ids, attention_mask=mask).logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            val_preds = np.argmax(self.predict_proba(val_list), axis=1)
            val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
            if val_f1 > best_f1:
                best_f1, best_ep, stale = val_f1, epoch, 0
                best_state = copy.deepcopy({k: v.cpu() for k, v in self.model.state_dict().items()})
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        peak_vram = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda" else 0.0
        )
        return {
            "trainable_params": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "num_train_chunks": len(train_chunks),
            "best_epoch": best_ep,
            "best_val_f1": best_f1,
            "train_time_sec": time.perf_counter() - start,
            "peak_vram_mb": float(peak_vram),
        }

    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        assert self.model is not None and self.tokenizer is not None, "Call fit() or load() first."
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.empty((0, self.num_classes), dtype=np.float32)

        chunks, doc_ids = encode_dataset_texts(
            text_list, self.tokenizer, strategy=self.strategy, max_len=self.max_len,
            head_len=self.head_len, stride=self.stride, max_chunks=self.max_chunks,
        )
        # Sort chunks by length so dynamic padding wastes minimal GPU compute for LIME/ELI5.
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
        pad_id = self._pad_id()
        self.model.eval()
        sorted_probs = []
        with torch.no_grad():
            for i in range(0, len(order), batch_size):
                batch_seqs = [chunks[j] for j in order[i : i + batch_size]]
                ids, mask = pad_transformer_batch(batch_seqs, pad_id)
                ids, mask = ids.to(self.device), mask.to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                    logits = self.model(input_ids=ids, attention_mask=mask).logits
                sorted_probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())

        chunk_probs = np.empty((len(chunks), self.num_classes), dtype=np.float32)
        chunk_probs[order] = np.vstack(sorted_probs)
        doc_ids_arr = np.asarray(doc_ids, dtype=np.int64)
        doc_probs = np.zeros((len(text_list), self.num_classes), dtype=np.float32)
        np.add.at(doc_probs, doc_ids_arr, chunk_probs)
        doc_probs /= np.bincount(doc_ids_arr, minlength=len(text_list))[:, None]
        return doc_probs.astype(np.float32)

    def predict(self, texts, batch_size: int = 64) -> np.ndarray:
        """Return predicted class IDs for compatibility with M3 evaluation/robustness scripts."""
        return np.argmax(self.predict_proba(texts, batch_size=batch_size), axis=1)

    def save(self, save_dir: str | Path) -> None:
        assert self.model is not None and self.tokenizer is not None, "Call fit() before save()."
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        cfg = {k: getattr(self, k) for k in (
            "model_name", "num_classes", "strategy", "max_len", "head_len",
            "stride", "max_chunks", "lr", "batch_size", "epochs", "patience", "fp16", "seed",
        )}
        (out / "m2_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, save_dir: str | Path) -> "TransformerClassifier":
        src = Path(save_dir)
        clf = cls(**json.loads((src / "m2_config.json").read_text(encoding="utf-8")))
        clf.tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
        clf.model = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=True).to(clf.device)
        clf.model.eval()
        return clf


if __name__ == "__main__":
    from src.data_loader import load_liar

    tr, va, _ = load_liar(binary=True)
    clf = TransformerClassifier(max_len=128, batch_size=32, epochs=1)
    summary = clf.fit(tr["text"].iloc[:256], tr["label"].iloc[:256], va["text"].iloc[:64], va["label"].iloc[:64])
    print("Quick self-test summary:", summary)
    probs = clf.predict_proba(va["text"].iloc[:3])
    print("Sample predict_proba shape:", probs.shape, "| row sums:", probs.sum(axis=1))
