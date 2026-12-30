"""BiLSTM classifier with pretrained GloVe embeddings for Task A4 (Mini-Step 3)."""

import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn

if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from src.data_loader import load_liar
from src.embeddings import PAD_ID, build_vocab, encode_text, load_pretrained_embeddings


def pad_batch(sequences: list[list[int]]) -> torch.Tensor:
    """Pad variable-length ID lists in a batch to the longest sequence."""
    max_len = max(len(seq) for seq in sequences)
    batch = torch.full((len(sequences), max_len), PAD_ID, dtype=torch.long)
    for row, seq in enumerate(sequences):
        batch[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return batch


class BiLSTMNet(nn.Module):
    """Bidirectional LSTM with masked mean+max pooling over non-pad tokens."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int,
                 pretrained: np.ndarray | None = None, freeze: bool = False, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        if pretrained is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(pretrained))
                self.embedding.weight[PAD_ID].zero_()
        self.embedding.weight.requires_grad = not freeze
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != PAD_ID).unsqueeze(-1)  # (B, L, 1)
        x = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(x)  # (B, L, 2 * hidden_dim)
        mean_pool = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        max_pool = out.masked_fill(~mask, -1e9).max(dim=1).values
        max_pool = torch.where(mask.any(dim=1), max_pool, torch.zeros_like(max_pool))
        return self.fc(self.dropout(torch.cat([mean_pool, max_pool], dim=1)))


class BiLSTMClassifier:
    """Trainer and LIME/ELI5-compatible predictor for the BiLSTM model."""

    def __init__(self, num_classes: int = 2, embed_dim: int = 100, hidden_dim: int = 128,
                 max_len: int = 128, freeze: bool = False, lr: float = 1e-3,
                 batch_size: int = 64, epochs: int = 8, seed: int = 42) -> None:
        self.num_classes, self.embed_dim, self.hidden_dim = num_classes, embed_dim, hidden_dim
        self.max_len, self.freeze, self.lr = max_len, freeze, lr
        self.batch_size, self.epochs, self.seed = batch_size, epochs, seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab: dict[str, int] = {}
        self.net: BiLSTMNet | None = None

    def fit(self, train_texts, train_labels, val_texts, val_labels,
            glove_path: str | Path | None = None) -> dict[str, float | int]:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        start = time.perf_counter()
        self.vocab = build_vocab(train_texts)
        pretrained = (
            load_pretrained_embeddings(glove_path, self.vocab, dim=self.embed_dim, seed=self.seed)[0]
            if glove_path is not None else None
        )
        self.net = BiLSTMNet(
            len(self.vocab), self.embed_dim, self.hidden_dim, self.num_classes, pretrained, self.freeze
        ).to(self.device)

        trainable = [p for p in self.net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        train_seqs = [encode_text(t, self.vocab, self.max_len) for t in train_texts]
        y_train = np.asarray(train_labels, dtype=np.int64)
        rng = np.random.default_rng(self.seed)

        best_val_f1, best_epoch, best_state = -1.0, 0, None
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = rng.permutation(len(train_seqs))
            for i in range(0, len(order), self.batch_size):
                idx = order[i : i + self.batch_size]
                batch_x = pad_batch([train_seqs[j] for j in idx]).to(self.device)
                batch_y = torch.tensor(y_train[idx], device=self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.net(batch_x), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()

            val_preds = np.argmax(self.predict_proba(val_texts), axis=1)
            val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
            if val_f1 > best_val_f1:
                best_val_f1, best_epoch = val_f1, epoch
                best_state = copy.deepcopy({k: v.cpu() for k, v in self.net.state_dict().items()})

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        return {
            "trainable_params": sum(p.numel() for p in trainable),
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "train_time_sec": time.perf_counter() - start,
        }

    def predict_proba(self, texts, batch_size: int = 128) -> np.ndarray:
        assert self.net is not None, "Call fit() before predict_proba()."
        text_list = [str(t) for t in texts]
        if not text_list:
            return np.empty((0, self.num_classes), dtype=np.float32)

        self.net.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(text_list), batch_size):
                seqs = [encode_text(t, self.vocab, self.max_len) for t in text_list[i : i + batch_size]]
                logits = self.net(pad_batch(seqs).to(self.device))
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs).astype(np.float32)

    def predict(self, texts, batch_size: int = 128) -> np.ndarray:
        """Return predicted class IDs for compatibility with M3 evaluation/robustness scripts."""
        return np.argmax(self.predict_proba(texts, batch_size=batch_size), axis=1)

    def save(self, save_dir: str | Path) -> None:
        """Save weights, vocabulary, and hyperparameters for M3/M4 reuse."""
        assert self.net is not None, "Call fit() before save()."
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), out / "weights.pt")
        (out / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")
        cfg = {k: getattr(self, k) for k in (
            "num_classes", "embed_dim", "hidden_dim", "max_len", "freeze", "lr", "batch_size", "epochs", "seed"
        )}
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, save_dir: str | Path) -> "BiLSTMClassifier":
        """Reload a saved BiLSTMClassifier without retraining."""
        src = Path(save_dir)
        clf = cls(**json.loads((src / "config.json").read_text(encoding="utf-8")))
        clf.vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8"))
        clf.net = BiLSTMNet(len(clf.vocab), clf.embed_dim, clf.hidden_dim, clf.num_classes, freeze=clf.freeze).to(clf.device)
        clf.net.load_state_dict(torch.load(src / "weights.pt", map_location=clf.device, weights_only=True))
        clf.net.eval()
        return clf


if __name__ == "__main__":
    train_df, val_df, test_df = load_liar(binary=True)
    for freeze in (True, False):
        clf = BiLSTMClassifier(freeze=freeze, epochs=8, seed=42)
        summary = clf.fit(
            train_df["text"], train_df["label"], val_df["text"], val_df["label"],
            glove_path="embeddings/glove.6B.100d.txt",
        )
        test_preds = np.argmax(clf.predict_proba(test_df["text"]), axis=1)
        test_f1 = f1_score(test_df["label"], test_preds, average="macro", zero_division=0)
        mode = "Frozen GloVe  " if freeze else "Fine-tuned GloVe"
        print(
            f"{mode} | device={clf.device} | trainable={summary['trainable_params']:,} | "
            f"best_ep={summary['best_epoch']} | val_f1={summary['best_val_f1']:.4f} | "
            f"test_f1={test_f1:.4f} | time={summary['train_time_sec']:.2f}s"
        )

    sample_probs = clf.predict_proba(test_df["text"].iloc[:3])
    print("\nSample predict_proba shape:", sample_probs.shape, "| row sums:", sample_probs.sum(axis=1))
    print(sample_probs)
