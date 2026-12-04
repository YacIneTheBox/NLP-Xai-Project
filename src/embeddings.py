"""Vocabulary, OOV metrics, and static embedding loader (Mini-Step 2)."""

from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np

PAD_TOKEN, PAD_ID = "<PAD>", 0
UNK_TOKEN, UNK_ID = "<UNK>", 1
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Lowercase regex tokenizer aligned with uncased GloVe/fastText embeddings."""
    return _TOKEN_RE.findall(str(text).lower())


def build_vocab(texts, min_freq: int = 2, max_size: int = 20000) -> dict[str, int]:
    """Build word-to-index dictionary strictly on training texts."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))

    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for word, freq in counts.most_common():
        if freq < min_freq or len(vocab) >= max_size:
            break
        vocab[word] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 128) -> list[int]:
    """Convert text into truncated token IDs; return [PAD_ID] if empty."""
    ids = [vocab.get(tok, UNK_ID) for tok in tokenize(text)[:max_len]]
    return ids if ids else [PAD_ID]


def corpus_oov_rate(texts, vocab: dict[str, int]) -> float:
    """Compute fraction of tokens in ``texts`` missing from ``vocab``."""
    total, oov = 0, 0
    for text in texts:
        for tok in tokenize(text):
            total += 1
            if tok not in vocab:
                oov += 1
    return (oov / total) if total > 0 else 0.0


def load_pretrained_embeddings(
    filepath: str | Path, vocab: dict[str, int], dim: int = 100, seed: int = 42
) -> tuple[np.ndarray, float]:
    """Load GloVe (.txt) or fastText (.vec) vectors aligned to ``vocab``."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.05, size=(len(vocab), dim)).astype(np.float32)
    matrix[PAD_ID] = 0.0

    matched = set()
    with Path(filepath).open("r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f):
            parts = line.rstrip().split(" ")
            # Skip fastText 2-integer header: "<num_tokens> <dim>".
            if line_idx == 0 and len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                continue
            if len(parts) != dim + 1:
                continue
            word = parts[0]
            if word in vocab and vocab[word] != PAD_ID:
                matrix[vocab[word]] = np.asarray(parts[1:], dtype=np.float32)
                matched.add(word)

    non_special = max(0, len(vocab) - 2)
    embedding_oov_rate = ((non_special - len(matched)) / non_special) if non_special else 0.0
    return matrix, embedding_oov_rate


if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from src.data_loader import load_liar

    train_df, val_df, _ = load_liar(binary=True)
    vocab = build_vocab(train_df["text"], min_freq=2, max_size=20000)

    print(f"Vocab size (fit on LIAR train only): {len(vocab)}")
    print(f"Train OOV rate: {100 * corpus_oov_rate(train_df['text'], vocab):.2f}%")
    print(f"Valid OOV rate: {100 * corpus_oov_rate(val_df['text'], vocab):.2f}%")

    sample = val_df["text"].iloc[0]
    tokens = tokenize(sample)
    ids = encode_text(sample, vocab)
    unk_tokens = [tok for tok, tid in zip(tokens, ids) if tid == UNK_ID]
    print(f"\nSample val text: {sample}")
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"Encoded IDs: {ids}")
    print(f"Tokens mapped to <UNK> (ID={UNK_ID}): {unk_tokens}")

    glove_path = Path("embeddings/glove.6B.100d.txt")
    if glove_path.exists():
        mat, emb_oov = load_pretrained_embeddings(glove_path, vocab, dim=100)
        print(f"\nGloVe matrix shape: {mat.shape} | GloVe vocab OOV rate: {100 * emb_oov:.2f}%")
    else:
        print(f"\nPretrained file not present at {glove_path} (ready for GloVe/fastText).")
