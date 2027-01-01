"""Long-document encoding strategies (> 512 tokens) for Transformers (Mini-Step 4)."""

from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer

if __name__ == "__main__":
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def load_hf_tokenizer(model_name: str = "distilbert-base-uncased"):
    """Load a HuggingFace tokenizer from local cache first to avoid offline delays."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except (OSError, ValueError):
        return AutoTokenizer.from_pretrained(model_name)


def encode_long_text(
    text: str,
    tokenizer,
    strategy: str = "head_tail",
    max_len: int = 512,
    head_len: int = 128,
    stride: int = 256,
    max_chunks: int = 6,
) -> list[list[int]]:
    """Encode one text into 512-capped token ID sequence(s): head, head_tail, or chunking."""
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    budget = max_len - 2

    tokens = tokenizer(str(text), add_special_tokens=False, truncation=False)["input_ids"]
    if len(tokens) <= budget:
        return [[cls_id] + tokens + [sep_id]]
    if strategy == "head":
        return [[cls_id] + tokens[:budget] + [sep_id]]
    if strategy == "head_tail":
        tail_len = budget - head_len
        return [[cls_id] + tokens[:head_len] + tokens[-tail_len:] + [sep_id]]
    if strategy == "chunking":
        chunks, start, end = [], 0, 0
        while start < len(tokens) and len(chunks) < max_chunks:
            end = start + budget
            chunks.append([cls_id] + tokens[start:end] + [sep_id])
            if end >= len(tokens):
                break
            start += stride
        if len(chunks) == max_chunks and end < len(tokens):
            chunks[-1] = [cls_id] + tokens[-budget:] + [sep_id]
        return chunks
    raise ValueError(f"Unknown long-document strategy: {strategy!r}")


def encode_dataset_texts(texts, tokenizer, strategy: str = "head_tail", **kwargs) -> tuple[list[list[int]], list[int]]:
    """Flatten all document chunks for batching while tracking each chunk's parent doc_id."""
    all_chunks, doc_ids = [], []
    for doc_id, text in enumerate(texts):
        for chunk in encode_long_text(text, tokenizer, strategy=strategy, **kwargs):
            all_chunks.append(chunk)
            doc_ids.append(doc_id)
    return all_chunks, doc_ids


if __name__ == "__main__":
    from src.data_loader import load_welfake

    train_df, _, _ = load_welfake()
    sample_texts = train_df["text"].iloc[:1000].tolist()
    tokenizer = load_hf_tokenizer("distilbert-base-uncased")

    raw_lens = np.array([
        len(tokenizer(t, add_special_tokens=True, truncation=False)["input_ids"])
        for t in sample_texts
    ])
    print(
        f"WELFake subword audit (n=1000): median={np.median(raw_lens):.0f} | "
        f"p90={np.percentile(raw_lens, 90):.0f} | max={raw_lens.max()} | "
        f">512 tokens={100 * (raw_lens > 512).mean():.1f}%"
    )

    demo_idx = next(i for i, n in enumerate(raw_lens) if 800 <= n <= 1200)
    demo_text = sample_texts[demo_idx]
    true_tail = tokenizer.decode(tokenizer(demo_text, add_special_tokens=False)["input_ids"][-12:])
    print(f"\nDemo article #{demo_idx} ({raw_lens[demo_idx]} subwords) | true ending: ...{true_tail!r}")

    for strat in ("head", "head_tail", "chunking"):
        seqs = encode_long_text(demo_text, tokenizer, strategy=strat)
        tail_preview = tokenizer.decode(seqs[-1][-13:-1])
        ok_bounds = all(s[0] == tokenizer.cls_token_id and s[-1] == tokenizer.sep_token_id and len(s) <= 512 for s in seqs)
        print(f"  {strat:9s} -> chunks={len(seqs)} | lens={[len(s) for s in seqs]} | valid={ok_bounds} | tail={tail_preview!r}")

    print("\nBatch cost comparison on 200 WELFake articles:")
    for strat in ("head", "head_tail", "chunking"):
        chunks, doc_ids = encode_dataset_texts(sample_texts[:200], tokenizer, strategy=strat)
        print(f"  {strat:9s} -> {len(chunks):3d} sequences ({len(chunks) / 200:.2f}x GPU passes vs 200 docs)")
