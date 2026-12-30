"""Simple dataset loaders for LIAR and WELFake (Mini-Step 1)."""

import csv
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

LIAR_6CLASS = {
    "pants-fire": 0,
    "false": 1,
    "barely-true": 2,
    "half-true": 3,
    "mostly-true": 4,
    "true": 5,
}

# Align binary polarity with WELFake: 0 = real, 1 = fake.
LIAR_BINARY = {
    "pants-fire": 1,
    "false": 1,
    "barely-true": 1,
    "half-true": 0,
    "mostly-true": 0,
    "true": 0,
}


def load_liar(liar_dir: str = "Datasets/LIAR", binary: bool = False):
    """Load official LIAR splits (prefers M1's exported CSVs when available)."""
    label_map = LIAR_BINARY if binary else LIAR_6CLASS
    for split_dir in ("data", "Datasets/official_m1"):
        if (Path(split_dir) / "liar_train.csv").exists():
            splits = []
            for split in ("train", "val", "test"):
                raw = pd.read_csv(Path(split_dir) / f"liar_{split}.csv")
                labels = raw["fake"].astype(int) if binary else raw["label"].str.strip().map(label_map).astype(int)
                splits.append(pd.DataFrame({"text": raw["statement"].fillna("").astype(str).str.strip(), "label": labels}))
            return splits[0], splits[1], splits[2]

    base = Path(liar_dir)
    splits = []

    for filename in ("train.tsv", "valid.tsv", "test.tsv"):
        # Use QUOTE_NONE because raw LIAR statements contain unescaped quotes.
        raw = pd.read_csv(base / filename, sep="\t", header=None, quoting=csv.QUOTE_NONE)
        df = pd.DataFrame({
            "text": raw[2].fillna("").astype(str).str.strip(),
            "label": raw[1].str.strip().map(label_map).astype(int),
        })
        splits.append(df)

    return splits[0], splits[1], splits[2]


def load_welfake(csv_path: str = "Datasets/WELFake_Dataset.csv", seed: int = SEED):
    """Load WELFake splits (prefers M1's exported CSVs, else deduplicates and splits 70/15/15)."""
    for split_dir in ("data", "Datasets/official_m1"):
        if (Path(split_dir) / "welfake_train.csv.gz").exists():
            splits = []
            for split in ("train", "val", "test"):
                raw = pd.read_csv(Path(split_dir) / f"welfake_{split}.csv.gz")
                splits.append(pd.DataFrame({"text": raw["content"].fillna("").astype(str).str.strip(), "label": raw["label"].astype(int)}))
            return splits[0], splits[1], splits[2]

    raw = pd.read_csv(csv_path, usecols=["title", "text", "label"])
    title = raw["title"].fillna("").astype(str).str.strip()
    body = raw["text"].fillna("").astype(str).str.strip()

    df = pd.DataFrame({
        "text": (title + "\n" + body).str.strip(),
        "label": raw["label"].astype(int),
    })
    df = df[df["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


if __name__ == "__main__":
    l6_train, l6_val, l6_test = load_liar(binary=False)
    print(f"LIAR 6-class -> train={len(l6_train)}, val={len(l6_val)}, test={len(l6_test)}")
    print("LIAR 6-class train counts:", l6_train["label"].value_counts().sort_index().to_dict())

    lb_train, lb_val, lb_test = load_liar(binary=True)
    print(f"LIAR binary  -> train={len(lb_train)}, val={len(lb_val)}, test={len(lb_test)}")
    print("LIAR binary train counts (0=real, 1=fake):", lb_train["label"].value_counts().sort_index().to_dict())

    wf_train, wf_val, wf_test = load_welfake()
    print(f"WELFake      -> train={len(wf_train)}, val={len(wf_val)}, test={len(wf_test)}")
    print("WELFake train counts (0=real, 1=fake):", wf_train["label"].value_counts().sort_index().to_dict())

    long_pct = 100.0 * (wf_train["text"].str.split().str.len() > 400).mean()
    print(f"WELFake train articles > 400 words: {long_pct:.1f}%")
