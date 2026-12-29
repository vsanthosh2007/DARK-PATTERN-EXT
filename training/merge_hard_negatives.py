"""Merge approved review_hard_negatives.csv rows into train/val and hard_negatives.csv.

Rules enforced:
- Only `train` rows (324) appended to training/data/processed/train.csv
- Only `val` rows (66) appended to training/data/processed/val.csv
- `test` rows (64) written to training/data/processed/hard_negatives.csv
- Original training/data/processed/test.csv is NEVER modified (SHA-256 verified)
- Checks zero cross-split template/text overlap across all 4 files
"""

import hashlib
import json
from pathlib import Path
import re

import pandas as pd

BASE_DIR = Path(__file__).parent
REVIEW_CSV = BASE_DIR / "data" / "review_hard_negatives.csv"
PROC_DIR = BASE_DIR / "data" / "processed"
SUMMARY_JSON = PROC_DIR / "dataset_summary.json"


def normalize_template(text: str) -> str:
    norm = re.sub(r"[^a-z\s]", " ", str(text).lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm if norm else "__numeric_or_symbol_only__"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digit_rate(df: pd.DataFrame, label: str) -> str:
    sub = df[df["label"] == label]["text"].fillna("").astype(str)
    if len(sub) == 0:
        return "0/0 (0.0%)"
    hits = int(sub.str.contains(r"\d", regex=True).sum())
    return f"{hits}/{len(sub)} ({100 * hits / len(sub):.1f}%)"


def main() -> None:
    test_path = PROC_DIR / "test.csv"
    train_path = PROC_DIR / "train.csv"
    val_path = PROC_DIR / "val.csv"
    hard_path = PROC_DIR / "hard_negatives.csv"

    test_hash_before = sha256_file(test_path)

    rev = pd.read_csv(REVIEW_CSV)
    rev["text"] = rev["text"].fillna("").astype(str)
    rev["template_group"] = rev["text"].map(normalize_template)

    # Guard against re-running merge twice
    orig_train = pd.read_csv(train_path)
    orig_val = pd.read_csv(val_path)
    orig_test = pd.read_csv(test_path)

    already_present = set(orig_train["text"].str.lower()) & set(rev[rev["suggested_split"] == "train"]["text"].str.lower())
    if already_present:
        raise RuntimeError(f"Hard negatives already merged ({len(already_present)} overlapping train texts). Aborting.")

    def to_proc_rows(sub: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "text": sub["text"],
            "label": "neutral",
            "source": sub["dataset_source"],
            "original_type": sub["subtype"],
            "template_group": sub["template_group"],
        })

    new_train = pd.concat([orig_train, to_proc_rows(rev[rev["suggested_split"] == "train"])], ignore_index=True)
    new_val = pd.concat([orig_val, to_proc_rows(rev[rev["suggested_split"] == "val"])], ignore_index=True)
    hard_test = rev[rev["suggested_split"] == "test"][[
        "text", "label", "subtype", "group_id", "source_url", "dataset_source", "license", "template_group",
    ]].reset_index(drop=True)

    # Shuffle train and val deterministically
    new_train = new_train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    new_val = new_val.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Strict cross-split leakage checks across train / val / test / hard_negatives
    splits = {
        "train": new_train,
        "val": new_val,
        "test": orig_test,
        "hard_negatives": hard_test,
    }
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            txt_ov = len(set(splits[a]["text"].str.lower()) & set(splits[b]["text"].str.lower()))
            tmpl_ov = len(set(splits[a]["template_group"]) & set(splits[b]["template_group"]))
            assert txt_ov == 0, f"Text overlap between {a} and {b}: {txt_ov}"
            assert tmpl_ov == 0, f"Template overlap between {a} and {b}: {tmpl_ov}"

    new_train.to_csv(train_path, index=False)
    new_val.to_csv(val_path, index=False)
    hard_test.to_csv(hard_path, index=False)

    test_hash_after = sha256_file(test_path)
    assert test_hash_before == test_hash_after, "test.csv was unexpectedly modified!"

    # Update dataset_summary.json
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    summary["splits"]["train"] = new_train["label"].value_counts().reindex(summary["labels"], fill_value=0).to_dict()
    summary["splits"]["val"] = new_val["label"].value_counts().reindex(summary["labels"], fill_value=0).to_dict()
    summary["splits"]["test"] = orig_test["label"].value_counts().reindex(summary["labels"], fill_value=0).to_dict()
    summary["splits"]["hard_negatives"] = {"neutral": int(len(hard_test))}
    summary["hard_negatives_merged"] = {
        "train_added": int(len(new_train) - len(orig_train)),
        "val_added": int(len(new_val) - len(orig_val)),
        "hard_negatives_test": int(len(hard_test)),
        "original_test_sha256": test_hash_after,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Merged: +{len(new_train) - len(orig_train)} train, +{len(new_val) - len(orig_val)} val, {len(hard_test)} -> hard_negatives.csv")
    print(f"train.csv         : {len(new_train)} rows | {new_train['label'].value_counts().to_dict()}")
    print(f"val.csv           : {len(new_val)} rows | {new_val['label'].value_counts().to_dict()}")
    print(f"test.csv (UNTOUCH): {len(orig_test)} rows | SHA-256 unchanged ({test_hash_after[:16]}...)")
    print(f"hard_negatives.csv: {len(hard_test)} rows | subtypes: {hard_test['subtype'].value_counts().to_dict()}")
    print("\nDigit rates after merge:")
    for name, df in splits.items():
        if name == "hard_negatives":
            print(f"  {name:14s} neutral={digit_rate(df, 'neutral')}")
        else:
            print(
                f"  {name:14s} neutral={digit_rate(df, 'neutral')} | "
                f"false_urgency={digit_rate(df, 'false_urgency')} | "
                f"confirm_shaming={digit_rate(df, 'confirm_shaming')}"
            )
    print("\nCross-split checks: PASS (0 text overlap, 0 template overlap across all 4 files)")


if __name__ == "__main__":
    main()
