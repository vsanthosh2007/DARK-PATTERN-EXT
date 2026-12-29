"""Prepare public dark pattern datasets for 3-class Deep Learning classification.

Sources (strictly real public text — no synthetic samples):
- Mathur et al. (2019), "Dark Patterns at Scale" (dark-patterns.csv)
- Yada et al. (2022), "ec-darkpattern" (ec-darkpattern.tsv, used for neutral samples;
  its positive samples are 100% identical to Mathur et al. and are deduplicated)

Model classes (mapped to India's CCPA Dark Patterns Guidelines, 2023):
- confirm_shaming : Confirm Shaming (CCPA 2023, Annexure 1, Item 2)
- false_urgency   : False Urgency — urgency + scarcity (CCPA 2023, Annexure 1, Item 1)
- neutral         : Non-dark-pattern UI text

Excluded from ML model (handled by clearly labelled DOM rules in Phase 4):
- trick_question  (only 9 unique in Mathur et al.)
- forced_action   (only 4 unique in Mathur et al.)

Leakage prevention:
- Near-identical texts are grouped by normalized template (ignoring case, numbers,
  and punctuation). Each group is kept strictly inside ONE split (train, val, or test).
"""

from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import random
import re

import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

LABELS = [
    "neutral",
    "false_urgency",
    "confirm_shaming",
]

CCPA_2023_MAPPING = {
    "false_urgency": "False Urgency (CCPA 2023, Annexure 1, Item 1)",
    "confirm_shaming": "Confirm Shaming (CCPA 2023, Annexure 1, Item 2)",
    "neutral": "No dark pattern detected",
}

# Exact mapping from Mathur et al. (Pattern Category, Pattern Type) -> target label
MATHUR_LABEL_MAP = {
    ("Misdirection", "Confirmshaming"): "confirm_shaming",
    ("Urgency", "Countdown Timer"): "false_urgency",
    ("Urgency", "Limited-time Message"): "false_urgency",
    ("Scarcity", "Low-stock Message"): "false_urgency",
    ("Scarcity", "High-demand Message"): "false_urgency",
}

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# Remaining 0.15 goes to test set


def clean_text(raw: str) -> str:
    """Clean HTML entities, URLs, and extra whitespace while keeping punctuation."""
    if not isinstance(raw, str):
        return ""
    text = html.unescape(raw)
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_template(text: str) -> str:
    """Normalize text by ignoring case, numbers, and punctuation for group splitting."""
    norm = re.sub(r"[^a-z\s]", " ", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm if norm else "__numeric_or_symbol_only__"


def load_mathur_records(csv_path: Path) -> tuple[list[dict], Counter]:
    """Load positive dark pattern rows for the 3 model classes from Mathur et al. CSV."""
    df = pd.read_csv(csv_path)
    records = []
    skipped = Counter()

    for _, row in df.iterrows():
        category = str(row.get("Pattern Category", "")).strip()
        pattern_type = str(row.get("Pattern Type", "")).strip()
        key = (category, pattern_type)

        if key not in MATHUR_LABEL_MAP:
            skipped[f"{category} / {pattern_type}"] += 1
            continue

        text = clean_text(row.get("Pattern String", ""))
        if len(text) < 5:
            continue

        records.append({
            "text": text,
            "label": MATHUR_LABEL_MAP[key],
            "source": "mathur_2019",
            "original_type": f"{category} / {pattern_type}",
            "template_group": normalize_template(text),
        })

    return records, skipped


def load_ec_neutral_records(tsv_path: Path) -> tuple[list[dict], int]:
    """Load non-dark-pattern (label == 0) rows from ec-darkpattern TSV."""
    df = pd.read_csv(tsv_path, sep="\t")
    records = []
    pos_skipped = 0

    for _, row in df.iterrows():
        if int(row.get("label", -1)) == 0:
            text = clean_text(row.get("text", ""))
            if len(text) < 5:
                continue
            records.append({
                "text": text,
                "label": "neutral",
                "source": "ec_darkpattern_2022",
                "original_type": "Not Dark Pattern",
                "template_group": normalize_template(text),
            })
        else:
            pos_skipped += 1

    return records, pos_skipped


def deduplicate(records: list[dict]) -> list[dict]:
    """Remove case-insensitive exact duplicate texts (keeps first occurrence)."""
    seen = set()
    unique = []
    for rec in records:
        key = rec["text"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique


def group_stratified_split(
    records: list[dict],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
) -> tuple[list[dict], list[dict], list[dict], int]:
    """Split normalized template groups into train/val/test without cross-split leakage.

    Each template group stays entirely in a single split. Groups are assigned to
    the stratum of their majority label and packed greedily to approximate
    70/15/15 row ratios per class.
    """
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        groups[rec["template_group"]].append(rec)

    mixed_label_groups = 0
    by_label: dict[str, list[list[dict]]] = {label: [] for label in LABELS}
    for items in groups.values():
        label_counts = Counter(r["label"] for r in items)
        if len(label_counts) > 1:
            mixed_label_groups += 1
        majority_label = label_counts.most_common(1)[0][0]
        by_label[majority_label].append(items)

    train, val, test = [], [], []
    for label in LABELS:
        label_groups = by_label[label]
        rng.shuffle(label_groups)
        # Place largest groups first after shuffling so splits match target ratios closely
        label_groups.sort(key=len, reverse=True)

        total_rows = sum(len(g) for g in label_groups)
        targets = {
            "train": total_rows * train_ratio,
            "val": total_rows * val_ratio,
            "test": total_rows * (1.0 - train_ratio - val_ratio),
        }
        buckets = {"train": [], "val": [], "test": []}
        counts = {"train": 0, "val": 0, "test": 0}

        for grp in label_groups:
            # Choose split with largest remaining capacity ratio
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
            )
            buckets[best_split].extend(grp)
            counts[best_split] += len(grp)

        train.extend(buckets["train"])
        val.extend(buckets["val"])
        test.extend(buckets["test"])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test, mixed_label_groups


def verify_zero_leakage(train: list[dict], val: list[dict], test: list[dict]) -> dict[str, int]:
    """Verify no normalized template appears in more than one split."""
    tr_g = {r["template_group"] for r in train}
    va_g = {r["template_group"] for r in val}
    te_g = {r["template_group"] for r in test}
    overlaps = {
        "train_val": len(tr_g & va_g),
        "train_test": len(tr_g & te_g),
        "val_test": len(va_g & te_g),
    }
    assert all(v == 0 for v in overlaps.values()), f"Template leakage detected: {overlaps}"
    return overlaps


def print_label_counts(title: str, records: list[dict]) -> dict[str, int]:
    counts = Counter(r["label"] for r in records)
    n_groups = len({r["template_group"] for r in records})
    print(f"\n--- {title} (rows={len(records)}, unique_templates={n_groups}) ---")
    result = {}
    for label in LABELS:
        c = counts.get(label, 0)
        result[label] = c
        print(f"  {label:18s}: {c:5d}")
    return result


def main() -> None:
    mathur_path = RAW_DIR / "dark-patterns.csv"
    ec_path = RAW_DIR / "ec-darkpattern.tsv"
    if not mathur_path.exists() or not ec_path.exists():
        raise FileNotFoundError("Missing raw datasets. Run training/download_data.py first.")

    mathur_records, mathur_skipped = load_mathur_records(mathur_path)
    ec_neutral_records, ec_pos_skipped = load_ec_neutral_records(ec_path)

    print(f"Loaded Mathur mapped rows (3 classes): {len(mathur_records)}")
    print(f"Skipped ec-darkpattern positives     : {ec_pos_skipped} (same texts as Mathur)")
    print(f"Loaded ec-darkpattern neutral rows   : {len(ec_neutral_records)}")

    print("\n--- Excluded Mathur (Category / Type) raw counts ---")
    for k, v in mathur_skipped.most_common():
        print(f"  {k:48s}: {v:4d}")

    all_records = deduplicate(mathur_records + ec_neutral_records)
    full_counts = print_label_counts("Full Deduplicated 3-Class Dataset", all_records)

    train_recs, val_recs, test_recs, mixed_groups = group_stratified_split(all_records)
    overlaps = verify_zero_leakage(train_recs, val_recs, test_recs)

    train_counts = print_label_counts("Train Split (~70%)", train_recs)
    val_counts = print_label_counts("Val Split (~15%)", val_recs)
    test_counts = print_label_counts("Test Split (~15%, real data only)", test_recs)

    print(f"\nTemplate groups with mixed labels (kept together): {mixed_groups}")
    print(f"Cross-split template overlap check: {overlaps} (PASS: zero leakage)")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_records).to_csv(PROCESSED_DIR / "full_dataset.csv", index=False)
    pd.DataFrame(train_recs).to_csv(PROCESSED_DIR / "train.csv", index=False)
    pd.DataFrame(val_recs).to_csv(PROCESSED_DIR / "val.csv", index=False)
    pd.DataFrame(test_recs).to_csv(PROCESSED_DIR / "test.csv", index=False)

    summary = {
        "labels": LABELS,
        "ccpa_2023_mapping": CCPA_2023_MAPPING,
        "seed": SEED,
        "split_method": "group_stratified_by_normalized_template",
        "mixed_label_template_groups": mixed_groups,
        "cross_split_template_overlap": overlaps,
        "splits": {
            "full": full_counts,
            "train": train_counts,
            "val": val_counts,
            "test": test_counts,
        },
        "excluded_mathur_raw_counts": dict(mathur_skipped.most_common()),
        "rule_based_classes_phase4": ["trick_question", "forced_action"],
    }
    (PROCESSED_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved processed CSVs and dataset_summary.json to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
