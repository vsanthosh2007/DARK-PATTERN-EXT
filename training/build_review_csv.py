"""Build a review-only CSV of REAL public hard-negative neutral candidates.

Sources (verified permissive licences):
1. papayaverse/cookie_banner_dataset (cookie_banner_dataset_july_23_24.csv) — MIT License
   https://github.com/papayaverse/cookie_banner_dataset
2. Amazon Berkeley Objects (listings_0.json.gz) — CC BY 4.0
   https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz

Does NOT modify train.csv, val.csv, test.csv, baselines, or the Colab notebook.
Every row includes source_url, group_id (website domain or product item_id),
dataset_source, license, suggested_split, and an empty approved column.

Targets:
- neutral_with_digits: 300 train / 60 val / 60 test (420 total, cookie + ABO mixed)
- opt-outs (cookie):   all 33 cookie opt-out buttons + 1 strict "No thanks" (accepts shortfall)

Leakage checks:
- Cookie rows grouped by website_domain (one website -> one split)
- ABO rows grouped by item_id (one product -> one split)
- Zero normalized-template overlap (ignore case, numbers, punctuation) across splits
- Zero exact-text overlap with existing train.csv / val.csv / test.csv
"""

import ast
from collections import Counter, defaultdict
import gzip
import html
import json
from pathlib import Path
import random
import re
from urllib.parse import urlparse

import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_EXTRA = BASE_DIR / "data" / "raw_extra"
COOKIE_CSV = RAW_EXTRA / "cookie_banner_dataset_july_23_24.csv"
ABO_GZ = RAW_EXTRA / "listings_0.json.gz"
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_CSV = BASE_DIR / "data" / "review_hard_negatives.csv"

SEED = 42
DIGIT_TARGETS = {"train": 300, "val": 60, "test": 60}
COOKIE_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

URGENCY_EXCL = re.compile(
    r"\b(hurry|limited[- ]time|only \d+|just \d+ left|left in stock|low stock|"
    r"high demand|flash sale|ends? in|expires?|selling fast|almost gone|last chance|"
    r"act now|don'?t miss|order now|buy now|while supplies last|reserved for|"
    r"today only|quick|urgent|rush|countdown|few left|selling out|going fast|"
    r"discount|%\s*off|save\s+\d+|special offer|promo|coupon|deal)\b",
    re.I,
)
SHAMING_EXCL = re.compile(
    r"\b(hate saving|full price|don'?t like saving|stay unprotected|miss out|lose out|rather pay)\b",
    re.I,
)
NON_EN_WORDS = re.compile(
    r"\b(les|des|vous|nous|der|die|das|und|mit|van|het|een|los|las|que|por|con|non|per|del|della|"
    r"votre|cette|sont|une|alle|ablehnen|tout|refuser|accepter|cookie-richtlinie|datenschutz)\b",
    re.I,
)
COOKIE_USEFUL_DIGIT = re.compile(
    r"(\$\s?\d|£\s?\d|€\s?\d|\d+\s*(days?|hours?|hrs?|months?|years?|minutes?|mins?|seconds?|weeks?|%|gb|mb|kb)|\b(19|20)\d{2}\b|\d{1,2}:\d{2}|\d+\s*(am|pm)\b)",
    re.I,
)
# Prefer realistic e-commerce digit snippets in ABO (warranty, pack, hours, days, dimensions, prices, dates)
ABO_PREFERRED_DIGIT = re.compile(
    r"(\bwarrant(?:y|ies)\b|\bguarantee\b|\bdeliver(?:y|ed)\b|\bshipping\b|\bstock\b|"
    r"\breturn(?:s|able)?\b|\brefund\b|\bhours?\b|\bdays?\b|\bmonths?\b|\byears?\b|"
    r"\bpack of \d+\b|\bset of \d+\b|\b\d+[- ]?(?:pack|piece|count|watt|volt|inch|cm|mm|oz|lb|kg|ml|gb|tb|mah)\b|"
    r"[\$£€]\s?\d|\b(?:rs\.?|inr)\s?\d)",
    re.I,
)
STRICT_OPTOUT = re.compile(
    r"^(no thanks|no,?\s*thanks|no thank you|not now|skip|skip for now|maybe later|no,?\s*i'll pass)$",
    re.I,
)
POLITE_OPTOUT = re.compile(
    r"\b(no thanks|no thank you|not now|skip|decline|reject|refuse|deny|opt[- ]?out|"
    r"do not sell|only necessary|necessary only|essential only|continue without|"
    r"strictly necessary only|non-essential)\b",
    re.I,
)


def clean_text(raw: str) -> str:
    text = html.unescape(str(raw))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def normalize_template(text: str) -> str:
    norm = re.sub(r"[^a-z\s]", " ", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm if norm else "__numeric_only__"


def is_clean_english(s: str) -> bool:
    if not s:
        return False
    ascii_ratio = sum(1 for c in s if ord(c) < 128) / len(s)
    if ascii_ratio < 0.96 or NON_EN_WORDS.search(s):
        return False
    if re.search(
        r"HTTP[\s_]*Cookie|HTTP[a-z_]|CookieDuration|Duration\d|[a-z][A-Z]{2,}[a-z]|"
        r"[a-z]\d+[A-Z]|cookie\s*name|provider:|_[a-z]{2,}|function\(|\{|\}|"
        r"\.com\d|\bmin\b|\bsec\b",
        s,
    ):
        return False
    if s.startswith("_"):
        return False
    return True


def parse_obj(val):
    if pd.isna(val):
        return {}
    s = str(val).strip()
    if not s:
        return {}
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(s)
        except Exception:
            pass
    return {}


def extract_button_texts(obj) -> list[str]:
    out = []
    if isinstance(obj, dict):
        if "text" in obj and isinstance(obj["text"], str):
            out.append(obj["text"].strip())
        else:
            for v in obj.values():
                out.extend(extract_button_texts(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(extract_button_texts(item))
    return out


def extract_cookie_rows(existing_texts: set[str]) -> list[dict]:
    df = pd.read_csv(COOKIE_CSV)
    rows = []
    seen = set(existing_texts)
    seen_cookie_templates = set()
    bad_dom = re.compile(r"1xbet|bet\d|xbet|casino|poker|slot|gambl|porn|xxx|sex", re.I)

    for _, row in df.iterrows():
        raw_url = "" if pd.isna(row["url"]) else str(row["url"]).strip()
        if not raw_url:
            continue
        url = raw_url if raw_url.startswith("http") else f"https://{raw_url}"
        domain = urlparse(url).netloc.lower().removeprefix("www.")
        if not domain or bad_dom.search(domain):
            continue

        # Opt-out buttons (keep all 33 cookie opt-out + 1 strict "No thanks")
        for col in ("external_buttons", "internal_buttons"):
            for text in extract_button_texts(parse_obj(row[col])):
                t = re.sub(r"\s+", " ", text).strip()
                if not (2 <= len(t) <= 80):
                    continue
                if not is_clean_english(t) or SHAMING_EXCL.search(t) or URGENCY_EXCL.search(t):
                    continue
                if not POLITE_OPTOUT.search(t):
                    continue
                k = t.lower()
                if k in seen:
                    continue
                seen.add(k)
                rows.append({
                    "text": t,
                    "label": "neutral",
                    "subtype": "polite_opt_out_strict" if STRICT_OPTOUT.search(t) else "cookie_opt_out_button",
                    "group_id": f"site:{domain}",
                    "template_group": normalize_template(t),
                    "source_url": url,
                    "dataset_source": "papayaverse/cookie_banner_dataset",
                    "license": "MIT",
                    "approved": "",
                })

        # Digit-containing cookie banner sentences
        for col in ("external_text", "internal_texts"):
            raw = "" if pd.isna(row[col]) else str(row[col])
            for chunk in re.split(r"[\n\r|]+|(?<=[.!?])\s+", raw):
                s = re.sub(r"^[\*\-•\s]+", "", re.sub(r"\s+", " ", chunk).strip()).strip()
                if not (25 <= len(s) <= 220):
                    continue
                if not re.search(r"\d", s) or not COOKIE_USEFUL_DIGIT.search(s):
                    continue
                if not is_clean_english(s) or URGENCY_EXCL.search(s) or SHAMING_EXCL.search(s):
                    continue
                if re.search(r"\b(beat|olympic|putin|korea|euro 2024|goal|tournament|match|president|minister|war)\b", s, re.I):
                    continue
                k = s.lower()
                tmpl = normalize_template(s)
                if k in seen or tmpl in seen_cookie_templates or tmpl == "__numeric_only__":
                    continue
                seen.add(k)
                seen_cookie_templates.add(tmpl)
                rows.append({
                    "text": s,
                    "label": "neutral",
                    "subtype": "neutral_with_digits",
                    "group_id": f"site:{domain}",
                    "template_group": tmpl,
                    "source_url": url,
                    "dataset_source": "papayaverse/cookie_banner_dataset",
                    "license": "MIT",
                    "approved": "",
                })

    # Assign splits grouped by website domain
    rng = random.Random(SEED)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)

    groups = list(by_group.keys())
    rng.shuffle(groups)
    groups.sort(key=lambda g: len(by_group[g]), reverse=True)

    targets = {k: len(rows) * v for k, v in COOKIE_SPLIT_RATIOS.items()}
    counts = {"train": 0, "val": 0, "test": 0}
    group_split = {}
    for g in groups:
        best = max(("train", "val", "test"), key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0))
        group_split[g] = best
        counts[best] += len(by_group[g])

    for r in rows:
        r["suggested_split"] = group_split[r["group_id"]]
    return rows


def extract_abo_candidates(
    existing_texts: set[str],
    existing_templates: set[str],
    needed_total: int,
) -> list[dict]:
    """Extract clean short English digit snippets from ABO listings_0.json.gz.

    Max 1 snippet per product (item_id) and unique normalized template so no product
    or near-identical text can appear across splits.
    """
    preferred = []
    other = []
    seen_texts = set(existing_texts)
    seen_templates = set(existing_templates)
    seen_items = set()

    with gzip.open(ABO_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            item_id = str(item.get("item_id", "")).strip()
            if not item_id or item_id in seen_items:
                continue
            domain = str(item.get("domain_name", "www.amazon.com")).strip() or "www.amazon.com"
            if not domain.startswith("http"):
                source_url = f"https://{domain}/dp/{item_id}"
            else:
                source_url = f"{domain}/dp/{item_id}"

            # Collect English text fields (bullet_point, product_description, item_name)
            texts = []
            for field in ("bullet_point", "product_description", "item_name"):
                val = item.get(field)
                if not isinstance(val, list):
                    continue
                for entry in val:
                    if not isinstance(entry, dict):
                        continue
                    lang = str(entry.get("language_tag", "")).lower()
                    if not lang.startswith("en"):
                        continue
                    raw = entry.get("value", "")
                    if not raw:
                        continue
                    for chunk in re.split(r"[\n\r;]+|(?<=[.!?])\s+", str(raw)):
                        s = clean_text(chunk)
                        if 20 <= len(s) <= 160 and re.search(r"\d", s):
                            texts.append(s)

            # Pick first clean, non-urgent, non-duplicate snippet for this product
            chosen = None
            is_pref = False
            for s in texts:
                if not is_clean_english(s) or URGENCY_EXCL.search(s) or SHAMING_EXCL.search(s):
                    continue
                # Skip gibberish model-number-only titles (require >= 3 words with >= 3 letters)
                if len(re.findall(r"[A-Za-z]{3,}", s)) < 3:
                    continue
                k = s.lower()
                tmpl = normalize_template(s)
                if k in seen_texts or tmpl in seen_templates or tmpl == "__numeric_only__":
                    continue
                chosen = (s, k, tmpl)
                is_pref = bool(ABO_PREFERRED_DIGIT.search(s))
                if is_pref:
                    break

            if chosen is None:
                continue

            s, k, tmpl = chosen
            seen_texts.add(k)
            seen_templates.add(tmpl)
            seen_items.add(item_id)
            rec = {
                "text": s,
                "label": "neutral",
                "subtype": "neutral_with_digits",
                "group_id": f"abo_item:{item_id}",
                "template_group": tmpl,
                "source_url": source_url,
                "dataset_source": "amazon-berkeley-objects/listings_0.json.gz",
                "license": "CC-BY-4.0",
                "approved": "",
            }
            if is_pref:
                preferred.append(rec)
            else:
                other.append(rec)

    rng = random.Random(SEED)
    rng.shuffle(preferred)
    rng.shuffle(other)
    combined = preferred + other
    print(f"ABO clean unique candidates: {len(preferred)} preferred (warranty/pack/hours/units/price) + {len(other)} other")
    if len(combined) < needed_total:
        print(f"[WARN] Only {len(combined)} ABO candidates available (needed {needed_total}).")
    return combined[:needed_total]


def main() -> None:
    if not COOKIE_CSV.exists():
        raise FileNotFoundError(f"Missing cookie dataset: {COOKIE_CSV}")
    if not ABO_GZ.exists():
        raise FileNotFoundError(
            f"Missing ABO file: {ABO_GZ}\n"
            "Download from:\n"
            "  https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz\n"
            f"and save to:\n  {ABO_GZ}"
        )

    existing_texts = set()
    existing_templates = set()
    for split in ("train", "val", "test"):
        p = PROC_DIR / f"{split}.csv"
        if p.exists():
            sdf = pd.read_csv(p)
            for t in sdf["text"].fillna("").astype(str):
                existing_texts.add(t.strip().lower())
                existing_templates.add(normalize_template(t))

    cookie_rows = extract_cookie_rows(existing_texts)
    cookie_digit_counts = Counter(
        r["suggested_split"] for r in cookie_rows if r["subtype"] == "neutral_with_digits"
    )
    print("Cookie neutral_with_digits per split:", dict(cookie_digit_counts))

    # How many ABO rows needed per split to hit exactly 300 / 60 / 60
    abo_needed_per_split = {
        s: max(0, DIGIT_TARGETS[s] - cookie_digit_counts.get(s, 0))
        for s in ("train", "val", "test")
    }
    total_abo_needed = sum(abo_needed_per_split.values())
    print("ABO rows needed per split:", abo_needed_per_split, f"(total {total_abo_needed})")

    cookie_templates = {r["template_group"] for r in cookie_rows}
    cookie_texts = {r["text"].lower() for r in cookie_rows}
    abo_rows = extract_abo_candidates(
        existing_texts | cookie_texts,
        existing_templates | cookie_templates,
        total_abo_needed,
    )

    # Assign ABO rows to train/val/test to hit exact per-split targets
    idx = 0
    for split in ("train", "val", "test"):
        k = abo_needed_per_split[split]
        for r in abo_rows[idx : idx + k]:
            r["suggested_split"] = split
        idx += k

    all_rows = cookie_rows + abo_rows
    out_df = pd.DataFrame(all_rows)

    # Strict zero-leakage assertions across splits
    for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
        a = out_df[out_df["suggested_split"] == split_a]
        b = out_df[out_df["suggested_split"] == split_b]
        assert len(set(a["group_id"]) & set(b["group_id"])) == 0, f"Group overlap: {split_a}/{split_b}"
        assert len(set(a["template_group"]) & set(b["template_group"])) == 0, f"Template overlap: {split_a}/{split_b}"
        assert len(set(a["text"].str.lower()) & set(b["text"].str.lower())) == 0, f"Text overlap: {split_a}/{split_b}"

    # Verify zero exact overlap with existing processed splits
    assert len(set(out_df["text"].str.lower()) & existing_texts) == 0, "Overlap with existing train/val/test!"

    out_df = out_df[[
        "suggested_split", "label", "subtype", "text",
        "group_id", "source_url", "dataset_source", "license", "approved",
    ]].sort_values(["subtype", "suggested_split", "dataset_source", "group_id"])

    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(out_df)} candidate rows -> {OUT_CSV}")
    print("\nCounts by subtype & suggested_split:")
    print(pd.crosstab(out_df["subtype"], out_df["suggested_split"], margins=True).to_string())
    print("\nCounts by dataset_source & suggested_split:")
    print(pd.crosstab(out_df["dataset_source"], out_df["suggested_split"], margins=True).to_string())
    print("\nLeakage checks: PASS (0 group overlap, 0 template overlap, 0 text overlap)")


if __name__ == "__main__":
    main()
