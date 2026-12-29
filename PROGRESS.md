# Progress Tracker

Project: **Real-Time Web Dark Pattern Detection Using Fine-Tuned Transformers and DOM Analysis** (Deep Learning project — not Gen AI)
Root folder: `d:\dark-pattern-detector\dark-pattern-detector\`

## Completed Phases
- [x] **Phase 1: Data preparation + both baselines (3 classes, leak-free + hard negatives)**
  - Model classes (3): `neutral`, `false_urgency`, `confirm_shaming` (real public data only; no synthetic text).
  - Removed `trick_question` (9 unique) and `forced_action` (4 unique) from ML train/val/test — handled by clearly labelled DOM rules in Phase 4.
  - Added approved real hard-negative neutral rows (`training/data/review_hard_negatives.csv` → `training/merge_hard_negatives.py`):
    - Sources: `amazon-berkeley-objects/listings_0.json.gz` (CC BY 4.0, 372 rows) + `papayaverse/cookie_banner_dataset` (MIT, 82 rows: 48 digit sentences, 33 cookie opt-out buttons, 1 strict `"No thanks"`).
    - `+324` train, `+66` val, `64` test → separate `training/data/processed/hard_negatives.csv` (`60` digit + `4` cookie opt-out, all `neutral`, `93.8%` digits).
    - Original `test.csv` (`n=273`) **unchanged** (SHA-256 `fa88596e07b18f21...`).
    - Zero text/template overlap across all 4 files (`train`, `val`, `test`, `hard_negatives`).
  - Final split counts:
    - `train.csv`: `1592` (`neutral`: 1128 [`26.6%` digits], `false_urgency`: 387 [`80.1%`], `confirm_shaming`: 77 [`3.9%`])
    - `val.csv`: `338` (`neutral`: 238 [`25.2%` digits], `false_urgency`: 83 [`79.5%`], `confirm_shaming`: 17 [`5.9%`])
    - `test.csv`: `273` (`neutral`: 172 [`0.0%` digits], `false_urgency`: 84 [`82.1%`], `confirm_shaming`: 17 [`0.0%`])
    - `hard_negatives.csv`: `64` (`neutral`: 64 [`93.8%` digits])
  - Baseline results (`training/results/baseline_metrics.json`):
    - **Keyword Baseline (train-derived)**: `test.csv` Acc `0.9524`, Macro P `0.9766`, Macro R `0.9484`, Macro F1 `0.9599` | `hard_negatives.csv` Acc `1.0000` (`0/64` false positives)
    - **TF-IDF + LogReg**: `test.csv` Acc `0.9890`, Macro P `0.9943`, Macro R `0.9881`, Macro F1 `0.9911` | `hard_negatives.csv` Acc `1.0000` (`0/64` false positives)
  - `CREDITS.md`: Attributions & licences for Mathur (GPL v3), `ec-darkpattern` (Apache 2.0), `papayaverse` (MIT), and ABO (CC BY 4.0).

- [x] **Phase 2: Colab training notebook + evaluation**
  - `training/train_distilbert_colab.ipynb`: 15-cell Colab notebook fine-tuning `distilbert-base-uncased` in PyTorch with a visible training loop, weighted `CrossEntropyLoss`, `val_macro_f1` checkpointing, loss/F1 curves, confusion matrix, `test.csv` comparison table, **plus** `hard_negatives.csv` comparison (accuracy & false positive count, NOT Macro F1) across DistilBERT, TF-IDF + LogReg, and Keyword Baseline.
  - DistilBERT metrics will be recorded after running the notebook on Colab (no invented metrics).

## Pending Phases
- [ ] **Phase 3**: FastAPI backend (`POST /analyze`, fixed-template explanations, CCPA 2023 mapping)
- [ ] **Phase 4**: Chrome Extension MV3 (DOM extraction, MutationObserver, rule-based DOM checks including `trick_question` & `forced_action`)
- [ ] **Phase 5**: Overlay + 0–100 deception score + popup
- [ ] **Phase 6**: Demo HTML page, end-to-end testing, README
