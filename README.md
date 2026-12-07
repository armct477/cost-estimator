# Cost-per-piece estimator for a custom uniform maker

15.561 HW4: AI-assisted machine learning project.
Webpage: https://armct477.github.io/cost-estimator/ (built from `docs/index.html`).

A gradient-boosted tree model estimates **cost per piece** for a new custom-apparel order at
quoting time. Its 23 inputs are the 8 the business quotes from (customer, quantity, fabric price, colour,
weight and type, print/embroidery vendor, sewing labour cost per piece), the garment description read
from free Thai text (by keyword rules or by Claude), and the history of earlier orders. On 2026 orders
held out from training, it is compared with four non-AI quoting methods.

## Repository layout

| Path | What it is |
|---|---|
| `data/orders_anonymized.csv` | 1,780 orders: coded IDs, rescaled money, no free text (the raw workbooks are private) |
| `data/features_regex.csv` | garment attributes from the keyword rules |
| `data/features_llm.csv` | garment attributes from Claude (after `extract_llm.py` has run) |
| `data/features_fabric.csv` | fabric type, unit, catalog price and fabric-cost estimate per order (prices rescaled) |
| `data/gold_labels_public.csv` | hand labels used to score the extractors (after labelling) |
| `src/prepare_data.py` | clean + anonymize the raw workbooks (needs the private files) |
| `src/extract_regex.py` | keyword-rule extractor (non-AI baseline) |
| `src/extract_llm.py` | Claude extractor (structured outputs, cached) |
| `src/fabric_features.py` | fabric prices from the PO book + inventory map (needs the private files) |
| `src/make_label_sheet.py`, `src/eval_extraction.py` | hand-label sheet; score both extractors |
| `src/features.py` | inputs shared by training and the quoting tool, incl. leakage-safe history features |
| `src/train_eval.py` | baselines, ridge, trees, time-based evaluation, figures |
| `scripts/feature_search.py` | the search over input sets and settings that chose the main model (CV on 2024-25 only) |
| `src/predict.py` | quoting tool with input validation |
| `src/build_site.py` | writes `docs/index.html` from the results |
| `results/` | `metrics.json`, `test_predictions.csv`, search summary, extraction scores |
| `tests/` | unit tests (input handling, colour and fabric rules, leakage checks) |

## Reproduce the results from this repository

Python 3.11+.

```bash
pip install -r requirements.txt
python src/train_eval.py              # models, metrics, figures  -> results/, docs/assets/
python src/build_site.py              # regenerates docs/index.html
python -m unittest discover -s tests
python scripts/feature_search.py 7500 # optional: re-run the 2-hour input search
```

`train_eval.py` is deterministic (fixed seeds), so the numbers on the webpage come out exactly the same.

Try the quoting tool (money in the same rescaled units as the data):

```bash
python src/predict.py '{"qty": 500, "customer_id": "C001", "job_text": "เสื้อคอโปโล สีกรมท่า แขนสั้น", "fabric_text": "จูติ CVC 24", "fabric_weight_g": 200, "deco_vendor_id": "D001", "labour_cost": 20}'
```

Add `"job_id": "J0012"` for a repeat of an earlier job.

## Steps that need the private data (author only)

```bash
python src/prepare_data.py --raw-dir ..   # raw Cost6x_New_vF.xlsx files live outside the repo
python src/extract_regex.py
python src/fabric_features.py --raw-dir ..  # needs PO.xlsx and *_Inventory_Map_*.xlsx in the raw folder
python src/make_label_sheet.py            # -> data/private/gold_labels_TODO.xlsx, label by hand
python src/extract_llm.py                 # needs Anthropic credentials, see below
python src/eval_extraction.py             # extractor accuracy vs the hand labels
```

`extract_llm.py` uses `claude-opus-5-5` and needs credentials: run `ant auth login`, or put
`ANTHROPIC_API_KEY=...` in a `.env` file at the repo root. Both `.env` and `data/private/` are
gitignored, so **no key or confidential text is ever committed**. Answers are cached in
`data/private/llm_cache.json`, so re-runs cost nothing.

## Confidentiality

- Customers, salespeople, suppliers, vendors and job descriptions → codes. The mappings stay in `data/private/`.
- Money × a private random factor. All reported metrics are percentage errors, which the scaling does not change.
- Free-text job descriptions (they name client brands) are never published; only the extracted attributes
  and a code shared by identical descriptions are.

## Data source

Internal company records, published here only in anonymized form, with the owner's permission:
cost-summary workbooks (Thai years 2567–2569, Jan 2024 to May 2026), the fabric purchase-order book
(2565–2569) and the fabric inventory map (snapshot of 1 July 2025).
