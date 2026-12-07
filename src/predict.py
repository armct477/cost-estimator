"""Estimate the cost per piece of a new order (the tool a salesperson would use when quoting).

Input: a JSON object with the 8 quote inputs, e.g.
  {"customer_id": "C001", "qty": 500, "fabric_text": "จูติ CVC 24", "fabric_colour": "navy",
   "fabric_weight_g": 160, "deco_vendor_id": "D001", "labour_cost": 20,
   "job_text": "เสื้อโปโล สีกรมท่า แขนสั้น", "job_id": "J0012"}
job_text gives the garment attributes (keyword rules); job_id is optional and marks a repeat of an
earlier job, whose last cost is then used.
fabric_text gives the fabric type and its catalog price; fabric_colour may instead be read from
job_text (e.g. "เสื้อโปโล สีกรมท่า"); labour_cost is the sewing cost per piece, in the same rescaled
money units as the published data. Only qty is required. Unknown or missing values are handled and reported as warnings,
never silently: unseen IDs are treated as "OTHER", missing text gives "unknown"
attributes, and quantities outside the range seen in training are flagged.

Usage: python src/predict.py '{"qty": 500, "fabric_text": "จูติ CVC 24", "labour_cost": 20}'
       python src/predict.py --file order.json
Output: JSON with the estimate, an 80% range and any warnings. Values are on the same
rescaled money index as the published data.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS  # noqa: E402
from extract_regex import regex_extract  # noqa: E402
from fabric_features import lookup_fabric  # noqa: E402
from prepare_data import COLOURS, colour  # noqa: E402
from features import ID_COLS, add_history, design  # noqa: E402
from schema import ALLOWED, BOOL_FIELDS, CATEGORICAL_FIELDS  # noqa: E402

MODEL_PATH = MODELS / "cost_model.joblib"


class InputError(ValueError):
    """Raised for inputs that cannot be turned into an estimate."""


def _num(v, name, lo=None, hi=None, required=False):
    if v is None or (isinstance(v, str) and not v.strip()):
        if required:
            raise InputError(f"'{name}' is required")
        return None
    try:
        x = float(str(v).replace(",", ""))
    except ValueError:
        raise InputError(f"'{name}' must be a number, got {v!r}") from None
    if math.isnan(x) or math.isinf(x):
        raise InputError(f"'{name}' must be a finite number")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise InputError(f"'{name}'={x:g} is outside the allowed range [{lo}, {hi}]")
    return x


def load_bundle(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python src/train_eval.py` first")
    return joblib.load(path)


def estimate(order: dict, bundle: dict) -> dict:
    if not isinstance(order, dict):
        raise InputError("input must be a JSON object")
    warnings: list[str] = []

    qty = _num(order.get("qty"), "qty", lo=1, required=True)
    if qty != int(qty):
        raise InputError("'qty' must be a whole number of pieces")
    qmin, qmax = bundle["train_qty_range"]
    if not qmin <= qty <= qmax:
        warnings.append(f"qty {qty:g} is outside the range seen in training ({qmin:g}-{qmax:g}); "
                        "the estimate is an extrapolation")
    month = _num(order.get("month"), "month", lo=1, hi=12) or pd.Timestamp.today().month
    weight = _num(order.get("fabric_weight_g"), "fabric_weight_g", lo=0)
    if weight is not None and not 60 <= weight <= 600:
        warnings.append(f"fabric_weight_g {weight:g} looks wrong (expected 60-600 g); ignored")
        weight = None

    labour = _num(order.get("labour_cost"), "labour_cost", lo=0)
    if not labour:
        labour = None
        if "log_labour" in bundle["columns"]:
            warnings.append("no labour_cost given: the sewing cost per piece is the most important input, "
                            "so the estimate is much less precise")
    col = order.get("fabric_colour")
    known_colours = [n for n, _ in COLOURS] + ["unknown"]
    if col is not None and col not in known_colours:
        raise InputError(f"'fabric_colour' must be one of {known_colours}, got {col!r}")
    if col is None:
        col = colour(f"{order.get('job_text') or ''} {order.get('fabric_text') or ''}")

    # Garment attributes: given directly, or extracted from the text with the keyword rules
    job, fabric = order.get("job_text"), order.get("fabric_text")
    attrs = regex_extract(job if isinstance(job, str) else None, fabric if isinstance(fabric, str) else None)
    if not job and "garment_type" in bundle["columns"]:
        warnings.append("no job_text given: garment attributes are unknown, so the estimate is less precise")
    for f in CATEGORICAL_FIELDS + BOOL_FIELDS + ["fabric_code"]:
        if f in order:
            v = order[f]
            if f in ALLOWED and v not in ALLOWED[f]:
                raise InputError(f"'{f}' must be one of {ALLOWED[f]}, got {v!r}")
            attrs[f] = v

    row = {"qty": qty, "month": month, "fabric_weight_g": weight if weight is not None else np.nan,
           "labour_cost_idx": labour if labour is not None else np.nan, "fabric_colour": col, **attrs}
    for c in ID_COLS:
        v = order.get(c)
        row[c] = str(v) if v else "UNKNOWN"
        if v and str(v) not in bundle["levels"][c]:
            warnings.append(f"{c}={v!r} has fewer than 5 past orders; treated as 'OTHER'")
    for b in BOOL_FIELDS:
        row[b] = int(bool(row[b]))

    # Fabric price features (only if the chosen model uses them)
    lk = bundle.get("fabric_lookup")
    if lk:
        fab = lookup_fabric(fabric if isinstance(fabric, str) else "", lk)
        usage = lk["usage"].get(f"{attrs['garment_type']}|{fab['fabric_unit']}",
                                lk["usage_by_unit"].get(fab["fabric_unit"], np.nan))
        row.update(fab)
        row["log_fabric_price"] = math.log(fab["fabric_price_idx"]) if fab["fabric_type"] else np.nan
        row["log_fabric_cost_est"] = (math.log(fab["fabric_price_idx"] * usage)
                                      if fab["fabric_type"] and usage == usage else np.nan)
        if not fab["fabric_type"]:
            warnings.append("fabric text not matched to a catalog fabric: no fabric price used")
    elif "log_fabric_price" in bundle["columns"]:
        # The fabric price list is built from private files and is not in the public repository
        warnings.append("no fabric price list in this copy (it is private): the estimate is made without the "
                        "fabric price, so it is less precise")

    # History features from the stored order book: the new order is appended as the latest row, so
    # the same code as in training computes them (from earlier orders only)
    h = bundle["history"]
    job_id = order.get("job_id")
    row["job_id"] = str(job_id) if job_id else "UNKNOWN"
    if job_id and str(job_id) not in set(h["job_id"]):
        warnings.append(f"job_id={job_id!r} has no earlier orders; treated as a new job")
    new = pd.DataFrame([{**row, "order_id": "ZNEW", "log_cost": np.nan}])
    last = add_history(pd.concat([h, new], ignore_index=True)).iloc[-1]
    for c in ["cust_n_prior", "log_cust_n_prior", "cust_prior_med", "cust_garment_last", "h_cust_kind_garment_last",
              "h_job_last_cost", "h_garment_med_trims", "h_vendor_garment_med_print", "h_kind_fabric_vs_est"]:
        row[c] = last[c]
    if last["cust_n_prior"] == 0:
        warnings.append("new customer (no order history): expect larger errors")

    X = design(pd.DataFrame([row]), bundle["levels"])[bundle["columns"]]
    mid = float(np.exp(bundle["model"].predict(X)[0]))
    lo = float(np.exp(bundle["lo"].predict(X)[0] - bundle["q_hat"]))
    hi = float(np.exp(bundle["hi"].predict(X)[0] + bundle["q_hat"]))
    lo, hi = min(lo, mid), max(hi, mid)  # quantile models can cross the point estimate
    return {
        "unit_cost_estimate": round(mid, 2),
        "range_80pct": [round(lo, 2), round(hi, 2)],
        "total_cost_estimate": round(mid * qty, 0),
        "inputs_used": {"fabric_type": row.get("fabric_type") or f"family:{attrs['fabric_family']}",
                        "fabric_colour": col, "labour_cost": labour},
        "attributes_used": {k: attrs[k] for k in CATEGORICAL_FIELDS + BOOL_FIELDS},
        "warnings": warnings,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("order", nargs="?", help="order as a JSON string")
    ap.add_argument("--file", help="path to a JSON file with the order")
    a = ap.parse_args()
    try:
        raw = Path(a.file).read_text(encoding="utf-8") if a.file else a.order
        if not raw:
            raise InputError("give an order as a JSON string or with --file")
        try:
            order = json.loads(raw)
        except json.JSONDecodeError as e:
            raise InputError(f"input is not valid JSON: {e}") from None
        out = estimate(order, load_bundle())
    except (InputError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
