"""Feature construction shared by training (train_eval.py) and inference (predict.py).

Only information available *when a quote is written* is used: what the customer asks for
(garment attributes, fabric, quantity), who is involved (customer, salesperson, chosen
suppliers), the sewing labour cost per piece (the subcontractor's piece rate, agreed before
quoting) and the history of earlier orders. The other cost-breakdown columns (fabric cost, print,
trims, ...) are only known after production: they are never used for the order itself, only as
history from strictly earlier orders (e.g. a print vendor's usual print cost per piece).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from schema import BOOL_FIELDS, CATEGORICAL_FIELDS

ID_COLS = ["customer_id", "salesperson_id", "fabric_supplier_id", "deco_vendor_id"]
# From the PO book + inventory map (fabric_features.py)
FABRIC_CAT = ["fabric_type", "fabric_unit"]
FABRIC_NUM = ["log_fabric_price", "log_fabric_cost_est"]
# The 8 quote inputs of the main model: customer, order quantity, fabric price per kg (or yard),
# fabric colour, fabric weight, fabric type, print/embroidery vendor, sewing labour cost per piece
QUOTE_CAT = ["customer_id", "fabric_colour", "fabric_kind", "deco_vendor_id"]
QUOTE_NUM = ["log_qty", "log_fabric_price", "fabric_weight_g", "log_labour"]
# History of strictly earlier orders (see add_history)
HIST_NUM = ["h_cust_kind_garment_last", "h_job_last_cost", "h_garment_med_trims", "h_vendor_garment_med_print",
            "h_kind_fabric_vs_est"]
# Main model: the input set found by the feature search (time-ordered CV inside 2024-25 only)
SEARCH_CAT = ["customer_id", "fabric_colour", "collar", "garment_type", "fabric_family", "fabric_unit",
              "fabric_code", "fabric_supplier_id", "qty_band"]
SEARCH_NUM = ["log_qty", "log_fabric_price", "fabric_weight_g", "log_labour", "h_cust_kind_garment_last",
              "h_job_last_cost", "contrast_panels", "h_garment_med_trims", "log_fabric_cost_est", "sublimation",
              "h_vendor_garment_med_print", "h_kind_fabric_vs_est", "cust_prior_med", "is_kids"]
SEARCH_PARAMS = {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 10,
                 "l2_regularization": 1.0}
NEW_COLS = ["fabric_colour", "fabric_kind", "log_labour", "qty_band"] + HIST_NUM  # not in the garment-text models
CAT_COLS = ID_COLS + CATEGORICAL_FIELDS + ["fabric_code"] + FABRIC_CAT + ["fabric_colour", "fabric_kind", "qty_band"]
NUM_COLS = ["log_qty", "fabric_weight_g", "month", "log_cust_n_prior",
            "cust_prior_med", "cust_garment_last"] + BOOL_FIELDS + FABRIC_NUM + ["log_labour"] + HIST_NUM
MIN_COUNT = 5  # categories seen fewer times than this in training become "OTHER"

QTY_BINS = [0, 100, 300, 1000, 3000, np.inf]
QTY_LABELS = ["<100", "100-299", "300-999", "1k-3k", "3k+"]


def qty_band(q: pd.Series) -> pd.Series:
    return pd.cut(q, QTY_BINS, labels=QTY_LABELS, right=False).astype(str)


def _prior(df: pd.DataFrame, keys: list[str], value: np.ndarray, how: str) -> np.ndarray:
    """For each row: median (or last) of `value` over EARLIER rows with the same keys (NaNs skipped)."""
    out = np.full(len(df), np.nan)
    if any(k not in df for k in keys):
        return out
    for k, idx in df.groupby(keys, dropna=False, sort=False).indices.items():
        k = k if isinstance(k, tuple) else (k,)
        if "UNKNOWN" in k:
            continue
        seen: list[float] = []
        for i in np.sort(idx):
            if seen:
                out[i] = float(np.median(seen)) if how == "median" else seen[-1]
            if not np.isnan(value[i]):
                seen.append(value[i])
    return out


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """History features computed from strictly earlier orders only.

    df must be sorted chronologically and contain log_cost and garment_type. Rows whose cost is not
    known yet (a new quote) may have log_cost = NaN: they receive features but add nothing to history.
    """
    df = derive(df).reset_index(drop=True)
    pos = lambda c: df[c].astype(float).to_numpy() if c in df else np.full(len(df), np.nan)  # noqa: E731
    y = df["log_cost"].astype(float).to_numpy()
    df["h_cust_kind_garment_last"] = _prior(df, ["customer_id", "fabric_kind", "garment_type"], y, "last")
    df["h_job_last_cost"] = _prior(df, ["job_id"], y, "last") if "job_id" in df else np.nan
    df["h_garment_med_trims"] = _prior(df, ["garment_type"], np.log1p(pos("trims_cost_idx")), "median")
    df["h_vendor_garment_med_print"] = _prior(df, ["deco_vendor_id", "garment_type"],
                                              np.log1p(pos("print_cost_idx")), "median")
    fab = pos("fabric_cost_idx")
    fab_vs_est = np.log(np.where(fab > 0, fab, np.nan)) - df["log_fabric_cost_est"].astype(float).to_numpy()
    df["h_kind_fabric_vs_est"] = _prior(df, ["fabric_kind"], fab_vs_est, "median")
    n_prior, med_prior, last_same = [], [], []
    hist: dict[str, list[float]] = {}
    last: dict[tuple, float] = {}
    for c, g, y in zip(df["customer_id"], df["garment_type"], df["log_cost"]):
        h = hist.get(c, [])
        n_prior.append(len(h))
        med_prior.append(float(np.median(h)) if h else np.nan)
        last_same.append(last.get((c, g), np.nan))
        if c != "UNKNOWN" and y == y:  # skip unknown customers and orders without a known cost
            hist.setdefault(c, []).append(y)
            last[(c, g)] = y
    df["cust_n_prior"] = n_prior
    df["log_cust_n_prior"] = np.log1p(n_prior)
    df["cust_prior_med"] = med_prior
    df["cust_garment_last"] = last_same
    return df


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Columns built from others: fabric type (catalog code, else the text's fabric family) and log labour."""
    df = df.copy()
    for c in FABRIC_CAT + ["fabric_colour"]:
        if c not in df:
            df[c] = ""
    for c in FABRIC_NUM + ["labour_cost_idx"]:
        if c not in df:
            df[c] = np.nan
    ft = df["fabric_type"].fillna("").astype(str)
    fam = df["fabric_family"].fillna("unknown").astype(str) if "fabric_family" in df else "unknown"
    df["fabric_kind"] = ft.where(ft != "", "family:" + fam)
    df["fabric_colour"] = df["fabric_colour"].replace("", "unknown").fillna("unknown")
    df["log_labour"] = np.log(df["labour_cost_idx"].astype(float))
    if "qty" in df:
        df["qty_band"] = qty_band(df["qty"].astype(float))
    if "job_id" in df:
        df["job_id"] = df["job_id"].fillna("UNKNOWN")
    return df


def fit_levels(train: pd.DataFrame) -> dict[str, list[str]]:
    """Category levels kept (seen >= MIN_COUNT times in training)."""
    train = derive(train)
    levels = {}
    for c in CAT_COLS:
        if c not in train:
            levels[c] = ["OTHER"]
            continue
        vc = train[c].fillna("").astype(str).value_counts()
        levels[c] = sorted(vc[vc >= MIN_COUNT].index.tolist()) + ["OTHER"]
    return levels


def design(df: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Model matrix with pandas categoricals (rare / unseen values -> OTHER)."""
    X = pd.DataFrame(index=df.index)
    df = derive(df)
    for c in CAT_COLS:
        v = df[c].fillna("").astype(str)
        v = v.where(v.isin(levels[c]), "OTHER")
        X[c] = pd.Categorical(v, categories=levels[c])
    X["log_qty"] = np.log(df["qty"].astype(float))
    for c in NUM_COLS:
        if c != "log_qty":
            X[c] = df[c].astype(float)
    return X
