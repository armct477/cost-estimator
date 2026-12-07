"""Step 3: train the cost models and evaluate them on orders the models never saw.

Task   : predict cost per piece (log scale) for a new order at quoting time.
Split  : train = 2024-2025 orders (Thai years 2567-2568); test = 2026 orders (2569), held out
         and touched once. Hyper-parameters are chosen with time-ordered CV inside training.
Main model: gradient-boosted trees on 8 quote inputs (customer, quantity, fabric price, colour,
         weight and type, print/embroidery vendor, sewing labour cost per piece).
Compare: four non-AI baselines (lookup table, last similar order, fabric share, costing formula),
         a linear model, and trees that read the garment description instead of the labour cost.

Usage: python src/train_eval.py  -> results/metrics.json, results/test_predictions.csv,
                                     docs/assets/*.png, models/cost_model.joblib
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASSETS, LLM_FEATURES, MODELS, ORDERS_PUBLIC, REGEX_FEATURES, RESULTS  # noqa: E402
from features import (CAT_COLS, FABRIC_CAT, FABRIC_NUM, NEW_COLS, NUM_COLS, QUOTE_CAT, QUOTE_NUM,  # noqa: E402
                      SEARCH_CAT, SEARCH_NUM, SEARCH_PARAMS, add_history, design, fit_levels, qty_band)

FABRIC_FEATURES = ORDERS_PUBLIC.parent / "features_fabric.csv"
FABRIC_LOOKUP = ORDERS_PUBLIC.parent / "private" / "fabric_lookup.json"
from schema import BOOL_FIELDS, CATEGORICAL_FIELDS  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
TEST_YEAR = 2026
SEED = 561
TEXT_COLS = CATEGORICAL_FIELDS + ["fabric_code"] + BOOL_FIELDS + ["cust_garment_last"]

# Chart palette (reference data-viz palette, light mode)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a3a3a3"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


# ----------------------------------------------------------------------------- data
def load(feature_file: Path) -> pd.DataFrame:
    orders = pd.read_csv(ORDERS_PUBLIC)
    orders = orders[orders["exclude_reason"].isna()].drop(columns="exclude_reason")
    feats = pd.read_csv(feature_file)
    df = orders.merge(feats, on="order_id", how="left", validate="1:1")
    df["fabric_code"] = df["fabric_code"].fillna("")
    for b in BOOL_FIELDS:
        df[b] = df[b].astype(str).str.lower().eq("true").astype(int)
    if FABRIC_FEATURES.exists():
        fab = pd.read_csv(FABRIC_FEATURES).drop(columns="fabric_map_method")
        df = df.merge(fab, on="order_id", how="left", validate="1:1")
        df["log_fabric_price"] = np.log(df["fabric_price_idx"])
        df["log_fabric_cost_est"] = np.log(df["fabric_cost_est_idx"])
        df[FABRIC_CAT] = df[FABRIC_CAT].fillna("")
    df["log_cost"] = np.log(df["unit_cost_idx"])
    df = df.sort_values("order_id").reset_index(drop=True)  # order_id is chronological
    return add_history(df)


# ----------------------------------------------------------------------------- metrics
def metrics(y_true_cost: np.ndarray, y_pred_cost: np.ndarray, qty: np.ndarray) -> dict:
    ape = np.abs(y_pred_cost - y_true_cost) / y_true_cost
    under = (y_pred_cost - y_true_cost) / y_true_cost < -0.10
    value = y_true_cost * qty
    return {
        "MAPE": float(ape.mean()),
        "MdAPE": float(np.median(ape)),
        "within_5pct": float((ape <= 0.05).mean()),
        "within_10pct": float((ape <= 0.10).mean()),
        "within_20pct": float((ape <= 0.20).mean()),
        "under_by_10pct_plus": float(under.mean()),  # quotes that would be priced on too low a cost
        "value_weighted_APE": float((ape * value).sum() / value.sum()),
    }


def paired_bootstrap(ape_a: np.ndarray, ape_b: np.ndarray, n: int = 5000) -> dict:
    """95% CI for MAPE(a) - MAPE(b) on the test set, resampling orders."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ape_a), size=(n, len(ape_a)))
    d = ape_a[idx].mean(1) - ape_b[idx].mean(1)
    return {"diff": float(ape_a.mean() - ape_b.mean()), "ci95": [float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5))], "p_a_not_better": float((d >= 0).mean())}


def share_bootstrap(ape_a: np.ndarray, ape_b: np.ndarray, tol: float, n: int = 5000) -> dict:
    """95% CI for [share of orders within tol](a) - (b), resampling orders."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ape_a), size=(n, len(ape_a)))
    d = (ape_a[idx] <= tol).mean(1) - (ape_b[idx] <= tol).mean(1)
    return {"diff": float((ape_a <= tol).mean() - (ape_b <= tol).mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


# ----------------------------------------------------------------------------- baselines (non-AI)
def baseline_lookup(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median cost per piece for the same garment type and quantity band (a price-list style table)."""
    tr, te = train.assign(qb=qty_band(train["qty"])), test.assign(qb=qty_band(test["qty"]))
    cell = tr.groupby(["garment_type", "qb"])["log_cost"].median()
    garment = tr.groupby("garment_type")["log_cost"].median()
    overall = tr["log_cost"].median()
    out = [cell.get((g, q), garment.get(g, overall)) for g, q in zip(te["garment_type"], te["qb"])]
    return np.array(out)


def baseline_fabric_share(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Costing-sheet rule using the new data: estimated fabric cost per piece (catalog price x typical
    usage) divided by the usual fabric share of total cost for that garment type."""
    look = baseline_lookup(train, test)
    if "log_fabric_cost_est" not in test:
        return look
    share = (train["log_fabric_cost_est"] - train["log_cost"]).groupby(train["garment_type"]).median()
    overall = (train["log_fabric_cost_est"] - train["log_cost"]).median()
    est = test["log_fabric_cost_est"].to_numpy() - test["garment_type"].map(share).fillna(overall).to_numpy()
    return np.where(np.isnan(est), look, est)


def baseline_costing_formula(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a costing clerk can do in Excel with the same quote inputs: fabric-cost estimate (catalog
    price x typical usage) + sewing labour + the usual remaining cost per piece (print, trims) for that
    garment type and decoration vendor in 2024-25."""
    def rest(d):
        return np.exp(d["log_cost"]) - np.exp(d["log_fabric_cost_est"]).fillna(0) - d["labour_cost_idx"].fillna(0)
    tr = train.assign(rest=rest(train), has_fab=train["log_fabric_cost_est"].notna())
    cell = tr.groupby(["garment_type", "deco_vendor_id", "has_fab"])["rest"].median()
    garment = tr.groupby(["garment_type", "has_fab"])["rest"].median()
    overall = tr.groupby("has_fab")["rest"].median()
    hf = test["log_fabric_cost_est"].notna()
    r = [cell.get((g, d, h), garment.get((g, h), overall[h]))
         for g, d, h in zip(test["garment_type"], test["deco_vendor_id"], hf)]
    est = (np.exp(test["log_fabric_cost_est"]).fillna(0) + test["labour_cost_idx"].fillna(0) + np.array(r)).to_numpy()
    return np.log(np.maximum(est, 1e-3))


def baseline_last_order(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a salesperson often does: reuse the cost of this customer's last order of the same
    garment; if there is none, use the lookup table."""
    look = baseline_lookup(train, test)
    last = test["cust_garment_last"].to_numpy()
    return np.where(np.isnan(last), look, last)


# ----------------------------------------------------------------------------- models
def ridge_pipeline(alpha: float, cat_cols: list[str], num_cols: list[str]):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num_cols),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


def to_str(X: pd.DataFrame, cat_cols) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return X


HGB_GRID = {
    "learning_rate": [0.04, 0.08],
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [10, 25],
    "l2_regularization": [0.0, 1.0],
}


def hgb(params: dict, loss: str = "squared_error", quantile: float | None = None):
    kw = dict(categorical_features="from_dtype", max_iter=400, random_state=SEED, loss=loss)
    kw.update(params)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def time_cv_score(make_model, X: pd.DataFrame, y: np.ndarray, n_splits: int = 4) -> float:
    """Mean MAPE (on cost scale) across expanding-window, time-ordered folds."""
    scores = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = make_model().fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[va])
        scores.append(np.mean(np.abs(np.exp(p) - np.exp(y[va])) / np.exp(y[va])))
    return float(np.mean(scores))


def fit_family(train: pd.DataFrame, test: pd.DataFrame, use_text: bool = True, use_fabric: bool = False,
               cols: tuple[list[str], list[str]] | None = None, params: dict | None = None) -> dict:
    if cols:  # an explicit input set, e.g. the 8 quote inputs
        cat_cols, num_cols = cols
    else:     # garment-text models: description, suppliers, history (+ fabric prices)
        drop = set(NEW_COLS) | (set() if use_text else set(TEXT_COLS))
        if not use_fabric:
            drop |= set(FABRIC_CAT + FABRIC_NUM)
        cat_cols = [c for c in CAT_COLS if c not in drop]
        num_cols = [c for c in NUM_COLS if c not in drop]
    levels = fit_levels(train)
    Xtr, Xte = design(train, levels)[cat_cols + num_cols], design(test, levels)[cat_cols + num_cols]
    ytr = train["log_cost"].to_numpy()

    # Ridge: choose alpha by time-ordered CV
    alphas = [0.3, 1, 3, 10, 30]
    cv_r = {a: time_cv_score(lambda a=a: ridge_pipeline(a, cat_cols, num_cols), to_str(Xtr, cat_cols), ytr)
            for a in alphas}
    a_best = min(cv_r, key=cv_r.get)
    ridge = ridge_pipeline(a_best, cat_cols, num_cols).fit(to_str(Xtr, cat_cols), ytr)

    # Gradient-boosted trees: small grid by time-ordered CV
    grid = [params] if params else [dict(zip(HGB_GRID, v)) for v in itertools.product(*HGB_GRID.values())]
    cv_h = [(time_cv_score(lambda p=p: hgb(p), Xtr, ytr), p) for p in grid]
    cv_best, p_best = min(cv_h, key=lambda t: t[0])
    tree = hgb(p_best).fit(Xtr, ytr)

    return {
        "levels": levels, "cat_cols": cat_cols, "num_cols": num_cols, "Xte": Xte, "Xtr": Xtr,
        "ridge": ridge, "ridge_alpha": a_best, "ridge_cv_MAPE": cv_r[a_best],
        "tree": tree, "tree_params": p_best, "tree_cv_MAPE": cv_best,
        "pred_ridge": ridge.predict(to_str(Xte, cat_cols)), "pred_tree": tree.predict(Xte),
    }


# ----------------------------------------------------------------------------- main
def main() -> None:
    feature_sets = {"keyword_rules": REGEX_FEATURES}
    if LLM_FEATURES.exists():
        feature_sets["claude"] = LLM_FEATURES
    data = {k: load(v) for k, v in feature_sets.items()}

    # Baselines always use the keyword-rule garment type: they are the non-AI reference.
    base = data["keyword_rules"]
    train_b, test_b = base[base.year_ad < TEST_YEAR], base[base.year_ad == TEST_YEAR]
    y_cost = test_b["unit_cost_idx"].to_numpy()
    qty = test_b["qty"].to_numpy()
    print(f"train orders: {len(train_b)} (2024-2025) | test orders: {len(test_b)} (2026)")

    has_fabric = FABRIC_FEATURES.exists()
    baselines = ["Baseline: lookup table", "Baseline: last similar order"]
    preds = {
        "Baseline: lookup table": np.exp(baseline_lookup(train_b, test_b)),
        "Baseline: last similar order": np.exp(baseline_last_order(train_b, test_b)),
    }
    if has_fabric:
        baselines.append("Baseline: fabric estimate ÷ fabric share")
        preds[baselines[-1]] = np.exp(baseline_fabric_share(train_b, test_b))
        baselines.append("Baseline: costing formula")
        preds[baselines[-1]] = np.exp(baseline_costing_formula(train_b, test_b))

    # (text source, fabric data) variants
    variants = [("no_text", False)] + [(k, False) for k in data]
    if has_fabric:
        variants += [("no_text", True)] + [(k, True) for k in data]
    names = {"no_text": "no text", "keyword_rules": "keyword rules", "claude": "Claude"}
    fits, labels = {}, {}
    for src, fab in variants:
        df = data["keyword_rules" if src == "no_text" else src]
        tr, te = df[df.year_ad < TEST_YEAR], df[df.year_ad == TEST_YEAR]
        assert (te["order_id"].to_numpy() == test_b["order_id"].to_numpy()).all()
        key = src + ("+fabric" if fab else "")
        if src == "no_text":
            label = "no text, fabric prices" if fab else "no text features"
            label = f"{{}}, {label}"
        else:
            label = f"{{}} + {names[src]} features" + (" + fabric prices" if fab else "")
        fits[key] = fit_family(tr, te, use_text=src != "no_text", use_fabric=fab)
        fits[key]["source"] = "keyword_rules" if src == "no_text" else src
        labels[key] = label
        preds[label.format("Ridge")] = np.exp(fits[key]["pred_ridge"])
        preds[label.format("Trees")] = np.exp(fits[key]["pred_tree"])
        print(f"  fitted {label.format('Trees')}: CV MAPE {fits[key]['tree_cv_MAPE']:.3f}")

    # The main model: 8 quote inputs, with and without the sewing labour cost
    if has_fabric:
        tr, te = base[base.year_ad < TEST_YEAR], base[base.year_ad == TEST_YEAR]
        for key, label, num in [("quote8", "{}, 8 quote inputs", QUOTE_NUM),
                                ("quote7", "{}, 7 quote inputs (no labour cost)",
                                 [c for c in QUOTE_NUM if c != "log_labour"])]:
            fits[key] = fit_family(tr, te, cols=(QUOTE_CAT, num))
            fits[key]["source"] = "keyword_rules"
            labels[key] = label
            preds[label.format("Ridge")] = np.exp(fits[key]["pred_ridge"])
            preds[label.format("Trees")] = np.exp(fits[key]["pred_tree"])
            print(f"  fitted {label.format('Trees')}: CV MAPE {fits[key]['tree_cv_MAPE']:.3f}")
        # The input set and settings found by the feature search (scripts/feature_search.py), which
        # selected them by time-ordered CV inside 2024-25 only. This is the main model.
        fits["search"] = fit_family(tr, te, cols=(SEARCH_CAT, SEARCH_NUM), params=SEARCH_PARAMS)
        fits["search"]["source"] = "keyword_rules"
        labels["search"] = "{}, 23 inputs (quote + description + history)"
        preds[labels["search"].format("Ridge")] = np.exp(fits["search"]["pred_ridge"])
        preds[labels["search"].format("Trees")] = np.exp(fits["search"]["pred_tree"])
        print(f"  fitted search model: CV MAPE {fits['search']['tree_cv_MAPE']:.3f}")

    results = {m: metrics(y_cost, p, qty) for m, p in preds.items()}
    table = pd.DataFrame(results).T.sort_values("MAPE")
    print(table.round(3).to_string())

    # Best ML model (by CV inside training, not by test score, to keep the test set honest)
    best_key = "search" if "search" in fits else min(fits, key=lambda k: fits[k]["tree_cv_MAPE"])
    best_label = labels[best_key].format("Trees")
    best_fit = fits[best_key]
    best_base = min(baselines, key=lambda k: results[k]["MAPE"])
    ape = {k: np.abs(p - y_cost) / y_cost for k, p in preds.items()}
    comparisons = {
        f"{best_label} vs {best_base}": paired_bootstrap(ape[best_label], ape[best_base]),
        f"{best_label} vs Trees, no text features": paired_bootstrap(ape[best_label], ape["Trees, no text features"]),
        f"{best_label} vs Trees + keyword rules features": paired_bootstrap(
            ape[best_label], ape["Trees + keyword rules features"]),
        f"{best_label} vs Ridge + same features": paired_bootstrap(
            ape[best_label], ape[best_label.replace("Trees", "Ridge")]),
    }
    within_vs_baseline = {b: {f"within_{int(t * 100)}pct": share_bootstrap(ape[best_label], ape[b], t)
                              for t in (0.05, 0.10, 0.20)} for b in baselines}
    if "keyword_rules+fabric" in fits:
        comparisons["fabric prices added (Trees + keyword rules)"] = paired_bootstrap(
            ape["Trees + keyword rules features + fabric prices"], ape["Trees + keyword rules features"])
        comparisons["fabric prices added (Trees, no text)"] = paired_bootstrap(
            ape["Trees, no text, fabric prices"], ape["Trees, no text features"])
    if "quote8" in fits:
        comparisons["labour cost added (8 vs 7 quote inputs)"] = paired_bootstrap(
            ape["Trees, 8 quote inputs"], ape["Trees, 7 quote inputs (no labour cost)"])
        comparisons["8 quote inputs vs garment description + fabric prices"] = paired_bootstrap(
            ape["Trees, 8 quote inputs"], ape["Trees + keyword rules features + fabric prices"])
        comparisons["search model vs 8 quote inputs"] = paired_bootstrap(ape[best_label], ape["Trees, 8 quote inputs"])
        comparisons["search model vs costing formula"] = paired_bootstrap(ape[best_label], ape["Baseline: costing formula"])
    if "claude" in fits:
        comparisons["Trees + Claude vs Trees + keyword rules"] = paired_bootstrap(
            ape["Trees + Claude features"], ape["Trees + keyword rules features"])

    # 80% prediction interval: quantile trees, then conformal calibration (CQR) on the last
    # six months of training data, because raw quantile trees are usually over-confident.
    best_data = data[best_fit["source"]]
    test_best = best_data[best_data.year_ad == TEST_YEAR]
    train_best = best_data[best_data.year_ad < TEST_YEAR]
    params = best_fit["tree_params"]
    is_cal = ((train_best["year_ad"] == TEST_YEAR - 1) & (train_best["month"] >= 7)).to_numpy()
    Xp, Xc = best_fit["Xtr"][~is_cal], best_fit["Xtr"][is_cal]
    yp, yc = train_best["log_cost"].to_numpy()[~is_cal], train_best["log_cost"].to_numpy()[is_cal]
    lo_p = hgb(params, "quantile", 0.10).fit(Xp, yp)
    hi_p = hgb(params, "quantile", 0.90).fit(Xp, yp)
    score = np.maximum(lo_p.predict(Xc) - yc, yc - hi_p.predict(Xc))
    q_hat = float(np.quantile(score, min(1.0, 0.80 * (1 + 1 / len(score)))))
    lo = hgb(params, "quantile", 0.10).fit(best_fit["Xtr"], train_best["log_cost"])
    hi = hgb(params, "quantile", 0.90).fit(best_fit["Xtr"], train_best["log_cost"])
    raw_lo, raw_hi = lo.predict(best_fit["Xte"]), hi.predict(best_fit["Xte"])
    p_lo, p_hi = np.exp(raw_lo - q_hat), np.exp(raw_hi + q_hat)
    raw_cov = float(((y_cost >= np.exp(raw_lo)) & (y_cost <= np.exp(raw_hi))).mean())
    coverage = float(((y_cost >= p_lo) & (y_cost <= p_hi)).mean())
    width = float(np.median((p_hi - p_lo) / preds[best_label]))

    # Segment analysis: where does each approach fail?
    seg = test_b[["order_id", "garment_type", "qty", "cust_n_prior"]].copy()
    seg["qty_band"] = qty_band(seg["qty"])
    seg["customer"] = np.where(seg["cust_n_prior"] == 0, "new customer", "repeat customer")
    seg["ape_ml"], seg["ape_base"] = ape[best_label], ape[best_base]
    segments = {}
    for col in ["garment_type", "qty_band", "customer"]:
        g = seg.groupby(col).agg(n=("ape_ml", "size"), MdAPE_ml=("ape_ml", "median"),
                                 MdAPE_baseline=("ape_base", "median"), MAPE_ml=("ape_ml", "mean"))
        segments[col] = g.sort_values("n", ascending=False).round(4).reset_index().to_dict("records")

    # Which inputs matter? permutation importance on the test set
    imp = permutation_importance(best_fit["tree"], best_fit["Xte"], test_best["log_cost"].to_numpy(),
                                 n_repeats=20, random_state=SEED, scoring="neg_mean_absolute_error")
    importance = (pd.Series(imp.importances_mean, index=best_fit["Xte"].columns)
                  .sort_values(ascending=False).round(4))

    # Largest misses, for the "where it still fails" section (ids + attributes only)
    worst = seg.assign(actual=y_cost, predicted=preds[best_label]).sort_values("ape_ml", ascending=False)
    worst = worst.merge(test_best[["order_id", "fabric_family", "sleeve", "sublimation"]], on="order_id")

    # ---- save
    out_pred = test_b[["order_id", "garment_type", "qty"]].copy()
    out_pred["actual"] = y_cost
    for k, p in preds.items():
        out_pred[k] = np.round(p, 3)
    out_pred["interval_lo"], out_pred["interval_hi"] = np.round(p_lo, 3), np.round(p_hi, 3)
    out_pred.to_csv(RESULTS / "test_predictions.csv", index=False)

    summary = {
        "n_train": int(len(train_b)), "n_test": int(len(test_b)),
        "test_period": "Jan-May 2026", "train_period": "Jan 2024 - Dec 2025",
        "feature_sets": list(feature_sets),
        "results": results,
        "best_model": best_label, "best_baseline": best_base,
        "selection": "best tree model chosen by time-ordered CV MAPE inside training data",
        "cv": {k: {"ridge_alpha": f["ridge_alpha"], "ridge_cv_MAPE": f["ridge_cv_MAPE"],
                   "tree_params": f["tree_params"], "tree_cv_MAPE": f["tree_cv_MAPE"]} for k, f in fits.items()},
        "comparisons": comparisons,
        "within_vs_baselines": within_vs_baseline,
        "baselines": baselines,
        "interval_80": {"raw_quantile_coverage": raw_cov, "conformal_coverage": coverage,
                        "q_hat_log": q_hat, "median_relative_width": width},
        "segments": segments,
        "importance": importance.to_dict(),
        "worst_10": worst.head(10)[["order_id", "garment_type", "fabric_family", "qty", "customer",
                                    "actual", "predicted", "ape_ml"]].round(3).to_dict("records"),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["best_model", "best_baseline", "comparisons", "interval_80"]},
                     indent=2))

    make_figures(table, y_cost, preds[best_label], best_label, best_base, segments, importance)

    # ---- final model for predict.py: refit on ALL orders (train + test) with the chosen settings
    full = data[best_fit["source"]]
    levels = fit_levels(full)
    Xall = design(full, levels)[best_fit["cat_cols"] + best_fit["num_cols"]]
    bundle = {
        "feature_set": best_key, "levels": levels, "columns": list(Xall.columns),
        "model": hgb(best_fit["tree_params"]).fit(Xall, full["log_cost"]),
        "q_hat": q_hat,
        "lo": hgb(best_fit["tree_params"], "quantile", 0.10).fit(Xall, full["log_cost"]),
        "hi": hgb(best_fit["tree_params"], "quantile", 0.90).fit(Xall, full["log_cost"]),
        "history": full[["order_id", "customer_id", "garment_type", "job_id", "deco_vendor_id", "fabric_type",
                          "fabric_family", "log_fabric_cost_est", "fabric_cost_idx", "print_cost_idx",
                          "trims_cost_idx", "log_cost"]],
        "train_qty_range": [float(full["qty"].min()), float(full["qty"].max())],
        "fabric_lookup": (json.loads(FABRIC_LOOKUP.read_text(encoding="utf-8"))
                          if "log_fabric_price" in Xall.columns and FABRIC_LOOKUP.exists() else None),
    }
    joblib.dump(bundle, MODELS / "cost_model.joblib")
    print("saved models/cost_model.joblib")


# ----------------------------------------------------------------------------- figures
def make_figures(table, y, p, best_label, best_base, segments, importance) -> None:
    # 1. model comparison (single measure, one hue; baselines in gray)
    t = table.sort_values("MAPE", ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(t) + 0.8))
    colors = [GRAY if k.startswith("Baseline") else BLUE for k in t.index]
    ax.barh(t.index[::-1], t["MAPE"][::-1] * 100, color=colors[::-1], height=0.62)
    for i, v in enumerate(t["MAPE"][::-1] * 100):
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Mean absolute % error on 2026 test orders (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Cost-per-piece error by approach", loc="left", color=INK, fontsize=12)
    fig.savefig(ASSETS / "fig_model_comparison.png")
    plt.close(fig)

    # 2. predicted vs actual
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(y, p, s=22, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.6)
    lim = [min(y.min(), p.min()) * 0.8, max(y.max(), p.max()) * 1.25]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.fill_between(lim, [l * 0.8 for l in lim], [l * 1.2 for l in lim], color=BLUE, alpha=0.07, lw=0)
    ax.text(0.03, 0.96, "dashed line = perfect prediction\nshaded band = within ±20%", transform=ax.transAxes,
            color=INK2, fontsize=8, va="top")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("Actual cost per piece (rescaled, log)")
    ax.set_ylabel("Predicted cost per piece (rescaled, log)")
    ax.set_title(f"{best_label}: 2026 test orders", loc="left", color=INK, fontsize=11)
    fig.savefig(ASSETS / "fig_pred_vs_actual.png")
    plt.close(fig)

    # 3. median error by garment type, model vs baseline (two series, direct legend)
    g = pd.DataFrame(segments["garment_type"])
    g = g[g["n"] >= 5].sort_values("n")
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(g) + 1))
    yy = np.arange(len(g))
    ax.barh(yy + 0.19, g["MdAPE_baseline"] * 100, height=0.36, color=GRAY, label=best_base,
            edgecolor="white", linewidth=1)
    ax.barh(yy - 0.19, g["MdAPE_ml"] * 100, height=0.36, color=BLUE, label=best_label,
            edgecolor="white", linewidth=1)
    ax.set_yticks(yy, [f"{a} (n={n})" for a, n in zip(g["garment_type"], g["n"])])
    ax.set_xlabel("Median absolute % error, 2026 test orders")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
    ax.set_title("Where the model helps, by garment type", loc="left", color=INK, fontsize=12, pad=26)
    fig.savefig(ASSETS / "fig_error_by_garment.png")
    plt.close(fig)

    # 4. permutation importance
    imp = importance[importance > 0].head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 0.36 * len(imp) + 0.9))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.set_xlabel("Increase in error (log-cost MAE) when the input is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title("Which inputs the model relies on", loc="left", color=INK, fontsize=12)
    fig.savefig(ASSETS / "fig_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
