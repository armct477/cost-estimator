"""Time-budgeted search over input sets, targets and tree settings for the cost-per-piece model.

Usage: python scripts/feature_search.py [seconds]   (default 7500)  -> results/feature_search/

Selection uses ONLY 2024-2025 orders (4-fold expanding-window CV). The 2026 orders are scored once,
at the end, for the finalists. Objective: share of orders within +-20% of actual cost (CV), MAPE as
tie-break. Every evaluated configuration is logged to log.jsonl.
"""
import itertools, json, os, random, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
OUT = os.path.join(ROOT, "results", "feature_search")
os.makedirs(OUT, exist_ok=True)
BUDGET_S = float(sys.argv[1]) if len(sys.argv) > 1 else 7500
T0 = time.time()
rng = random.Random(561)
sys.path.insert(0, ROOT + "/src")
from schema import BOOL_FIELDS  # noqa: E402

# ----------------------------------------------------------------------------- data
o = pd.read_csv(ROOT + "/data/orders_anonymized.csv")
o = o[o.exclude_reason.isna()].drop(columns="exclude_reason")
o = o.merge(pd.read_csv(ROOT + "/data/features_regex.csv"), on="order_id")
o = o.merge(pd.read_csv(ROOT + "/data/features_fabric.csv").drop(columns="fabric_map_method"), on="order_id", how="left")
for k in ["fabric", "print", "trims"]:
    o[f"pp_{k}"] = o[f"{k}_cost_idx"]               # actual component cost per piece: history use only
o = o.sort_values("order_id").reset_index(drop=True)
for b in BOOL_FIELDS:
    o[b] = o[b].astype(str).str.lower().eq("true").astype(int)

# ---- base features (known at quote time)
o["log_cost"] = np.log(o["unit_cost_idx"])
o["log_qty"] = np.log(o["qty"])
o["log_labour"] = np.log(o["labour_cost_idx"])
o["log_fabric_price"] = np.log(o["fabric_price_idx"])
o["log_fabric_cost_est"] = np.log(o["fabric_cost_est_idx"])
o["fabric_type"] = o["fabric_type"].fillna("")
o["fabric_kind"] = o["fabric_type"].where(o["fabric_type"] != "", "family:" + o["fabric_family"].astype(str))
o["fabric_unit"] = o["fabric_unit"].fillna("")
o["fabric_code"] = o["fabric_code"].fillna("")
o["qty_band"] = pd.cut(o["qty"], [0, 100, 300, 1000, 3000, np.inf], right=False).astype(str)
o["log_known"] = np.log(o["fabric_cost_est_idx"].fillna(0) + o["labour_cost_idx"].fillna(0)).replace(-np.inf, np.nan)
o["labour_share_of_known"] = o["labour_cost_idx"] / (o["fabric_cost_est_idx"] + o["labour_cost_idx"])

# ---- leakage-safe history features: each order sees strictly earlier orders only
def hist_feature(keys, value, how="median", name=None):
    """For each row, aggregate `value` over EARLIER rows with the same keys."""
    out = np.full(len(o), np.nan)
    for _, idx in o.groupby(keys, dropna=False).indices.items():
        idx = np.sort(idx)
        v = o.loc[idx, value].to_numpy()
        for j in range(1, len(idx)):
            prev = v[:j][~np.isnan(v[:j])]
            if len(prev):
                out[idx[j]] = np.median(prev) if how == "median" else prev[-1]
    o[name] = out

o["r_labour"] = o["log_cost"] - o["log_labour"]               # cost relative to labour
o["r_known"] = o["log_cost"] - o["log_known"]                 # cost relative to fabric est + labour
o["log_print_pp"] = np.log1p(o["pp_print"])
o["log_trims_pp"] = np.log1p(o["pp_trims"])
o["r_fabric_actual_vs_est"] = np.log(o["pp_fabric"].where(o["pp_fabric"] > 0)) - o["log_fabric_cost_est"]
o["log_fabric_pp"] = np.log(o["pp_fabric"].where(o["pp_fabric"] > 0))
o["log_rest_pp"] = np.log1p(np.maximum(o["unit_cost_idx"] - o["labour_cost_idx"].fillna(0), 0))

o["cust_n_prior"] = o.groupby("customer_id").cumcount()
o["h_cust_n"] = np.log1p(o["cust_n_prior"])
hist_feature(["customer_id"], "log_cost", "median", "h_cust_med_cost")
hist_feature(["customer_id", "garment_type"], "log_cost", "last", "h_cust_garment_last")
hist_feature(["customer_id"], "r_labour", "median", "h_cust_med_r_labour")
hist_feature(["customer_id", "garment_type"], "r_labour", "last", "h_cust_garment_last_r_labour")
hist_feature(["customer_id"], "r_known", "median", "h_cust_med_r_known")
hist_feature(["customer_id"], "log_print_pp", "median", "h_cust_med_print")
hist_feature(["customer_id"], "r_fabric_actual_vs_est", "median", "h_cust_fabric_vs_est")
hist_feature(["deco_vendor_id"], "log_print_pp", "median", "h_vendor_med_print")
hist_feature(["deco_vendor_id", "garment_type"], "log_print_pp", "median", "h_vendor_garment_med_print")
hist_feature(["garment_type", "deco_vendor_id"], "r_labour", "median", "h_garment_vendor_r_labour")
hist_feature(["garment_type"], "log_trims_pp", "median", "h_garment_med_trims")
hist_feature(["fabric_kind", "garment_type"], "log_fabric_pp", "median", "h_kind_garment_fabric_pp")
hist_feature(["fabric_kind"], "r_fabric_actual_vs_est", "median", "h_kind_fabric_vs_est")
hist_feature(["job_id"], "log_cost", "last", "h_job_last_cost")
hist_feature(["job_id"], "r_labour", "last", "h_job_last_r_labour")
hist_feature(["job_id"], "log_qty", "last", "h_job_last_log_qty")
o["h_job_qty_change"] = o["log_qty"] - o["h_job_last_log_qty"]
hist_feature(["customer_id", "fabric_kind", "garment_type"], "log_cost", "last", "h_cust_kind_garment_last")
hist_feature(["salesperson_id"], "r_known", "median", "h_sales_med_r_known")

CAT = ["customer_id", "salesperson_id", "fabric_supplier_id", "deco_vendor_id", "fabric_colour", "fabric_kind",
       "fabric_type", "fabric_unit", "garment_type", "sleeve", "collar", "fabric_family", "fabric_code", "qty_band"]
NUM = ["log_qty", "fabric_weight_g", "month", "log_fabric_price", "log_fabric_cost_est", "log_labour", "log_known",
       "labour_share_of_known", "h_cust_n", "h_cust_med_cost", "h_cust_garment_last", "h_cust_med_r_labour",
       "h_cust_garment_last_r_labour", "h_cust_med_r_known", "h_cust_med_print", "h_cust_fabric_vs_est",
       "h_vendor_med_print", "h_vendor_garment_med_print", "h_garment_vendor_r_labour", "h_garment_med_trims",
       "h_kind_garment_fabric_pp", "h_kind_fabric_vs_est", "h_job_last_cost", "h_job_last_r_labour",
       "h_job_qty_change", "h_cust_kind_garment_last", "h_sales_med_r_known"] + BOOL_FIELDS
POOL = CAT + NUM
EIGHT = ["customer_id", "log_qty", "log_fabric_price", "fabric_colour", "fabric_weight_g", "fabric_kind",
         "deco_vendor_id", "log_labour"]

TR = o[o.year_ad < 2026].reset_index(drop=True)
TE = o[o.year_ad == 2026].reset_index(drop=True)

# offsets for relative targets (missing parts filled with training medians by garment)
def offsets(d, ref):
    lab = d["log_labour"].fillna(d["garment_type"].map(ref.groupby("garment_type")["log_labour"].median())).fillna(ref["log_labour"].median())
    kn = d["log_known"].fillna(lab + np.log(2))
    return {"log": np.zeros(len(d)), "r_labour": lab.to_numpy(), "r_known": kn.to_numpy()}

def matrix(d, feats, levels):
    X = pd.DataFrame(index=d.index)
    for c in feats:
        if c in CAT:
            v = d[c].fillna("").astype(str)
            X[c] = pd.Categorical(v.where(v.isin(levels[c]), "OTHER"), categories=levels[c])
        else:
            X[c] = d[c].astype(float)
    return X

def fit_predict(tr, te, cfg):
    feats = cfg["feats"]
    levels = {}
    for c in feats:
        if c in CAT:
            vc = tr[c].fillna("").astype(str).value_counts()
            levels[c] = sorted(vc[vc >= cfg.get("min_count", 5)].index.tolist()) + ["OTHER"]
    otr, ote = offsets(tr, tr)[cfg["target"]], offsets(te, tr)[cfg["target"]]
    y = tr["log_cost"].to_numpy() - otr
    p = cfg["params"]
    m = HistGradientBoostingRegressor(loss=p["loss"], learning_rate=p["lr"], max_iter=p["iters"],
                                      max_leaf_nodes=p["leaves"], min_samples_leaf=p["min_leaf"],
                                      l2_regularization=p["l2"], categorical_features="from_dtype",
                                      random_state=561)
    m.fit(matrix(tr, feats, levels), y)
    return np.exp(m.predict(matrix(te, feats, levels)) + ote)

def scores(pred, actual):
    a = np.abs(pred - actual) / actual
    return {"MAPE": float(a.mean()), "MdAPE": float(np.median(a)), "w5": float((a <= .05).mean()),
            "w10": float((a <= .10).mean()), "w20": float((a <= .20).mean())}

FOLDS = []
n = len(TR)
for k in range(1, 5):          # expanding window: train on first k/5, validate on next 1/5
    a, b = int(n * k / 5), int(n * (k + 1) / 5)
    FOLDS.append((np.arange(a), np.arange(a, b)))

def cv(cfg):
    preds, acts = [], []
    for tr_i, va_i in FOLDS:
        preds.append(fit_predict(TR.iloc[tr_i], TR.iloc[va_i], cfg)); acts.append(TR["unit_cost_idx"].to_numpy()[va_i])
    s = scores(np.concatenate(preds), np.concatenate(acts))
    return {**cfg, "cv": s}

DEFAULT = {"loss": "squared_error", "lr": 0.05, "iters": 300, "leaves": 15, "min_leaf": 20, "l2": 1.0}
PGRID = {"loss": ["squared_error", "absolute_error"], "lr": [0.03, 0.05, 0.08], "iters": [200, 300, 500],
         "leaves": [7, 15, 31], "min_leaf": [10, 20, 40], "l2": [0.0, 1.0, 3.0]}
TARGETS = ["log", "r_labour", "r_known"]

def key(cfg):
    return json.dumps([sorted(cfg["feats"]), cfg["target"], cfg["params"]], sort_keys=True)

seen, results = {}, []
logf = open(os.path.join(OUT, "log.jsonl"), "a", encoding="utf-8")
POOLX = Parallel(n_jobs=22, backend="loky")

def objective(r):
    return r["cv"]["w20"] - 0.25 * r["cv"]["MAPE"]   # within-20% first; MAPE breaks ties / punishes big misses

def run(cfgs):
    cfgs = [c for c in cfgs if key(c) not in seen]
    if not cfgs:
        return []
    out = POOLX(delayed(cv)(c) for c in cfgs)
    for r in out:
        r["elapsed_min"] = round((time.time() - T0) / 60, 1)
        seen[key(r)] = r; results.append(r)
        logf.write(json.dumps(r) + "\n")
    logf.flush()
    return out

def best(k=1, pool=None):
    pool = pool if pool is not None else results
    return sorted(pool, key=objective, reverse=True)[:k]

def status(tag):
    b = best()[0]
    msg = (f"[{(time.time()-T0)/60:6.1f} min] {tag:28s} evaluated {len(results):5d} | best CV within20 {b['cv']['w20']:.3f} "
           f"within10 {b['cv']['w10']:.3f} MAPE {b['cv']['MAPE']:.3f} | target {b['target']} | {len(b['feats'])} inputs")
    print(msg, flush=True)
    open(os.path.join(OUT, "progress.txt"), "a", encoding="utf-8").write(msg + "\n")

def left():
    return BUDGET_S - (time.time() - T0)

# ---- phase 1: reference points
ref = []
for t in TARGETS:
    ref += [{"feats": EIGHT, "target": t, "params": DEFAULT}, {"feats": POOL, "target": t, "params": DEFAULT}]
run(ref); status("phase 1 reference")

# ---- phase 2: greedy forward selection from the 8 inputs, then backward elimination, per target
for t in TARGETS:
    cur = {"feats": list(EIGHT), "target": t, "params": DEFAULT}
    cur = seen[key(cur)]
    while left() > BUDGET_S * 0.45:
        cand = [{"feats": cur["feats"] + [f], "target": t, "params": DEFAULT} for f in POOL if f not in cur["feats"]]
        run(cand)
        top = best(1, [seen[key(c)] for c in cand])[0]
        if objective(top) <= objective(cur) + 0.002:
            break
        cur = top
    status(f"forward done ({t})")
    while left() > BUDGET_S * 0.45 and len(cur["feats"]) > 3:
        cand = [{"feats": [g for g in cur["feats"] if g != f], "target": t, "params": DEFAULT} for f in cur["feats"]]
        run(cand)
        top = best(1, [seen[key(c)] for c in cand])[0]
        if objective(top) < objective(cur) - 0.001:
            break
        cur = top
    status(f"backward done ({t})")

# ---- phase 3: evolutionary search over inputs, target and tree settings until the budget runs out
def mutate(cfg):
    feats, params, t = list(cfg["feats"]), dict(cfg["params"]), cfg["target"]
    for _ in range(rng.choice([1, 1, 2, 3])):
        move = rng.random()
        if move < 0.35:
            add = [f for f in POOL if f not in feats]
            if add: feats.append(rng.choice(add))
        elif move < 0.65 and len(feats) > 3:
            feats.remove(rng.choice(feats))
        elif move < 0.9:
            k = rng.choice(list(PGRID)); params[k] = rng.choice(PGRID[k])
        else:
            t = rng.choice(TARGETS)
    return {"feats": feats, "target": t, "params": params}

gen = 0
while left() > 600:
    parents = best(12)
    kids = [mutate(rng.choice(parents)) for _ in range(44)]
    run(kids); gen += 1
    if gen % 5 == 0:
        status(f"evolution gen {gen}")
status("search finished")

# ---- final: finalists scored ONCE on the 2026 test orders
fin, used = [], set()
for r in best(400):
    sig = (tuple(sorted(r["feats"])), r["target"])
    if sig in used: continue
    used.add(sig); fin.append(r)
    if len(fin) == 10: break
y = TE["unit_cost_idx"].to_numpy()
report, preds = [], []
for r in fin:
    p = fit_predict(TR, TE, r); preds.append(p)
    report.append({"feats": r["feats"], "target": r["target"], "params": r["params"], "cv": r["cv"], "test": scores(p, y)})
ens = np.exp(np.mean(np.log(preds[:5]), axis=0))
eight = fit_predict(TR, TE, {"feats": EIGHT, "target": "log", "params": DEFAULT})
summary = {"evaluated": len(results), "minutes": round((time.time() - T0) / 60, 1),
           "eight_inputs_test": scores(eight, y), "eight_inputs_cv": seen[key({"feats": EIGHT, "target": "log", "params": DEFAULT})]["cv"],
           "ensemble_top5_test": scores(ens, y), "finalists": report}
json.dump(summary, open(os.path.join(OUT, "final.json"), "w", encoding="utf-8"), indent=1)
pd.DataFrame({"order_id": TE["order_id"], "actual": y, "best": preds[0], "ensemble": ens}).to_csv(os.path.join(OUT, "test_preds.csv"), index=False)
print(json.dumps({k: summary[k] for k in ["evaluated", "minutes", "eight_inputs_test", "ensemble_top5_test"]}, indent=1))
for r in report[:5]:
    print(r["target"], len(r["feats"]), "CV", {k: round(v, 3) for k, v in r["cv"].items()}, "TEST", {k: round(v, 3) for k, v in r["test"].items()})
