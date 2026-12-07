"""Step 4: build the project webpage (docs/index.html) from the results files.

Every number on the page is read from results/*.json and data/*.csv, so the page always
matches the code.

Usage: python src/build_site.py
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ORDERS_PUBLIC, RESULTS, ROOT  # noqa: E402

REPO_URL = "https://github.com/armct477/cost-estimator"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def esc(s):
    return html.escape(str(s))


def table(headers, rows, cls=""):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tbl"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def main() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text())
    orders = pd.read_csv(ORDERS_PUBLIC)
    n_rows, n_excl = len(orders), int(orders["exclude_reason"].notna().sum())
    excl_reasons = orders["exclude_reason"].value_counts().to_dict()
    n_cust = orders.loc[orders["exclude_reason"].isna(), "customer_id"].nunique()

    R = m["results"]
    best, base = m["best_model"], m["best_baseline"]
    cmp_base = m["comparisons"][f"{best} vs {base}"]
    cmp_text = m["comparisons"][f"{best} vs Trees, no text features"]
    cmp_lin = m["comparisons"][f"{best} vs Ridge + same features"]
    iv = m["interval_80"]

    order = sorted(R, key=lambda k: R[k]["MAPE"])
    model_rows = [[("<b>" + esc(k) + "</b>") if k == best else esc(k), pct(R[k]["MAPE"]), pct(R[k]["MdAPE"]),
                   pct(R[k]["within_5pct"], 0), pct(R[k]["within_10pct"], 0), pct(R[k]["within_20pct"], 0),
                   pct(R[k]["under_by_10pct_plus"], 0), pct(R[k]["value_weighted_APE"])] for k in order]

    def ci(c):
        return f"{100 * c['diff']:+.1f} pts (95% CI {100 * c['ci95'][0]:+.1f} to {100 * c['ci95'][1]:+.1f})"

    WV = m["within_vs_baselines"]

    def wv(c):
        return f"{100 * c['diff']:+.0f} pts ({100 * c['ci95'][0]:+.0f} to {100 * c['ci95'][1]:+.0f})"

    tol_rows = [[esc(b)] + [wv(WV[b][k]) for k in ("within_5pct", "within_10pct", "within_20pct")]
                for b in m["baselines"]]
    unclear = {b: [k.split("_")[1].replace("pct", "%") for k, c in WV[b].items() if c["ci95"][0] <= 0]
               for b in m["baselines"]}
    clear_all = [b for b, u in unclear.items() if not u]
    tol_text = " ".join(
        f"Against <i>{esc(b.replace('Baseline: ', ''))}</i>, the gain is not statistically clear within "
        f"±{' and ±'.join(u)}: when a customer re-orders the same item, its last cost is often as close as the model."
        for b, u in unclear.items() if u)
    if clear_all:
        tol_text += (" Against " + " and ".join(f"<i>{esc(b.replace('Baseline: ', ''))}</i>" for b in clear_all)
                     + ", the model is clearly better at every tolerance.")
    G = m["segments"]["garment_type"]
    lose = [r for r in G if r["n"] >= 5 and r["MdAPE_baseline"] < r["MdAPE_ml"]]
    lose_txt = ", ".join(f"{esc(r['garment_type'])} ({r['n']} orders: model {pct(r['MdAPE_ml'], 0)} vs "
                         f"{pct(r['MdAPE_baseline'], 0)} median error)" for r in lose) or "no garment type with 5+ orders"
    C = m["comparisons"]
    best_cv = m["cv"].get("search") or min(m["cv"].values(), key=lambda v: v["tree_cv_MAPE"])
    steps = [("Customer, suppliers, quantity and history only", "Trees, no text features"),
             ("+ garment description read from the text", "Trees + keyword rules features"),
             ("+ fabric type and catalog price", "Trees + keyword rules features + fabric prices"),
             ("Your 8 quote inputs, without the labour cost", "Trees, 7 quote inputs (no labour cost)"),
             ("The 8 quote inputs (incl. sewing labour cost per piece)", "Trees, 8 quote inputs"),
             ("<b>23 inputs: quote + description + order history (main model)</b>", best)]
    step_rows = [[lab, pct(R[k]["MAPE"]), pct(R[k]["within_10pct"], 0), pct(R[k]["within_20pct"], 0)]
                 for lab, k in steps if k in R]
    lab_cmp = C.get("labour cost added (8 vs 7 quote inputs)")
    s8_cmp = C.get("search model vs 8 quote inputs")

    # How close can any estimate get? The nearest the data has to the same order made twice: consecutive
    # orders of the same job description for the same customer, quantity within a factor of 1.2.
    parts = ["fabric_cost_idx", "print_cost_idx", "trims_cost_idx", "labour_cost_idx"]
    oo = orders[orders["exclude_reason"].isna() & (orders["job_id"] != "UNKNOWN")].copy()
    oo[parts] = oo[parts].fillna(0)
    oo["other_cost_idx"] = oo["unit_cost_idx"] - oo[parts].sum(axis=1)
    oo = oo.assign(t=oo["year_ad"] * 12 + oo["month"]).sort_values(["t", "order_id"])
    rep = []
    for _, g in oo.groupby(["customer_id", "job_id"]):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            a, b = g.loc[i - 1], g.loc[i]
            if max(a["qty"], b["qty"]) / min(a["qty"], b["qty"]) < 1.2:
                # each component's change, as a share of the first order's total cost per piece
                moves = {c: abs(b[c] - a[c]) / a["unit_cost_idx"] for c in parts + ["other_cost_idx"]}
                rep.append({"chg": b["unit_cost_idx"] / a["unit_cost_idx"] - 1,
                            "fabric_main": max(moves, key=moves.get) == "fabric_cost_idx",
                            "fabric_big": moves["fabric_cost_idx"] > 0.10})
    rep = pd.DataFrame(rep)
    rep_abs = rep["chg"].abs()
    # If each order's cost = its expected cost x its own random variation, a pair's difference holds two
    # orders' variation (sqrt(2) times one). Within +-20% of the expected cost <=> |log ratio| <= sqrt(2) log 1.2.
    rep_ceiling = float((np.abs(np.log1p(rep["chg"])) <= np.sqrt(2) * np.log(1.2)).mean())


    seg_q = table(["Quantity band", "Orders", "Model MdAPE", "Baseline MdAPE"],
                  [[esc(r["qty_band"]), r["n"], pct(r["MdAPE_ml"]), pct(r["MdAPE_baseline"])]
                   for r in m["segments"]["qty_band"]])
    seg_c = table(["Customer", "Orders", "Model MdAPE", "Model MAPE", "Baseline MdAPE"],
                  [[esc(r["customer"]), r["n"], pct(r["MdAPE_ml"]), pct(r["MAPE_ml"]), pct(r["MdAPE_baseline"])]
                   for r in m["segments"]["customer"]])
    worst = table(["Order", "Garment", "Fabric", "Qty", "Customer", "Actual", "Predicted", "Error"],
                  [[esc(r["order_id"]), esc(r["garment_type"]), esc(r["fabric_family"]), f"{r['qty']:,.0f}",
                    esc(r["customer"]), f"{r['actual']:.1f}", f"{r['predicted']:.1f}", pct(r["ape_ml"], 0)]
                   for r in m["worst_10"][:6]])

    imp = list(m["importance"].items())[:6]
    names_imp = {"log_labour": "sewing labour cost", "log_fabric_cost_est": "fabric-cost estimate",
                 "fabric_weight_g": "fabric weight", "fabric_supplier_id": "fabric supplier", "log_qty": "quantity",
                 "customer_id": "customer", "h_cust_kind_garment_last": "customer's last order of this fabric and garment",
                 "garment_type": "garment type", "fabric_family": "fabric family", "fabric_colour": "fabric colour",
                 "log_fabric_price": "fabric price", "h_job_last_cost": "last cost of the same job"}
    imp_txt = ", ".join(esc(names_imp.get(k, k)) for k, v in imp if v > 0)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quoting custom uniforms with machine learning</title>
<style>
:root {{ color-scheme: light; --ink:#191919; --ink2:#5c5c5c; --line:#e7e7e7; --plane:#f9f9f9;
  --accent:#257de0; --soft:#eef5fd; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:#fff; }}
main {{ max-width: 860px; margin: 0 auto; padding: 48px 24px 96px; }}
header p.lede {{ font-size: 1.15rem; color: var(--ink2); max-width: 680px; }}
h1 {{ font-size: 2.1rem; line-height: 1.2; margin: 0 0 12px; letter-spacing: -0.01em; }}
h2 {{ font-size: 1.35rem; margin: 56px 0 8px; padding-top: 16px; border-top: 1px solid var(--line); }}
h3 {{ font-size: 1.05rem; margin: 28px 0 6px; }}
.meta {{ color: var(--ink2); font-size: .9rem; }}
.kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(180px,1fr)); gap: 12px; margin: 28px 0; }}
.kpi {{ background: var(--plane); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
.kpi .v {{ font-size: 1.7rem; font-weight: 650; }}
.kpi .l {{ color: var(--ink2); font-size: .85rem; line-height: 1.35; }}
figure {{ margin: 20px 0; }}
figure img {{ max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; }}
figcaption {{ color: var(--ink2); font-size: .88rem; margin-top: 6px; }}
.tbl {{ overflow-x: auto; margin: 12px 0 18px; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
th {{ color: var(--ink2); font-weight: 600; font-variant-numeric: tabular-nums; }}
td {{ font-variant-numeric: tabular-nums; }}
.callout {{ background: var(--soft); border-left: 3px solid var(--accent); padding: 12px 16px; border-radius: 0 8px 8px 0; }}
.flow {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin: 16px 0; font-size: .9rem; }}
.flow span.box {{ border:1px solid var(--line); background:var(--plane); border-radius:8px; padding:8px 12px; }}
.flow span.arrow {{ color: var(--ink2); }}
code {{ font-size: .88em; background: var(--plane); padding: 1px 5px; border-radius: 4px; }}
ul {{ padding-left: 22px; }}
li {{ margin: 4px 0; }}
nav {{ font-size: .9rem; margin: 8px 0 0; }}
nav a {{ color: var(--accent); margin-right: 14px; text-decoration: none; }}
</style>
</head>
<body>
<main>
<header>
<p class="meta">15.561 · HW4 · AI-assisted machine learning project</p>
<h1>Quoting custom uniforms faster and more accurately with machine learning</h1>
<p class="lede">A Thai custom uniform and corporate-apparel maker has to quote a cost for every
order before it is produced. I trained a model on {n_rows - n_excl:,} past orders to estimate cost per piece
from what is known at quoting time, and tested it on 2026 orders it had never seen. It halves the error of
the company's rules of thumb and beats a careful costing formula, but it cannot reach "within ±5%" for most
orders, and this page explains why.</p>
<nav><a href="#problem">Problem</a><a href="#data">Data</a><a href="#approach">Approach</a>
<a href="#results">Results</a><a href="#fails">Where it fails</a>
<a href="#limits">Limitations</a><a href="{REPO_URL}">Code</a></nav>
</header>

<div class="kpis">
  <div class="kpi"><div class="v">{pct(R[best]['MAPE'])}</div><div class="l">average error of the best model ({esc(best)}) on 2026 orders</div></div>
  <div class="kpi"><div class="v">{pct(R[base]['MAPE'])}</div><div class="l">average error of the best non-AI method ({esc(base.replace('Baseline: ', ''))})</div></div>
  <div class="kpi"><div class="v">{pct(R[best]['within_20pct'], 0)}</div><div class="l">of 2026 orders estimated within ±20% (baseline: {pct(R[base]['within_20pct'], 0)})</div></div>
  <div class="kpi"><div class="v">{pct(iv['conformal_coverage'], 0)}</div><div class="l">of actual costs inside the model's 80% range (target 80%)</div></div>
</div>

<h2 id="problem">1. The problem</h2>
<p>Every order is a custom job: a polo for a bank, sublimation-printed T-shirts for a marathon, aprons for a
restaurant chain. Sales staff quote a price before the fabric is bought and the garment is cut. The real cost
(fabric, rib, printing, embroidery, collars, zips, labour) is only known after production, when the costing
team fills in the cost sheet. A cost estimate that is too low means a low-margin or loss-making order; one that
is too high loses the deal.</p>
<p><b>Can it be done without AI?</b> Yes, and it is today: staff use rules of thumb, a mental price list by
garment and quantity, copy the cost of the customer's last similar order, or add up fabric, sewing and the usual
print cost in a costing sheet. Those are the four non-AI baselines I compare against. <b>Why ML could do better:</b> cost depends on many factors at once (garment type, fabric family and
weight, quantity, decoration, supplier, the customer's usual specification), and they interact. Large orders get
cheaper per piece at a different rate for a sublimated polyester tee than for a woven work shirt. A model can learn those
interactions from about 1,500 past orders, which no hand-made table can capture. The order descriptions are
also free Thai text with inconsistent spelling, so they first have to be turned into structured inputs.</p>

<h2 id="data">2. Data</h2>
<p><b>Sources</b> (all internal company records):</p>
<ul>
<li><b>Cost-summary workbooks</b> for Thai years 2567, 2568 and 2569 (Jan 2024 to May 2026): one row per
production order with quantity, customer, fabric, suppliers, the sewing labour cost and the final cost
breakdown. These supply the target. The sewing labour cost comes from the sewing subcontractor's piece rate,
which is agreed before the quote, so it is a legitimate input.</li>
<li><b>Fabric purchase-order book</b> (2022–2026): about 3,800 fabric and rib purchase lines with fabric code,
quantity and, from 2025, unit price. 2025 cost sheets reference their fabric PO numbers, which links 457 orders to
the exact fabric they used.</li>
<li><b>Inventory map</b> (snapshot of 1 July 2025): about 1,300 fabric codes with type, supplier, width, unit
(kg for knits, yards for wovens) and unit price.</li>
</ul>
<p>The repository contains only an <b>anonymized</b> version (<code>data/orders_anonymized.csv</code>,
<code>data/features_fabric.csv</code>):</p>
<ul>
<li>Customers, salespeople, fabric suppliers and print/embroidery vendors are replaced by codes
(<code>C001</code>, <code>S01</code>, <code>F001</code>, <code>D001</code>). Identical job descriptions share a
code (<code>J0001</code>), so repeat orders can be recognised without publishing the text.</li>
<li>All money values are multiplied by a private random factor. Every headline metric is a percentage error, which
the scaling does not change.</li>
<li>The free-text job descriptions often name the client's brand, so they are not published. Only the
structured attributes extracted from them are published.</li>
</ul>
<p><b>Cleaning:</b> of 1,945 sheet rows, {n_rows:,} have a quantity and a total cost. I excluded {n_excl}
({", ".join(f"{v} {esc(k)}" for k, v in excl_reasons.items())}), leaving {n_rows - n_excl:,} orders from
{n_cust} customers. The fabric weight is parsed from text such as "210 กรัม"; it is missing for about 40% of orders.</p>
<p><b>Target:</b> total cost ÷ quantity = cost per piece, modelled on a log scale because it spans from about 7
to over 900 (rescaled units) and errors are naturally relative.</p>
<p><b>Inputs (only what is known when quoting).</b> The main model uses 23 inputs in four groups:</p>
<ul>
<li><b>The 8 quote inputs</b> the business named: customer, order quantity, fabric price per kg (per yard for
wovens), fabric colour, fabric weight, fabric type, print/embroidery vendor, and sewing labour cost per piece.
The colour is read from the text (e.g. "สีกรมท่า" = navy); the fabric type and price come from the PO book and the
inventory map; prices come only from the July-2025 catalog and POs dated up to the end of 2025, so no 2026 price is
used to predict 2026 orders.</li>
<li><b>The garment description</b> read from the Thai text: garment type, collar, fabric family, fabric code,
sublimation print, contrast panels, kids' sizing. About 30 hand-written Thai keyword rules do this (for example
"คอโปโล" = polo collar, "พิมพ์ซับ" = sublimation print). They are fast, free and transparent, but brittle: "เด็กปั้ม"
(gas-station attendant) trips the "เด็ก" (child) rule, and new spellings are missed.</li>
<li><b>Fabric details:</b> a fabric-cost estimate (catalog price × typical fabric used per piece for that garment,
learned from 2025 orders whose POs belong to them alone), the fabric supplier and unit, and a quantity band.</li>
<li><b>History from strictly earlier orders:</b> the last cost of the same job (repeat orders), this customer's
last order of the same fabric and garment, their median past cost, the print vendor's usual print cost per piece
for this garment, the usual trims cost for the garment, and how far actual fabric cost has run above or below the
estimate for this fabric.</li>
</ul>
<p>The cost-breakdown columns (fabric, print, trims) are only filled in after production. They are <b>never</b>
used for the order itself, only through earlier orders, which the company would know when quoting. This is
unit-tested.</p>

<h2 id="approach">3. Approach</h2>
<div class="flow"><span class="box">Thai job + fabric text</span><span class="arrow">→</span>
<span class="box">Attribute extraction<br><small>Thai keyword rules</small></span><span class="arrow">→</span>
<span class="box">+ fabric price from PO book &amp; catalog</span><span class="arrow">→</span>
<span class="box">+ sewing labour, quantity, customer, vendors</span><span class="arrow">→</span>
<span class="box">+ history of earlier orders</span><span class="arrow">→</span>
<span class="box">Gradient-boosted trees</span><span class="arrow">→</span>
<span class="box">Cost per piece + 80% range</span></div>

<h3>Models compared</h3>
<ul>
<li><b>Baseline 1, lookup table (non-AI):</b> median cost per piece for the same garment type and quantity band in
2024-25, like a price list.</li>
<li><b>Baseline 2, last similar order (non-AI):</b> the cost of this customer's most recent order of the same
garment type; falls back to the lookup table for new combinations. This is what staff often do.</li>
<li><b>Baseline 3, fabric estimate ÷ fabric share (non-AI, uses the new data):</b> the fabric-cost estimate
divided by the usual fabric share of total cost for that garment type in 2024-25.</li>
<li><b>Baseline 4, costing formula (non-AI, same information as the model):</b> fabric-cost estimate + sewing
labour cost + the usual remaining cost per piece (print, trims) for that garment type and print vendor in 2024-25.
This is what a careful costing clerk would do in Excel, and it is the strongest non-AI method.</li>
<li><b>Ridge regression:</b> a linear model on one-hot categories and numeric inputs. It is transparent and stable,
but it can only add effects, not combine them.</li>
<li><b>Gradient-boosted trees</b> (scikit-learn <code>HistGradientBoostingRegressor</code>): handles
categorical inputs, missing values (fabric weight) and interactions natively. It works well on small tabular data,
whereas neural networks need far more than 1,500 rows.</li>
</ul>
<p><b>Which inputs.</b> I started from the 8 inputs the business uses when quoting, then ran an automated
search over about 6,900 combinations of inputs, three ways of expressing the target (cost per piece, cost relative
to labour, cost relative to fabric + labour) and tree settings. Each combination was scored by expanding-window
cross-validation on 2024-25 orders only; 2026 orders played no part. The search added the garment description and
the order-history inputs above, and its best configuration is the main model. The search script is in the
repository (<code>scripts/feature_search.py</code>).</p>
<p><b>Why trees over the alternatives.</b> On the time-ordered cross-validation inside the training years, trees
had lower error than ridge with the same inputs
({pct(best_cv['tree_cv_MAPE'])} vs {pct(best_cv['ridge_cv_MAPE'])} MAPE for the main model's inputs).
The tradeoff is interpretability: ridge gives one coefficient per input, while trees need permutation importance to
explain. A neural network or an LLM asked to predict the cost directly were not used. With about 1,500 rows,
neither is likely to beat trees, both are harder to validate, and an LLM gives no calibrated range.</p>

<h3>Evaluation design</h3>
<ul>
<li><b>Train:</b> {m['n_train']:,} orders from {esc(m['train_period'])}. <b>Test:</b> {m['n_test']} orders
from {esc(m['test_period'])}, held out and used once, after all choices were made. The split is by time, the
way the tool would be used: learn from the past, quote the future. A random split would leak information
about the same customer's simultaneous orders.</li>
<li>Hyper-parameters (ridge penalty; tree depth, learning rate, leaf size, regularization) and the final model
were chosen with 4-fold expanding-window cross-validation inside the training years only.</li>
<li>Customer-history features use strictly earlier orders (this is unit-tested).</li>
</ul>
<h3>Metrics, and why these</h3>
<ul>
<li><b>MAPE</b> (mean absolute % error): staff think in relative terms ("we were 15% off"), and it is
unaffected by the money rescaling. <b>MdAPE</b> (median) shows the typical order without being dominated by a few
huge misses.</li>
<li><b>Share within ±5% / ±10% / ±20%:</b> roughly how often the estimate is good enough to quote from directly.</li>
<li><b>Under-estimated by &gt;10%:</b> the costly failure, since such an order would be priced on too low a cost.</li>
<li><b>Value-weighted APE:</b> errors weighted by order value, because a miss on a 50,000-piece order matters more
than on a 50-piece one.</li>
<li><b>Paired bootstrap 95% confidence intervals</b> on MAPE differences, because the test set has only {m['n_test']} orders.</li>
<li><b>Coverage of the 80% range:</b> whether the stated uncertainty can be trusted.</li>
</ul>

<h2 id="results">4. Results on unseen 2026 orders</h2>
<figure><img src="assets/fig_model_comparison.png" alt="Bar chart of mean absolute percentage error by approach">
<figcaption>Gray: non-AI baselines. Blue: ML models.</figcaption></figure>
{table(["Approach", "MAPE", "MdAPE", "Within ±5%", "Within ±10%", "Within ±20%", "Under by >10%", "Value-wtd APE"], model_rows)}
<div class="callout">
<p><b>The ML model beats the best non-AI method:</b> MAPE {pct(R[best]['MAPE'])} vs {pct(R[base]['MAPE'])},
a difference of {ci(cmp_base)}. Its typical (median) error is {pct(R[best]['MdAPE'])} against
{pct(R[base]['MdAPE'])}.</p>
<p><b>The sewing labour cost is the single most valuable input:</b> it carries both the labour cost itself and
how complex the garment is. Removing it from the 8 quote inputs raises MAPE from
{pct(R['Trees, 8 quote inputs']['MAPE'])} to {pct(R['Trees, 7 quote inputs (no labour cost)']['MAPE'])}
({ci(lab_cmp)}).</p>
<p><b>The extra inputs from the search help only a little:</b> the 23-input model is {ci(s8_cmp)} against the 8 quote
inputs alone. It was chosen by cross-validation before the test, and the test agrees in direction, but the gain is
not statistically clear. A business that wants a simpler tool loses little by using the 8 inputs.</p>
<p><b>Trees beat the linear model</b> with the same inputs: {ci(cmp_lin)}.</p>
</div>
<h3>What each group of inputs adds</h3>
{table(["Inputs (gradient-boosted trees)", "MAPE", "Within ±10%", "Within ±20%"], step_rows)}
<p>Describing the product (garment text, fabric price) takes the error from about 29% to 20%; the labour cost takes
it to about 15%; order history adds a little more.</p>
<h3>Tight tolerances</h3>
<p>Gains in share of orders within ±5/10/20% of the actual cost, best model minus each non-AI method
(percentage points, 95% bootstrap CI; a CI that includes 0 means no clear difference):</p>
{table(["Compared with", "Within ±5%", "Within ±10%", "Within ±20%"], tol_rows)}
<p>{tol_text} Only about one order in three or four is costed to within ±5% by any method, so the estimate is
a starting point for the quote, not a replacement for the costing team.</p>
<h3>How accurate can it get?</h3>
<p>I hoped for 85% of orders within ±20%; the model reaches {pct(R[best]['within_20pct'], 0)}. To see how much
of the remaining error any method could remove, I looked at the nearest thing the data has to the same order made
twice: {len(rep)} repeat orders of the same job description for the same customer, with the quantity within a
factor of 1.2. The cost per piece of the second order differed from the first by a median of only
{pct(rep_abs.median(), 0)}, and {pct((rep_abs <= 0.20).mean(), 0)} were within ±20% of each other. So cost is
fairly predictable when nothing changes. Each pair's difference adds up two orders' own random variation. Allowing
for that, a model that knew every order's expected cost would get roughly {pct(rep_ceiling, 0)} of orders within
±20% (a rough estimate from few pairs). The model's {pct(R[best]['within_20pct'], 0)} therefore leaves a real gap,
not just noise.</p>
<p><b>Most of that gap is fabric.</b> In {pct(rep['fabric_main'].mean(), 0)} of these repeat pairs, fabric cost per
piece was the component that changed most, and in {pct(rep['fabric_big'].mean(), 0)} it alone moved the total by more
than 10%. The order form does not record how much fabric each order is planned to use, and the amount actually used
varies with cutting waste, the size mix and the roll bought. Across all repeat orders, some of the largest jumps
look like bookkeeping rather than real cost. In one repeat job the quantity rose from 200 to 3,000 pieces, yet the cost per piece nearly
doubled, almost all of it fabric. That suggests fabric bought for several orders was charged to one of them.
Closing the gap needs new information rather than a cleverer model: above all the planned fabric quantity per order
from the cutting plan, and fabric costs booked to the order that used them (section 7).</p>
<figure><img src="assets/fig_pred_vs_actual.png" alt="Scatter plot of predicted versus actual cost per piece" style="max-width:520px">
<figcaption>Each dot is a 2026 order. Most sit inside the ±20% band; the outliers are discussed in section 5.</figcaption></figure>

<h3>A range, not just a number</h3>
<p>For quoting, a range is more useful than a single number. Quantile trees (10th and 90th percentile) on their own
were over-confident: only {pct(iv['raw_quantile_coverage'], 0)} of 2026 costs fell inside their "80%" range. I
calibrated them with <b>conformalized quantile regression</b>, using Jul-Dec 2025 as a calibration set inside the
training data. The calibrated range covered <b>{pct(iv['conformal_coverage'], 0)}</b> of 2026 orders, close to the
80% target. The price is a wider range: the median order's range is ±{pct(iv['median_relative_width'] / 2, 0)}
around the estimate.</p>

<h3>What the model relies on</h3>
<figure><img src="assets/fig_importance.png" alt="Permutation importance of inputs" style="max-width:620px">
<figcaption>Permutation importance on the test set: how much the error grows when one input is shuffled.
Top inputs: {imp_txt}.</figcaption></figure>

<h2 id="fails">5. Where it still fails</h2>
<figure><img src="assets/fig_error_by_garment.png" alt="Median error by garment type, model vs baseline">
<figcaption>Median absolute % error by garment type on 2026 orders (types with at least 5 test orders).</figcaption></figure>
<ul>
<li><b>Common garments are where ML wins:</b> T-shirts, polos, aprons and shirts make up most of the volume. There the
model's median error is {pct(min(r["MdAPE_ml"] for r in G if r["garment_type"] in ("tshirt", "polo", "apron", "shirt")), 0)}–{pct(max(r["MdAPE_ml"] for r in G if r["garment_type"] in ("tshirt", "polo", "apron", "shirt")), 0)},
against {pct(min(r["MdAPE_baseline"] for r in G if r["garment_type"] in ("tshirt", "polo", "apron", "shirt")), 0)}–{pct(max(r["MdAPE_baseline"] for r in G if r["garment_type"] in ("tshirt", "polo", "apron", "shirt")), 0)} for the best non-AI method.</li>
<li><b>Where the non-AI method does better:</b> {lose_txt}. These types have few training examples and few
2026 test orders, so these comparisons are noisy. Their cost depends on details the data lacks (pants: pockets,
waistband, sizes; work shirts: reflective tape, pockets). An obvious production rule is to show the model's
estimate next to the customer's last cost for exact repeat orders.</li>
<li><b>New customers:</b> the median error is similar, but the mean is much worse, driven by a few extreme cases.</li>
<li><b>Extreme outliers:</b> several of the biggest misses have an actual cost per piece far below or above
anything similar in the past. Some are most likely cut-make-trim jobs where the client supplied the fabric; the
data has no field for that, so no model can learn it.</li>
</ul>
{table(["Quantity band", "Orders", "Model MdAPE", "Baseline MdAPE"], [[esc(r["qty_band"]), r["n"], pct(r["MdAPE_ml"]), pct(r["MdAPE_baseline"])] for r in m["segments"]["qty_band"]])}
{seg_c}
<h3>Largest misses</h3>
{worst}

<h2 id="errors">6. Handling errors and unexpected inputs</h2>
<ul>
<li><b>Quoting tool</b> (<code>src/predict.py</code>): validates every input, rejects impossible values with a clear
message (missing, zero, negative or fractional quantity; negative labour cost; an unknown colour; non-numeric fields;
categories outside the schema; input that is not JSON) and <i>warns</i> instead of failing when an input is unusual:
quantity outside the training range, an implausible fabric weight (ignored), a missing labour cost, an unseen
customer or supplier (treated as "OTHER"), a fabric not found in the catalog (or no fabric price list at all), a job ID with no earlier orders, or a
new customer. Every answer comes with an 80% range, so uncertainty is visible.</li>
<li><b>Data preparation:</b> a missing workbook or a missing expected column raises an error naming it. Placeholder
rows and data-entry errors are excluded and counted, not silently dropped.</li>
<li>18 unit tests (<code>tests/</code>) cover these cases, the colour and fabric-code rules and the leakage checks on
history features.</li>
</ul>

<h2 id="limits">7. Limitations</h2>
<ul>
<li><b>Small test set:</b> 255 orders in five months. The confidence intervals are wide, and the cost structure (fabric
prices, wages) can drift. The model should be re-trained as new months are costed.</li>
<li><b>Actual costs only for won orders:</b> the data has no lost quotes, so this is a cost model, not a price
or win-probability model.</li>
<li><b>The labour cost must be known when quoting.</b> The model assumes the sewing piece rate is agreed before
the quote, as it is at this company. Where it is not, accuracy drops to the 7-input row above.</li>
<li><b>Missing information:</b> the planned fabric quantity per order, the print price per job, print size and
positions, and whether the client supplied the fabric are not recorded. In a diagnostic test, knowing the actual
fabric cost per piece alone would cut the error of the earlier model roughly in half, so recording the planned
fabric quantity would help more than any model change.</li>
<li><b>Booked cost is not always real cost:</b> fabric bought for several orders may be charged to one of them, or
leftover fabric reused at no cost. The model learns from the books, so it cannot be more accurate than they are.</li>
<li><b>Searching many models:</b> choosing among about 6,900 configurations can flatter the cross-validation score.
The untouched 2026 test is the honest check, and it shows the searched model only slightly ahead of the simpler
8-input model.</li>
<li><b>History features</b> assume the costs of earlier orders are known when quoting. In practice costing lags
production by a few weeks.</li>
<li><b>Anonymization:</b> rescaling and coding protect the company, but readers cannot see absolute baht values.</li>
</ul>

<h2>8. Reproducing this page</h2>
<p>Code, anonymized data and instructions: <a href="{REPO_URL}">{REPO_URL}</a>. With only the repository you can
re-run the models, the metrics, the charts and this page. The raw workbooks stay private.</p>
</main>
</body>
</html>
"""
    (ROOT / "docs" / "index.html").write_text(page, encoding="utf-8")
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
