"""Score the keyword rules and Claude against the hand labels.

Input : data/private/gold_labels.xlsx (filled-in copy of gold_labels_TODO.xlsx)
Output: data/gold_labels_public.csv  (order_id + labels, no text: safe to commit)
        results/extraction_eval.json (accuracy and macro-F1 per field, per extractor)
        results/extraction_errors.csv (rows where an extractor disagrees with the label; order_id only)

If the private sheet is absent, the public CSV is used, so the scores can be reproduced
from the repo alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GOLD_DONE, GOLD_PUBLIC, LLM_FEATURES, REGEX_FEATURES, RESULTS  # noqa: E402
from schema import ALLOWED, BOOL_FIELDS, FIELDS  # noqa: E402


def norm(v, field):
    if pd.isna(v):
        return None
    if field in BOOL_FIELDS:
        return str(v).strip().upper() in ("TRUE", "1", "YES", "Y")
    v = str(v).strip()
    return v if v in ALLOWED[field] else None


def load_gold() -> pd.DataFrame:
    if GOLD_DONE.exists():
        g = pd.read_excel(GOLD_DONE)
        g = g[["order_id", *FIELDS]]
        for f in FIELDS:
            g[f] = g[f].map(lambda v, f=f: norm(v, f))
        bad = g[FIELDS].isna().any(axis=1)
        if bad.any():
            print(f"warning: {bad.sum()} label rows incomplete or invalid; they are skipped:",
                  g.loc[bad, "order_id"].tolist())
        g = g[~bad]
        g.to_csv(GOLD_PUBLIC, index=False)
        return g
    if GOLD_PUBLIC.exists():
        return pd.read_csv(GOLD_PUBLIC)
    sys.exit("No hand labels yet: fill in data/private/gold_labels_TODO.xlsx and save it as gold_labels.xlsx")


def main() -> None:
    gold = load_gold()
    systems = {"keyword_rules": pd.read_csv(REGEX_FEATURES)}
    if LLM_FEATURES.exists():
        systems["claude"] = pd.read_csv(LLM_FEATURES)

    report = {"n_labeled": int(len(gold)), "fields": {}}
    errors = []
    for name, pred in systems.items():
        m = gold.merge(pred, on="order_id", suffixes=("_true", "_pred"))
        for f in FIELDS:
            yt = m[f + "_true"].astype(str)
            yp = m[f + "_pred"].astype(str)
            report["fields"].setdefault(f, {})[name] = {
                "accuracy": round(accuracy_score(yt, yp), 4),
                "macro_f1": round(f1_score(yt, yp, average="macro", zero_division=0), 4),
            }
            for oid, t, p in zip(m["order_id"], yt, yp):
                if t != p:
                    errors.append({"system": name, "order_id": oid, "field": f, "true": t, "pred": p})
        exact = (m[[f + "_true" for f in FIELDS]].astype(str).values ==
                 m[[f + "_pred" for f in FIELDS]].astype(str).values).all(axis=1).mean()
        report.setdefault("all_fields_correct", {})[name] = round(float(exact), 4)

    (RESULTS / "extraction_eval.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(errors).to_csv(RESULTS / "extraction_errors.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
