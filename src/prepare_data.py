"""Step 1: clean and anonymize the company's yearly cost workbooks.

Input  (private, NOT in the repo): Cost67_New_vF.xlsx, Cost68_New_vF.xlsx, Cost69F_New_vF.xlsx
         (Thai Buddhist years 2567-2569 = Jan 2024 - mid 2026), first sheet of each.
Output: data/orders_anonymized.csv        public: IDs replaced by codes, money rescaled, no free text
        data/private/orders_with_text.csv  private: same rows + the free-text job / fabric descriptions
        data/private/id_mappings.json      private: code -> real name
        data/private/secret.json           private: the money rescaling factor

Usage:  python src/prepare_data.py --raw-dir ".."
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MAPPINGS, ORDERS_PRIVATE, ORDERS_PUBLIC, SECRET  # noqa: E402

FILES = {
    2567: "Cost67_New_vF.xlsx",
    2568: "Cost68_New_vF.xlsx",
    2569: "Cost69F_New_vF.xlsx",
}

# Thai header -> English name
COLS = {
    "PD #": "pd",
    "ชื่อลูกค้า": "customer",
    "พนักงานขาย": "salesperson",
    "ชื่องาน": "job_name",
    "แบบเสื้อ": "style",
    "บริษัท": "fabric_supplier",
    "ชนิดผ้า": "fabric_text",
    "น้ำหนัก": "fabric_weight_raw",
    "คนพิมพ์,รีด,ปัก": "deco_vendor",
    "ORDER": "qty",
    "ค่าแรง": "labour_cost",   # sewing labour, from the subcontractor's piece rate (known when quoting)
    "รวมต้นทุน": "total_cost",
    "ราคาขาย": "sale_price",
}
NO_DECORATION = "ไม่ปัก ไม่พิมพ์"  # "no embroidery, no print"

# Cost-breakdown columns, filled in after production. They are published per piece (rescaled) and used
# ONLY through earlier orders (e.g. a print vendor's usual print cost), never for the order itself.
COMPONENTS = {
    "fabric": ["ต้นทุนผ้า", "ต้นทุนริบ"],
    "print": ["ต้นทุนรีด/พิมพ์", "ต้นทุนปัก"],
    "trims": ["ต้นทุนปก", "ต้นทุนกระดุม", "ต้นทุนซิป", "ต้นทุนห่วง", "ต้นทุนเทปก้างปลา", "ต้นทุนเชือก",
              "ต้นทุนอื่นๆ ป้าย"],
}

# Fabric colour: the first colour word in the job or fabric text (checked in this order)
COLOURS = [("top-dyed", r"ท[็๊]?อปดราย|ท๊อป"), ("maroon", r"เลือดหมู|เหลือดหมู"), ("navy", r"กรม"),
           ("white", r"ขาว"), ("black", r"ดำ"), ("grey", r"เทา"), ("red", r"แดง"), ("green", r"เขียว"),
           ("blue", r"น้ำเงิน"), ("light blue", r"ฟ้า"), ("yellow", r"เหลือง"), ("orange", r"ส้ม|โอรส"),
           ("cream", r"ครีม|ดิบ"), ("brown", r"น้ำตาล"), ("pink", r"ชมพู|บานเย็น"), ("purple", r"ม่วง")]


def colour(text) -> str:
    text = text if isinstance(text, str) else ""
    # compound names: "แดงเลือดหมู" is maroon, not red; "เทาท็อปดราย" is top-dyed, not plain grey
    text = re.sub(r"แดง(?=เลือดหมู)|เทา(?=ท[็๊]?อปดราย)", "", text)
    hits = [(m.start(), name) for name, pat in COLOURS for m in [re.search(pat, text)] if m]
    return min(hits)[1] if hits else "unknown"


def load_year(raw_dir: Path, year: int, fname: str) -> pd.DataFrame:
    path = raw_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Missing raw workbook: {path}")
    # Row 5 of the sheet holds the column headers (rows 1-4 are titles / group labels)
    df = pd.read_excel(path, sheet_name=0, header=4, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{fname}: expected columns not found: {missing}")
    comp_cols = [c for cols in COMPONENTS.values() for c in cols if c in df.columns]
    df = df[list(COLS) + comp_cols].rename(columns=COLS)
    df["year_be"] = year
    return df


def clean_text(s) -> str | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = re.sub(r"\s+", " ", str(s)).strip()
    return None if s in ("", "0", "-", "nan") else s


def parse_weight(s) -> float:
    """'210 กรัม' -> 210.0 ; 0 / blank / unparseable -> NaN."""
    m = re.search(r"(\d{2,3}(?:\.\d+)?)", str(s))
    if not m:
        return np.nan
    w = float(m.group(1))
    return w if 60 <= w <= 600 else np.nan


def code_map(series: pd.Series, prefix: str, width: int) -> dict:
    """Map names to codes ordered by frequency (most frequent = 1)."""
    counts = series.dropna().value_counts()
    return {name: f"{prefix}{i:0{width}d}" for i, name in enumerate(counts.index, start=1)}


def main(raw_dir: Path) -> None:
    df = pd.concat([load_year(raw_dir, y, f) for y, f in FILES.items()], ignore_index=True)
    n_raw = len(df)

    # --- order id -> year / month / sequence (PD67-3/12 = year 67, month 3, 12th order)
    m = df["pd"].astype(str).str.extract(r"^PD(\d\d)-(\d+)/(\d+)$")
    df["month"] = pd.to_numeric(m[1], errors="coerce")
    df["seq"] = pd.to_numeric(m[2], errors="coerce")

    for c in ["qty", "total_cost", "sale_price", "labour_cost"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for k, cols in COMPONENTS.items():
        df[k + "_cost"] = df[[c for c in cols if c in df]].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    for c in ["customer", "salesperson", "job_name", "style", "fabric_supplier", "fabric_text", "deco_vendor"]:
        df[c] = df[c].map(clean_text)

    # Rows with no quantity / cost are unused placeholder rows in the sheets
    df = df[(df["qty"] > 0) & (df["total_cost"] > 0) & df["month"].notna()].copy()
    n_valid = len(df)

    df["unit_cost"] = df["total_cost"] / df["qty"]
    df["fabric_weight_g"] = df["fabric_weight_raw"].map(parse_weight)

    # Job description = job name (+ style column when it adds information; only filled in 2568)
    def job_text(r):
        name = r["job_name"] if isinstance(r["job_name"], str) else None
        style = r["style"] if isinstance(r["style"], str) else None
        parts = [name] + ([style] if style and style != name else [])
        return " | ".join(p for p in parts if p) or None

    df["job_text"] = df.apply(job_text, axis=1)
    df["fabric_colour"] = (df["job_text"].fillna("") + " " + df["fabric_text"].fillna("")).map(colour)

    # --- data-quality exclusions (documented on the webpage)
    gm = (df["sale_price"] - df["total_cost"]) / df["sale_price"]
    reason = pd.Series("", index=df.index)
    reason[df["job_text"].isna()] = "no job description"
    reason[(df["unit_cost"] < 5) | (df["unit_cost"] > 3000)] = "implausible unit cost"
    reason[(df["sale_price"] > 0) & ((gm < -1) | (gm > 0.95))] = "cost/price entry error"
    df["exclude_reason"] = reason.replace("", None)

    # --- chronological order
    df["year_ad"] = df["year_be"] - 543
    df = df.sort_values(["year_be", "month", "seq"]).reset_index(drop=True)
    df["order_id"] = [f"O{i:04d}" for i in range(1, len(df) + 1)]

    # --- anonymize
    maps = {
        "customer": code_map(df["customer"], "C", 3),
        "salesperson": code_map(df["salesperson"], "S", 2),
        "fabric_supplier": code_map(df["fabric_supplier"], "F", 3),
        "deco_vendor": code_map(df.loc[df["deco_vendor"] != NO_DECORATION, "deco_vendor"], "D", 3),
        "job_text": code_map(df["job_text"], "J", 4),  # identical job descriptions (repeat orders) share a code
    }
    maps["deco_vendor"][NO_DECORATION] = "NONE"
    for col, mp in maps.items():
        df[col + "_id"] = df[col].map(mp).fillna("UNKNOWN")
    df["job_id"] = df.pop("job_text_id")

    # Money is rescaled by a private random factor so absolute THB values are not disclosed.
    # All headline metrics are percentage errors, which are unaffected by the scale.
    if SECRET.exists():
        scale = json.loads(SECRET.read_text())["money_scale"]
    else:
        scale = round(random.uniform(0.75, 1.35), 4)
        SECRET.write_text(json.dumps({"money_scale": scale}))
    df["unit_cost_idx"] = (df["unit_cost"] * scale).round(3)
    df["labour_cost_idx"] = (df["labour_cost"] / df["qty"] * scale).where(df["labour_cost"] > 0).round(3)
    for k in COMPONENTS:
        df[k + "_cost_idx"] = (df[k + "_cost"] / df["qty"] * scale).round(3)

    public_cols = [
        "order_id", "year_ad", "month", "customer_id", "salesperson_id", "fabric_supplier_id",
        "deco_vendor_id", "job_id", "fabric_colour", "fabric_weight_g", "qty", "labour_cost_idx",
        "fabric_cost_idx", "print_cost_idx", "trims_cost_idx", "unit_cost_idx", "exclude_reason",
    ]
    df[public_cols].to_csv(ORDERS_PUBLIC, index=False, encoding="utf-8")
    df[public_cols + ["pd", "customer", "job_text", "fabric_text"]].to_csv(
        ORDERS_PRIVATE, index=False, encoding="utf-8-sig"
    )
    MAPPINGS.write_text(json.dumps({k: {v: n for n, v in mp.items()} for k, mp in maps.items()},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"raw rows: {n_raw} | rows with qty & cost: {n_valid} | "
          f"excluded: {df['exclude_reason'].notna().sum()} | modelling rows: {df['exclude_reason'].isna().sum()}")
    print(df["exclude_reason"].value_counts().to_string())
    print(df[df["exclude_reason"].isna()].groupby("year_ad").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="..", help="folder containing the Cost6x_New_vF.xlsx files")
    main(Path(ap.parse_args().raw_dir))
