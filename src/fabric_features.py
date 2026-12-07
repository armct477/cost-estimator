"""Step 2c: fabric price features from the purchase-order book and the inventory map.

New private inputs (outside the repo):
  PO.xlsx                    fabric / rib purchase orders, sheets 65-69 (Thai years); unit prices in 68-69
  *_Inventory_Map_*.xlsx     catalog of ~1,400 fabric codes as of 1 July 2025: type, supplier, width,
                             unit (kg or yard) and unit price

What we derive for every order (all information a salesperson has when quoting):
  fabric_type        catalog fabric code (e.g. PLI465, TK30, TCCT), mapped from the order's fabric text
  fabric_unit        kg (knits) or yard (wovens)
  fabric_price       catalog unit price of that fabric (rescaled), as known before 2026
  fabric_cost_est    fabric price x typical fabric usage per piece for that garment (rescaled)

Leakage rules:
  * Prices come only from the July-2025 inventory snapshot and POs dated up to the cutoff
    (end of 2025), so no 2026 (test-period) prices are used.
  * Typical usage per piece is learned only from 2025 orders (training years) linked to their POs.
  * A PO is used only to identify *which* fabric an order uses, never its quantity or cost.

Usage: python src/fabric_features.py --raw-dir ..   -> data/features_fabric.csv (public)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ORDERS_PRIVATE, PRIVATE, REGEX_FEATURES, SECRET  # noqa: E402

FABRIC_FEATURES = DATA / "features_fabric.csv"
FABRIC_LOOKUP = DATA / "private" / "fabric_lookup.json"  # used by predict.py for new orders
CUTOFF = pd.Timestamp("2025-12-31")
INVENTORY_DATE = pd.Timestamp("2025-07-01")


# ----------------------------------------------------------------------------- loaders
def load_inventory(raw_dir: Path) -> pd.DataFrame:
    path = next(raw_dir.glob("*Inventory_Map*.xlsx"), None)
    if path is None:
        raise FileNotFoundError(f"no *Inventory_Map*.xlsx in {raw_dir}")
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True)["Master"].iter_rows(values_only=True))
    hi = next(i for i, r in enumerate(rows) if "Original" in [str(c).strip() if c else "" for c in r])
    hdr = [str(c).strip() if c else f"c{i}" for i, c in enumerate(rows[hi])]
    inv = pd.DataFrame(rows[hi + 1:], columns=hdr)
    inv = inv[inv["Original"].notna() & inv["Fabric type"].notna()].copy()
    # "Original" ends with: <stock> <unit> <unit price> <stock value>
    tail = inv["Original"].astype(str).str.replace("\xa0", " ").str.extract(
        r"([\d,\.]+)\s*(\S+)\s+([\d,\.]+)\s+([\d,\.]+)\s*$")
    inv["unit"] = tail[1].map({"ก.ก.": "kg", "หลา": "yard", "เมตร": "yard"}).fillna("other")
    inv["price"] = pd.to_numeric(tail[2].str.replace(",", ""), errors="coerce")
    inv["ftype"] = inv["Fabric type"].astype(str).str.strip().str.upper()
    inv["desc"] = inv["Fabric description"].astype(str)
    return inv[["ftype", "desc", "unit", "price"]]


def parse_be_date(v) -> pd.Timestamp:
    """PO dates are stored as numbers DMMYY in Thai years, e.g. 110369 = 11 Mar 2569 (2026)."""
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        return pd.NaT
    d, m, y = v // 10000, (v // 100) % 100, 2500 + v % 100 - 543
    try:
        return pd.Timestamp(year=y, month=m, day=d)
    except ValueError:
        return pd.NaT


def load_po(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "PO.xlsx"
    if not path.exists():
        raise FileNotFoundError(path)
    book = pd.ExcelFile(path)
    out = []
    for sheet in ["65", "66", "67", "68", "69"]:
        d = book.parse(sheet)
        d.columns = [re.sub(r"\s+", "", str(c)) for c in d.columns]
        d = d.rename(columns={"PO": "เลขที่PO"})
        d = d[d["รหัสสินค้า"].notna()].copy()
        d["po_no"] = d["เลขที่PO"].ffill().astype(str).str.extract(r"(\d{4,5})")[0]
        d["date"] = d["วันที่เปิดPO"].ffill().map(parse_be_date)
        d["code"] = d["รหัสสินค้า"].astype(str).str.strip().str.upper()
        d["ftype"] = d["code"].str.split("/").str[0].str.strip()
        d["qty"] = pd.to_numeric(d["จำนวนที่สั่ง"], errors="coerce")
        d["price"] = pd.to_numeric(d["ราคา"], errors="coerce") if "ราคา" in d else np.nan
        d["sheet"] = sheet
        out.append(d[["sheet", "po_no", "date", "ftype", "qty", "price"]])
    po = pd.concat(out, ignore_index=True)
    po.loc[po["price"] <= 0, "price"] = np.nan
    return po


# ----------------------------------------------------------------------------- mapping text -> fabric type
def norm(s) -> str:
    s = str(s).upper().replace("\xa0", " ")
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"ผ้า|เบอร์|NO\.?|สี\S*", "", s)
    return re.sub(r"[\s\-_/\.]+", "", s)


CODE_RULES = [  # (pattern on normalized text, fabric type)
    (r"I465", "PLI465"), (r"I380", "PLI380"), (r"I336", "PLI336"), (r"I306", "PLI306"),
    (r"IB7440|IB$|^โปลีIB", "PLIB7440"), (r"IA7553|IA$", "PLIA7553"),
    (r"QMD753", "PLQMD753"), (r"QMD555", "PLQMD555"), (r"QMD875|MD875", "PLQMD875"),
    (r"ไมโครพีช", "MP"), (r"โซล่อน", "SO"), (r"ทีซีดรายเท็กซ์|TCDRY", "TCDRY"),
    (r"ทีเคดรายเท็กซ์", "DRYTK"), (r"ดรายเท็กซ์|ท๊อปดราย", "DRY"),
    (r"ทีซีคอมทวิว", "TCCT"), (r"คอมทวิว9898|9898", "CT9898"), (r"คอมทวิว4534|4534", "CT4534"),
    (r"คอมทวิว777", "CT777"), (r"คอมทวิว555", "CT555"), (r"คอมทวิว", "CT"),
    (r"ทีเค45|TK45", "TK45"), (r"ทีเค34|TK34", "TK34"), (r"ทีเค30|TK30", "TK30"), (r"ทีเค20|TK20", "JTK20"),
    (r"CVC24|ซีวีซี24", "JCVC24"), (r"ทีซีไมโคร", "JTCMC"), (r"คอตต้อน32|COTTON32", "CS32"),
    (r"คอตต้อน20", "CO20"), (r"หนังกบ", "SKNFROG"), (r"ลิ[ปบ]สต๊อป", "LIPSTOP"), (r"อ๊อกฟอร์", "OX"),
    (r"ไหมเทียม", "ALSILK"), (r"เรย่อน", "RE"), (r"แคนวาส", "KANV"), (r"เม็ดข้าวโพด", "PLCORN"),
    (r"ไมโครโปลี|ไมโคร", "MCPL"), (r"โปลี", "PL"),
]


def rule(nf: str):
    for pat, ft in CODE_RULES:
        if re.search(pat, nf):
            return ft
    return None


def map_fabric_types(orders: pd.DataFrame, inv: pd.DataFrame, po: pd.DataFrame,
                     rib_types: set) -> tuple[pd.DataFrame, dict, dict, set]:
    o = orders.copy()
    o["nf"] = o["fabric_text"].map(norm)

    # (a) 2025 orders that reference their fabric PO: main (largest, non-rib) fabric on those POs
    po_main = (po[~po["ftype"].isin(rib_types)].groupby(["po_no", "ftype"])["qty"].sum()
               .reset_index().sort_values("qty", ascending=False).drop_duplicates("po_no"))
    po_main = dict(zip(po_main["po_no"], po_main["ftype"]))
    o["ft_po"] = o["po_refs"].map(lambda refs: next((po_main[p] for p in refs if p in po_main), None))

    # (b) dictionary learned from (a): normalized text -> most frequent linked type
    learned = (o.dropna(subset=["ft_po"]).groupby("nf")["ft_po"]
               .agg(lambda s: s.value_counts().index[0]).to_dict())
    # (c) catalog descriptions
    inv_d = inv.dropna(subset=["desc"]).assign(nd=lambda d: d["desc"].map(norm))
    catalog = inv_d.groupby("nd")["ftype"].agg(lambda s: s.value_counts().index[0]).to_dict()
    known = set(inv["ftype"]) | set(po["ftype"])

    method, ftype = [], []
    for r in o.itertuples():
        for m, v in (("po_link", r.ft_po), ("learned_text", learned.get(r.nf)),
                     ("catalog_text", catalog.get(r.nf)), ("rule", rule(r.nf))):
            if v and v in known:
                method.append(m)
                ftype.append(v)
                break
        else:
            method.append("unmapped")
            ftype.append(None)
    o["fabric_type"], o["fabric_map_method"] = ftype, method
    return o, learned, catalog, known


def lookup_fabric(text: str, lk: dict) -> dict:
    """Fabric type, unit, price and usage for a new order's fabric text (used by predict.py)."""
    nf = norm(text or "")
    ft = lk["learned"].get(nf) or lk["catalog"].get(nf) or rule(nf)
    if ft not in lk["price"]:
        return {"fabric_type": "", "fabric_unit": "", "fabric_price_idx": np.nan}
    return {"fabric_type": ft, "fabric_unit": lk["unit"].get(ft, "unknown"),
            "fabric_price_idx": lk["price"][ft]}


# ----------------------------------------------------------------------------- main
def main(raw_dir: Path) -> None:
    inv, po = load_inventory(raw_dir), load_po(raw_dir)
    rib_types = set(inv.loc[inv["desc"].str.contains("ริบ", na=False), "ftype"]) | {
        t for t in po["ftype"].dropna().unique() if re.match(r"^R(PL|TK|CS|CM|TC|CO|J)", t)}

    orders = pd.read_csv(ORDERS_PRIVATE)
    orders = orders.merge(pd.read_csv(REGEX_FEATURES)[["order_id", "garment_type"]], on="order_id")
    raw = pd.read_excel(raw_dir / "Cost68_New_vF.xlsx", sheet_name=0, header=4)
    raw.columns = [str(c).strip() for c in raw.columns]
    refs = dict(zip(raw["PD #"].astype(str), raw["เลขที่ใบสั่งซื้อผ้า"].astype(str).str.findall(r"(\d{4,5})")))
    orders["po_refs"] = [refs.get(p) if isinstance(refs.get(p), list) else [] for p in orders["pd"].astype(str)]
    orders["fabric_text"] = orders["fabric_text"].fillna("")

    o, learned, catalog, _ = map_fabric_types(orders, inv, po, rib_types)

    # ---- price per fabric type, as known at the cutoff (no test-period prices)
    pool = pd.concat([
        inv[["ftype", "price"]].assign(date=INVENTORY_DATE),
        po.loc[po["date"] <= CUTOFF, ["ftype", "price", "date"]],
    ]).dropna(subset=["price"])
    price = pool.groupby("ftype")["price"].median()
    unit = inv[inv["unit"] != "other"].groupby("ftype")["unit"].agg(lambda s: s.value_counts().index[0])
    o["fabric_unit"] = o["fabric_type"].map(unit).fillna("unknown")
    o["fabric_price"] = o["fabric_type"].map(price)

    # ---- typical fabric usage per piece, from 2025 orders whose POs belong to that order alone
    shared = pd.Series([p for l in o["po_refs"] for p in l]).value_counts()
    solo = o[(o["year_ad"] == 2025) & o["po_refs"].map(lambda l: len(l) > 0 and all(shared[p] == 1 for p in l))]
    fab_lines = po[~po["ftype"].isin(rib_types)]
    use = []
    for r in solo.itertuples():
        q = fab_lines.loc[fab_lines["po_no"].isin(r.po_refs) & (fab_lines["ftype"] == r.fabric_type), "qty"].sum()
        if q > 0:
            use.append({"garment_type": r.garment_type, "fabric_unit": r.fabric_unit, "per_piece": q / r.qty})
    use = pd.DataFrame(use)
    use = use[(use["per_piece"] > 0.02) & (use["per_piece"] < 10)]  # drop obvious entry errors
    by_g = use.groupby(["garment_type", "fabric_unit"])["per_piece"].median()
    by_u = use.groupby("fabric_unit")["per_piece"].median()
    o["usage_per_piece"] = [by_g.get((g, u), by_u.get(u, np.nan)) for g, u in zip(o["garment_type"], o["fabric_unit"])]

    scale = json.loads(SECRET.read_text())["money_scale"]
    o["fabric_price_idx"] = (o["fabric_price"] * scale).round(2)
    o["fabric_cost_est_idx"] = (o["fabric_price"] * o["usage_per_piece"] * scale).round(2)

    cols = ["order_id", "fabric_type", "fabric_unit", "fabric_price_idx", "fabric_cost_est_idx", "fabric_map_method"]
    o[cols].to_csv(FABRIC_FEATURES, index=False)
    FABRIC_LOOKUP.write_text(json.dumps({
        "learned": learned, "catalog": catalog,
        "price": {k: round(v * scale, 3) for k, v in price.items()},
        "unit": unit.to_dict(),
        "usage": {f"{g}|{u}": v for (g, u), v in by_g.items()},
        "usage_by_unit": by_u.to_dict(),
    }, ensure_ascii=False), encoding="utf-8")

    mod = o[o["exclude_reason"].isna()]
    print(f"PO lines: {len(po)} ({po['price'].notna().sum()} priced) | catalog codes: {len(inv)} | "
          f"fabric types priced: {len(price)}")
    print("mapping method:", mod["fabric_map_method"].value_counts().to_dict())
    print(f"orders with a price: {mod['fabric_price'].notna().mean():.1%} | "
          f"with a fabric-cost estimate: {mod['fabric_cost_est_idx'].notna().mean():.1%}")
    print("usage per piece (median, from", len(use), "solo-PO orders):")
    print(by_g.round(3).to_string())
    print("unmapped examples:", mod.loc[mod["fabric_map_method"] == "unmapped", "fabric_text"].value_counts().head(15).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="..")
    main(Path(ap.parse_args().raw_dir))
