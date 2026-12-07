"""Create the hand-labeling sheet used to evaluate the two text extractors.

Samples N unique (job, fabric) descriptions and writes an Excel sheet with drop-down lists.
A person (not the AI) fills in the true attributes; the sheet never shows either extractor's
answer, so the labels are not anchored on them.

Usage: python src/make_label_sheet.py [--n 100]
       -> data/private/gold_labels_TODO.xlsx   (fill it in, save as data/private/gold_labels.xlsx)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GOLD_TODO, ORDERS_PRIVATE, REGEX_FEATURES  # noqa: E402
from schema import ALLOWED, FIELDS, GUIDE  # noqa: E402


def main(n: int, seed: int = 561) -> None:
    df = pd.read_csv(ORDERS_PRIVATE)
    df = df[df["exclude_reason"].isna()].merge(pd.read_csv(REGEX_FEATURES)[["order_id", "garment_type"]],
                                               on="order_id")
    uniq = df.drop_duplicates(["job_text", "fabric_text"])
    # 70% simple random sample + 30% from less common garment types, so rare classes are tested
    rare = uniq[~uniq["garment_type"].isin(["tshirt", "polo"])]
    n_rare = int(n * 0.3)
    pick_rare = rare.sample(min(n_rare, len(rare)), random_state=seed)
    pick_rand = uniq.drop(pick_rare.index).sample(n - len(pick_rare), random_state=seed)
    sample = pd.concat([pick_rand, pick_rare]).sample(frac=1, random_state=seed)

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    header = ["order_id", "job_text", "fabric_text", *FIELDS, "notes"]
    ws.append(header)
    for r in sample.itertuples():
        ws.append([r.order_id, r.job_text, r.fabric_text] + [None] * len(FIELDS) + [None])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    ws.column_dimensions["B"].width = 55
    ws.column_dimensions["C"].width = 28
    for i, f in enumerate(FIELDS):
        col = chr(ord("D") + i)
        ws.column_dimensions[col].width = 16
        opts = ",".join("TRUE,FALSE".split(",") if isinstance(ALLOWED[f][0], bool) else ALLOWED[f])
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=False)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(sample) + 1}")
    ws.freeze_panes = "D2"

    g = wb.create_sheet("guide")
    for line in ["Fill every coloured column using the drop-downs. Judge from the text only.", ""] + GUIDE.splitlines():
        g.append([line])
    g.column_dimensions["A"].width = 140
    for row in g.iter_rows():
        row[0].alignment = Alignment(wrap_text=True)

    wb.save(GOLD_TODO)
    print(f"wrote {GOLD_TODO} with {len(sample)} rows ({len(pick_rare)} from rarer garment types)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    main(ap.parse_args().n)
