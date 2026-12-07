"""Step 2a (non-AI baseline): keyword rules that turn Thai job / fabric text into attributes.

This is the "reasonable non-AI approach" for the text-structuring step: a hand-written keyword
list of the kind a staff member could maintain in Excel. Same output schema as the LLM extractor.

Usage: python src/extract_regex.py   ->  data/features_regex.csv (public, no free text)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ORDERS_PRIVATE, REGEX_FEATURES  # noqa: E402

# Order matters: first match wins
GARMENT_RULES = [
    ("apron", r"ผ้ากันเปื้อน|เอี๊ยม|apron"),
    ("cap", r"หมวก|cap\b"),
    ("bag", r"กระเป๋า|ถุง|bag\b"),
    ("pants", r"กางเกง|pants"),
    ("vest", r"เสื้อกั๊ก|กั๊ก|vest"),
    ("jacket", r"แจ๊?็?คเก็ต|แจ็คเก็ต|jacket|สูท|กันหนาว"),
    ("work_shirt", r"ช๊อป|ช็อป|ช้อป|ช่าง"),
    ("polo", r"โปโล|polo"),
    ("shirt", r"เชิ้ต|เชิ๊ต|คอจีน|shirt"),
    ("tshirt", r"คอกลม|คอวี|เสื้อยืด|กล้าม|t-?shirt"),
    ("set_or_dress", r"^ชุด|\bชุด"),
]
NON_TOPS = {"pants", "apron", "cap", "bag"}

FABRIC_RULES = [
    ("polyester_micro", r"ไมโคร|micro"),
    ("drytex", r"ดราย|dry"),
    ("cvc", r"cvc|ซีวีซี"),
    ("tc_tk_blend", r"ทีซี|ทีเค|ทีคอต|\btc\b|\btk\b|t/c"),
    ("twill_woven", r"ทวิว|คอม|อ๊อกฟอร์|oxford|แคนวาส|canvas|ลิ[ปบ]สต๊อป|โทเร"),
    ("rayon_silk", r"เรย่อน|ไหม|rayon"),
    ("cotton", r"คอตต้อน|cotton|ฝ้าย"),
    ("polyester", r"โปลี|poly|\bI\s?\d{3}|QMD|โซล่อน"),
]


def _first(rules, text: str, default: str) -> str:
    for label, pat in rules:
        if re.search(pat, text, flags=re.IGNORECASE):
            return label
    return default


def fabric_code(fabric: str) -> str:
    m = re.search(r"\b([A-Z]{1,4})\s?(\d{3,4})\b", fabric.upper())
    if m:
        return m.group(1) + m.group(2)
    m = re.search(r"(?:CVC|เบอร์)\s?(\d{2})", fabric, flags=re.IGNORECASE)
    if m:
        return ("CVC" if "CVC" in fabric.upper() else "COTTON") + m.group(1)
    return ""


def regex_extract(job: str | None, fabric: str | None) -> dict:
    job = job or ""
    fabric = fabric or ""
    g = _first(GARMENT_RULES, job, "other")
    top = g not in NON_TOPS
    if not top:
        sleeve, collar = "not_applicable", "not_applicable"
    else:
        sleeve = ("long" if re.search(r"แขนยาว|ขายาว", job) else
                  "short" if re.search(r"แขนสั้น", job) else
                  "sleeveless" if re.search(r"แขนกุด|กล้าม", job) else "unknown")
        collar = ("round" if "คอกลม" in job else
                  "v_neck" if "คอวี" in job else
                  "polo" if re.search(r"โปโล", job) else
                  "mandarin" if "คอจีน" in job else
                  "hood" if "ฮู้ด" in job else
                  "shirt_collar" if re.search(r"ปกเชิ้ต|เชิ้ต|ช๊อป|ช็อป", job) else "unknown")
    return {
        "garment_type": g,
        "sleeve": sleeve,
        "collar": collar,
        "fabric_family": _first(FABRIC_RULES, fabric, "other" if fabric else "unknown"),
        "fabric_code": fabric_code(fabric),
        "sublimation": bool(re.search(r"พิมพ์\s*ซับ|ซับลิ|sublim", job, flags=re.IGNORECASE)),
        "contrast_panels": bool(re.search(r"ตัดต่อ|แขน\s*สี|แขน(?:แดง|ดำ|เทา|ขาว|เขียว|ฟ้า|น้ำเงิน|กรม)", job)),
        "is_kids": "เด็ก" in job,  # naive: also fires on "เด็กปั้ม" (gas-station attendant)
    }


def main() -> None:
    df = pd.read_csv(ORDERS_PRIVATE)
    feats = [regex_extract(j if isinstance(j, str) else None, f if isinstance(f, str) else None)
             for j, f in zip(df["job_text"], df["fabric_text"])]
    out = pd.concat([df[["order_id"]], pd.DataFrame(feats)], axis=1)
    out.to_csv(REGEX_FEATURES, index=False)
    print(out["garment_type"].value_counts().to_string())
    print("fabric:", out["fabric_family"].value_counts().to_dict())


if __name__ == "__main__":
    main()
