"""The structured attributes we extract from the free-text job and fabric descriptions.

Both extractors (keyword rules in extract_regex.py, Claude in extract_llm.py) produce exactly
these fields with these allowed values, so they can be compared head-to-head against
hand labels and swapped as model inputs.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

GARMENT = Literal[
    "tshirt", "polo", "shirt", "work_shirt", "jacket", "vest", "pants",
    "apron", "cap", "bag", "set_or_dress", "other",
]
SLEEVE = Literal["short", "long", "sleeveless", "not_applicable", "unknown"]
COLLAR = Literal["round", "v_neck", "polo", "mandarin", "shirt_collar", "hood", "not_applicable", "unknown"]
FABRIC = Literal[
    "polyester", "polyester_micro", "drytex", "cotton", "cvc", "tc_tk_blend",
    "twill_woven", "rayon_silk", "other", "unknown",
]

FIELDS = ["garment_type", "sleeve", "collar", "fabric_family", "sublimation", "contrast_panels", "is_kids"]
CATEGORICAL_FIELDS = ["garment_type", "sleeve", "collar", "fabric_family"]
BOOL_FIELDS = ["sublimation", "contrast_panels", "is_kids"]

ALLOWED = {
    "garment_type": list(GARMENT.__args__),
    "sleeve": list(SLEEVE.__args__),
    "collar": list(COLLAR.__args__),
    "fabric_family": list(FABRIC.__args__),
    "sublimation": [True, False],
    "contrast_panels": [True, False],
    "is_kids": [True, False],
}

# Plain-language definitions, shared by the LLM prompt and the hand-labeling sheet
GUIDE = """
garment_type: tshirt = knit crew/V-neck tee (เสื้อคอกลม, เสื้อคอวี, เสื้อยืด, เสื้อกล้าม);
  polo = knit polo shirt (เสื้อคอโปโล, เสื้อโปโล); shirt = woven button shirt incl. mandarin-collar
  shirts (เสื้อเชิ้ต, เสื้อคอจีน); work_shirt = workshop/mechanic/technician shirt (เสื้อช็อป, เสื้อช่าง);
  jacket = jacket/coat/suit jacket (แจ๊คเก็ต, สูท, เสื้อกันหนาว); vest = vest (เสื้อกั๊ก);
  pants = trousers/shorts (กางเกง); apron = apron/bib (ผ้ากันเปื้อน, เอี๊ยม);
  cap = cap/hat (หมวก); bag = bag/sack (กระเป๋า, ถุง); set_or_dress = full uniform set, dress,
  gown or cape (ชุด..., ชุดคลุม, ชุดคลุมท้อง); other = anything else.
sleeve: short (แขนสั้น), long (แขนยาว), sleeveless (แขนกุด, กล้าม); not_applicable for pants, aprons,
  caps, bags; unknown if a top does not say.
collar: round (คอกลม), v_neck (คอวี), polo (คอโปโล / ปกโปโล), mandarin (คอจีน), shirt_collar (ปกเชิ้ต,
  ปกฮาวาย, ปกเชิ้ตของเสื้อช็อป), hood (ฮู้ด); not_applicable for non-tops; unknown if a top does not say.
fabric_family (from the fabric text): polyester = plain polyester / "โปลี" codes such as I465, I380, QMD;
  polyester_micro = micro polyester (ไมโคร, ไมโครพีช, จูติไมโคร); drytex = dry-fit (ดรายเท็กซ์, ท๊อปดราย);
  cotton = 100% cotton (คอตต้อน, cotton no. 20/32); cvc = CVC / ซีวีซี (cotton-rich blend);
  tc_tk_blend = TC / TK / T/C poly-cotton blends (ทีซี, ทีเค, ทีคอต, จูติ ทีซี);
  twill_woven = woven workwear/bag fabrics (คอมทวิว, เซมิคอม, อ๊อกฟอร์ด, แคนวาส, ลิปสต๊อป, โทเร);
  rayon_silk = rayon / artificial silk (เรย่อน, ไหมเทียม, ไหมอิตาลี); other; unknown if blank.
sublimation: true if the item is sublimation printed (พิมพ์ซับ, ซับลิเมชั่น).
contrast_panels: true if the garment mixes colours/panels (ตัดต่อ, sleeves or shoulders in another colour,
  e.g. "สีขาว แขนแดง").
is_kids: true only for children's garments (เสื้อเด็ก). NOTE "เด็กปั้ม" means gas-station attendant
  (an adult uniform), not a child.
""".strip()


class Attributes(BaseModel):
    garment_type: GARMENT
    sleeve: SLEEVE
    collar: COLLAR
    fabric_family: FABRIC
    fabric_code: str = Field(
        description="Normalised fabric product code in upper case without spaces, e.g. 'I465', 'QMD753', "
                    "'CVC24', 'COTTON32'; empty string if none is given."
    )
    sublimation: bool
    contrast_panels: bool
    is_kids: bool


class LabeledItem(Attributes):
    id: int = Field(description="The id given for this row in the input")


class Batch(BaseModel):
    items: list[LabeledItem]
