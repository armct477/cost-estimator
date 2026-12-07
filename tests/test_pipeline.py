"""Tests for input handling and leakage safety. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract_regex import regex_extract  # noqa: E402
from features import add_history  # noqa: E402
from predict import MODEL_PATH, InputError, estimate, load_bundle  # noqa: E402


class TestKeywordRules(unittest.TestCase):
    def test_polo(self):
        a = regex_extract("เสื้อคอโปโล สีกรมท่า แขนสั้น", "จูติ CVC 24")
        self.assertEqual((a["garment_type"], a["sleeve"], a["collar"], a["fabric_family"]),
                         ("polo", "short", "polo", "cvc"))

    def test_empty_text(self):
        a = regex_extract(None, None)
        self.assertEqual(a["garment_type"], "other")
        self.assertEqual(a["fabric_family"], "unknown")

    def test_known_weakness_gas_attendant(self):
        # "เด็กปั้ม" = gas-station attendant (adult); the keyword rules wrongly mark it as kids'.
        self.assertTrue(regex_extract("เสื้อเด็กปั้ม", "")["is_kids"])


class TestColour(unittest.TestCase):
    def test_first_colour_wins(self):
        from prepare_data import colour
        self.assertEqual(colour("เสื้อโปโล สีกรมท่า ปกขาว"), "navy")
        self.assertEqual(colour("สีแดงเลือดหมู"), "maroon")
        self.assertEqual(colour(None), "unknown")


class TestFabricMapping(unittest.TestCase):
    def test_rules(self):
        from fabric_features import norm, rule
        self.assertEqual(rule(norm("โปลี I 465")), "PLI465")
        self.assertEqual(rule(norm("ทีซี คอมทวิว")), "TCCT")
        self.assertEqual(rule(norm("คอตต้อน เบอร์ 32")), "CS32")

    def test_be_dates(self):
        from fabric_features import parse_be_date
        self.assertEqual(parse_be_date(110369), pd.Timestamp("2026-03-11"))
        self.assertTrue(pd.isna(parse_be_date("not a date")))


class TestHistoryHasNoLeakage(unittest.TestCase):
    def test_only_earlier_orders_used(self):
        df = pd.DataFrame({"customer_id": ["A", "A", "A"], "garment_type": ["polo"] * 3,
                           "log_cost": [1.0, 2.0, 3.0]})
        h = add_history(df)
        self.assertTrue(np.isnan(h.loc[0, "cust_prior_med"]))   # first order: no history
        self.assertEqual(h.loc[1, "cust_garment_last"], 1.0)    # sees order 0 only
        self.assertEqual(h.loc[2, "cust_prior_med"], 1.5)       # median of orders 0,1, not 2

    def test_repeat_job_uses_earlier_cost_only(self):
        df = pd.DataFrame({"customer_id": ["A", "B", "A"], "garment_type": ["polo"] * 3, "qty": [100] * 3,
                           "job_id": ["J1", "J2", "J1"], "deco_vendor_id": ["D1"] * 3,
                           "fabric_type": ["PL1"] * 3, "fabric_family": ["polyester"] * 3,
                           "log_fabric_cost_est": [1.0] * 3, "fabric_cost_idx": [3.0, 3.0, 3.0],
                           "print_cost_idx": [1.0, 2.0, 3.0], "trims_cost_idx": [0.0] * 3,
                           "log_cost": [1.0, 2.0, 3.0]})
        h = add_history(df)
        self.assertTrue(np.isnan(h.loc[0, "h_job_last_cost"]))
        self.assertEqual(h.loc[2, "h_job_last_cost"], 1.0)      # job J1's earlier order, not itself
        self.assertAlmostEqual(h.loc[2, "h_vendor_garment_med_print"], np.median(np.log1p([1.0, 2.0])))


@unittest.skipUnless(MODEL_PATH.exists(), "run src/train_eval.py first")
class TestPredictInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = load_bundle()

    def test_normal(self):
        out = estimate({"qty": 500, "job_text": "เสื้อคอโปโล แขนสั้น", "fabric_text": "จูติ CVC 24"}, self.b)
        lo, hi = out["range_80pct"]
        self.assertTrue(lo <= out["unit_cost_estimate"] <= hi)

    def test_missing_qty(self):
        with self.assertRaises(InputError):
            estimate({"job_text": "เสื้อคอกลม"}, self.b)

    def test_bad_qty(self):
        for q in [0, -5, "abc", 12.5, float("nan")]:
            with self.assertRaises(InputError):
                estimate({"qty": q}, self.b)

    def test_bad_category(self):
        with self.assertRaises(InputError):
            estimate({"qty": 100, "garment_type": "spaceship"}, self.b)

    def test_unknown_customer_and_odd_values_warn(self):
        out = estimate({"qty": 10_000_000, "customer_id": "C999", "fabric_weight_g": 5000}, self.b)
        w = " ".join(out["warnings"])
        self.assertIn("outside the range", w)
        self.assertIn("treated as 'OTHER'", w)
        self.assertIn("looks wrong", w)
        self.assertIn("no labour_cost", w)

    def test_labour_and_colour(self):
        out = estimate({"qty": 500, "job_text": "เสื้อโปโล สีกรมท่า", "fabric_text": "จูติ CVC 24",
                        "labour_cost": 20}, self.b)
        self.assertEqual(out["inputs_used"]["fabric_colour"], "navy")
        cheap = estimate({"qty": 500, "fabric_text": "จูติ CVC 24", "labour_cost": 10}, self.b)
        dear = estimate({"qty": 500, "fabric_text": "จูติ CVC 24", "labour_cost": 40}, self.b)
        self.assertLess(cheap["unit_cost_estimate"], dear["unit_cost_estimate"])
        with self.assertRaises(InputError):
            estimate({"qty": 500, "labour_cost": -3}, self.b)
        with self.assertRaises(InputError):
            estimate({"qty": 500, "fabric_colour": "plaid"}, self.b)

    def test_repeat_job(self):
        h = self.b["history"]
        job = h["job_id"][h["job_id"] != "UNKNOWN"].iloc[-1]
        out = estimate({"qty": 300, "job_id": job, "labour_cost": 15}, self.b)
        self.assertNotIn("has no earlier orders", " ".join(out["warnings"]))
        out = estimate({"qty": 300, "job_id": "J9999", "labour_cost": 15}, self.b)
        self.assertIn("has no earlier orders", " ".join(out["warnings"]))

    def test_unmatched_fabric_warns(self):
        if not self.b.get("fabric_lookup"):
            self.skipTest("no fabric price list (private file) in this copy")
        out = estimate({"qty": 300, "job_text": "เสื้อคอกลม", "fabric_text": "ผ้าลึกลับ XYZ"}, self.b)
        self.assertIn("not matched to a catalog fabric", " ".join(out["warnings"]))

    def test_missing_price_list_warns(self):
        if "log_fabric_price" not in self.b["columns"]:
            self.skipTest("model does not use fabric prices")
        out = estimate({"qty": 300, "job_text": "เสื้อคอกลม", "fabric_text": "จูติ CVC 24"},
                       {**self.b, "fabric_lookup": None})
        self.assertIn("no fabric price list", " ".join(out["warnings"]))

    def test_not_a_dict(self):
        with self.assertRaises(InputError):
            estimate(["qty", 5], self.b)


if __name__ == "__main__":
    unittest.main()
