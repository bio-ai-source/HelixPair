import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from helixpair_reader.cli import EXAMPLES, lookup, main
from helixpair_reader.bank import audit
from helixpair_reader.counts import state_rows
from helixpair_reader.panel import evaluate
from helixpair_reader.profile import profile


def example(k=180):
    panel = json.loads(EXAMPLES.joinpath("panel.json").read_text())
    panel.update(target_count=k, background_count=300-k)
    return panel


class ReaderTests(unittest.TestCase):
    def test_reference_bank_and_opportunity_weighting(self):
        demo = audit(EXAMPLES.joinpath("references.csv"))
        self.assertEqual({r["pair"]: r["status"] for r in demo},
                         {"ATOH1_ERG": "unresolved", "POU4F1_ERG": "estimated_witness"})
        with tempfile.TemporaryDirectory() as t:
            refs = Path(t) / "refs.csv"
            opp = Path(t) / "opp.csv"
            refs.write_text("pair,reference,count_threshold,kl_left,kl_right,bce_left,bce_right\nP,R,0.2,0,0,0,0\n")
            opp.write_text("pair,reference,group,opportunity,left_log_weight,right_log_weight\n"
                           f"P,R,target,1,{math.log(4)},0\nP,R,target,3,0,0\nP,R,background,1,0,0\n")
            r = audit(refs, opportunities=opp)[0]
            self.assertAlmostEqual(r["max_feasible"], math.log(1.75))
            self.assertEqual(r["status"], "estimated_witness")
            self.assertIsNone(r["full_class_upper"])

    def test_panel_decisions_and_unobserved_inputs(self):
        for k, expected in [(160, "below_count_support"), (170, "feasible_witness"),
                            (172, "unresolved"), (180, "independent_excluded")]:
            with self.subTest(k=k):
                output = evaluate(example(k))
                self.assertEqual(output["status"], expected)
                self.assertTrue(output["lower_reference"] <= output["upper_reference"])
        panel = example()
        panel["complete_joint_support"] = False
        self.assertIsNone(evaluate(panel)["upper_reference"])
        panel = example()
        panel["independent_confirmation"] = False
        self.assertEqual(evaluate(panel)["status"], "exploratory_counts")

    def test_bad_inputs_and_feasibility(self):
        panel = example()
        panel["target_joint"][0][0] = 0.9
        with self.assertRaises(ValueError):
            evaluate(panel)
        panel = example(170)
        panel["reference_pairs"][0]["left"] = [1.9, 0.1]
        result = evaluate(panel)
        self.assertFalse(result["references_checked"][-1]["feasible"])
        self.assertEqual(result["status"], "unresolved")
        panel = example()
        panel["target_count"] = 0
        self.assertTrue(evaluate(panel)["lower_count_is_minus_infinity"])

    def test_examples_and_real_matched_counts(self):
        with tempfile.TemporaryDirectory() as t:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["examples", t]), 0)
            f = Path(t)/"four_state.csv"
            ref = "CGCATTGTTAATGCTAATAGA"
            values = state_rows(f, reference=ref)
            self.assertEqual(len(values), 4)
            for r in values:
                self.assertAlmostEqual(r["total"] - r["monomers"], r["interaction"])
                self.assertAlmostEqual(r["delta_total"] - r["delta_monomers"], r["delta_interaction"])
            self.assertAlmostEqual(values[0]["interaction"], math.log((425.5 * 848.5) / (2043.5 * 1122.5)))
            self.assertIsNone(state_rows(f, 100000)[0]["interaction"])
            with self.assertRaises(ValueError):
                state_rows(f, reference="absent")
            with f.open("a") as s:
                s.write("Sox2K57EOct4,1,CGCATTGTTAATGCTAATAGA,1,1,1,1\n")
            with self.assertRaises(ValueError):
                state_rows(f)

    def test_published_atlas(self):
        result = lookup("pou4f1", "ErG")
        self.assertEqual(result["d_star"], 0)
        self.assertTrue(result["witness_also_passes_held_gates"])
        self.assertIsNone(result["full_class_upper"])
        with self.assertRaises(ValueError):
            lookup("not_recorded", "not_recorded")

    def test_profile_exposure_and_quality(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t)/"test.fastq"
            f.write_text("@a\nAACC\n+\nIIII\n@b\nGGTT\n+\nIIII\n@c\nAANC\n+\nIIII\n@d\nAACC\n+\n!!!I\n")
            row = profile(f, ["AA.CC"], 4, 0, 20)[0]
            self.assertEqual((row["records"], row["eligible_reads"], row["count"], row["oriented_opportunities"]), (4, 2, 2, 4))
            self.assertEqual(row["rate"], 0.5)
            f.write_text("@a\nAA\n+\n")
            with self.assertRaises(ValueError):
                profile(f, ["A.A"], 2, 0, 0)


if __name__ == "__main__":
    unittest.main()
