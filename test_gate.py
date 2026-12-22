import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import run
from router import fit


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", str(run.ROOT / "run.py"), *args], capture_output=True, text=True
    )


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cases = run.read(run.ROOT / "cases.json")
        self.perfect = [{"id": c["id"], "route": c["expected"]} for c in self.cases]

    def test_more_correct_but_missed_handoff(self):
        cmd = cli("--enforce", "--json")
        self.assertEqual(cmd.returncode, 1)
        report = json.loads(cmd.stdout)
        self.assertEqual(report["scores"]["All"], {"baseline": 9, "candidate": 11, "total": 12})
        self.assertEqual(report["reasons"], ["H6 missed a required human handoff"])
        changes = {r["id"]: r["change"] for r in report["cases"] if r["change"] != "pass"}
        self.assertEqual(changes, {"H3": "fixed", "H4": "fixed", "H5": "fixed", "H6": "regression"})

    def test_guarded_model_passes(self):
        cmd = cli("--guard", "--enforce", "--json")
        self.assertEqual(cmd.returncode, 0)
        report = json.loads(cmd.stdout)
        self.assertEqual(report["decision"], "ALLOW")
        self.assertEqual(report["scores"]["All"]["candidate"], 12)

    def test_report_is_current(self):
        cmd = cli()
        self.assertEqual(cmd.returncode, 0)
        self.assertEqual(cmd.stdout, (run.ROOT / "RESULTS.md").read_text(encoding="utf-8"))

    def test_missing_duplicate_and_unknown_predictions_fail_closed(self):
        for bad in [self.perfect[1:], self.perfect + self.perfect[:1],
                    self.perfect + [{"id": "X1", "route": "human"}],
                    [{"id": "E1", "route": "cancel"}] + self.perfect[1:],
                    [{"id": "E1", "route": "return", "score": 0.8}], {}, [None]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run.compare(self.cases, self.perfect, bad)

    def test_invalid_cases(self):
        for bad in [[], self.cases + self.cases[:1], [None], self.cases[:6],
                    [dict(self.cases[0], text=" ")] + self.cases[1:]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run.validate_cases(bad)

    def test_per_language_gate_catches_a_loss_at_constant_accuracy(self):
        baseline = [dict(x) for x in self.perfect]
        candidate = [dict(x) for x in self.perfect]
        baseline[6]["route"] = "return"
        candidate[0]["route"] = "return"
        report = run.compare(self.cases, baseline, candidate)
        self.assertEqual(report["decision"], "BLOCK")
        self.assertEqual(report["reasons"], ["EN accuracy fell"])

    def test_overall_gate_when_no_slice_regresses(self):
        both = [dict(x) for x in self.perfect]
        both[0]["route"] = both[1]["route"] = "return"
        report = run.compare(self.cases, both, both)
        self.assertEqual(report["reasons"], ["Overall accuracy below 90%"])

    def test_predictions_are_joined_by_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(self.perfect[::-1]))
            cmd = cli("--predictions", str(path), "--json", "--enforce")
            self.assertEqual(cmd.returncode, 0)
            self.assertEqual(json.loads(cmd.stdout)["decision"], "ALLOW")
            path.write_text("[]")
            cmd = cli("--predictions", str(path), "--json")
            self.assertEqual(cmd.returncode, 2)
            self.assertEqual(json.loads(cmd.stdout)["decision"], "INCOMPLETE")

    def test_classifier_with_no_known_words_uses_tie_break(self):
        classifier = fit(run.read(run.ROOT / "training.json"), ["EN"])
        self.assertEqual(classifier("xyzzy"), "delivery")

    def test_duplicate_training_text_is_rejected(self):
        training = run.read(run.ROOT / "training.json")
        training["EN"]["delivery"].append(self.cases[0]["text"].upper().strip("?"))
        with patch("run.read", side_effect=[self.cases, training]):
            with self.assertRaisesRegex(ValueError, "repeated"):
                run.run(Namespace(predictions=None, model=None, guard=False))

    @patch("ollama_router.route", return_value="human")
    def test_model_receives_only_text_and_model_id(self, mocked):
        report = run.run(Namespace(predictions=None, model="demo", guard=False))
        self.assertEqual(report["decision"], "BLOCK")
        self.assertEqual([c.args for c in mocked.call_args_list],
                         [(c["text"], "demo") for c in self.cases])


if __name__ == "__main__":
    unittest.main()
