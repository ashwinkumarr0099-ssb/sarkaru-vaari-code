"""Offline demo, hot-path parity, integrity checks and CPU episode boundaries."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import network_context
from network_hybrid import tree_scores
from prepare_review import strict_cutoff
from round1 import walkthrough, render, pick_row, live
import services as api
from test_cpu import records


class Presentation(unittest.TestCase):
    def test_interactive_reveal_with_no_csv(self):
        capture = io.StringIO()
        with TemporaryDirectory() as folder, patch.object(api, "DATA", Path(folder)), \
                redirect_stdout(capture), patch("builtins.input", side_effect=["abc", "100", "399", "", "q"]):
            live()
            with self.assertRaises(ValueError):
                pick_row(0)
            with self.assertRaises(ValueError):
                pick_row(82333)
            (Path(folder) / "UNSW_NB15_testing-set.csv").write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "checksum"):
                pick_row(399)
        printed = capture.getvalue()
        self.assertIn("Full test CSV unavailable", printed)
        self.assertLess(printed.index("Quiet decision"), printed.index("Recorded label: Fuzzers"))

    def test_judge_can_choose_any_row(self):
        if not (api.DATA / "UNSW_NB15_testing-set.csv").exists():
            self.skipTest("Optional test partition absent")
        for number in (1, 399, 82332):
            case = pick_row(number)
            self.assertEqual(case["test_row"], number)
            self.assertEqual(tuple(case["record"]), api.CONTEXT_FEATURES)
            self.assertEqual(case["label"], int(case["family"] != "Normal"))
        self.assertEqual(pick_row(399)["record"], api.get_review_benchmark()["examples"]["disagreement"]["record"])

    def test_no_training_or_local_data(self):
        with TemporaryDirectory() as folder, patch.object(api, "DATA", Path(folder)), \
                patch.object(api, "_fit", side_effect=AssertionError("no fitting")), \
                patch("sklearn.ensemble.HistGradientBoostingClassifier.fit",
                      side_effect=AssertionError("no boosting fit")):
            demo = walkthrough()
        text = json.dumps(demo, allow_nan=False)
        for alias in ("demo-user", "demo-host"):
            self.assertNotIn(alias, text)
        incident = demo["incident"]
        self.assertEqual(incident["network_only"], "Review")
        self.assertEqual(incident["linked"]["priority"], "Critical")
        self.assertEqual(incident["linked"]["source"], "synthetic")
        self.assertEqual(incident["linked"]["flagged_count"], 3)
        self.assertEqual((incident["repeated_flags"], incident["alerts"]), (2, 1))
        self.assertEqual(len(demo["family_holdouts"]["Boosting"]["families"]), 9)
        self.assertEqual(len(demo["examples"]), 5)
        with redirect_stdout(io.StringIO()) as out:
            render(demo)
        self.assertIn("Fuzzers", out.getvalue())

    def test_circuit_reconstructs_hybrid(self):
        summary = api.get_context_benchmark()
        trees = network_context._artifact("context_trees.json", summary)
        for name, sample in api.get_review_benchmark()["examples"].items():
            record = sample["record"]
            result = api.compare_context(record)
            circuit = result["circuit"]
            probs = circuit["basis_probabilities"]
            self.assertAlmostEqual(sum(probs), 1, delta=.00001)
            self.assertEqual(np.shape(circuit["ry_radians"]), (2, 4))
            self.assertTrue(circuit["simulated"])
            self.assertNotIn("hybrid_explanation", result)
            features = [record[k] for k in api.CONTEXT_FEATURES] + probs
            hybrid = result["models"]["Context hybrid"]
            self.assertAlmostEqual(tree_scores([features], trees)[0], hybrid["score"])
            for policy, decision in hybrid["decisions"].items():
                direct = api.predict_network(record, policy)
                self.assertEqual(decision["threshold"], direct["threshold"])
                self.assertEqual(decision["prediction"], direct["prediction"])
            flagged = hybrid["decisions"]["hybrid_quiet"]["prediction"] == "Attack"
            self.assertEqual(flagged, name in ("confirmed", "disagreement", "false_alarm"))
            if name == "disagreement":
                self.assertEqual(result["models"]["Context boosting"]["decisions"]["hybrid_quiet"]["prediction"],
                                 "Normal")
                self.assertEqual(sample["label"], 1)

    def test_tied_budget_and_checksums(self):
        self.assertGreater(strict_cutoff(np.zeros(100), np.array([.9, .9]+[.1]*98)), .9)
        with self.assertRaises(ValueError):
            strict_cutoff(np.ones(10), np.ones(10))
        saved = api.get_review_benchmark()
        sample = saved["examples"]["normal"]["record"]
        with patch.object(api, "get_review_benchmark", return_value=dict(saved, classical_sha256="bad")):
            with self.assertRaises(ValueError):
                api.compare_context(sample)

    def test_full_control_and_strict_replay(self):
        if not api._files():
            self.skipTest("Optional raw UNSW partition absent")
        from evaluate_context import load, PARTS
        df = load(PARTS[1])
        saved = api.get_review_benchmark()
        normal = api.get_context_benchmark()
        x = df[list(api.CONTEXT_FEATURES)].to_numpy(float)
        y = df.label.to_numpy(bool)
        for item in saved["examples"].values():
            i = item["test_row"] - 1
            np.testing.assert_array_equal(x[i], [item["record"][f] for f in api.CONTEXT_FEATURES])
            self.assertEqual(df.attack_cat.iloc[i], item["family"])
            self.assertEqual(item["label"], y[i])
        _, _, hybrid = api._network_predictor(api.CONTEXT_FEATURES, "hybrid_strict")
        for name, predict in (("Context boosting", network_context.classical_predictor(saved)),
                              ("Context hybrid", hybrid)):
            scores = predict(x)
            strict = saved["models"][name]
            self.assertLessEqual(strict["validation"]["false_positive_rate"], .01)
            for row in [strict, *normal["models"][name].values()]:
                pred = scores >= row["threshold"]
                self.assertEqual(int(pred[y].sum()), row["test"]["tp"])
                self.assertEqual(int(pred[~y].sum()), row["test"]["fp"])
            band = (scores >= normal["models"][name]["hybrid_quiet"]["threshold"]) & (scores < strict["threshold"])
            self.assertEqual(int(band[y].sum()), strict["review_band"]["attacks"])
            self.assertEqual(int(band[~y].sum()), strict["review_band"]["normal"])

    def test_cpu_episodes_retain_evidence(self):
        values = [10.]*76 + [90.]*12
        flags = np.zeros(16)
        flags[[0, 7, 15]] = 1
        with patch("cpu_detector._score_run", return_value=(flags, flags, np.full(16, .5),
                                                            np.ones(16, dtype=bool))):
            result = api.analyze_cpu_series(records(values))
        self.assertEqual([a["alert_indices"] for a in result["episodes"]], [[0, 1], [2]])
        self.assertEqual(result["flagged"], sum(e["flagged_readings"] for e in result["episodes"]))
        self.assertEqual(result["latest"]["load_context"]["change_percentage_points"], 80)
        before = records([20.]*147)
        with patch("cpu_detector._score_run", return_value=(np.ones(1), np.ones(1),
                   np.array([.5]), np.ones(1, dtype=bool))):
            separate = api.analyze_cpu_series(before[:73] + before[74:])
        self.assertEqual(len(separate["episodes"]), 2)


if __name__ == "__main__":
    unittest.main()
