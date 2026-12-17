"""Regression tests for the separate, eight-input network benchmark."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import qshield_reupload as qr
import services as api
from run_extended import conservative_cutoff, novel_mask, partitions, read_frame, PARTS


SAMPLE = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734,
              dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)


class ProtocolTests(unittest.TestCase):
    def test_holdout_precedes_validation(self):
        data = pd.DataFrame({"attack_cat": ["Normal", "A", "B"] * 20, "label": [0, 1, 1] * 20})
        fit, val, test = partitions(data, data.copy(), "A")
        self.assertTrue(set(fit.index).isdisjoint(val.index))
        self.assertEqual(len(fit) + len(val), 40)
        for fold in (fit, val):
            self.assertEqual(set(fold.attack_cat), {"Normal", "B"})
        self.assertEqual(set(test.attack_cat), {"Normal", "A"})

    def test_overlap_in_either_partition(self):
        x = np.arange(32).reshape(4, 8)
        np.testing.assert_array_equal(novel_mask(x[:1], x[1:2], x), [False, False, True, True])

    def test_validation_ties_are_excluded(self):
        labels = np.array([0] * 40 + [1] * 5)
        scores = np.array([.9, .8, .8] + [.2] * 37 + [.99] * 5, dtype=np.float32)
        cut = conservative_cutoff(labels, scores)
        self.assertEqual(int((scores[:40].astype(float) >= cut).sum()), 1)
        with self.assertRaises(ValueError):
            conservative_cutoff(np.ones(2), np.ones(2))

    def test_extended_input_validation(self):
        for key, value in [("sttl", 256), ("dpkts", 2.2), ("dbytes", -10), ("sttl", True),
                           ("ct_dst_sport_ltm", float("nan")), ("dur", float("inf"))]:
            with self.assertRaises(ValueError):
                api.analyze_extended({**SAMPLE, key: value})
        with self.assertRaises(ValueError):
            api.analyze_extended({k: SAMPLE[k] for k in api.FEATURES})
        with self.assertRaises(ValueError):
            api.analyze_extended({**SAMPLE, "label": 1})
        with self.assertRaises(ValueError):
            api.analyze_extended(SAMPLE, "unknown")


class ArtifactTests(unittest.TestCase):
    def test_checkpoint_and_policy(self):
        report = api.get_extended_results()
        scores = []
        for policy in ("balanced", "conservative"):
            result = api.analyze_extended(dict(reversed(list(SAMPLE.items()))), policy)
            self.assertEqual(result["threshold"], report["standard"]["models"]["VQC ring"][policy]["threshold"])
            self.assertEqual(result["prediction"], "Attack" if result["score"] >= result["threshold"] else "Normal")
            self.assertTrue(0 <= result["score"] <= 1)
            scores.append(result["score"])
        self.assertEqual(*scores)
        with patch.object(api, "get_extended_results", return_value={**report, "checkpoint_sha256": "bad"}):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                api.analyze_extended(SAMPLE)

    def test_all_families_and_counts(self):
        doc = api.get_extended_results()
        self.assertEqual(len(doc["holdouts"]), 9)
        self.assertEqual(sum(r["attacks"] for r in doc["holdouts"].values()), 45332)
        self.assertEqual(sum(175341 - r["fit"] - r["validation"] for r in doc["holdouts"].values()), 119341)
        for key, run in [(None, doc["standard"]), *doc["holdouts"].items()]:
            self.assertEqual(key, run["withheld"])
            self.assertEqual(run["test"] - run["attacks"], 37000)
            self.assertEqual(set(run["models"]), {"VQC ring", "Boosting"})
            for model in run["models"].values():
                self.assertLessEqual(model["conservative"]["validation"]["false_positive_rate"], .05)
                for policy in ("balanced", "conservative"):
                    for split in ("test", "novel"):
                        row = model[policy][split]
                        attacks = run["attacks" if split == "test" else "novel_attacks"]
                        self.assertEqual(row["tp"] + row["fn"], attacks)
                        self.assertEqual(row["tn"] + row["fp"], run[split] - attacks)
                        self.assertAlmostEqual(row["accuracy"], (row["tp"] + row["tn"]) / run[split])

    def test_rescore_test_partition_if_installed(self):
        if not api._files():
            self.skipTest("UNSW-NB15 CSVs are optional")
        test = read_frame(api.DATA, PARTS[1])
        ck = json.loads((api.ROOT / "extended_vqc.json").read_bytes())
        x = test[list(api.EXTENDED_FEATURES)].to_numpy(float)
        scores = qr.evaluate(qr.restore(ck), qr.encode(x, ck["knots"]))[0].astype(float)
        truth = test.label.to_numpy(bool)
        for policy in api.get_extended_results()["standard"]["models"]["VQC ring"].values():
            flagged = scores >= policy["threshold"]
            self.assertEqual(int((flagged & truth).sum()), policy["test"]["tp"])
            self.assertEqual(int((flagged & ~truth).sum()), policy["test"]["fp"])
        np.testing.assert_allclose(api.analyze_extended(SAMPLE)["score"], scores[253], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
