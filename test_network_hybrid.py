"""Parity, split and public API tests for the eight-field hybrid."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import network_hybrid as nh
from run_extended import PARTS, read_frame
import services as api
from train_network_hybrid import recall_cutoff

SAMPLE = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734,
              dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)


class NetworkTests(unittest.TestCase):
    def test_positive_rank_and_boundary(self):
        y = [0, 1, 1, 1, 1]
        scores = [.99, .4, .6, .6, .7]
        self.assertEqual(recall_cutoff(y, scores, 50), .6)
        self.assertEqual(recall_cutoff(y, scores, 96), .4)
        with self.assertRaises(ValueError):
            recall_cutoff([0], [.5], 95)

    def test_tree_comparison(self):
        m = {"columns": 1, "intercept": 0., "trees": [[[0, 5., 1, 2], -2., 1.]]}
        batch = nh.tree_scores([[4.], [5.], [6.]], m)
        self.assertEqual(batch[0], batch[1])
        self.assertGreater(batch[2], batch[1])
        self.assertEqual(batch[2], nh.tree_scores([[6.]], m)[0])
        with self.assertRaises(ValueError):
            nh.tree_scores([[np.nan]], m)

    def test_policy_and_incident_offline(self):
        with TemporaryDirectory() as tmp, patch.object(api, "DATA", Path(tmp)):
            report = api.get_hybrid_benchmark()
            self.assertTrue(api.get_status()["demo"])
            self.assertEqual(api.analyze_extended(SAMPLE)["policy"], "balanced")
            for policy in nh.POLICIES:
                r = api.analyze_extended(dict(reversed(list(SAMPLE.items()))), policy)
                self.assertEqual(r["threshold"], report["models"]["Hybrid"][policy]["threshold"])
                self.assertEqual(r["prediction"], "Attack" if r["score"] >= r["threshold"] else "Normal")
                flow = dict(record=SAMPLE, observed_at="2026-01-03T00:00:00Z")
                case = api.review_incident(flow, network_policy=policy)
                self.assertEqual(case["network"]["score"], r["score"])
                self.assertEqual(case["network"]["policy"], policy)
            with self.assertRaises(ValueError):
                api.analyze_extended({**SAMPLE, "label": 1}, "hybrid")
            with self.assertRaises(ValueError):
                api.analyze_extended({k:SAMPLE[k] for k in api.FEATURES}, "hybrid")

    def test_mismatched_artifact(self):
        summary = nh.report()
        with patch.object(nh, "report", return_value={**summary, "trees_sha256":"wrong"}):
            with self.assertRaisesRegex(ValueError, "trees"):
                api.analyze_extended(SAMPLE, "hybrid")
        with patch.object(nh, "report", return_value={**summary, "circuit_sha256":"wrong"}):
            with self.assertRaises(ValueError):
                api.get_hybrid_benchmark()
            with self.assertRaises(ValueError):
                api.analyze_extended(SAMPLE, "hybrid_recall")

    def test_accounting(self):
        doc = api.get_hybrid_benchmark()
        original = doc["models"]["VQC ring"]["balanced"]["test"]
        for p, target in nh.POLICIES.items():
            for candidate in doc["models"].values():
                self.assertGreaterEqual(candidate[p]["validation"]["recall"], target / 100)
            row = doc["models"]["Hybrid"][p]
            counts, changes = row["test"], row["changes"]
            self.assertEqual(counts["fp"], original["fp"] - changes["false_alerts_removed"]
                             + changes["new_false_alerts"])
            self.assertEqual(counts["tp"], original["tp"] + changes["newly_caught"]
                             - changes["newly_missed"])
            self.assertEqual(len(changes["families"]), 9)
            self.assertEqual(sum(c["caught"] for c in changes["families"].values()), counts["tp"])
            self.assertEqual(sum(c["novel_caught"] for c in changes["families"].values()),
                             row["novel"]["tp"])

    def test_rescore_all_connections(self):
        if not api._files():
            self.skipTest("UNSW CSVs not installed")
        frame = read_frame(api.DATA, PARTS[1])
        x = frame[list(api.EXTENDED_FEATURES)].to_numpy(float)
        truth = frame.label.to_numpy(bool)
        ck = json.loads((api.ROOT / "extended_vqc.json").read_bytes())
        blob = (api.ROOT / "network_hybrid.json").read_bytes()
        report = api.get_hybrid_benchmark()
        self.assertEqual(report["trees_sha256"], sha256(blob).hexdigest())
        scores = nh.tree_scores(nh.hybrid_features(x, ck), json.loads(blob))
        for p in nh.POLICIES:
            row = report["models"]["Hybrid"][p]
            flagged = scores >= row["threshold"]
            self.assertEqual(int(flagged[truth].sum()), row["test"]["tp"])
            self.assertEqual(int(flagged[~truth].sum()), row["test"]["fp"])
        for i in [0, 8, 253, 262, 4096, len(x)-1]:
            record = dict(zip(api.EXTENDED_FEATURES, x[i]))
            self.assertAlmostEqual(api.analyze_extended(record, "hybrid")["score"], scores[i])


if __name__ == "__main__":
    unittest.main()
