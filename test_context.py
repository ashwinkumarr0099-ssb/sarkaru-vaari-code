"""Context, novelty and grouped incident review regression checks."""
import json
from unittest.mock import patch
import unittest

import numpy as np

import network_context as nc
import services as api
from test_network_hybrid import SAMPLE


FLOW = dict(SAMPLE, dttl=252, tcprtt=.055643, ct_dst_src_ltm=2, ct_srv_dst=3)
EVENT = dict(record=FLOW, user="demo-user", host="demo-host", observed_at="2026-01-01T06:22:00Z")


class ContextTests(unittest.TestCase):
    def test_new_schema(self):
        result = api.predict_network(FLOW, "auto", explain=True)
        self.assertEqual(result["policy"], "hybrid_recall")
        self.assertEqual(len(result["explanation"]["contributions"]), 12)
        for bad in [dict(FLOW, tcprtt=-1), dict(FLOW, dttl=256), dict(FLOW, ct_srv_dst=1.2),
                    dict(SAMPLE, dttl=2), dict(FLOW, label=1)]:
            with self.assertRaises(ValueError):
                api.predict_network(bad)
        with self.assertRaises(ValueError):
            api.review_novelty({k: FLOW[k] for k in api.FEATURES})
        self.assertEqual(api.review_novelty(FLOW), api.review_novelty(SAMPLE))
        self.assertTrue(api.review_novelty(FLOW)["advisory_only"])

    def test_artifact_consistency(self):
        for file, fn in [("context_trees.json", api.predict_network),
                         ("normal_profile.json", api.review_novelty)]:
            summary = nc.report()
            summary["artifacts"][file] = "invalid"
            with patch.object(nc, "report", return_value=summary), self.assertRaises(ValueError):
                fn(FLOW)

    def test_grouping_and_advisory(self):
        text = api.get_activity_demo()["csv"]
        other = dict(EVENT, host="other-host")
        later = dict(EVENT, observed_at="2026-01-01T06:37:00Z")
        missing = dict(record=FLOW, observed_at=EVENT["observed_at"])
        flows = [EVENT, other, later, EVENT, missing, missing]
        with_advice = api.review_flows(flows, text, network_policy="auto", include_novelty=True)
        plain = api.review_flows(flows, text, network_policy="auto")
        self.assertEqual(plain["alerts"], with_advice["alerts"])
        self.assertEqual(plain["flagged_flows"], 6)
        self.assertEqual(plain["grouped_alerts"], 5)
        self.assertEqual(plain["alerts"][0]["indices"], [1, 4])
        self.assertEqual(plain["alerts"][0]["priority"], "Critical")
        self.assertEqual(sorted(i for g in plain["alerts"] for i in g["indices"]), list(range(1, 7)))
        for i, row in enumerate(with_advice["results"]):
            single = api.review_incident(flows[i], text, network_policy="auto")
            for key in ("priority", "source_status", "reasons"):
                self.assertEqual(single[key], row[key])
        serialized = json.dumps(with_advice, allow_nan=False)
        for label in ("demo-user", "demo-host", "other-host"):
            self.assertNotIn(label, serialized)
        for bad in ([], [EVENT, dict(EVENT, record=SAMPLE)], [dict(EVENT, observed_at="2026-01-01")]):
            with self.assertRaises(ValueError):
                api.review_flows(bad)

    def test_calibration_and_totals(self):
        report = api.get_context_benchmark()
        normal = report["normal_only"]
        self.assertEqual((normal["fit"], normal["validation"]), (44800, 11200))
        self.assertLessEqual(normal["validation_fp"], 112)
        for rows in report["models"].values():
            self.assertLessEqual(rows["hybrid_quiet"]["validation"]["false_positive_rate"], .05)
            self.assertGreaterEqual(rows["hybrid_recall"]["validation"]["recall"], .96)
            for row in rows.values():
                self.assertEqual(sum(f["caught"] for f in row["families"].values()), row["test"]["tp"])
                self.assertEqual(sum(f["attacks"] for f in row["families"].values()), 45332)
                self.assertEqual(row["test"]["fp"] + row["test"]["tn"], 37000)

    def test_saved_scores_on_full_partition(self):
        if not api._files():
            self.skipTest("Verified UNSW-NB15 CSVs absent")
        from evaluate_context import load, PARTS
        df = load(PARTS[1])
        x = df[list(api.CONTEXT_FEATURES)].to_numpy(float)
        y = df.label.to_numpy(bool)
        report = api.get_context_benchmark()
        for fields, name in [(api.CONTEXT_FEATURES, "Context hybrid"),
                             (api.EXTENDED_FEATURES, "Original hybrid")]:
            _, _, predictor = api._network_predictor(fields, "hybrid_quiet")
            scores = predictor(x[:, :len(fields)])
            for policy, row in report["models"][name].items():
                sample = api.predict_network({k: FLOW[k] for k in fields}, policy)
                self.assertEqual(sample["threshold"], row["threshold"])
                self.assertAlmostEqual(sample["score"], scores[253])
                alerts = scores >= sample["threshold"]
                self.assertEqual(int(alerts[y].sum()), row["test"]["tp"])
                self.assertEqual(int(alerts[~y].sum()), row["test"]["fp"])
        distance = nc.distance_model(nc._artifact("normal_profile.json", report))
        normal = report["normal_only"]
        mask = distance(x[:, :8])[0] >= normal["threshold"]
        self.assertEqual(int(mask[y].sum()), normal["test"]["tp"])
        self.assertEqual(int(mask[~y].sum()), normal["test"]["fp"])


if __name__ == "__main__":
    unittest.main()
