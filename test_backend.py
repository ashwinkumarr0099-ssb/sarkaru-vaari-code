"""Public contracts for QShield offline predictions, correlation and reporting."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_backend import check_backend
import services as api


BASE = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734)
FULL = dict(BASE, dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)
STAMP = "2026-01-01T06:22:00Z"


class UnifiedBackend(unittest.TestCase):
    def test_offline_end_to_end(self):
        with TemporaryDirectory() as empty, patch.object(api, "DATA", Path(empty)), \
                patch.object(api, "_fit", side_effect=AssertionError("unexpected training")):
            result = check_backend()
            self.assertEqual(len(result["network_checks"]), 10)
            self.assertEqual(result["status"], "ok")

    def test_explanations_match_each_policy(self):
        for schema in api.get_network_options()["schemas"]:
            fixture = dict(FULL, dttl=252, tcprtt=.055643, ct_dst_src_ltm=2, ct_srv_dst=3)
            row = {name: fixture[name] for name in schema["features"]}
            for policy in schema["policies"]:
                with self.subTest(fields=len(row), policy=policy):
                    r = api.predict_network(row, policy, explain=True)
                    old = api.analyze_reupload(row) if row == BASE else api.analyze_extended(row, policy)
                    for name in ("model", "prediction", "score", "threshold"):
                        self.assertEqual(r[name], old[name])
                    self.assertNotIn("explanation", old)
                    exp = r["explanation"]
                    self.assertEqual(set(row), {c["feature"] for c in exp["contributions"]})
                    self.assertAlmostEqual(r["score"], exp["reference_score"] + math.fsum(
                        c["contribution"] for c in exp["contributions"]), places=10)
                    same = api.explain_record(row, row, policy=policy)
                    self.assertTrue(all(abs(c["contribution"]) < 1e-7 for c in same["contributions"]))
                    json.dumps(r, allow_nan=False)

    def test_single_feature_reference(self):
        reference = {**FULL, "sttl": 31}
        r = api.explain_record(FULL, reference, policy="hybrid_recall")
        self.assertEqual(r["reference_score"], api.predict_network(reference, "hybrid_recall")["score"])
        self.assertGreater(abs(r["score"] - r["reference_score"]), .01)
        for effect in r["contributions"]:
            if effect["feature"] != "sttl":
                self.assertAlmostEqual(effect["contribution"], 0., places=10)

    def test_routing_and_validation(self):
        self.assertEqual(api.predict_network(BASE, "auto")["policy"], "balanced")
        self.assertEqual(api.predict_network(FULL, "auto")["policy"], "hybrid_recall")
        self.assertEqual(api.predict_network(FULL)["policy"], "balanced")
        for row, policy in [(BASE, "hybrid"), (FULL, "typo"), (dict(FULL, label=0), "auto"),
                            (dict(BASE, dpkts=8), "auto"), (dict(FULL, sttl=256), "auto"),
                            (dict(FULL, dbytes=float("inf")), "auto"), (None, "auto")]:
            with self.assertRaises(ValueError):
                api.predict_network(row, policy)
        with self.assertRaises(ValueError):
            api.predict_network(FULL, reference=FULL)
        with self.assertRaises(ValueError):
            api.predict_network(FULL, explain=True, reference=BASE)
        with self.assertRaises(ValueError):
            api.analyze_reupload(FULL)
        with self.assertRaises(ValueError):
            api.analyze_extended(BASE)

    def test_export_matches_incident(self):
        case = api.get_incident_demo(extended=True)["incident"]
        with patch.object(api, "predict_network", side_effect=AssertionError("unexpected rescore")):
            public = json.loads(api.incident_json(case))
            private = json.loads(api.incident_json(case, include_identifiers=True))
        self.assertEqual(public["network"], private["network"])
        self.assertEqual(public["source"], "synthetic")
        self.assertNotIn("entities", public)
        self.assertTrue(all("entity" not in a for a in public["activity"]))
        self.assertEqual(private["entities"], case["entities"])
        self.assertIn("failed_logins", public["reasons"]["user"])
        self.assertIn("cpu_pct", public["reasons"]["system"])
        private["network"]["score"] = 0.
        with self.assertRaises(ValueError):
            api.incident_json(private)
        case["priority"] = "No flags"
        with self.assertRaises(ValueError):
            api.incident_json(case)

    def test_missing_evidence_and_advisories(self):
        flow = dict(observed_at=STAMP, record=FULL, host="demo-host", user="demo-user")
        case = api.review_incident(flow, network_policy="auto")
        self.assertEqual(case["source_status"]["user"], "unavailable")
        self.assertEqual(case["source_status"]["system"], "unavailable")
        self.assertFalse(case["linked"])
        self.assertEqual(case["activity"], [])
        cpu = dict(kind="cpu", observed_at=STAMP, entity="demo-host", values=[1]*72 + [95])
        case = api.review_incident(flow, observations=[cpu])
        self.assertEqual(case["source_status"]["system"], "advisory_only")
        self.assertNotIn("system", case["flagged_sources"])
        demo = api.get_activity_demo()["csv"]
        warm = api.review_incident(dict(flow, observed_at="2026-01-01T00:00:00Z"), demo)
        self.assertEqual(warm["source_status"]["user"], "insufficient_history")
        clear = api.review_incident(dict(flow, observed_at="2026-01-01T06:00:00Z"), demo)
        self.assertEqual(clear["source_status"]["user"], "clear")

    def test_hybrid_html_uses_selected_score(self):
        result = api.predict_network(FULL, "hybrid_recall")
        html = api.investigation_html(FULL, policy="hybrid_recall")
        self.assertIn(result["model"], html)
        self.assertIn(f"{result['threshold']:.4f}", html)
        self.assertIn("ct_dst_sport_ltm", html)
        self.assertIn("Synthetic activity demo", html)


if __name__ == "__main__":
    unittest.main()
