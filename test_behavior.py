"""Offline model, evaluation and correlation checks."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import services as api
import qshield_reupload as qr
from activity_models import cpu_features, typing_features, ROOT
from prepare_activity import HASHES, FOLDER, check
from train_activity import cpu_data, cpu_windows, split_keys, typing_data


class BehaviorTests(unittest.TestCase):
    def test_split_without_reused_entities(self):
        for sizes in [(4, 2, 2), (31, 10, 10)]:
            keys = list(range(sum(sizes)))
            groups = split_keys(keys, sizes)
            self.assertEqual(sorted(sum(groups, [])), keys)
            self.assertEqual([len(g) for g in groups], list(sizes))

    def test_cpu_gaps_and_boundaries(self):
        times = pd.date_range("2026-01-01", periods=150, freq="5min")
        frame = pd.DataFrame(dict(timestamp=times.delete(74), value=np.ones(149)))
        x, y = cpu_windows(frame, [[times[72], times[73]]])
        self.assertEqual(x.shape, (5, 8))
        self.assertEqual(y.tolist(), [1, 1, 0, 0, 0])
        frame.loc[148, "value"] = 99
        changed, _ = cpu_windows(frame, [])
        np.testing.assert_array_equal(changed[:-1], x[:-1])
        self.assertFalse(np.array_equal(changed[-1], x[-1]))

    def test_input_contract(self):
        for row in [[5] * 72, [5] * 72 + [101], [np.nan] * 73, [-1] * 73]:
            with self.assertRaises(ValueError):
                cpu_features([row])
        with self.assertRaises(ValueError):
            typing_features(np.zeros((199, 31)), np.ones((1, 31)))
        for mode in ("typing", "invalid"):
            with self.assertRaises(ValueError):
                api.analyze_behavior(mode, [])
        with self.assertRaises(ValueError):
            check("combined_windows.json", b"changed")

    def test_results_and_scores(self):
        doc = api.get_activity_benchmark()
        self.assertEqual(doc["sources"], HASHES)
        for kind, values, reference, expected in [
                ("typing", [.15] * 31, [[.1] * 31] * 200, 4000),
                ("cpu", [3] * 72 + [80], None, 7776)]:
            result = api.analyze_behavior(kind, values, reference)
            self.assertEqual(result["flagged"], result["score"] >= result["threshold"])
            for model in doc[kind]["models"].values():
                m = model["test"]
                self.assertEqual(sum(m[k] for k in ("tp", "fp", "tn", "fn")), expected)
                self.assertEqual(m["tp"] + m["fn"], doc[kind]["test"]["positives"])
        with patch("activity_models.get_activity_benchmark", return_value={"checkpoint_sha256": "wrong"}):
            with self.assertRaises(ValueError):
                api.analyze_behavior("cpu", [0] * 73)

    def test_replay_saved_models(self):
        if not all((FOLDER / name).is_file() for name in HASHES):
            self.skipTest("Optional raw activity datasets unavailable")
        for name in HASHES:
            check(name, (FOLDER / name).read_bytes())
        checkpoints = json.loads((ROOT / "activity_vqc.json").read_bytes())
        for kind, load in [("typing", typing_data), ("cpu", cpu_data)]:
            x, y, _ = load()[-1]
            ck = checkpoints[kind]
            r = api.get_activity_benchmark()[kind]["models"]["VQC ring"]
            scores = qr.evaluate(qr.restore(ck), qr.encode(x, ck["knots"]))[0]
            flags = scores.astype(float) >= r["threshold"]
            self.assertEqual(int(flags[y == 1].sum()), r["test"]["tp"])
            self.assertEqual(int(flags[y == 0].sum()), r["test"]["fp"])


class IncidentTests(unittest.TestCase):
    def setUp(self):
        self.flow = dict(observed_at="2026-01-01T11:45:00+05:30", user="demo-user", host="demo-host",
                         record=dict(dur=.25, spkts=10, sbytes=840, rate=76.))
        self.csv = api.get_activity_demo()["csv"]

    def test_same_window_and_user(self):
        result = api.review_incident(self.flow, self.csv)
        self.assertEqual(result["start"], "2026-01-01T06:15:00+00:00")
        self.assertEqual(result["flagged_sources"], ["network", "system", "user"])
        self.assertTrue(api.get_incident_demo()["demo"])
        self.assertEqual(result["priority"], "Critical")
        json.dumps(result, allow_nan=False)

    def test_no_accidental_links(self):
        for changes in [dict(user="other", host="other"), dict(observed_at="2026-01-01T06:30:00Z")]:
            result = api.review_incident({**self.flow, **changes}, self.csv)
            self.assertFalse(result["linked"])
            self.assertEqual(result["flagged_sources"], ["network"])
        result = api.review_incident({**self.flow, "observed_at": "2026-01-01T00:01:00Z"}, self.csv)
        self.assertEqual(len(result["activity"]), 2)
        self.assertEqual(result["flagged_sources"], ["network"])
        with self.assertRaises(ValueError):
            api.review_incident({**self.flow, "observed_at": "2026-01-01T06:22:00"})
        with self.assertRaises(ValueError):
            api.review_incident(self.flow, "bad,data")
        self.assertFalse(api.review_incident(self.flow)["linked"])

    def test_advisory_cpu_and_no_double_counting(self):
        when = self.flow["observed_at"]
        cpu = dict(kind="cpu", entity="demo-host", observed_at=when, values=[5]*72 + [95])
        typing = dict(kind="typing", entity="demo-user", observed_at=when, values=[.8]*31,
                      reference=[[.1]*31]*200)
        result = api.review_incident(self.flow, observations=[cpu, {**cpu, "entity":"other"}])
        self.assertFalse(result["model_evidence"][0]["eligible"])
        self.assertEqual(result["unlinked_observations"], 1)
        self.assertEqual(result["flagged_sources"], ["network"])
        result = api.review_incident(self.flow, self.csv, [typing, typing])
        self.assertEqual(result["flagged_sources"].count("user"), 1)
        self.assertNotIn("reference", result["model_evidence"][0])
        self.assertNotIn("values", result["model_evidence"][0])

    def test_policy(self):
        with self.assertRaises(ValueError):
            api.review_incident(self.flow, network_policy="conservative")
        self.flow["record"].update(dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)
        result = api.review_incident(self.flow, network_policy="conservative")
        self.assertEqual(result["network"]["policy"], "conservative")


if __name__ == "__main__":
    unittest.main()
