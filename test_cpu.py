"""Regression tests for causal CPU scoring, cadence checks and report parity."""
from datetime import datetime, timedelta, timezone
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import services as api
from cpu_detector import cpu_matrix, predict_cpu, ranked_scores
from prepare_activity import FOLDER, CPU_EXTRA, WINDOWS, check
from train_cpu import cutoff


def records(values):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [dict(timestamp=(start + timedelta(minutes=i*5)).isoformat(), value=v)
            for i, v in enumerate(values)]


class CpuTests(TestCase):
    def test_validation_limits_and_ties(self):
        report = api.get_cpu_benchmark()
        for name in ("sustained", "peak", "Original VQC", "VQC ring", "Boosting"):
            for policy, limit in report["limits"].items():
                r = report["models"][name][policy]["validation"]
                self.assertLessEqual(r["false_positive_rate"], limit)
        scores = np.array([.9, .5, .5, .4, .2, .99])
        cut = cutoff(np.array([0]*5 + [1]), scores, .4)
        self.assertEqual((scores[:-1] >= cut).sum(), 1)

    def test_causality(self):
        values = np.random.default_rng(31).uniform(0, 100, 1000)
        for mode in ("history", "local"):
            np.testing.assert_allclose(cpu_matrix(values[:180], mode), cpu_matrix(values, mode)[:108])
        for mode in ("sustained", "peak"):
            np.testing.assert_allclose(ranked_scores(values[:150], mode), ranked_scores(values, mode)[:150])
        original = api.analyze_behavior("cpu", values)
        self.assertEqual(original["score_type"], "rolling_percentile")
        batch = api.analyze_cpu_series(records(values))
        self.assertAlmostEqual(batch["latest"]["score"], original["score"])
        self.assertEqual(batch["scored"], 928)
        self.assertEqual(sum(a["readings"] for a in batch["alerts"]), batch["flagged"])
        json.dumps(batch, allow_nan=False)

    def test_warmup_gaps(self):
        samples = records([10] * 250)
        for n, scale in [(73, "vqc"), (143, "vqc"), (144, "rolling_percentile")]:
            out = api.analyze_cpu_series(samples[:n])
            self.assertEqual(out["latest"]["score_type"], scale)
        out = api.analyze_cpu_series(samples[:150] + samples[200:])
        self.assertEqual(out["gaps"], 1)
        self.assertEqual(out["scored"], 78)
        self.assertIsNone(out["latest"])
        with patch("cpu_detector._score_run", return_value=(np.ones(1), np.ones(1),
                   np.array([.5]), np.ones(1, bool))):
            out = api.analyze_cpu_series(samples[:73] + samples[74:147])
            self.assertEqual(len(out["alerts"]), 2)

    def test_reject_invalid_input(self):
        for bad in [0, -2, 7]:
            samples = records([5] * 73)
            samples[-1]["timestamp"] = (datetime.fromisoformat(samples[-2]["timestamp"])
                                          + timedelta(minutes=bad)).isoformat()
            with self.assertRaises(ValueError):
                api.analyze_cpu_series(samples)
        for bad in (True, None, -1, float("nan"), 101):
            with self.assertRaises(ValueError):
                api.analyze_cpu_series(records([10]*72 + [bad]))
        with self.assertRaises(ValueError):
            predict_cpu([2]*73, "other")
        with patch("cpu_detector.cpu_report", return_value={"original_sha256": "bad"}):
            with self.assertRaises(ValueError):
                predict_cpu([2]*73)

    def test_held_out_replay(self):
        doc = api.get_cpu_benchmark()
        test = doc["models"][doc["adaptive"]]
        names = ["realAWSCloudwatch/" + name for name in doc["test"]] + list(CPU_EXTRA)
        if not all((FOLDER / key.split("/")[-1]).exists() for key in names):
            self.skipTest("Run prepare_activity.py --cpu-only for full replay.")
        labels = json.loads((FOLDER / WINDOWS).read_bytes())
        for key in names:
            name = key.split("/")[-1]
            path = FOLDER / name
            check(key if key in CPU_EXTRA else name, path.read_bytes())
            df = pd.read_csv(path)
            t = pd.to_datetime(df.timestamp)
            rows = [dict(timestamp=stamp.isoformat() + "Z", value=v) for stamp,v in zip(t, df.value)]
            truth = np.zeros(len(t), dtype=bool)
            for start, end in labels[key]:
                truth |= t.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
            lookup = {r["timestamp"].replace("Z", "+00:00"): i for i,r in enumerate(rows)}
            for policy in ("standard", "quiet"):
                target = doc["external"][policy] if key in CPU_EXTRA else test[policy]["test"]
                expected = target["series"][name]
                scored = api.analyze_cpu_series(rows, policy)
                flagged = np.zeros(len(t), dtype=bool)
                for a in scored["alerts"]:
                    flagged[lookup[a["start"]]:lookup[a["last"]]+1] = True
                self.assertEqual(scored["scored"], expected["n"])
                self.assertEqual(int((flagged & truth).sum()), expected["tp"])
                self.assertEqual(int((flagged & ~truth).sum()), expected["fp"])
                self.assertEqual(scored["flagged"], int(flagged.sum()))
