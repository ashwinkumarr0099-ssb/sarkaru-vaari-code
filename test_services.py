"""Run with python -m unittest test_services. No network or real traffic required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import services as api


class Contract(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(api, "DATA", Path(directory)):
            self.assertTrue(api.get_status()["demo"])
            benchmark = api.get_benchmark()
            self.assertEqual((benchmark["train_size"], benchmark["test_size"]), (500, 200))
            self.assertEqual(len(benchmark["loss"]), 15)
            self.assertEqual([m["model"] for m in benchmark["metrics"]], list(api.MODELS))
            replay = api.get_replay(2)
            self.assertEqual(len(replay), 2)
            output = api.analyze_record(replay[0]["record"])
            self.assertEqual([p["model"] for p in output["predictions"]], list(api.MODELS))
            for p in output["predictions"]:
                self.assertTrue(0 <= p["score"] <= 1)
                self.assertEqual(p["prediction"], "Attack" if p["score"] >= .5 else "Normal")
            json.dumps([api.get_status(), benchmark, replay, output], allow_nan=False)
            for part in ("training", "testing"):
                with (api.DATA / f"UNSW_NB15_{part}-set.csv").open("w", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(["label", "spkts", "sbytes", "rate", "dur"])
                    for i in range(24):
                        writer.writerow([i % 2, i + 1, i * 100, i * 2, .1])
                if part == "training":
                    with self.assertRaises(ValueError):
                        api.get_status()
            self.assertFalse(api.get_status()["demo"])
            self.assertEqual(api.get_benchmark()["test_size"], 24)
            self.assertEqual(api.get_replay(1)[0]["record"]["dur"], .1)

    def test_bad_inputs(self):
        for bad in (-1, 1.5, float("nan"), True, None):
            with self.assertRaises(ValueError):
                api.analyze_record(dict(dur=1, spkts=bad, sbytes=40, rate=1))
        with self.assertRaises(ValueError):
            api.get_replay(101)
