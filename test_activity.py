import csv
import io
import json
import unittest
from datetime import datetime, timedelta, timezone

import services as api


class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.demo = api.get_activity_demo()
        self.rows = list(csv.DictReader(io.StringIO(self.demo["csv"])))

    def test_replay(self):
        result = self.demo["results"]
        json.dumps(self.demo, allow_nan=False)
        self.assertEqual(len(result), 52)
        self.assertEqual(sum(r["score"] is None for r in result), 40)
        self.assertEqual(sum(r["severity"] == "Low" for r in result), 10)
        final = {r["kind"]: r for r in result[-2:]}
        self.assertEqual(final["system"]["severity"], "Critical")
        self.assertEqual(final["user"]["severity"], "High")
        self.assertEqual(final["user"]["history_size"], 25)
        self.assertEqual({x["feature"] for x in final["user"]["signals"]},
                         {"failed_logins", "resources_accessed"})

    def test_temporal_order_and_leakage(self):
        lines = self.demo["csv"].splitlines()
        backwards = "\n".join([lines[0], *reversed(lines[1:])])
        self.assertEqual(api.analyze_activity_csv(backwards.encode()), self.demo["results"])
        self.assertEqual(api.analyze_activity_csv("\n".join(lines[:-2])), self.demo["results"][:-2])
        with self.assertRaises(ValueError):
            api.analyze_activity_csv(self.demo["csv"] + lines[-1])

    def test_history_and_validation(self):
        windows = [{k: v for k, v in row.items() if v} for row in self.rows if row["kind"] == "user"]
        current = windows[-1]
        self.assertIsNone(api.analyze_activity(current, windows[:19])["score"])
        self.assertEqual(api.analyze_activity(current, windows[:20])["score"], 70)
        for bad in [dict(current, failed_logins=-1), dict(current, successful_logins=True),
                    dict(current, start="2026-01-01T13:04:00Z"), dict(current, entity="another"),
                    dict(current, resources_accessed="nan"), dict(current, failed_logins=2.1)]:
            with self.assertRaises(ValueError):
                api.analyze_activity(bad, windows[:20])
        with self.assertRaises(ValueError):
            api.analyze_activity(windows[0], windows[1:])
        system = {k: v for k, v in self.rows[-1].items() if v}
        with self.assertRaises(ValueError):
            api.analyze_activity(dict(system, cpu_pct=101), [])

    def test_bounded_history(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [dict(kind="user", entity="A", start=(start + timedelta(minutes=15*i)).isoformat(),
                     failed_logins=0, successful_logins=1, resources_accessed=5) for i in range(105)]
        self.assertEqual(api.analyze_activity(rows[-1], rows[:-1])["history_size"], 96)
        self.assertEqual(api.analyze_activity(rows[-1], rows[:-1])["score"], 0)


class ExplanationTests(unittest.TestCase):
    def test_export(self):
        row = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734)
        demo = api.investigation_html(row)
        self.assertIn("Synthetic activity demo", demo)
        self.assertIn("Critical", demo)
        supplied = api.get_activity_demo()["csv"].replace("demo-user", "<script>alert(1)</script>")
        html = api.investigation_html(row, supplied)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)
        self.assertIn("Supplied activity CSV", html)
        with self.assertRaises(ValueError):
            api.investigation_html(row, "")

    def test_conservation(self):
        for row in [dict(dur=.000009, spkts=2, sbytes=114, rate=111111.1072),
                    dict(dur=0, spkts=1, sbytes=46, rate=0)]:
            result = api.explain_record(row)
            json.dumps(result, allow_nan=False)
            self.assertAlmostEqual(result["reference_score"] + sum(
                x["contribution"] for x in result["contributions"]), result["score"], places=7)
            self.assertAlmostEqual(api.analyze_reupload(row)["score"], result["score"], places=5)
            null = api.explain_record(row, row)
            self.assertTrue(all(abs(x["contribution"]) < 1e-6 for x in null["contributions"]))
