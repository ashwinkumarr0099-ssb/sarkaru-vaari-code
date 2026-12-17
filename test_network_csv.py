"""Network batch ingestion and saved robustness report tests."""
import json
import unittest
from unittest.mock import patch

import services as api
from robustness import audit


class NetworkBatch(unittest.TestCase):
    def test_schema_and_order(self):
        row = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734,
                   dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1,
                   dttl=252, tcprtt=.055643, ct_dst_src_ltm=2, ct_srv_dst=3)
        for spec in api.get_network_options()["schemas"]:
            fields = spec["features"][::-1]
            sample = {k: row[k] for k in fields}
            rows = [sample, dict(sample, dur=1.25, spkts=21)]
            content = ",".join(fields) + "\r\n" + "\r\n".join(
                ",".join(str(r[k]) for k in fields) for r in rows)
            for policy in [*spec["policies"], "auto"]:
                result = api.analyze_network_csv(content.encode("utf-8-sig"), policy)
                self.assertEqual(result["total"], 2)
                self.assertEqual(result["flagged"], sum(
                    r["prediction"] == "Attack" for r in result["results"]))
                for i, record in enumerate(rows):
                    single = api.predict_network(record, policy)
                    for key in ("model", "threshold", "policy"):
                        self.assertEqual(result[key], single[key])
                    actual = result["results"][i]
                    self.assertEqual(actual["row"], i + 2)
                    self.assertEqual(actual["prediction"], single["prediction"])
                    self.assertAlmostEqual(actual["score"], single["score"], places=6)

    def test_reject_before_inference(self):
        header = "dur,spkts,sbytes,rate"
        valid = header + "\n1,2,3,4\n"
        with patch.object(api, "_network_predictor") as predictor:
            for bad in (b"\xff", "", None, header, "file.csv", header + ",label\n1,2,3,4,1",
                        header + ",dur\n1,2,3,4,5", valid + "1,2,3", valid + "2,1.5,3,4",
                        valid + "1,2,3,NaN", valid + '"1,2,3,4', valid + "1,2,3,4\n"*10000,
                        "x"*5_000_001):
                with self.assertRaises(ValueError):
                    api.analyze_network_csv(bad)
            with self.assertRaises(ValueError):
                api.analyze_network_csv(valid, "hybrid")
            predictor.assert_not_called()

    def test_saved_robustness(self):
        report = api.get_robustness_benchmark()
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["hybrid_holdout_available"])
        self.assertEqual(set(report["withheld_families"]), {"VQC ring", "Boosting"})
        for policy in report["known_families"].values():
            for view in policy.values():
                self.assertEqual(len(view["families"]), 9)
                self.assertAlmostEqual(sum(r["share_of_misses"] for r in view["families"]), 1)
        for candidate in report["withheld_families"].values():
            for policy in candidate.values():
                rows = policy["test"]["families"].values()
                self.assertAlmostEqual(policy["test"]["mean_fpr"],
                                       sum(r["fp"] for r in rows) / (9 * 37000))
                self.assertAlmostEqual(policy["test"]["pooled_recall"],
                                       sum(r["tp"] for r in rows) / 45332)
        broken = api.get_hybrid_benchmark()
        broken["models"]["Hybrid"]["hybrid"]["test"]["fn"] += 1
        with self.assertRaises(ValueError):
            audit(api.get_extended_results(), broken)

    def test_batch_replay(self):
        if not api._files():
            self.skipTest("Verified test partition absent")
        from run_extended import read_frame, PARTS
        data = read_frame(api.DATA, PARTS[1])
        counts = dict(tp=0, tn=0, fp=0, fn=0)
        for start in range(0, len(data), 10000):
            batch = data.iloc[start:start+10000]
            csv = batch[list(api.EXTENDED_FEATURES)].to_csv(index=False)
            result = api.analyze_network_csv(csv, "auto")
            for truth, row in zip(batch.label, result["results"], strict=True):
                alert = row["prediction"] == "Attack"
                counts[("t" if alert == bool(truth) else "f") + ("p" if alert else "n")] += 1
        expected = api.get_hybrid_benchmark()["models"]["Hybrid"]["hybrid_recall"]["test"]
        self.assertEqual(counts, {k: expected[k] for k in counts})


if __name__ == "__main__":
    unittest.main()
