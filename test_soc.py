"""Offline regression checks for the dashboard. No network listeners or downloads."""
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import services

from backend_api import handle
from soc_replay import SAMPLE, replay
from soc_server import app, CHUNKS, ROOT
from starlette.requests import Request


async def request(payload=None):
    scope = dict(type="http", method="GET" if payload is None else "POST",
                 path="/v1/replay", root_path="", scheme="http",
                 headers=[(b"content-type", b"application/json"), (b"host", b"localhost")],
                 query_string=b"")

    async def receive():
        return dict(type="http.request", body=json.dumps(payload).encode(), more_body=False)

    response = await handle(Request(scope, receive))
    return response.status_code, json.loads(response.body)


class Dashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status, cls.data = asyncio.run(request())
        assert status == 200
        cls.sample = cls.data["sample"]

    def test_sample(self):
        expected = SAMPLE if self.data["verified"] else SAMPLE[:5]
        self.assertEqual([r["test_row"] for r in self.sample], list(expected))
        self.assertEqual(len({tuple(r["record"].values()) for r in self.sample}), len(expected))
        for row in self.sample:
            self.assertEqual(len(row["record"]), 12)
            self.assertFalse({"label", "id", "attack_cat"} & row["record"].keys())
            explanation = row["hybrid_explanation"]
            total = explanation["reference_score"] + sum(e["contribution"] for e in explanation["contributions"])
            self.assertAlmostEqual(total, row["models"]["Context hybrid"]["score"], places=6)

    def test_lookup(self):
        self.assertTrue(any(route.path == "/v1/replay" and {"GET","POST"} <= route.methods
                            for route in app.routes))
        for value in (0, 82333, True, 1.2, "399"):
            self.assertEqual(asyncio.run(request({"number": value}))[0], 422)
        for n in ([1, 399, 82332] if self.data["verified"] else [399]):
            status, row = asyncio.run(request({"number": n}))
            self.assertEqual(status, 200)
            self.assertEqual(row["test_row"], n)
            if n == 399:
                self.assertEqual(row["models"], self.sample[0]["models"])

    def test_missing_or_corrupted_csv(self):
        with TemporaryDirectory() as folder, patch.object(services, "DATA", Path(folder)):
            status, fallback = asyncio.run(request())
            self.assertEqual(status, 200)
            self.assertFalse(fallback["verified"])
            self.assertEqual([c["test_row"] for c in fallback["sample"]], list(SAMPLE[:5]))
            self.assertEqual(asyncio.run(request({"number": 1}))[0], 422)
            (Path(folder) / "UNSW_NB15_testing-set.csv").write_bytes(b"incorrect data")
            self.assertEqual(asyncio.run(request())[0], 503)

    @unittest.skipUnless(shutil.which("node"), "Node required for browser maths")
    def test_probabilities(self):
        script = """
        import {stateAt} from './dashboard.mjs'
        import {readFileSync} from 'node:fs'
        import assert from 'node:assert/strict'
        for(const c of JSON.parse(readFileSync(0,'utf8'))){
          for(let q=0;q<4;q++){
            const {vector,probs}=stateAt(c.ry_radians,q)
            assert.ok(probs.every((p,i)=>Math.abs(p-c.basis_probabilities[i])<0.000002))
            assert.ok(Math.hypot(...vector)<=1.000001)
            const one=probs.reduce((s,x,i)=>s+((i&(8>>q))?x:0),0)
            assert.ok(Math.abs(1-2*one-vector[2])<0.000001)
            assert.equal(stateAt([],q).probs[0],1)
          }
        }
        """
        subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, check=True,
                       input=json.dumps([r["circuit"] for r in self.sample]), text=True)

    def test_metrics(self):
        for model in json.loads((ROOT / "arena.json").read_text()).values():
            self.assertEqual(model["tp"] + model["fn"], self.data["test_attacks"])
            self.assertEqual(model["fp"] + model["tn"] + self.data["test_attacks"], self.data["test_rows"])
            self.assertAlmostEqual(model["accuracy"], (model["tp"]+model["tn"])/self.data["test_rows"])
        from importlib.util import find_spec
        js = Path(find_spec("streamlit").origin).parent / "static/static/js"
        self.assertTrue(all((js / k).is_file() for k in CHUNKS))


if __name__ == "__main__":
    unittest.main()
