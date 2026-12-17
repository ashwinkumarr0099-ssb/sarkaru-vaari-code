"""Exercise the HTTP interface with synthetic inputs on an ephemeral loopback port."""
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import importlib.util
import json
import socket
import threading
import time
import unittest

import services

RECORD = dict(dur=.25, spkts=10, sbytes=840, rate=76., dpkts=8, dbytes=960,
              sttl=62, ct_dst_sport_ltm=1)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("starlette", "uvicorn")),
                     "Install requirements-api.txt for HTTP tests")
class LocalAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend_api import app
        import uvicorn
        sock = socket.socket()
        cls.addClassCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        cls.port = sock.getsockname()[1]
        config = uvicorn.Config(app, log_level="error", access_log=False, ws="none",
                                proxy_headers=False, lifespan="off")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(setattr, server, "should_exit", True)
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Local test server did not start")
            time.sleep(.02)

    def request(self, path, data=None, expected=200, **headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=45)
        try:
            if data is None:
                conn.request("GET", "/v1/" + path, headers=headers)
            else:
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                conn.request("POST", "/v1/" + path, body, {"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, expected, raw[:150])
            if expected == 200:
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                return json.loads(raw)
            return raw
        finally:
            conn.close()

    def test_reports(self):
        self.assertEqual(self.request("health")["status"], "ok")
        self.assertEqual(self.request("network/options"), services.get_network_options())
        for name in ("network", "activity", "cpu", "robustness", "context", "review"):
            self.assertTrue(self.request("benchmarks/" + name))

    def test_walkthrough_and_comparison(self):
        demo = self.request("demo")
        self.assertEqual(demo["incident"]["linked"]["priority"], "Critical")
        example = demo["examples"]["disagreement"]
        comparison = self.request("network/compare", dict(record=example["record"], explain=True))
        self.assertEqual(comparison["models"], example["models"])
        self.assertIn("hybrid_explanation", comparison)
        self.request("network/compare", dict(record=RECORD), 422)
        self.request("network/compare", dict(record=example["record"], explain="false"), 422)

    def test_network(self):
        result = self.request("network", dict(record=RECORD, policy="auto", explain=True))
        self.assertEqual(result["policy"], "hybrid_recall")
        self.assertEqual(len(result["explanation"]["contributions"]), 8)
        text = ",".join(RECORD) + "\n" + ",".join(map(str, RECORD.values()))
        batch = self.request("network/csv", dict(content=text, policy="auto"))
        self.assertEqual(batch["results"][0]["score"], result["score"])

    def test_incident(self):
        flow = dict(record=RECORD, observed_at="2026-01-01T06:22:00Z",
                    host="demo-host", user="demo-user")
        text = services.get_activity_demo()["csv"]
        self.assertEqual(len(self.request("activity/csv", dict(content=text))), 52)
        result = self.request("incident", dict(flow=flow, activity_csv=text, network_policy="auto"))
        self.assertEqual(result["priority"], "Critical")
        self.assertFalse(result["identifiers_included"])
        self.assertNotIn("demo-user", json.dumps(result))
        self.assertNotIn("demo-host", json.dumps(result))
        advisory = self.request("network/novelty", dict(record=RECORD))
        grouped = self.request("incidents", dict(flows=[flow, flow], activity_csv=text,
                                                  network_policy="auto", include_novelty=True))
        self.assertEqual(grouped["results"][0]["novelty"], advisory)
        self.assertEqual(grouped["alerts"][0]["indices"], [1, 2])
        self.assertNotIn("demo-user", json.dumps(grouped))

    def test_behavior_and_cpu(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [dict(timestamp=(start + timedelta(minutes=5*i)).isoformat(), value=12)
                for i in range(100)]
        self.assertTrue(self.request("cpu", dict(readings=rows)))
        result = self.request("behavior", dict(kind="typing", values=[.2]*31,
                                               reference=[[.1]*31]*200))
        self.assertEqual(result["kind"], "typing")

    def test_errors(self):
        self.request("network", b'{"record":{},"record":{}}', 400)
        self.request("network", b'{"record":NaN}', 400)
        self.request("network", {"record": RECORD, "extra": 1}, 422)
        self.request("network", {"record": RECORD}, 403, Origin="https://example.invalid")
        self.request("network", b"", 415, **{"Content-Type": "text/plain"})
        self.request("health", expected=400, Host="example.invalid")
        self.request("incident", dict(flow={}, include_identifiers=True), 422)
        self.request("network/csv", dict(content="x" * 5_000_001), 413)
        message = self.request("network/csv", dict(content="dur,spkts,sbytes,rate\n1,2,private,3"), 422)
        self.assertIn(b"Row 2", message)
        self.assertNotIn(b"private", message)


if __name__ == "__main__":
    unittest.main()
