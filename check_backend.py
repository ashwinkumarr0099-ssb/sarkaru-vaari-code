"""Offline end-to-end check. Does not read user data, fit models or change the repository."""
import json
from math import isclose

import services as api


def check_backend():
    # Synthetic values exercise all scorers. These decisions are not benchmark results.
    example = dict(dur=.25, spkts=10, sbytes=840, rate=76., dpkts=8, dbytes=960,
                   sttl=62, ct_dst_sport_ltm=1, dttl=252, tcprtt=.055643, ct_dst_src_ltm=2, ct_srv_dst=3)
    checked = []
    for spec in api.get_network_options()["schemas"]:
        record = {k: example[k] for k in spec["features"]}
        for policy in spec["policies"]:
            prediction = api.predict_network(record, policy, explain=True)
            exp = prediction["explanation"]
            total = exp["reference_score"] + sum(x["contribution"] for x in exp["contributions"])
            if not isclose(total, prediction["score"], abs_tol=1e-8):
                raise RuntimeError(f"Score mismatch for {policy} with {len(record)} inputs")
            checked.append(dict(fields=len(record), policy=policy, model=prediction["model"]))

    stamp = "2026-01-01T06:22:00Z"
    flow = dict(record=example, user="demo-user", host="demo-host", observed_at=stamp)
    observations = [
        dict(kind="cpu", entity="demo-host", observed_at=stamp, values=[12.]*170 + [92.]*20),
        dict(kind="typing", entity="demo-user", observed_at=stamp,
             values=[.2]*31, reference=[[.1]*31]*200),
    ]
    case = api.review_incident(flow, api.get_activity_demo()["csv"], observations,
                               network_policy="auto", explain=True)
    exported = api.incident_json(case)
    result = json.loads(exported)
    if (result["network"]["policy"] != "hybrid_recall" or result["flagged_count"] != 3
            or len(result["model_evidence"]) != 2 or result["model_evidence"][0]["eligible"]
            or "demo-host" in exported or "demo-user" in exported):
        raise RuntimeError("Check the incident, model routing and export contracts")
    return dict(status="ok", inputs="synthetic", network_checks=checked,
                evidence=[row["kind"] for row in result["model_evidence"]],
                priority=result["priority"], identifiers_included=result["identifiers_included"])


if __name__ == "__main__":
    print(json.dumps(check_backend(), indent=2))
