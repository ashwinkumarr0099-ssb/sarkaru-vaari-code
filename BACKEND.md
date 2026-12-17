# QShield backend

Use `services.py` as the public Python interface. Saved network, typing and CPU
models run offline without the training CSVs. No traffic capture, automatic
blocking, network server or UI is required.

## Run the backend check

Use Python 3.12 in the project environment. On a fresh checkout install
`requirements-backend.txt` first. The checks below need no downloads.

```powershell
python check_backend.py
python -m unittest test_backend -v
```

The first command exercises five network configurations, verifies score
explanations, joins synthetic activity, runs CPU and typing inference, and
checks the redacted export. Its Critical result is a synthetic demonstration.
The full suite also tests the existing backup dashboard when those local
files and Streamlit dependencies are present.

## Predict and explain

```python
import services as api

# Synthetic example
record = dict(dur=.25, spkts=10, sbytes=840, rate=76.,
              dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)

print(api.get_network_options())
p = api.predict_network(record, policy="auto", explain=True)
print(p["model"], p["policy"], p["prediction"], p["score"], p["threshold"])
print(p["explanation"]["contributions"])
```

| Fields | Policy | Model |
|---|---|---|
| Four | balanced or auto | Four-input VQC ring |
| Eight | balanced | Extended VQC ring |
| Eight | conservative | Extended VQC with a stricter cutoff |
| Eight | hybrid | Hybrid targeting 95% validation recall |
| Eight | hybrid_recall or auto | Hybrid targeting 96% validation recall |

The default remains `balanced`. Use `auto` explicitly to select by field count.
It never fills in missing data or falls back after a model error. The returned
policy is the resolved setting. The four fields are dur, spkts, sbytes and
rate. Additional fields are specified in [EXTENDED.md](EXTENDED.md).
The decision is Attack when the model score meets or exceeds the selected
cutoff. Inference timing excludes model loading and optional explanation.
Scores are uncalibrated.

When requested, the explanation uses the same model and exact single-reference
Shapley attribution over 16 or 256 subsets. The hybrid recomputes its quantum
features for each subset before evaluating the fitted trees. The reference
is normal training record 3206. Supply a same-schema `reference` with
`explain=True` to change it. Signed effects sum to the score minus reference
score. Mixing fields can produce unrealistic connections and cannot prove
causation. See [NETWORK_HYBRID.md](NETWORK_HYBRID.md) for test results and tradeoffs.

## Correlate once and export

```python
demo = api.get_incident_demo(extended=True)
case = demo["incident"]
print(case["priority"], case["source_status"], case["reasons"])
text = api.incident_json(case)
```

For caller-supplied data the single entry point is
`api.review_incident(flow, activity_csv, observations, network_policy="auto", explain=True)`.
The flow includes record, observed_at with timezone, and optional user and
host pseudonyms. Only attach a user or host when the association is known.
Omitting the optional CSV or observations supplies no evidence from that source.
The service labels caller-provided data as supplied, without asserting its origin.
See [BEHAVIOR.md](BEHAVIOR.md) for input formats.

Each of network, user and system can contribute once. Zero through three
flags give No flags, Review, High and Critical respectively. Review priority is
a heuristic. A clear network prediction does not clear missing user evidence.

| Source status | Meaning |
|---|---|
| flagged | Eligible evidence raised priority |
| clear | Eligible evidence evaluated with no flag |
| unavailable | No linked evidence |
| insufficient_history | Activity rules lacked enough prior observations |
| advisory_only | CPU model output only, excluded from escalation |

Matching requires the same pseudonym and UTC quarter hour. The end boundary
is exclusive. CPU predictions remain advisory. System activity rules can
still count independently. See [CPU.md](CPU.md) for evaluation limitations.

`incident_json` exports the completed case without rescoring. It omits user
and host pseudonyms by default. Use `include_identifiers=True` only for a
private review. Timestamps, aggregate signals and any explained network values
remain in the report. Keep reports private. The legacy `investigation_html`
function is a separate uncorrelated export with an explicitly labelled synthetic
example when the CSV is omitted. Use `incident_json` for correlated evidence.

## Compatibility

The older four-field and extended calls remain available. `explain_record`
and `investigation_html` also accept the selected policy as a keyword.
`get_status()["demo"]` describes the original CSV-backed comparison pipeline.
Use `check_backend.py` to verify the saved offline models independently.
