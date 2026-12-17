# QShield backend

Use `services.py` as the public Python interface. Saved network, typing and CPU
models run offline without the training CSVs. No traffic capture, automatic
blocking, network server or UI is required.

## Optional local HTTP API

Run these commands on the machine hosting the frontend. On a new checkout
use a Python 3.12 environment and install `requirements-api.txt` first.

```powershell
python backend_api.py
```

From another terminal, check the service and send a synthetic input.

```powershell
$base = "http://127.0.0.1:8765/v1"
Invoke-RestMethod "$base/health"
$body = @{
    policy = "auto"
    explain = $true
    record = @{ dur = 0.25; spkts = 10; sbytes = 840; rate = 76; dpkts = 8; dbytes = 960; sttl = 62; ct_dst_sport_ltm = 1 }
} | ConvertTo-Json -Depth 4
Invoke-RestMethod "$base/network" -Method Post -ContentType "application/json" -Body $body
```

Use Ctrl+C in the server terminal to stop. Each teammate runs a separate
local copy. A Python frontend can import services directly. For a browser
frontend, call the API via a local server-side client or a same-origin proxy
that validates the browser origin and uses the loopback Host header upstream.
Browser requests across origins are rejected. There is no authentication.
Keep this demo on loopback and use pseudonyms. The server disables access
logging. Do not send raw credentials, packet captures or identifying data.

| Method and path under /v1 | Input or result |
|---|---|
| GET /health | Process status and interface version |
| GET /demo | Five selected UNSW-NB15 records scored on demand, synthetic correlated incident and recorded metrics |
| GET /network/options | Supported input fields and policies |
| GET /benchmarks/network | Standard network comparisons |
| GET /benchmarks/context | Matched twelve-field comparisons, eight-field controls and novelty results |
| GET /benchmarks/review | Strict cutoff results for both twelve-field models and five labelled test examples |
| GET /benchmarks/robustness | Known-family errors and separate withheld-family results |
| GET /benchmarks/activity | Typing and CPU comparisons |
| GET /benchmarks/cpu | CPU alert policy tests |
| POST /network | record, optional policy, explain and reference |
| POST /network/compare | Twelve-field record, optional explain. Both models, three decision cutoffs, circuit trace and novelty |
| POST /network/csv | content as CSV text, optional policy |
| POST /network/novelty | record with eight or twelve fields. Returns advisory distance from normal training profiles |
| POST /incidents | flows, optional activity_csv, network_policy and include_novelty. Groups repeated flags and omits pseudonyms |
| POST /activity/csv | content as CSV text per [ACTIVITY.md](ACTIVITY.md). Results include supplied pseudonyms |
| POST /behavior | kind and values, plus reference for typing per [BEHAVIOR.md](BEHAVIOR.md) |
| POST /cpu | readings and optional policy per [CPU.md](CPU.md) |
| POST /incident | flow, optional activity_csv, observations, network_policy, explain and reference. Returns the redacted incident |

POST an application/json object up to 5,000,000 bytes including JSON overhead.
Check HTTP status before reading results. Invalid JSON or duplicate keys return
400, oversized requests 413, unsupported media 415 and invalid fields 422.
Run `python -m unittest test_backend_api test_network_csv -v` to check the
interface on a temporary loopback port and test CSV import.

## Network CSV and evaluation

Use `services.analyze_network_csv(content, policy="auto")` for UTF-8 bytes or
text up to 5 MB and 10,000 rows. Supply four, eight or twelve numeric columns in any
order. Remove identifiers, timestamps, attack categories and labels. Both
examples below use synthetic values in the eight-column format.

```csv
dur,spkts,sbytes,rate,dpkts,dbytes,sttl,ct_dst_sport_ltm
0.25,10,840,76,8,960,62,1
0.42,12,1064,50,9,2100,31,2
```

The entire upload is validated before scoring. A successful result includes
model, policy, threshold, total, flagged and results in input order. Each result
contains a row number (header counts as row 1), prediction and score. Flagged
counts are model alerts. Only labelled evaluations can measure false positives.

`services.get_robustness_benchmark()` summarizes recorded experiments.
`known_families` ranks hybrid misses by family. In the high-recall policy,
Fuzzers account for 1,222 of 1,617 misses on the standard split.
`withheld_families` reports separate retraining experiments for the VQC
and classical boosting only. Each attack contributes once to pooled recall.
Mean false positive rate averages the nine rates because normal records recur.
The novel subset excludes exact input combinations seen in fit or validation.
It does not establish performance on unseen attack families. No complete
hybrid family holdout result is available.

## Run the backend check

Use Python 3.12 in the project environment. On a fresh checkout install
`requirements-backend.txt` first. The checks below need no downloads.

```powershell
python check_backend.py
python -m unittest test_backend -v
```

The first command exercises ten network configurations, verifies score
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
| Eight | hybrid_quiet | Same hybrid with a 5% validation false-positive budget |
| Twelve | balanced | Context hybrid at maximum validation balanced accuracy |
| Twelve | hybrid_recall or auto | Context hybrid targeting 96% validation recall |
| Twelve | hybrid_quiet | Context hybrid with a 5% validation false-positive budget |
| Twelve | hybrid_strict | Context hybrid with a 1% validation false-positive budget |

For the frontend, `api.compare_context(record, explain=True)` loads verified
portable numeric trees. Each entry in `models` contains a score and a
`decisions` dictionary keyed by hybrid_recall, hybrid_quiet and hybrid_strict.
For example, the quiet hybrid label is
`result["models"]["Context hybrid"]["decisions"]["hybrid_quiet"]["prediction"]`.
Use the same policy for both models. The returned `hybrid_explanation` applies
only to the hybrid score. Circuit probabilities use computational basis order
0000 through 1111 and are rounded to six decimals for the tree ensemble.
Scores are uncalibrated. Use `api.get_review_benchmark()` for the strict results.
Regenerate the classical control and strict cutoffs with `python prepare_review.py`
after preparing the verified CSVs. The script checks the two models against
all previously recorded twelve-field confusion counts before writing files.

The default remains `balanced`. Use `auto` explicitly to select by field count.
It never fills in missing data or falls back after a model error. The returned
policy is the resolved setting. The four fields are dur, spkts, sbytes and
rate. Additional fields are specified in [EXTENDED.md](EXTENDED.md) and
[CONTEXT.md](CONTEXT.md). Validation targets can change substantially on new data.
The decision is Attack when the model score meets or exceeds the selected
cutoff. Inference timing excludes model loading and optional explanation.
Scores are uncalibrated.

When requested, the explanation uses the same model and exact single-reference
Shapley attribution over 16, 256 or 4,096 subsets. The hybrid recomputes its quantum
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
