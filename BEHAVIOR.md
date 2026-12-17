# Activity models and incident review

QShield can now run three network and activity tasks independently. They have
different labels and different test splits. There is no combined accuracy figure.

## Try the offline walkthrough

From the repo root, use Python 3.12 with requirements-backend.txt installed.

```powershell
python -c "import services as s, json; print(json.dumps(s.get_incident_demo(), indent=2))"
python -m unittest test_behavior -v
```

The synthetic walkthrough places a flagged connection, increased login failures,
unusual resource access and a busy host in the same quarter hour. The user and
host are pseudonyms. The three distinct sources give Critical review priority.
The UNSW-NB15 name inside the network prediction identifies its model training
dataset. The demo flow and the relationship between sources are invented.
No monitored accounts, live network capture or background collection are involved.

## Interface for the frontend

Use the following calls from services.py. Existing dashboard calls remain compatible.

- `get_activity_benchmark()` returns recorded results. Show typing and CPU separately.
  Each model has validation, threshold, test and average_precision fields.
- `analyze_behavior("typing", values, reference)` takes one sequence of 31 timing
  intervals in seconds and 200 comparable reference sequences in the same column
  order as the CMU CSV after the first three fields. These intervals apply to
  the same fixed task. Supply numeric data only. Never log or commit private
  timing data or collect users' input text.
- `analyze_behavior("cpu", values)` takes at least 73 consecutive five-minute
  CPU percentages. Supply longer histories for adaptive alert filtering.
  Use `analyze_cpu_series(readings)` to check timestamps and group alerts.
  See [CPU.md](CPU.md) for the current advisory policy and its limitations.
- `review_incident(flow, activity_csv=None, observations=(), network_policy="balanced")`
  returns network prediction, matching activity rows, optional model evidence,
  flagged_sources, priority, link status and unmatched counts. Only provide
  pseudonyms that refer to the same entities across the supplied sources.
- `get_incident_demo()` returns an explicitly synthetic wrapper with a nested
  incident. Keep the demo label visible. Never use the demo as an upload fallback.

Example for one recorded flow with supplied context

```python
import services as api

flow = dict(observed_at="2026-01-01T06:22:00Z", user="demo-user", host="demo-host",
            record=dict(dur=.25, spkts=10, sbytes=840, rate=76.))
activity = api.get_activity_demo()["csv"]
cpu = dict(kind="cpu", entity="demo-host", observed_at="2026-01-01T06:20:00Z",
           values=[5] * 72 + [95])
case = api.review_incident(flow, activity, [cpu])
print(case["priority"], case["flagged_sources"])
```

Use the four existing fields or all eight fields in [EXTENDED.md](EXTENDED.md).
Eight-field records also support the conservative network cutoff. In the saved
network test that policy reduced false alarms from 12,039 to 4,288 while misses
rose from 1,834 to 9,998. The default remains balanced.

Activity CSVs follow [ACTIVITY.md](ACTIVITY.md). Each optional observation has
kind, entity, observed_at and values. Typing also requires reference.
Supply both timestamps with offsets. After the aligned UTC quarter hour closes,
the review includes matching IDs within that interval, including its start and
excluding its end. The comparison is case-sensitive. An absent ID never matches.
A shared interval cannot establish causation or precise event order.

Count each flagged source at most once. A network prediction of Attack counts
as network. A positive rule score counts as user or system. A flagged typing
comparison can also count as user. The CPU classifier cannot add a source.
Unscored history is excluded. Zero, one, two or three distinct flagged sources
map to No flags, Review, High or Critical respectively. These are heuristic
triage priorities. No flags does not imply safety. Inspect linked, activity and
model_evidence to distinguish missing inputs from evaluated inputs.

## Original benchmark results and limitations

| Held-out task | Model | Accuracy | Balanced accuracy | Recall | False positive rate |
|---|---|---:|---:|---:|---:|
| Typing mismatch | Simulated VQC | 84.83% | 84.83% | 74.85% | 5.20% |
| Typing mismatch | Boosting | 86.70% | 86.70% | 83.10% | 9.70% |
| CPU window membership | Simulated VQC | 64.97% | 51.63% | 35.20% | 31.93% |
| CPU window membership | Boosting | 82.96% | 48.61% | 6.28% | 9.06% |

**Typing.** The [CMU benchmark](https://www.cs.cmu.edu/~keystroke/) has
20,400 repetitions from 51 participants. Credit Kevin Killourhy and Roy Maxion,
“Comparing Anomaly-Detection Algorithms for Keystroke Dynamics,” DSN 2009.
This project uses its own protocol. Participant groups of 31, 10 and 10 are
disjoint. Each person's first four sessions define their reference. For the
last four sessions, each trial is paired once with its own reference and once
with a different participant's reference in the same split. The 4,000 test
pairs include 2,000 mismatches. Pairs reuse trials and are dependent.
The eight features summarize absolute deviations of hold and transition
timings against reference medians, scaled with median absolute deviations.
This benchmark tests a fixed typing task. It does not validate detection of
account compromise or unusual file access.

**CPU.** The [Numenta Anomaly Benchmark](https://github.com/numenta/NAB)
provides [AWS series](https://github.com/numenta/NAB/tree/master/data/realAWSCloudwatch)
and [annotation windows](https://github.com/numenta/NAB/blob/master/labels/combined_windows.json).
We use all eight EC2 CPU utilization series, split 4/2/2 by series. The
32,256 readings yield 31,426 usable windows after warm-up and gaps.
Each feature vector uses the current reading and 72 previous readings.
Features describe level, change, recent variability and position relative
to that local history. Adjacent windows overlap. The label tests whether
the final timestamp falls inside an annotation interval, endpoints included.
This supervised point classification differs from official NAB scoring.
Only 733 of 7,776 test points were inside those intervals. Always predicting
outside gives 90.57% accuracy and 50% balanced accuracy. Both learned models
generalized poorly across series. CPU anomalies can have operational causes.

**Training.** Both tasks use eight measurements, a simulated four-qubit ring
with two rotation rounds, 15 epochs, and a matching classical histogram
boosting control. Quantile maps use the fit portion only. Each threshold
maximizes balanced accuracy on validation. All splits use seed 42.
No raw examples, participant profiles or private logs are needed for the demo.

## Reproduce locally

```powershell
python prepare_activity.py
python train_activity.py
python -m unittest test_behavior -v
```

The downloader verifies SHA-256 hashes and keeps the raw inputs under the
ignored data/activity_raw directory. Review source terms before redistribution.
Training replaces activity_vqc.json and activity_results.json. Keep them
together. The service checks the checkpoint digest. With all ten source
files present the tests rescore both complete held-out sets. The three public
datasets share no known identity mapping. Real incident correlation still
requires authorized telemetry with shared identifiers and timestamps.
