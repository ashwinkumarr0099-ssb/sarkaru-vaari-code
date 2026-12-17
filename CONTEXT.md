# QShield backend evaluation and integration

The hackathon asks for network, user and system anomaly analysis, quantum
feature mapping, variational classifiers and a comparison with classical ML.
QShield combines an offline network classifier with user timing comparisons
and activity windows. CPU scores and network novelty are advisory. A user
timing mismatch measures dissimilarity on the CMU task. It cannot establish
account compromise. The three datasets have no shared identity mapping.
See [BEHAVIOR.md](BEHAVIOR.md) and [CPU.md](CPU.md) for those evaluations.

## What informed the design

| Reference | Implication for QShield |
|---|---|
| [Altay and Küçüksille, Electronics](https://doi.org/10.3390/electronics15194506) | Their quantum autoencoder study compared seven classical methods and found recall sensitive to false alarm limits. Compare matched controls and report the cost of tightening the cutoff. |
| [Quantum Machine Intelligence benchmark](https://doi.org/10.1007/s42484-026-00379-4) | Quantum results depend on circuit and noise conditions. Our four-qubit computation is a noiseless simulation. No hardware performance claim follows. |
| [EM-AUC study, Sensors](https://pmc.ncbi.nlm.nih.gov/articles/PMC11723195/) | Use only normal examples to fit a separate anomaly detector. Keep novelty distinct from supervised attack predictions. |
| [Microsoft Sentinel UEBA](https://learn.microsoft.com/en-us/azure/sentinel/identify-threats-with-entity-behavior-analytics) | Use time and entity context. QShield uses caller-supplied pseudonyms and individual histories. It lacks organizational peer baselines. |
| [Elastic Security alert suppression](https://www.elastic.co/docs/solutions/security/detect-and-alert/alert-suppression) | Group repeated alerts while retaining the underlying events. Group count measures analyst workload, separate from classifier errors. |

These are design references. Published metrics use different datasets, features
or splits and cannot be ranked directly against the QShield scores.

## Network inputs

Keep the original eight [input fields](EXTENDED.md) and add these four
[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) measurements.
Use the dataset's connection history semantics when preparing external records.

| Field | Measurement |
|---|---|
| dttl | Destination time to live, integer from 0 through 255 |
| tcprtt | TCP handshake round-trip time, in seconds |
| ct_dst_src_ltm | Recent connection count for the same source and destination |
| ct_srv_dst | Recent connection count for the same service and destination |

A synthetic integration example follows. Keep the eight-field schema when the
extra measurements are unavailable. Never fill missing inputs with zero.

```python
import services as api

record = dict(dur=.25, spkts=10, sbytes=840, rate=76, dpkts=8, dbytes=960,
              sttl=62, ct_dst_sport_ltm=1, dttl=252, tcprtt=.055643,
              ct_dst_src_ltm=2, ct_srv_dst=3)
print(api.predict_network(record, policy="hybrid_quiet", explain=True))
print(api.review_novelty(record))
flow = dict(record=record, user="demo-user", host="demo-host",
            observed_at="2026-01-01T06:22:00Z")
review = api.review_flows([flow, flow], api.get_activity_demo()["csv"],
                          network_policy="auto", include_novelty=True)
print(review["alerts"])
```

For the HTTP equivalents see [BACKEND.md](BACKEND.md). Batch incident review
accepts up to 10,000 flows of one schema and optional activity CSV windows.
It groups flagged records with the same user, host, UTC quarter hour and
flagged domains. A missing user or host keeps each alert separate. Indices
are one-based positions in the supplied list. Results omit identifiers but
retain timestamps and scores. No state is shared across uploads. Use the
single incident endpoint for optional individual typing and CPU observations.

## Results on the standard split

The verified test partition has 45,332 attacks and 37,000 normal connections.
Recall uses the attack rows. The false positive rate uses the normal rows.
The target column refers to validation alone.

| Inputs and model | Target | Accuracy | Recall | False positive rate | Misses | False alarms | Fuzzers caught / 6,062 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 hybrid | 96% recall | 88.52% | 96.43% | 21.17% | 1,617 | 7,832 | 4,840 |
| 12 boosting | 96% recall | 89.55% | 97.77% | 20.52% | 1,013 | 7,594 | 5,186 |
| 12 hybrid | 96% recall | 89.55% | 97.74% | 20.48% | 1,026 | 7,577 | 5,166 |
| 8 hybrid | 5% false positives | 91.17% | 92.78% | 10.80% | 3,275 | 3,997 | 3,630 |
| 12 boosting | 5% false positives | 90.91% | 96.81% | 16.33% | 1,445 | 6,041 | 4,841 |
| 12 hybrid | 5% false positives | 91.20% | 96.88% | 15.76% | 1,415 | 5,830 | 4,824 |

With twelve measurements, switching from high recall to quiet removes 1,747
false alarms and misses 389 more attacks. The original eight-field quiet model
has the lowest false alarm count here, at a cost of more misses. The high-recall
twelve-field hybrid raises 17 fewer false alarms than matched boosting and misses
13 more attacks. This is insufficient evidence for a quantum advantage.

## Protocol and limits

The existing seed-42 split has 140,272 fit and 35,069 validation rows.
The frozen four-qubit variational circuit encodes the original eight fields
in two rounds. The hybrid adds its 16 simulated basis probabilities to the
twelve measured inputs. The matched classical tree ensemble sees the same
measurements without the probabilities. Both use 120 boosting iterations.
Each cutoff is selected on validation. Test counts and performance on the
67,083 rows with previously unseen twelve-field tuples are in
`context_results.json`. All nine attack families were represented in training.
The existing [family holdouts](EXTENDED.md) cover the standalone VQC and
boosting. There is no completed hybrid family exclusion benchmark.

The independent novelty detector uses 44,800 normal fit rows. For each of
the first eight fields it divides log1p values by the training standard
deviation floored at 0.1 and rounds to tenths. The 4,102 unique grid points
represent normal traffic. The score is Euclidean distance from the unrounded
input to its closest point. The largest differences identify the coordinates
with the largest gaps. Exactly 112 of 11,200 normal validation rows were
above or at the cutoff. Of 37,000 normal test rows, 1,887 were flagged.
The detector also flagged 30,457 attacks, including 52 missed by the
high-recall context hybrid. Adding those alerts automatically would generate
1,361 additional false alarms. Novelty never alters incident priority.

The test partition has informed earlier development, including the choice
to investigate Fuzzers. These are exploratory results on one laboratory
dataset. Counts and TTL can encode network-specific conditions. New data
requires independent evaluation and calibration. No automatic blocking or
general zero-day detection claim is warranted.

## Reproduce

Run `python evaluate_context.py --output models/context` in the backend
environment with the two verified CSVs installed. The runner fits the new
trees and normal profile locally. It verifies the fitted trees against
the portable scorer. Without an output directory it replaces the three
context artifacts in the project. Keep the report, context trees and normal
profile together. Run `python -m unittest test_context -v` to replay the
saved scores when the official CSVs are available.
