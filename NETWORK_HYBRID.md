# Reducing network false alarms

The eight-field API supports two optional hybrid policies. For a demo emphasizing
attack detection, use `hybrid_recall`. To prioritize fewer false alarms, use
`hybrid`. The existing `balanced` default still uses the standalone variational
quantum classifier (VQC). Four-field callers are unchanged.

## Use from the frontend

```python
import services as api

# Recorded UNSW-NB15 test connection 254, with the eight fields in EXTENDED.md
record = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734,
              dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)
for policy in ("balanced", "hybrid_recall", "hybrid"):
    print(api.analyze_extended(record, policy=policy))

report = api.get_hybrid_benchmark()
print(report["models"]["Hybrid"]["hybrid_recall"]["test"])
```

For a time-stamped eight-field connection, pass the same policy to
`api.review_incident(flow, network_policy="hybrid_recall")`. Display model,
policy, prediction, score and threshold from the returned network result.
Scores are model outputs. The four-input explanation cannot explain this hybrid.
Missing inputs should remain missing. See [EXTENDED.md](EXTENDED.md) for the
field definitions and [BEHAVIOR.md](BEHAVIOR.md) for correlation requirements.

## Results on 82,332 test connections

| Classifier | Cutoff selection | Accuracy | Attack recall | False positive rate | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|
| Standalone VQC | Original balanced | 83.15% | 95.95% | 32.54% | 12,039 | 1,834 |
| VQC | 95% validation recall | 83.11% | 96.00% | 32.68% | 12,091 | 1,814 |
| Boosting | 95% validation recall | 89.35% | 95.66% | 18.39% | 6,803 | 1,967 |
| Hybrid | 95% validation recall | 89.44% | 95.29% | 17.72% | 6,556 | 2,136 |
| VQC | 96% validation recall | 82.27% | 96.87% | 35.63% | 13,184 | 1,417 |
| Boosting | 96% validation recall | 88.34% | 96.53% | 21.70% | 8,028 | 1,571 |
| Hybrid | 96% validation recall | 88.52% | 96.43% | 21.17% | 7,832 | 1,617 |

The higher-recall hybrid corrected 5,842 of the standalone VQC's false alarms
and added 1,635 new ones. It caught 1,387 previously missed attacks while
missing 1,170 that the standalone VQC caught. Compared with boosting at the
same validation recall target, it produced 196 fewer false alarms and missed
46 more attacks. This comparison provides no evidence of a general quantum advantage.

### Which families changed?

These are counts on the standard split. Each family was represented in training.
For experiments excluding entire families, see [EXTENDED.md](EXTENDED.md).

| Family | Attacks | Original VQC detections | Higher-recall hybrid detections | Change |
|---|---:|---:|---:|---:|
| Analysis | 677 | 675 | 637 | -38 |
| Backdoor | 583 | 567 | 581 | +14 |
| DoS | 4,089 | 3,915 | 4,009 | +94 |
| Exploits | 11,132 | 10,619 | 10,914 | +295 |
| Fuzzers | 6,062 | 5,059 | 4,840 | -219 |
| Generic | 18,871 | 18,808 | 18,857 | +49 |
| Reconnaissance | 3,496 | 3,455 | 3,489 | +34 |
| Shellcode | 378 | 366 | 344 | -22 |
| Worms | 44 | 34 | 44 | +10 |

On the 50,540 test rows whose eight fields never occurred together in fitting
or validation, recall fell from 94.01% to 93.71% and the false positive rate
fell from 37.56% to 21.94%. Previously unseen combinations are a narrower
test than new attack families. Results are exploratory given prior use of this
test partition, the single seed and the lab setting.

## Reproduction

Use the Python 3.12 backend environment with pinned scikit-learn. Run
`python prepare_unsw.py` if the verified CSVs are absent. Run
`python train_network_hybrid.py` to replace both network JSON artifacts.
Run `python -m unittest test_network_hybrid -v` for checks including a full
replay when the CSVs are available. Inference needs no CSVs or model fitting.

We reuse the saved eight-field circuit on its original seed-42 fit split of
140,272 rows. Boosting uses the eight fields. The hybrid appends 16 simulated
basis probabilities rounded to six decimal places. Both use the same histogram
boosting settings. For each classifier the highest score cutoff retaining at
least 95% or 96% of validation attacks is chosen on 35,069 validation rows.
A score equal to the cutoff counts as an alert. The test labels are read after
the cutoffs are fixed. In the report the keys hybrid and hybrid_recall denote
the 95% and 96% targets respectively, including for comparison models.

The training exporter uses the pinned estimator's internal numeric tree layout
and checks the exported predictions against scikit-learn on validation and
test rows before saving. Runtime reads numeric JSON trees and verifies their
digest and the circuit digest. Commit both JSON artifacts together.
