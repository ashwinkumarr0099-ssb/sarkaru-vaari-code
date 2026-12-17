# QShield extended network evaluation

This is a separate experiment on the two verified UNSW-NB15 partitions.
The four-input dashboard and the existing API continue to use their original checkpoints.

## Standard results

All 82,332 test connections include 45,332 attacks and 37,000 normal connections.
Detection is the fraction of attacks flagged. False alarm rate uses only normal connections.

| Model | Policy | Accuracy | Detection | False alarm rate | Misses | False alarms |
|---|---|---:|---:|---:|---:|---:|
| VQC ring | balanced | 83.15% | 95.95% | 32.54% | 1,834 | 12,039 |
| VQC ring | conservative | 82.65% | 77.94% | 11.59% | 9,998 | 4,288 |
| Boosting | balanced | 90.16% | 94.70% | 15.40% | 2,404 | 5,698 |
| Boosting | conservative | 91.16% | 93.13% | 11.25% | 3,113 | 4,162 |

Compared with the original four-input ring at its balanced cutoff, the extended
balanced ring catches 1,241 more attacks and produces 1,974 fewer false alarms.
This changes the inputs as well as the learned weights. Among the eight-input
models at their balanced cutoffs, the ring catches 570 more attacks than boosting
at the cost of 6,341 more false alarms.

## Detection of withheld families

Both models use their balanced cutoffs. The last three columns show the subset
with eight-input combinations absent from both fit and validation. See
`extended_results.json` for false alarms, confusion counts and both policies
for every run.

| Withheld family | Attacks | VQC | Boosting | New tuples, attack rows | VQC on new tuples | Boosting on new tuples |
|---|---:|---:|---:|---:|---:|---:|
| Analysis | 677 | 99.70% | 92.32% | 333 | 99.70% | 84.38% |
| Backdoor | 583 | 93.14% | 99.66% | 359 | 89.14% | 99.72% |
| DoS | 4,089 | 92.91% | 96.40% | 1,645 | 86.93% | 92.22% |
| Exploits | 11,132 | 79.10% | 93.77% | 8,732 | 73.73% | 92.33% |
| Fuzzers | 6,062 | 52.14% | 35.32% | 4,852 | 50.54% | 30.21% |
| Generic | 18,871 | 83.71% | 99.91% | 18,715 | 83.61% | 99.91% |
| Reconnaissance | 3,496 | 57.67% | 66.45% | 2,316 | 36.23% | 57.25% |
| Shellcode | 378 | 92.06% | 76.72% | 316 | 90.51% | 72.78% |
| Worms | 44 | 95.45% | 97.73% | 43 | 95.35% | 97.67% |

The number of cases matters. Worms has only 44 attacks. Reconnaissance detection
drops sharply when familiar combinations are removed. Comparing recall alone
also ignores how many normal records each model flags.

## Getting started

Use the same Python 3.12 environment as the other experiments. Reading the saved
results and scoring a connection require no network access or CSV files.

```python
import services as api

report = api.get_extended_results()
print(report["standard"]["models"]["VQC ring"]["balanced"]["test"])
print(report["holdouts"]["Exploits"]["models"]["Boosting"]["balanced"]["novel"])

# UNSW-NB15 test connection 254
record = dict(dur=.224524, spkts=10, sbytes=830, rate=75.715734,
              dpkts=8, dbytes=960, sttl=62, ct_dst_sport_ltm=1)
for policy in ("balanced", "conservative"):
    print(api.analyze_extended(record, policy))
```

The interactive endpoint always uses the standard eight-input circuit.
Holdout models are evaluated offline. Use the same score and the cutoff from
the selected policy. Never silently fill missing fields with zero, call the
four-input explanation on this model or treat the score as a probability.

## Evaluation design

- Both models see the same eight numeric fields. The first four are duration,
  source packets, source bytes and packet rate. The next four are destination
  packets, destination bytes, source TTL and the dataset's recent connection
  count for the destination address and source port. The last field requires
  traffic history. Neither labels, attack categories nor IDs enter the classifier.
- The simulated four-qubit variational classifier uses two RY encoding rounds
  with ring CNOTs and a learned readout of 16 probabilities. Each round uses
  four different measurements. Its quantile maps are fit on the fit split only.
  The classical control uses histogram gradient boosting with 120 iterations.
- Split the provided training file 80/20 by row with binary stratification
  and seed 42. Fit on the larger portion and set both cutoffs on validation.
  Balanced maximizes balanced accuracy. Conservative places the cutoff just
  above the first score that would flag more than 5% of validation normals.
  Ties at that score are excluded together. This validation target is no
  guarantee on future data. The two policies can rank differently across runs.
- Each holdout removes one family before splitting and retrains both models
  from scratch. The test subset contains that family plus the same 37,000
  normal test connections. Never add the normal counts across runs. The
  additional `novel` view removes test records whose exact eight-field tuple
  appeared in fit or validation. It uses the original cutoffs.
- These are exploratory results from one laboratory dataset and one seed.
  TTL and history can reflect how the laboratory network was set up. Row
  splits can share hosts and traffic patterns. The test set has been used
  in previous experiments. No independent deployment, general zero-day
  detection, quantum speedup or quantum advantage has been demonstrated.

## Reproduce

Follow [UNSW.md](UNSW.md) for dataset attribution and setup. Run from the project root.

```powershell
python -m pip install -r requirements-backend.txt
python prepare_unsw.py
python run_extended.py --output models/extended
python -m unittest test_extended -v
```

The optional output directory keeps new results separate. Without `--output`,
the runner replaces the two project artifacts. The tests use the project
copies and, when the CSVs are present, rescore the entire standard test set.
Keep both JSON files together. The report pins the exact checkpoint bytes.
