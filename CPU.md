# QShield CPU alert review

CPU activity is advisory. A CPU flag alone cannot raise the incident priority.
The goal here is to reduce repeated alerts and preserve coverage of unusual
periods. A flagged CPU reading does not establish a cyberattack.

## Using the backend

Supply ordered five-minute CPU percentages for one host. Use a timezone on each
timestamp. An interval that is a multiple of five minutes greater than five resets
the detector. Duplicate, out-of-order or off-cadence readings are rejected.

```python
from datetime import datetime, timedelta, timezone
import services as api

# Illustrative input only
start = datetime(2026, 1, 1, tzinfo=timezone.utc)
rows = [dict(timestamp=(start + timedelta(minutes=5*i)).isoformat(), value=v)
        for i, v in enumerate([12.0] * 200 + [92.0] * 20)]
review = api.analyze_cpu_series(rows, policy="standard")
print(review["alerts"], review["latest"])
```

The response includes scored, unscored and flagged counts, the latest result,
gap count and grouped alerts. An alert runs from its first flagged reading
through its last inclusive. One clear reading or a time gap ends it. Latest
is null while fewer than 73 consecutive readings are available after a gap.
The backend retains no series between calls. Supply up to 50,000 readings.

The optional review view is available in the `episodes` field of each
series response. It groups bursts separated by at most six observed clear
readings. A missing sample always ends the episode. The zero-based
`alert_indices` preserve references to every burst in `alerts`. At the
standard setting, 97 bursts became 60 episodes on the original two series
and 327 became 205 on the three additional series. Individual classifications
and false positive counts are unchanged. The latest `load_context` compares
the median of the last hour with the preceding five hours in percentage
points. This descriptive comparison never raises incident priority.

Use `api.analyze_behavior("cpu", values)` for the latest standard decision
on a known contiguous history. Incident correlation uses this same call.
A full 684 readings (57 hours of samples) reproduce the current rolling
decision, assuming no gaps. A 73-reading request only scores the base VQC.
The feature history and VQC are unchanged for typing and network calls.

## Results

| Test group and policy | False flags / normal | False positive rate | False bursts | Recall inside intervals | Intervals hit | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Original EC2, baseline | 2,249 / 7,043 | 31.93% | 645 | 35.20% | 3 / 3 | 51.63% |
| Original EC2, standard | 1,301 / 7,043 | 18.47% | 80 | 19.92% | 3 / 3 | 50.72% |
| Original EC2, quiet | 402 / 7,043 | 5.71% | 47 | 6.68% | 2 / 3 | 50.49% |
| Additional series, baseline | 19,684 / 23,595 | 83.42% | 1,583 | 67.01% | 5 / 5 | 41.79% |
| Additional series, standard | 3,676 / 23,595 | 15.58% | 302 | 24.65% | 5 / 5 | 54.54% |
| Additional series, quiet | 964 / 23,595 | 4.09% | 151 | 10.49% | 5 / 5 | 53.20% |

A false burst is a contiguous run of flagged readings outside an annotation.
An interval is hit if at least one reading inside it was flagged. With wide
intervals, even chance alerts can hit a window. These measures do not quantify
detection latency. The default retains interval coverage on these samples but
misses more individual positive readings. Balanced accuracy remains near chance.
Quiet missed one original interval and is opt-in. Neither mode blocks anything.

## Model and comparison

The data are [Numenta Anomaly Benchmark](https://github.com/numenta/NAB)
five-minute CPU series with combined annotation windows. These are supervised
reading-level comparisons, separate from official NAB scoring. See [BEHAVIOR.md](BEHAVIOR.md)
for the original 4/2/2 split by EC2 series. The original test results informed
follow-up experiments. Three more series (two RDS and one autoscaling
misconfiguration) were evaluated after filter selection, with no refitting.

The active detector uses the original simulated four-qubit classifier in
activity_vqc.json. The first 72 readings supply context. For the next 71
decisions the score is the original VQC output with a policy-specific cutoff.
Starting at reading 144, the score is the percentile rank of the trailing
36-score mean among up to 577 recent means, including the current one. The
earliest means use available scores. Ties take the average rank. Results identify
the scale with score_type and retain raw_score. Neither scale is a probability.

The standard and quiet policies target at most 10% and 2% false positives
on pooled validation normals. These limits include warm-up flags. Ties at
the first excess score are excluded. The validation targets do not guarantee
the same rates on new series. A sustained mean and a rolling peak were compared
using validation balanced accuracy. The sustained mean filter was chosen over the
peak based on validation. Only eight EC2 series were available for development.

The separate retraining experiment compares local and longer baselines with
a VQC and a boosting control. The selected history VQC is preserved in
cpu_vqc.json for reproducibility. It hit only two of three original intervals,
so it stays experimental. In `api.get_cpu_benchmark()`, use
`report["models"][report["adaptive"]]["standard"]["test"]` for the active EC2 results
where report is the returned dictionary.
Use `report["external"]["standard"]` for the extra series.
`get_activity_benchmark()` retains the original baseline.

## Reproduce

Use the Python 3.12 backend environment and the checked-in activity checkpoint.

```powershell
python prepare_activity.py --cpu-only
python train_cpu.py
python -m unittest test_cpu -v
```

After re-running train_activity.py, regenerate the CPU policy report as well.
The replay test checks the public API against the per-series counts for both
policies on all five evaluation series. Raw data stays in the ignored data folder.
