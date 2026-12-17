# QShield experiments and frontend handoff

Use a separate **Experiments** section in Model Arena. Leave the existing
baseline cards, circuit diagram and replay wired to the original API.

## Calls from Streamlit

- `services.get_experiments()` returns the saved UNSW-NB15 report without
  training or downloading data. Label this panel "Recorded UNSW-NB15 results"
  even if the rest of the app is using demo inputs. Hide it in mock mode.
- Choose `report["standard"]` or `report["family_holdout"]`. Show the fit,
  validation, test and test_attacks counts. Iterate over `run["models"].items()`.
  For each name and row, use `row["test"]` for measured scores and
  `row["threshold"]` for its cutoff. `row["at_half"]` is an alternate evaluation
  at 0.5. `row["novel"]` excludes four-feature combinations present in either
  fit or validation. Metric values are fractions, and tp, tn, fp and fn are counts.
- `services.analyze_reupload(record)` runs the selected circuit from
  `reupload.json` with no download. It returns model, prediction, score,
  threshold, inference_ms and dataset. Use the returned label directly.
- `services.compare_record(record)` returns predictions and disagreement for
  VQC ring, Boosting and Hybrid ring + boosting. Supply the same dur, spkts,
  sbytes and rate record as the baseline. Run `python prepare_unsw.py` first.
  Use a spinner on the first call while the two boosting models fit locally.
  Times exclude fitting. The hybrid includes generating circuit probabilities.
- Interactive calls use the **standard** model. The holdout panel is an
  offline retraining experiment only. Scores are not calibrated probabilities.

## What changed

Two rounds of RY rotations encode four original fields and four summaries
computed from those fields. The second round uses bytes per source packet,
estimated additional packets, source packet share and bytes per second.
Total packets are estimated as max(spkts, round(dur × rate) + 1).
Zero denominators use one packet or one microsecond. These summaries are
proxies derived from traffic, not independent endpoint measurements.

Each angle is a learned scale times a training quantile rank plus an offset.
The ring applies CNOTs 0→1→2→3→0 after each round. The independent circuit
omits all CNOTs. Both have the same initial parameters, batches and logistic
readout on 16 basis probabilities. The last ring permutes output probabilities.
The first ring can affect how the second encoding combines features.
Training is CPU state-vector simulation with PyTorch. The tests compare the
amplitudes squared to PennyLane. No quantum hardware or speedup claim.

Boosting uses the eight classical fields and summaries. The hybrid adds
the 16 fitted ring probabilities. The forest uses the original four inputs.
Both boosting models have the same learner settings. The hybrid generates
115 fewer false alarms but misses 244 more attacks than boosting on the
standard test. This run does not establish a quantum advantage.

## Protocol

Use `python run_experiments.py` to regenerate the two JSON outputs.
Use `python -m unittest test_services test_experiments` for regression tests.
See UNSW.md for installation, provenance and data attribution.

Each run splits the official training partition 80/20 by row, stratified
on binary label with seed 42. Fit only on the 80%. Choose every threshold
on the other 20% by maximizing balanced accuracy. Select the checkpoint
between the two circuits by validation balanced accuracy. There is no final
refit. The report includes all candidates, one seed and no uncertainty intervals.
The standard test set was also used to report the earlier baseline.
Changes versus that baseline combine preprocessing, training, readout and cutoff.

The second run removes all 33,393 Exploits rows before splitting training.
Its test includes only the 11,132 Exploits rows and 37,000 normal rows.
This tests one withheld family. Identical feature tuples may cross partitions.
These results do not establish general zero-day detection.
