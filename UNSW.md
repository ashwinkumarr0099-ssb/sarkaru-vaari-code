# Reproduce QShield's network traffic benchmark

The [UNSW-NB15 project](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
describes a laboratory benchmark combining ordinary traffic with generated
attacks. Credit the dataset authors and use the publications and terms listed
on the project page for academic or public use.

## Set up a second laptop

From the repository root in a Python 3.12 environment, run

```sh
python -m pip install -r requirements-backend.txt
python prepare_unsw.py
python -c "import services as s; print(s.get_status()); print(s.get_benchmark())"
```

The download uses the [tichill CSV mirror](https://github.com/tichill/UNSW_DATA).
The names there are reversed relative to the UNSW description. The downloader
assigns the 175,341-row file to training and the 82,332-row file to testing.
It checks both SHA-256 hashes and label counts. Hashes pin the mirror copies,
not a university signature. The two files occupy approximately 47 MB.
Do not commit the CSVs or joblib files.

The dashboard uses the project data directory, with a Windows fallback to
`C:/workspace/QShield/data` if the project has no CSVs. Set `QSHIELD_DATA`
to explicitly choose another directory. Verify that `demo` is false.
A remote checkout without data otherwise uses the synthetic demonstration.

## Training

Run `python train_unsw.py` to fit from scratch and write checkpoints and
metrics under the sibling models directory. Run `python -m unittest test_services`
for an offline interface check. Restart the app after training.

The dashboard reuses the four-qubit weights when the partition hashes match.
It refits the classical models and scaler once per process to avoid loading
external pickle files. The first request can take time. The saved
`benchmark_unsw.json` contains measured results from the reference run.

## Evaluation

All three models use dur, spkts, sbytes and rate. Fit min-max scaling on
log1p training values only, then clip test values to that range. Neither
the attack category nor the row ID enters the model. Binary attack threshold
is 0.5. The VQC uses simulated qubits, two rotation and CNOT layers, Adam
at 0.05, shuffled batches of 2,048 and 15 epochs. Seed 42.

35,842 test rows share their raw four-feature tuple with at least one
training row. The secondary comparison excludes those test rows without
retraining. The remaining 46,490 records have a different class balance.
This test does not hold out whole attack families or establish zero-day detection.
