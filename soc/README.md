# QShield replay

The dashboard reads saved models and an optional local UNSW-NB15 test CSV.
The Python entry point binds to loopback. Install `requirements-soc.txt`
from the repository root to include the API and local React assets.
No model training, browser CDN or external API is required.

From the project root in PowerShell, when ready to start the local preview, run

```powershell
python -B soc_server.py
```

Open <http://127.0.0.1:8765/>. The first load verifies the test data and computes
attributions. Stop the local preview with Ctrl+C. The optional Next.js app in
this directory forwards its API requests to the same Python entry point.

## A one-minute demonstration

1. On **Threat map**, point out that each marker is a different selected test row.
   The locations, links and device roles are illustrations. Open **UNSW-NB15** in
   the header to show the source and local file check.
2. In **Test row**, enter **399** and select **Inspect row**. Explain that the
   model sees twelve numeric measurements. It never receives the answer label.
   The hybrid score of 0.7538 crosses its 0.6595 cutoff. Classical boosting
   scores 0.6099, below its own 0.6701 cutoff.
3. Click **Reveal dataset label**. The label is Fuzzers. The hybrid detected
   the attack. It made a binary decision, so the category comes from the dataset.
   Row 2 shows a false alarm and row 255 shows a missed attack.
4. Inside the circuit, use **Input**, **Encode**, **Combine** and **Decide**.
   Say “We encode eight measurements into four simulated qubits in two rounds.
   Each qubit can read zero or one, giving sixteen possible joint readings.
   The hybrid uses the probability of each reading alongside the original
   twelve measurements to decide whether to raise an alert.”
5. In **Model benchmarks**, compare **Quiet** with **Strict** to show the
   trade-off between false alarms and missed attacks. The top table applies to
   the map. The lower table compares models that use the same eight fields.
   One disagreement does not establish a quantum advantage.

The simulator scores synthetic inputs. The login slider affects review priority.
The separate synthetic case explains how user and system evidence can change
priority. It is independent of both the sliders and UNSW flows.

## Offline checks

```powershell
python -B -m unittest -v test_soc test_round1
```

With Node installed, the suite checks the displayed circuit calculations against
Python. API checks run in process without starting a listener. The map uses the
16 IDs listed in `soc_replay.py` with a verified CSV, or five saved test cases
if absent. The selection is illustrative. Reported benchmark rates use the
entire 82,332-row test partition. See `UNSW.md` for dataset attribution and
`soc_benchmark.py` for the recorded standalone comparison.
