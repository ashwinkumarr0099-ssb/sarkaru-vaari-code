# QShield

WOXHACK · Woxsen University · Problem 2.2, Quantum Machine Learning for Cybersecurity

QShield helps an analyst investigate suspicious network traffic alongside user
and host activity. It compares classical boosting with a four-qubit simulated
variational classifier and a hybrid model. All decisions are for review.

## Run the interactive dashboard

From the repository root, run these commands in a Python 3.12 environment.

```powershell
python -m pip install -r requirements-soc.txt
python soc_server.py
```

Open [QShield](http://127.0.0.1:8765/) in Chrome and leave the terminal open.
Select **Inspect row** for row **399**, compare the hybrid and classical
decisions, then select **Reveal dataset label**. Try **2** for a false alarm
and **255** for a missed attack.

The local React dashboard includes five saved cases. With the [verified test
CSV](UNSW.md), it shows 16 sample flows and accepts all 82,332 test IDs.
The map locations are illustrative and the simulator uses synthetic scenarios.
See the [dashboard walkthrough](soc/README.md) for the circuit and benchmarks.

## Command-line walkthrough

From the project directory, use Python 3.12 with the backend dependencies.
For a fresh environment run `python -m pip install -r requirements-backend.txt` once.
The walkthrough uses saved models and needs no training, network access or server.

```powershell
python round1.py
python round1.py --live
```

In live mode enter **399**, inspect both decisions, press Enter for the label,
then try **2** or **255**. Enter Q to exit. Without the raw CSVs the five
included examples still work. With the verified UNSW-NB15 test CSV installed,
choose any ID from 1 to 82,332. See [UNSW.md](UNSW.md) for dataset setup.
Use `python round1.py --row 399 --json` for all input fields, angles, basis
probabilities, decisions and contributions.

## Round 1 walkthrough

1. **Start with the case.** A simulated host sends 390 MB compared with a
   15 MB baseline. The associated user has 12 failed logins. Linking these
   windows to a flagged network record changes the priority from Review to
   Critical. The entities and association are invented for this demonstration.
2. **Invite a test ID.** QShield reads twelve measurements from the dataset.
   Only eight feed the circuit. Two rounds of learned Y rotations and CNOT
   gates produce sixteen basis probabilities. The hybrid combines them with
   the twelve original measurements. The classical control gets those same
   measurements alone. Neither model sees the ID or label.
3. **Show one disagreement and one mistake.** At the quiet setting the hybrid
   catches the Fuzzers attack in row 399 while boosting misses it. Both flag
   normal row 2 and miss the Exploits attack in row 255. These selected examples
   illustrate behaviour. Use the full test set for performance claims.
4. **Change the decision cutoff.** The strict hybrid removes 4,553 false alarms
   relative to quiet but misses 3,006 more attacks. Row 399 is one such miss.
   The team can select a cutoff based on the cost of extra reviews and misses.

## Results

Recorded on 45,332 attack and 37,000 normal connections from the UNSW-NB15
test split. Recall uses the attack rows. False alarm rate uses the normal rows.

| Twelve-field model | Policy | Accuracy | Recall | False alarm rate | Missed attacks |
|---|---|---:|---:|---:|---:|
| Hybrid | High recall | 89.55% | 97.74% | 20.48% | 1,026 |
| Boosting | High recall | 89.55% | 97.77% | 20.52% | 1,013 |
| Hybrid | Quiet | 91.20% | 96.88% | 15.76% | 1,415 |
| Boosting | Quiet | 90.91% | 96.81% | 16.33% | 1,445 |
| Hybrid | Strict | 93.08% | 90.25% | 3.45% | 4,421 |
| Boosting | Strict | 93.42% | 90.87% | 3.46% | 4,138 |

Quiet favours the hybrid on this split. Strict favours boosting on accuracy
and recall. The evaluation uses a simulation, one seed and a lab dataset
revisited during development. It establishes no general quantum advantage.

## Questions to expect

**Can it find unfamiliar attacks?** A separate normal-only model marks
unusual records for inspection. In nine experiments we withheld one family
at a time from the eight-field VQC and boosting models. Pooled recall was
77.62% and 86.56%, respectively. Fuzzers was the weakest family for both.
The twelve-field hybrid has only standard-split results. We cannot promise
zero-day detection.

**Does a busy host prove an attack?** No. The CPU model is advisory.
Review priority combines network classification, user signals and system
activity rules. Shared time and identifiers give context, not proof of cause.
Typing and CPU models use separate datasets. There is no combined accuracy
claim, automatic blocking or live traffic collection.

**What is actually quantum?** The rotations, entangling gates and simulated
measurement distribution. The tree ensemble and incident priority logic
run classically. The printed score is a model output, not a probability of
compromise.

## Integration and reproducibility

- [Backend API and CSV formats](BACKEND.md) · [Model controls and datasets](CONTEXT.md)
- [Holdouts](EXTENDED.md) · [Typing and activity](BEHAVIOR.md) · [CPU](CPU.md)
- Run `python check_backend.py` for an offline smoke test, or
  `python -m unittest discover` for the suite. Optional HTTP tests require
  `requirements-api.txt`. Raw dataset replay tests skip if the CSVs are absent.
