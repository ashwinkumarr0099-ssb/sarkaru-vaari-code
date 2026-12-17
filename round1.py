"""Offline, read-only QShield walkthrough using saved models and labelled examples."""
import argparse
import csv
from hashlib import sha256
import io
import json
import os

if __name__ == "__main__":
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

import services as api
from prepare_unsw import PARTS

FIELD_NAMES = {
    "dur": "Duration (seconds)", "rate": "Packets per second",
    "spkts": "Source packets", "sbytes": "Source bytes", "sttl": "Source time to live",
    "dpkts": "Destination packets", "dbytes": "Destination bytes", "dttl": "Destination time to live",
    "ct_dst_sport_ltm": "Destination / source port count", "tcprtt": "TCP handshake (seconds)",
    "ct_dst_src_ltm": "Source / destination count", "ct_srv_dst": "Service / destination count",
}


def pick_row(number):
    """Only project twelve numeric fields into the scorer. Never pass IDs or labels."""
    part = PARTS[1]
    if type(number) is not int or not 1 <= number <= part[2]:
        raise ValueError(f"Pick a test row from 1 to {part[2]}.")
    path = api.DATA / "UNSW_NB15_testing-set.csv"
    if not path.is_file():
        for example in api.get_review_benchmark()["examples"].values():
            if example["test_row"] == number:
                return dict(source="Saved UNSW-NB15 example", **example,
                            **api.compare_context(example["record"], explain=True))
        raise ValueError("Full test CSV unavailable. Saved rows are 2, 9, 248, 255 and 399.")
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != part[-1]:
        raise ValueError("Test file checksum mismatch. Use the verified UNSW-NB15 partition.")
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(blob), encoding="utf-8-sig"))
    header = next(reader)
    for i, row in enumerate(reader, 1):
        if i == number:
            if int(row[header.index("id")]) != number:
                raise ValueError("Unexpected test row ID.")
            record = {field: float(row[header.index(field)]) for field in api.CONTEXT_FEATURES}
            result = api.compare_context(record, explain=True)
            return dict(source="Verified UNSW-NB15 test split", test_row=i, record=record,
                        family=row[header.index("attack_cat")], label=int(row[header.index("label")]),
                        **result)
    raise ValueError("Test row missing.")


def render_row(case, pause=False):
    print(f"\nQShield   |   {case['source']}   |   Row {case['test_row']}")
    print("Model              Score      Quiet decision       Strict decision")
    for name, result in case["models"].items():
        line = f"{name:<19}{result['score']:.4f}     "
        for key in ("hybrid_quiet", "hybrid_strict"):
            d = result["decisions"][key]
            line += f"{d['prediction']:6} at {d['threshold']:.4f}   "
        print(line.rstrip())
    circuit = case["circuit"]
    print("\nFour simulated qubits. Two rounds of RY rotations and ring entanglement.")
    for i, angles in enumerate(circuit["ry_radians"], 1):
        print(f"  Round {i} in radians   " + "   ".join(f"{a:+.3f}" for a in angles))
    probs = circuit["basis_probabilities"]
    top = sorted(range(16), key=probs.__getitem__, reverse=True)[:3]
    print("  Largest basis probabilities   " + "   ".join(f"{i:04b} {probs[i]:.3f}" for i in top))
    print("  The hybrid uses all 16 probabilities alongside the 12 measurements.")
    explanation = case["hybrid_explanation"]
    print(f"\nLargest shifts in hybrid score vs {explanation['reference_source']}")
    for feature in explanation["contributions"][:3]:
        print(f"  {FIELD_NAMES[feature['feature']]:<33}{feature['reference']:g} -> {feature['value']:g}    "
              f"{feature['contribution']:+.4f}")
    print("Novelty screen (advisory):", "Unusual" if case["novelty"]["unusual"] else "Within cutoff")
    if pause:
        input("\nPress Enter to reveal the dataset label. ")
    actual = "Attack" if case["label"] else "Normal"
    print(f"Recorded label: {case['family']}" + (" (attack)" if case["label"] else ""))
    for name, result in case["models"].items():
        predicted = result["decisions"]["hybrid_quiet"]["prediction"]
        verdict = "correct" if predicted == actual else "miss" if case["label"] else "false alarm"
        print(f"  {name} at quiet cutoff: {verdict}")


def live():
    print("QShield | Pick an UNSW-NB15 test ID. Scores appear before the label.")
    while True:
        try:
            choice = input("\nRow 1-82332 or Q to quit: ").strip()
            if choice.lower() in ("q", "quit", "exit"):
                return
            if not choice.isdecimal():
                print("Enter a numeric ID.")
                continue
            render_row(pick_row(int(choice)), pause=True)
        except (KeyboardInterrupt, EOFError):
            return
        except ValueError as error:
            print(error)


def linked_example():
    """Demonstrate the same flow alone and with explicitly synthetic linked windows."""
    stamp = "2026-01-01T06:22:00Z"
    record = dict(dur=.25, spkts=10, sbytes=840, rate=76., dpkts=8, dbytes=960,
                  sttl=62, ct_dst_sport_ltm=1, dttl=252, tcprtt=.055643, ct_dst_src_ltm=2, ct_srv_dst=3)
    flow = dict(record=record, user="demo-user", host="demo-host", observed_at=stamp)
    text = api.get_activity_demo()["csv"]
    alone = api.review_incident(flow, network_policy="hybrid_quiet")
    observations = [
        dict(kind="typing", entity=flow["user"], observed_at=stamp,
             values=[.2]*31, reference=[[.1]*31]*200),
        dict(kind="cpu", entity=flow["host"], observed_at=stamp, values=[12.]*170 + [92.]*20),
    ]
    case = api.review_incident(flow, text, observations, network_policy="hybrid_quiet")
    case["source"] = "synthetic"
    batch = api.review_flows([flow, dict(flow, observed_at="2026-01-01T06:23:00Z")],
                             text, network_policy="hybrid_quiet")
    return dict(source="Synthetic user, system, network and timing observations",
                network_only=alone["priority"], linked=json.loads(api.incident_json(case)),
                repeated_flags=batch["flagged_flows"], alerts=batch["grouped_alerts"])


def walkthrough():
    saved = api.get_review_benchmark()
    examples = {}
    for name, example in saved["examples"].items():
        result = api.compare_context(example["record"], explain=(name == "disagreement"))
        examples[name] = dict(**example, **result)
    benchmark = api.get_context_benchmark()
    table = {}
    for model in ("Context hybrid", "Context boosting"):
        table[model] = {p: benchmark["models"][model][p]["test"]
                        for p in ("hybrid_recall", "hybrid_quiet")}
        table[model]["hybrid_strict"] = saved["models"][model]["test"]
    holds = api.get_robustness_benchmark()["withheld_families"]
    return dict(source="UNSW-NB15 selected test examples, recorded test metrics and synthetic incident",
                simulated=True, test_rows=benchmark["test"], test_attacks=benchmark["attacks"],
                examples=examples, incident=linked_example(), metrics=table,
                family_holdouts={k: v["balanced"]["test"] for k, v in holds.items()},
                holdout_scope="Separate eight-field VQC and boosting retraining only.")


def render(data):
    print("QSHIELD    |    WOXHACK 2.2    |    Offline model replay")
    incident = data["incident"]
    case = incident["linked"]
    print("\n1   Why did the case move up the queue?   [synthetic scenario]")
    print(f"    Network alone: {incident['network_only']}    With linked activity: {case['priority']}")
    for row in case["activity"]:
        signal = max(row["signals"], key=lambda s: s["deviation"])
        label = signal["feature"].replace("_", " ").replace(" mb", " MB")
        print(f"    {row['kind'].title():8} {label:<20} {signal['baseline']:g} baseline  ->  {signal['value']:g} observed")
    print(f"    {incident['repeated_flags']} related flags grouped into {incident['alerts']} case. CPU model is advisory.")
    print("\n2   Live scores on selected UNSW-NB15 records   [quiet cutoff]")
    print("    Row     Known label    Hybrid             Boosting")
    for key in ("normal", "confirmed", "disagreement", "false_alarm", "miss"):
        item = data["examples"][key]
        cols = []
        for model in item["models"].values():
            decision = model["decisions"]["hybrid_quiet"]["prediction"]
            cols.append(f"{decision:6}  {model['score']:.4f}")
        print(f"    {item['test_row']:<8}{item['family']:<15}{cols[0]:<19}{cols[1]}")
    diff = data["examples"]["disagreement"]
    top = diff["hybrid_explanation"]["contributions"][0]
    print(f"    Row {diff['test_row']} was unusual against normal traffic: {diff['novelty']['unusual']}.")
    print(f"    Largest score contribution vs reference: {FIELD_NAMES[top['feature']]} {top['contribution']:+.3f}.")
    print("    8 inputs -> 4 simulated qubits -> 16 probabilities + 12 fields -> trees")
    print("\n3   Recorded results on 82,332 test flows   [45,332 attacks, 37,000 normal]")
    print("    Model      Cutoff       Accuracy     Recall   False alarm rate   Missed")
    for name, rows in data["metrics"].items():
        for policy, m in rows.items():
            print(f"    {name.split()[-1]:<11}{policy[7:]:<12}{m['accuracy']:>8.2%}"
                  f"{m['recall']:>11.2%}{m['false_positive_rate']:>16.2%}{m['fn']:>11,}")
    print("\n4   Separate study   |   9 attack families excluded one at a time")
    for name, hold in data["family_holdouts"].items():
        print(f"    {name:<10} pooled recall {hold['pooled_recall']:.2%}   "
              f"mean false alarm rate {hold['mean_fpr']:.2%}   weakest: {hold['lowest_recall_family']}")
    print("    These holdouts tested the standalone models. No zero-day guarantee.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--row", type=int, help="Replay a specific UNSW-NB15 test ID")
    mode.add_argument("--live", action="store_true", help="Prompt for IDs and pause before revealing each label")
    parser.add_argument("--json", action="store_true", help="Include all scores, thresholds and circuit details")
    args = parser.parse_args()
    if args.live:
        if args.json:
            parser.error("--live uses a terminal. Choose --row for JSON output.")
        live()
        raise SystemExit(0)
    try:
        report = walkthrough() if args.row is None else pick_row(args.row)
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.row is not None:
        render_row(report)
    else:
        render(report)
