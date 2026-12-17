"""Read-only analysis of saved UNSW-NB15 confusion counts. No training or downloads."""
from statistics import mean


def _counts(row):
    return {key: row[key] for key in ("tp", "fn", "fp", "tn", "recall", "false_positive_rate")}


def _family_errors(rows, view, totals):
    prefix = "novel_" if view == "novel" else ""
    result = []
    for name, row in rows.items():
        attacks, caught = row[prefix + "attacks"], row[prefix + "caught"]
        missed = attacks - caught
        if not 0 <= caught <= attacks:
            raise ValueError("Invalid family totals")
        result.append(dict(family=name, attacks=attacks, caught=caught, missed=missed,
                           recall=caught / attacks if attacks else None,
                           share_of_misses=missed / totals["fn"] if totals["fn"] else None))
    if (sum(r["missed"] for r in result) != totals["fn"]
            or sum(r["caught"] for r in result) != totals["tp"]):
        raise ValueError("Family totals disagree with the network benchmark")
    return sorted(result, key=lambda r: (-r["missed"], r["family"]))


def audit(extended, network):
    holdouts = extended["holdouts"]
    known = {}
    for policy, record in network["models"]["Hybrid"].items():
        families = record["changes"]["families"]
        if families.keys() != holdouts.keys():
            raise ValueError("Inconsistent attack families")
        known[policy] = {}
        for view in ("test", "novel"):
            totals = _counts(record[view])
            known[policy][view] = dict(**totals, families=_family_errors(families, view, totals))

    withheld = {}
    for model in ("VQC ring", "Boosting"):
        withheld[model] = {}
        for policy in ("balanced", "conservative"):
            withheld[model][policy] = {}
            for view in ("test", "novel"):
                rows = {name: _counts(run["models"][model][policy][view])
                        for name, run in holdouts.items()}
                # Each attack appears once. The normal subset is reused across runs.
                tp = sum(r["tp"] for r in rows.values())
                fn = sum(r["fn"] for r in rows.values())
                if view == "test" and tp + fn != network["attacks"]:
                    raise ValueError("Attack counts disagree across holdouts")
                withheld[model][policy][view] = dict(
                    families=rows, pooled_recall=tp / (tp + fn),
                    mean_family_recall=mean(r["recall"] for r in rows.values()),
                    mean_fpr=mean(r["false_positive_rate"] for r in rows.values()),
                    lowest_recall_family=min(rows, key=lambda f: rows[f]["recall"]))
    return dict(dataset="UNSW-NB15", seed=network["seed"], known_families=known,
                withheld_families=withheld, hybrid_holdout_available=False,
                note="Novel means an unseen input tuple. Only withheld families were excluded "
                     "from training. Normal test rows recur across holdouts.")
