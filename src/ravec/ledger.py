"""Reconcile per-method arithmetic costs with the decision trace."""

from collections import Counter, defaultdict


def costs(row):
    components = Counter(row["initial_parts"])
    if row["method"] == "single":
        components["features"] = 0.0
    for action in row["trace"]:
        components.update(action["parts"])
    components["controller"] = row["controller_cost"]
    return components


def ledger_report(rows):
    totals = defaultdict(Counter)
    for row in rows:
        key = row["benchmark"], row["method"]
        entries = costs(row)
        group = totals[key]
        group.update(entries)
        group["runs"] += 1
        group["baseline"] += row["c0"]
        group["cost"] += row["cost"]
        group["reopens"] += len(row["trace"])
        group["root"] += sum(a["offset"] == 0 for a in row["trace"])
        group["max_abs_error"] = max(
            group["max_abs_error"], abs(sum(entries.values()) - row["cost"])
        )
    return [
        {
            "benchmark": bench,
            "method": method,
            "runs": t["runs"],
            "mean_reopens": t["reopens"] / t["runs"],
            "root_fraction": t["root"] / t["reopens"] if t["reopens"] else None,
            "mean_cost_c0": t["cost"] / t["baseline"],
            "components_c0": {
                part: t[part] / t["baseline"]
                for part in ("generation_and_replay", "selector", "features", "controller")
            },
            "maximum_accounting_error": t["max_abs_error"],
        }
        for (bench, method), t in sorted(totals.items())
    ]
