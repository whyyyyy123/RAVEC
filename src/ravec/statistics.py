"""Question-cluster statistics for newly measured evaluation records."""

import numpy as np


def paired_arrays(rows, methods, fits):
    """Replicates -> question; never treat decoding repeats as new questions."""
    cells = {}
    for row in rows:
        key = (row["benchmark"], row["question_id"], row["method"], row["fit"])
        cell = cells.setdefault(key, {})
        value = float(row["correct"])
        if row["replicate"] in cell and cell[row["replicate"]] != value:
            raise ValueError("Conflicting outcomes for the same evaluation cell")
        cell[row["replicate"]] = value
    tasks = sorted({key[0] for key in cells})
    arrays = {}
    for task in tasks:
        questions = sorted({key[1] for key in cells if key[0] == task})
        array = np.empty((len(fits), len(questions), len(methods)))
        for f, fit in enumerate(fits):
            for q, question in enumerate(questions):
                replicate_sets = []
                for m, method in enumerate(methods):
                    # fit=-1 is the single bank of an unfitted method.
                    key = (task, question, method, -1)
                    if key not in cells:
                        key = (task, question, method, fit)
                    if key not in cells:
                        raise ValueError(f"Missing paired cell {key}")
                    cell = cells[key]
                    replicate_sets.append(set(cell))
                    array[f, q, m] = np.mean(list(cell.values()))
                if any(r != replicate_sets[0] for r in replicate_sets[1:]):
                    raise ValueError("Paired methods must contain identical replicate indices")
        arrays[task] = array
    return arrays


def bootstrap_gain(arrays, draws=10000, seed=0, nested=False):
    """Methods are ordered [comparator, RAVEC]; task macro has equal weights."""
    rng = np.random.default_rng(seed)
    tasks = list(arrays.values())
    nfits = tasks[0].shape[0]

    def delta(a):
        return a[..., 1] - a[..., 0]

    point = 100 * np.mean([delta(a).mean() for a in tasks])
    samples = np.empty(draws)
    for b in range(draws):
        fits = rng.integers(nfits, size=nfits) if nested else np.arange(nfits)
        samples[b] = 100 * np.mean(
            [delta(a[fits][:, rng.integers(a.shape[1], size=a.shape[1])]).mean() for a in tasks]
        )
    return {
        "gain_pp": point,
        "ci95_pp": np.quantile(samples, [0.025, 0.975]).tolist(),
        "draws": draws,
        "unit": "question",
        "nested_fits": nested,
    }


def frontier_cost(costs, accuracy, target):
    """Increasing nondominated frontier; no extrapolation at unattained targets."""
    frontier = []
    for cost, score in sorted(zip(costs, accuracy), key=lambda x: (x[0], -x[1])):
        if frontier and cost == frontier[-1][0]:
            continue
        if not frontier or score > frontier[-1][1]:
            frontier.append((cost, score))
    if not frontier or target > frontier[-1][1]:
        return None
    if target <= frontier[0][1]:
        return float(frontier[0][0])
    return float(np.interp(target, [p[1] for p in frontier], [p[0] for p in frontier]))


def matched_savings(costs_a, scores_a, costs_b, scores_b, target):
    """Input arrays [question, operating point]; paired whole-question draws."""
    rng = np.random.default_rng(0)
    savings, missing = [], 0
    for _ in range(10000):
        q = rng.integers(len(scores_a), size=len(scores_a))
        a = frontier_cost(costs_a[q].mean(0), scores_a[q].mean(0), target)
        b = frontier_cost(costs_b[q].mean(0), scores_b[q].mean(0), target)
        if a is None or b is None:
            missing += 1
        else:
            savings.append(100 * (1 - b / a))
    return {
        "unattained_fraction": missing / 10000,
        "conditional_ci95_pct": np.quantile(savings, [0.025, 0.975]).tolist() if savings else None,
    }
