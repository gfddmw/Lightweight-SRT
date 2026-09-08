"""Utilities for deterministic checkpoint-soup weight searches."""

import math

import torch


def _step_units(step):
    step = float(step)
    if not math.isfinite(step) or step <= 0 or step > 1:
        raise ValueError("step must be finite and within (0, 1]")
    units = round(1.0 / step)
    if not math.isclose(units * step, 1.0, abs_tol=1e-9):
        raise ValueError("step must divide 1 exactly")
    return units


def generate_simplex_grid(step, dimensions):
    """Generate non-negative weights summing to one on a regular grid."""
    dimensions = int(dimensions)
    if dimensions < 2:
        raise ValueError("dimensions must be at least two")
    units = _step_units(step)
    results = []

    def visit(prefix, remaining, slots):
        if slots == 1:
            results.append(
                tuple(value / units for value in prefix + [remaining])
            )
            return
        for value in range(remaining + 1):
            visit(prefix + [value], remaining - value, slots - 1)

    visit([], units, dimensions)
    return results


def generate_local_simplex_grid(center, step, radius):
    """Generate simplex-grid weights inside an L-infinity radius."""
    center = tuple(float(value) for value in center)
    if len(center) < 2:
        raise ValueError("center must contain at least two weights")
    if any(not math.isfinite(value) or value < 0 for value in center):
        raise ValueError("center weights must be finite and non-negative")
    if not math.isclose(sum(center), 1.0, abs_tol=1e-9):
        raise ValueError("center weights must sum to one")
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative")

    return [
        candidate
        for candidate in generate_simplex_grid(step, len(center))
        if max(
            abs(value - origin)
            for value, origin in zip(candidate, center)
        ) <= radius + 1e-12
    ]


def weighted_average_state_dicts(state_dicts, weights):
    """Average compatible state dictionaries using normalized weights."""
    state_dicts = list(state_dicts)
    weights = [float(value) for value in weights]
    if not state_dicts:
        raise ValueError("at least one state_dict is required")
    if len(state_dicts) != len(weights):
        raise ValueError("one weight is required per state_dict")
    if any(not math.isfinite(value) or value < 0 for value in weights):
        raise ValueError("weights must be finite and non-negative")
    total = sum(weights)
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    normalized = [value / total for value in weights]

    baseline = state_dicts[0]
    baseline_keys = baseline.keys()
    for state_dict in state_dicts[1:]:
        if state_dict.keys() != baseline_keys:
            raise ValueError("checkpoint state_dict keys do not match")

    result = {}
    for key, baseline_value in baseline.items():
        values = [state_dict[key] for state_dict in state_dicts]
        for value in values[1:]:
            if value.shape != baseline_value.shape:
                raise ValueError(
                    f"checkpoint tensor shape mismatch for {key!r}"
                )
            if value.dtype != baseline_value.dtype:
                raise ValueError(
                    f"checkpoint tensor dtype mismatch for {key!r}"
                )

        if baseline_value.is_floating_point() or baseline_value.is_complex():
            averaged = baseline_value.clone().mul_(normalized[0])
            for value, weight in zip(values[1:], normalized[1:]):
                averaged.add_(value, alpha=weight)
            result[key] = averaged
        else:
            differs = any(
                not torch.equal(baseline_value, value)
                for value in values[1:]
            )
            if differs and key.endswith("num_batches_tracked"):
                source_index = max(
                    range(len(normalized)),
                    key=normalized.__getitem__,
                )
                result[key] = values[source_index].clone()
            elif differs:
                raise ValueError(
                    f"non-floating checkpoint buffer differs for {key!r}"
                )
            else:
                result[key] = baseline_value.clone()
    return result


def _weight_key(weights):
    return ",".join(f"{float(value):.12g}" for value in weights)


def search_candidates(
    *,
    state_dicts,
    candidates,
    evaluate_fn,
    previous_results=None,
    on_result=None,
):
    """Evaluate unseen soup candidates and return all results plus the best."""
    results = [dict(record) for record in (previous_results or [])]
    known = {
        _weight_key(record["weights"]): record
        for record in results
    }
    best = min(results, key=lambda record: record["wer"]) if results else None

    for candidate in candidates:
        candidate = tuple(float(value) for value in candidate)
        key = _weight_key(candidate)
        if key in known:
            continue
        state_dict = weighted_average_state_dicts(state_dicts, candidate)
        metrics = dict(evaluate_fn(state_dict, candidate))
        if "wer" not in metrics:
            raise ValueError("evaluate_fn must return a wer metric")
        record = {"weights": list(candidate), **metrics}
        results.append(record)
        known[key] = record
        improved = best is None or record["wer"] < best["wer"]
        if improved:
            best = record
        if on_result is not None:
            on_result(record, results, improved)

    if best is None:
        raise ValueError("candidate search produced no results")
    return results, best
