"""Utilities for deterministic ensemble-weight searches."""

import math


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
