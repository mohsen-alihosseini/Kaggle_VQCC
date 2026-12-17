"""Exact competition cost functions and overall geometric-mean score."""

from __future__ import annotations

import math


def invsqrt_cost(qubits: float, toffolis: float, t_gates: float = 0.0) -> float:
    """Benchmark I (Fusion): Q * (Toffolis + T_gates / 4)."""
    if qubits <= 0 or toffolis < 0 or t_gates < 0:
        raise ValueError("qubits must be > 0 and gate counts must be >= 0")
    return qubits * (toffolis + t_gates / 4.0)


def dqi_repetition_factor(eps_plus: float) -> float:
    """R(eps) = ln(2) / -ln(0.5 + 2 * sqrt(eps)). Valid for 0 <= eps < 1/16."""
    if not (0.0 <= eps_plus < 0.0625):
        raise ValueError("eps_plus must be in [0, 0.0625)")
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps_plus))


def dqi_cost(qubits: float, toffolis: float, eps_plus: float) -> float:
    """Benchmark II (Optimization): R(eps_plus) * Q^2 * T."""
    if qubits <= 0 or toffolis <= 0:
        raise ValueError("qubits and toffolis must be > 0")
    return dqi_repetition_factor(eps_plus) * (qubits**2) * toffolis


def dfthcsos_lambda_eff(e_gap: float, lam: float) -> float:
    """lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap))."""
    if e_gap <= 0 or 2.0 * lam <= e_gap:
        raise ValueError("require e_gap > 0 and 2 * lam > e_gap")
    return math.sqrt(e_gap * (2.0 * lam - e_gap))


def dfthcsos_cost(qubits: float, toffolis: float, lambda_eff: float) -> float:
    """Benchmark III (Chemistry): lambda_eff * T * Q."""
    if qubits <= 0 or toffolis <= 0 or lambda_eff <= 0:
        raise ValueError("qubits, toffolis, and lambda_eff must be > 0")
    return lambda_eff * toffolis * qubits


def overall_score(
    costs: tuple[float, float, float],
    ref_costs: tuple[float, float, float],
) -> float:
    """Geometric mean of ref_cost / cost across the three tasks."""
    if any(c <= 0 for c in costs) or any(r <= 0 for r in ref_costs):
        raise ValueError("all costs and reference costs must be > 0")
    prod = 1.0
    for cost, ref in zip(costs, ref_costs):
        prod *= ref / cost
    return prod ** (1.0 / 3.0)
