"""Classical fixed-point precision and polynomial search for Benchmark I (`invsqrt`).

This script is part of our reproducible Apache-2.0 workflow (Discussion #768065):
it searches exact bit widths `(delta_bits, coef_bits, square_bits, product_bits, result_bits)`
and optional 4-interval cubic minimax (Chebyshev-initialized) polynomial coefficients
for `1 / sqrt(x)` over `x in [1, 3 * (2^n_p - 2)^2]`, evaluating worst-case relative
error and estimated `Q * C` cost including `Z_POW` rotation synthesis overhead.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np


POLY_A_REF = (
    0.99994132489119882162,
    0.49609891915903542303,
    0.33261112772430493331,
    0.14876762006038398086,
)
POLY_B_REF = (
    0.81648515205385221995,
    0.27136515484240234115,
    0.12756148214815175348,
    0.044753028579153842218,
)


@dataclasses.dataclass(frozen=True)
class InvSqrtConfig:
    delta_bits: int = 14
    coef_bits: int = 17
    square_bits: int = 28
    product_bits: int = 28
    result_bits: int = 29
    # Optional explicit 4x4 positive coefficient magnitudes for
    # [1, 1.5), [1.5, 2), [2, 3), [3, 4) with alternating signs c0 - c1*d + c2*d^2 - c3*d^3.
    # If None, uses scaled POLY_A_REF / POLY_B_REF matching nr_reference_circuit.py.
    table: tuple[tuple[int, int, int, int], ...] | None = None
    free_c3_early: bool = False
    lazy_alloc: bool = False
    pebble_square: bool = False
    pebble_horner: bool = False
    # Zero-Toffoli Clifford rounding-bias constants added to clean registers before accumulation.
    bias_sq: int = 0
    bias_z: int = 0
    bias_p: int = 0

    def coefficient_table(self) -> list[list[int]]:
        if self.table is not None:
            return [list(row) for row in self.table]
        cases = [
            POLY_A_REF,
            POLY_B_REF,
            [a / (2**j * math.sqrt(2)) for j, a in enumerate(POLY_A_REF)],
            [b / (2**j * math.sqrt(2)) for j, b in enumerate(POLY_B_REF)],
        ]
        return [[round(c * (1 << self.coef_bits)) for c in case] for case in cases]

    def output_bits(self, n_p: int) -> int:
        return self.result_bits + n_p + 1

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if d["table"] is not None:
            d["table"] = [list(r) for r in d["table"]]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> InvSqrtConfig:
        d = dict(d)
        if d.get("table") is not None:
            d["table"] = tuple(tuple(int(v) for v in r) for r in d["table"])
        return cls(**d)


def fit_chebyshev_cubics(coef_bits: int, n_nodes: int = 4) -> tuple[tuple[int, int, int, int], ...]:
    """Fit independent Chebyshev-node cubics on each of the 4 normalized intervals.

    Interval `M` in `[1, 1.5), [1.5, 2), [2, 3), [3, 4)` uses `delta = M - origin`
    with origins `1.0, 1.5, 2.0, 3.0` and widths `0.5, 0.5, 1.0, 1.0`.
    Returns positive integer magnitudes `round(|c_j| * 2^coef_bits)`.
    """
    intervals = [(1.0, 0.5), (1.5, 0.5), (2.0, 1.0), (3.0, 1.0)]
    rows = []
    # Chebyshev nodes of the first kind on [0, 1]
    k = np.arange(n_nodes)
    u = 0.5 * (1.0 - np.cos((2 * k + 1) * math.pi / (2 * n_nodes)))
    for origin, span in intervals:
        ds = u * span
        ys = 1.0 / np.sqrt(origin + ds)
        # Fit y = c0 + c1*d + c2*d^2 + c3*d^3
        coeffs = np.polyfit(ds, ys, deg=3)[::-1]  # ascending powers
        mags = [round(abs(float(c)) * (1 << coef_bits)) for c in coeffs]
        rows.append(tuple(mags))
    return tuple(rows)


def normalize_xs(n_p: int, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(s, x_norm)` so repeated model checks skip `log2`."""
    width = 2 * n_p + 2
    xs = np.asarray(xs, dtype=np.int64)
    s = (width - (np.floor(np.log2(xs)).astype(np.int64) + 1)) // 2
    x_norm = xs << (2 * s)
    return s, x_norm


def max_relative_error_fast(
    n_p: int,
    cfg: InvSqrtConfig,
    x_norm_unique: np.ndarray,
) -> float | None:
    """Exact max relative error over unique normalized `x_norm` values (scale-invariant!).

    Since `1 / sqrt(x) = 2^(s - n_p) / sqrt(M)` and `y1 = p << s`, the relative error
    depends ONLY on `M = x_norm / 2^(2 n_p)` (not on `s`). Checking unique `x_norm`
    is identical to checking all `x` and avoids redundant work.
    Returns `None` on intermediate overflow.
    """
    width = 2 * n_p + 2
    d, wc, wsq, wz, wp = (
        cfg.delta_bits,
        cfg.coef_bits,
        cfg.square_bits,
        cfg.product_bits,
        cfg.result_bits,
    )

    def bit(v: np.ndarray, i: int) -> np.ndarray:
        return (v >> i) & 1

    def product(rows, operand, out_bits, operand_bits, limit):
        acc = np.zeros_like(x_norm_unique)
        for ctl, weight in rows:
            e = out_bits - operand_bits + weight
            acc += ctl * (operand << e if e >= 0 else operand >> -e)
        if int(acc.max()) >= (1 << limit):
            return None
        return acc

    top = bit(x_norm_unique, width - 1)
    second = bit(x_norm_unique, width - 2)
    third = bit(x_norm_unique, width - 3)

    table = np.array(cfg.coefficient_table(), dtype=np.int64)
    case_idx = np.where(top == 0, third, 2 + second)
    c0, c1, c2, c3 = (table[case_idx, j] for j in range(4))
    delta = [(top & third, -1)] + [
        (bit(x_norm_unique, width - 2 - m), -m)
        for m in range(2, min(d, width - 2) + 1)
    ]

    mult = c3
    for acc in (c2, c1, c0):
        prod = product(delta, mult, wc, wc, wc)
        if prod is None:
            return None
        mult = acc - prod
        if int(mult.min()) <= 0 or int(mult.max()) >= (1 << wc):
            return None
    y0 = mult

    y = {k: bit(y0, wc - k) for k in range(1, wc + 1)}
    square = np.full_like(x_norm_unique, cfg.bias_sq)
    for k in range(1, wc + 1):
        if 2 * k <= wsq:
            square += y[k] << (wsq - 2 * k)
        for l in range(k + 1, wc + 1):
            if k + l - 1 <= wsq:
                square += (y[k] & y[l]) << (wsq - (k + l - 1))
    if int(square.max()) >= (1 << wsq):
        return None

    m_rows = [(bit(x_norm_unique, i), i - width + 2) for i in range(width)]
    z = product(m_rows, square, wz, wsq, wz + 2)
    if z is None:
        return None
    correction = (3 << wz) - z - cfg.bias_z
    if int(correction.min()) < 0 or int(correction.max()) >= (1 << (wz + 2)):
        return None
    p = product([(y[k], -k) for k in range(1, wc + 1)], correction, wp, wz, wp + 1)
    if p is None:
        return None
    p = p + cfg.bias_p
    if int(p.max()) >= (1 << (wp + 1)):
        return None

    # Compare p / 2^(wp + 1) against 1 / sqrt(M)
    m_val = x_norm_unique.astype(np.float64) / float(1 << (2 * n_p))
    exact = 1.0 / np.sqrt(m_val)
    approx = p.astype(np.float64) / float(1 << (wp + 1))
    return float(np.max(np.abs(approx - exact) / exact))


def estimate_cost(n_p: int, cfg: InvSqrtConfig, max_rel_err: float) -> float:
    """Fast proxy for `Q * C` (for ranking candidates before building kickmix circuits)."""
    tol = 2.0**-24
    if max_rel_err >= tol:
        return float("inf")
    # Worst-case absolute phase margin occurs at x = max_x (~2^21.58, 1/sqrt(x) ~ 2^-10.79).
    max_x = 3 * (2**n_p - 2) ** 2
    min_abs_margin = (tol - max_rel_err) / math.sqrt(max_x)
    n_rot = cfg.output_bits(n_p) - 3
    eps = math.pi * min_abs_margin / n_rot
    if eps <= 0:
        return float("inf")
    rot_toff = n_rot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

    # Proxy Toffolis (2 * forward): roughly proportional to partial-product additions
    d, wc, wsq, wz, wp = (
        cfg.delta_bits,
        cfg.coef_bits,
        cfg.square_bits,
        cfg.product_bits,
        cfg.result_bits,
    )
    width = 2 * n_p + 2
    horner = 3 * sum(max(0, wc - m) * 2 for m in range(1, d + 1))
    square = sum(max(0, min(wc, wsq - k + 1) - k) * 2 for k in range(1, wc + 1))
    mul_m = sum(max(0, min(wsq, wz - (wz - wsq + i - width + 2))) * 2 for i in range(width))
    mul_y0 = sum(max(0, wp - k) * 2 for k in range(1, wc + 1))
    denorm = n_p * (wp + 1)
    norm = n_p * (width // 2)
    toff = 2 * (horner + square + mul_m + mul_y0 + denorm + norm) + rot_toff

    # Proxy qubits (matching baseline 260)
    q_scratch = max(wsq, wz + 2, wp + 1)
    q_y1 = wp + 1 + n_p
    q_coefs = (3 if cfg.free_c3_early else 4) * wc
    q = width + n_p + 3 + q_coefs + wsq + (wz + 2) + q_y1 + q_scratch + (q_scratch - 1)
    return q * toff


def _eval_product(rows, operand: np.ndarray, out_bits: int, operand_bits: int, limit: int) -> np.ndarray | None:
    acc = np.zeros_like(operand)
    for ctl, weight in rows:
        e = out_bits - operand_bits + weight
        acc += ctl * (operand << e if e >= 0 else operand >> -e)
    if int(acc.max()) >= (1 << limit):
        return None
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Search tight fixed-point configs for invsqrt.")
    parser.add_argument("--n-p", type=int, default=10)
    parser.add_argument("--sample", type=int, default=4096, help="Subsample size for coarse grid")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None, help="Save best config JSON")
    args = parser.parse_args()

    width = 2 * args.n_p + 2
    max_x = 3 * (2**args.n_p - 2) ** 2
    all_xs = np.arange(1, max_x + 1, dtype=np.int64)
    _, all_xnorm = normalize_xs(args.n_p, all_xs)
    xnorm_unique = np.unique(all_xnorm)
    print(f"Domain: {max_x:,} x values -> {len(xnorm_unique):,} unique normalized x_norm values")

    step = max(1, len(xnorm_unique) // args.sample)
    xn = xnorm_unique[::step]
    m_val = xn.astype(np.float64) / float(1 << (2 * args.n_p))
    exact = 1.0 / np.sqrt(m_val)

    def bit(v: np.ndarray, i: int) -> np.ndarray:
        return (v >> i) & 1

    top = bit(xn, width - 1)
    second = bit(xn, width - 2)
    third = bit(xn, width - 3)
    case_idx = np.where(top == 0, third, 2 + second)
    m_rows = [(bit(xn, i), i - width + 2) for i in range(width)]

    tol = 2.0**-24
    # NR doubles precision: err_NR ~ 1.5 * err_y0^2, so err_y0 must be < sqrt(tol / 1.5) ~ 2e-4.
    y0_tol = 4.0e-4
    candidates: list[tuple[float, float, InvSqrtConfig, str]] = []

    for use_cheb in (False, True):
        label = "cheb" if use_cheb else "refpoly"
        for wc in range(13, 18):
            table_tuple = fit_chebyshev_cubics(wc) if use_cheb else None
            table = np.array(InvSqrtConfig(coef_bits=wc, table=table_tuple).coefficient_table(), dtype=np.int64)
            c0, c1, c2, c3 = (table[case_idx, j] for j in range(4))
            for d in range(10, 15):
                delta = [(top & third, -1)] + [
                    (bit(xn, width - 2 - m), -m) for m in range(2, min(d, width - 2) + 1)
                ]
                mult = c3
                ok = True
                for acc in (c2, c1, c0):
                    prod = _eval_product(delta, mult, wc, wc, wc)
                    if prod is None:
                        ok = False
                        break
                    mult = acc - prod
                    if int(mult.min()) <= 0 or int(mult.max()) >= (1 << wc):
                        ok = False
                        break
                if not ok:
                    continue
                y0 = mult
                y0_err = float(np.max(np.abs(y0.astype(np.float64) / (1 << wc) - exact) / exact))
                if y0_err > y0_tol:
                    continue
                y = {k: bit(y0, wc - k) for k in range(1, wc + 1)}
                y_rows = [(y[k], -k) for k in range(1, wc + 1)]

                for wsq in range(23, 29):
                    square = np.zeros_like(xn)
                    for k in range(1, wc + 1):
                        if 2 * k <= wsq:
                            square += y[k] << (wsq - 2 * k)
                        for l in range(k + 1, wc + 1):
                            if k + l - 1 <= wsq:
                                square += (y[k] & y[l]) << (wsq - (k + l - 1))
                    for wz in range(23, 29):
                        z = _eval_product(m_rows, square, wz, wsq, wz + 2)
                        if z is None:
                            continue
                        correction = (3 << wz) - z
                        if int(correction.min()) < 0:
                            continue
                        for wp in range(25, 30):
                            p = _eval_product(y_rows, correction, wp, wz, wp + 1)
                            if p is None:
                                continue
                            err = float(np.max(np.abs(p.astype(np.float64) / (1 << (wp + 1)) - exact) / exact))
                            if err >= tol * 0.98:
                                continue
                            cfg = InvSqrtConfig(
                                d, wc, wsq, wz, wp,
                                table=table_tuple,
                                free_c3_early=True,
                                lazy_alloc=True,
                                pebble_square=True,
                                pebble_horner=True,
                            )
                            score = estimate_cost(args.n_p, cfg, err)
                            candidates.append((score, err, cfg, label))

    candidates.sort(key=lambda t: t[0])
    print(f"Found {len(candidates)} coarse-valid configs. Checking top 25 on ALL {len(xnorm_unique):,} values...")

    verified: list[tuple[float, float, InvSqrtConfig, str]] = []
    for _, _, cfg, label in candidates[:25]:
        err = max_relative_error_fast(args.n_p, cfg, xnorm_unique)
        if err is None or err >= tol * 0.99:
            continue
        score = estimate_cost(args.n_p, cfg, err)
        verified.append((score, err, cfg, label))

    verified.sort(key=lambda t: t[0])
    print(f"\nTop {min(args.top, len(verified))} exact-verified configs (tol = 2^-24 = {tol:.3e}):")
    for rank, (score, err, cfg, label) in enumerate(verified[: args.top], 1):
        print(
            f"  #{rank:2d} [{label:7s}] d={cfg.delta_bits} wc={cfg.coef_bits} "
            f"wsq={cfg.square_bits} wz={cfg.product_bits} wp={cfg.result_bits} | "
            f"max_err=2^{math.log2(err):.2f} ({err/tol*100:5.1f}% tol) | proxy={score:,.0f}"
        )

    if args.out and verified:
        best_cfg = verified[0][2]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(best_cfg.to_dict(), indent=2) + "\n")
        print(f"\nSaved best config to {args.out}")


if __name__ == "__main__":
    main()
