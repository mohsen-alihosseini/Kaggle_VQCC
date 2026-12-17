"""Fast rounding-bias & bit-width search for `inv-002` (zero-Toffoli Clifford centering).

Compensates the downward truncation bias of `T(.)` by:
1. Folding per-interval Horner rounding offsets directly into `(c0, c1, c2)`.
2. Initializing `square`, `z`, and `p` to exact minimax midpoint offsets `(bias_sq, bias_z, bias_p)`
   via pure Clifford `X` gates (`gf2_iadd`), which add 0 Toffolis and 0 qubits.
3. Also updates `estimate_cost` to account for `free_c3_early`, `lazy_alloc`,
   `pebble_square`, and `pebble_horner` and ranks verified candidates across ALL
   2,350,089 unique normalized `x_norm` values (plus a `bias_p` refinement pass).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import time

import numpy as np

from src.invsqrt.search import (
    InvSqrtConfig,
    fit_chebyshev_cubics,
    max_relative_error_fast,
    normalize_xs,
    _eval_product,
)


def _bit(v: np.ndarray, i: int) -> np.ndarray:
    return (v >> i) & 1


def _fit_biased_table(
    base_table: np.ndarray,
    xn: np.ndarray,
    case_idx: np.ndarray,
    delta: list[tuple[np.ndarray, int]],
    wc: int,
    exact: np.ndarray,
) -> np.ndarray | None:
    """Shift `c2, c1, c0` per interval to cancel truncated Horner bias."""
    table = base_table.copy()
    # Evaluate exact continuous Horner deltas per case
    d_float = np.zeros_like(exact)
    for ctl, weight in delta:
        d_float += ctl.astype(np.float64) * (2.0**weight)

    c3 = table[case_idx, 3]
    p3 = _eval_product(delta, c3, wc, wc, wc)
    if p3 is None:
        return None
    # Exact c3 * d in units of 2^-wc
    err3 = c3.astype(np.float64) * d_float - p3.astype(np.float64)
    for k in range(4):
        m = case_idx == k
        if m.any():
            # r1 = c2 - T(c3*d); T is smaller than exact by err3, so r1 is too large by err3 -> subtract from c2
            table[k, 2] -= round(0.5 * (float(err3[m].min()) + float(err3[m].max())))
    if (table[:, 2] <= 0).any() or (table[:, 2] >= (1 << wc)).any():
        return None

    r1 = table[case_idx, 2] - p3
    if int(r1.min()) <= 0 or int(r1.max()) >= (1 << wc):
        return None

    p2 = _eval_product(delta, r1, wc, wc, wc)
    if p2 is None:
        return None
    err2 = r1.astype(np.float64) * d_float - p2.astype(np.float64)
    for k in range(4):
        m = case_idx == k
        if m.any():
            table[k, 1] -= round(0.5 * (float(err2[m].min()) + float(err2[m].max())))
    if (table[:, 1] <= 0).any() or (table[:, 1] >= (1 << wc)).any():
        return None

    r2 = table[case_idx, 1] - p2
    if int(r2.min()) <= 0 or int(r2.max()) >= (1 << wc):
        return None

    p1 = _eval_product(delta, r2, wc, wc, wc)
    if p1 is None:
        return None
    # Center y0 = c0 - p1 directly against exact 1/sqrt(M) * 2^wc per interval!
    target_y0 = exact * float(1 << wc)
    for k in range(4):
        m = case_idx == k
        if m.any():
            y0_k = table[k, 0] - p1[m]
            diff = y0_k.astype(np.float64) - target_y0[m]
            table[k, 0] -= round(0.5 * (float(diff.min()) + float(diff.max())))
    if (table[:, 0] <= 0).any() or (table[:, 0] >= (1 << wc)).any():
        return None
    return table


def _best_bias_p(p_raw: np.ndarray, exact: np.ndarray, wp: int) -> tuple[int, float]:
    """Find non-negative integer `bias_p` minimizing max relative error of `(p_raw + bias_p) / 2^(wp+1)`."""
    scale = float(1 << (wp + 1))
    # Approximate ideal bias from midpoint of (exact*scale - p_raw)
    diff = exact * scale - p_raw.astype(np.float64)
    b0 = max(0, round(0.5 * (float(diff.min()) + float(diff.max()))))
    best_b, best_err = b0, float("inf")
    limit = 1 << (wp + 1)
    for b in range(max(0, b0 - 3), b0 + 4):
        if int(p_raw.max()) + b >= limit:
            continue
        err = float(np.max(np.abs((p_raw + b).astype(np.float64) / scale - exact) / exact))
        if err < best_err:
            best_err = err
            best_b = b
    return best_b, best_err


def _proxy_pebbled_cost(n_p: int, cfg: InvSqrtConfig, max_rel_err: float) -> float:
    """Estimate `Q * C` with `pebble_square=True, pebble_horner=True, free_c3_early=True, lazy_alloc=True`."""
    tol = 2.0**-24
    if max_rel_err >= tol:
        return float("inf")
    max_x = 3 * (2**n_p - 2) ** 2
    min_abs_margin = (tol - max_rel_err) / math.sqrt(max_x)
    n_rot = cfg.output_bits(n_p) - 3
    eps = math.pi * min_abs_margin / n_rot
    if eps <= 0:
        return float("inf")
    rot_toff = n_rot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

    d, wc, wsq, wz, wp = cfg.delta_bits, cfg.coef_bits, cfg.square_bits, cfg.product_bits, cfg.result_bits
    width = 2 * n_p + 2
    # Approximate per-stage Toffolis (calibrated against inv-000 / inv-001)
    h_step = sum(max(0, wc - m) * 2 for m in range(1, d + 1))
    horner = 3 * h_step
    square = sum(max(0, min(wc, wsq - k + 1) - k) * 2 for k in range(1, wc + 1))
    mul_m = sum(max(0, min(wsq, wz - (wz - wsq + i - width + 2))) * 2 for i in range(width))
    mul_y0 = sum(max(0, wp - k) * 2 for k in range(1, wc + 1))
    denorm = n_p * (wp + 1)
    norm = n_p * (width // 2)
    # With both pebbled: +2*h_step forward +2*h_step back, +square forward +square back
    toff = 2 * (horner + 2 * h_step + 2 * square + mul_m + mul_y0 + denorm + norm) + rot_toff

    # Peak qubits during multiply_y0 (or multiply_m / denormalize): x + flags + sel + y0 + z + p + scratch + carry
    base_q = width + n_p + 3 + wc
    q_mul_m = base_q + wsq + (wz + 2) + (wz + 2) + (wz + 1)
    q_mul_y0 = base_q + (wz + 2) + (wp + 1) + (wp + 1) + wp
    q_horner = base_q + 2 * wc + wc + (wc - 1)
    q = max(q_mul_m, q_mul_y0, q_horner)
    return q * toff


def main() -> None:
    parser = argparse.ArgumentParser(description="Search zero-Toffoli rounding-bias configs for invsqrt.")
    parser.add_argument("--n-p", type=int, default=10)
    parser.add_argument("--sample", type=int, default=4096)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("src/invsqrt/best_inv002.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    width = 2 * args.n_p + 2
    max_x = 3 * (2**args.n_p - 2) ** 2
    _, all_xnorm = normalize_xs(args.n_p, np.arange(1, max_x + 1, dtype=np.int64))
    xnorm_unique = np.unique(all_xnorm)

    step = max(1, len(xnorm_unique) // args.sample)
    xn = xnorm_unique[::step]
    m_val = xn.astype(np.float64) / float(1 << (2 * args.n_p))
    exact = 1.0 / np.sqrt(m_val)

    top, second, third = _bit(xn, width - 1), _bit(xn, width - 2), _bit(xn, width - 3)
    case_idx = np.where(top == 0, third, 2 + second)
    m_rows = [(_bit(xn, i), i - width + 2) for i in range(width)]

    tol = 2.0**-24
    # NR error ~ 1.5 * err_y0^2; keep loose filter so exact check catches edge cases.
    y0_tol = 3.0e-4
    candidates: list[tuple[float, float, InvSqrtConfig]] = []

    for wc in range(12, 18):
        base_tbl = np.array(fit_chebyshev_cubics(wc), dtype=np.int64)
        for d in range(8, min(15, wc)):
            delta = [(top & third, -1)] + [
                (_bit(xn, width - 2 - m), -m) for m in range(2, min(d, width - 2) + 1)
            ]
            tbl = _fit_biased_table(base_tbl, xn, case_idx, delta, wc, exact)
            if tbl is None:
                continue
            mult = tbl[case_idx, 3]
            ok = True
            for j in (2, 1, 0):
                prod = _eval_product(delta, mult, wc, wc, wc)
                if prod is None:
                    ok = False
                    break
                mult = tbl[case_idx, j] - prod
                if int(mult.min()) <= 0 or int(mult.max()) >= (1 << wc):
                    ok = False
                    break
            if not ok:
                continue
            y0 = mult
            y0_f = y0.astype(np.float64) / float(1 << wc)
            y0_err = float(np.max(np.abs(y0_f - exact) / exact))
            if y0_err > y0_tol:
                continue

            y = {k: _bit(y0, wc - k) for k in range(1, wc + 1)}
            y_rows = [(y[k], -k) for k in range(1, wc + 1)]
            y0_sq_exact = y0_f * y0_f
            tbl_tuple = tuple(tuple(int(v) for v in row) for row in tbl.tolist())

            for wsq in range(21, 29):
                sq_raw = np.zeros_like(xn)
                for k in range(1, wc + 1):
                    if 2 * k <= wsq:
                        sq_raw += y[k] << (wsq - 2 * k)
                    for l in range(k + 1, wc + 1):
                        if k + l - 1 <= wsq:
                            sq_raw += (y[k] & y[l]) << (wsq - (k + l - 1))
                diff_sq = y0_sq_exact * float(1 << wsq) - sq_raw.astype(np.float64)
                bias_sq = max(0, round(0.5 * (float(diff_sq.min()) + float(diff_sq.max()))))
                sq = sq_raw + bias_sq
                if int(sq.max()) >= (1 << wsq):
                    continue
                sq_f = sq.astype(np.float64) / float(1 << wsq)

                for wz in range(22, 29):
                    z_raw = _eval_product(m_rows, sq, wz, wsq, wz + 2)
                    if z_raw is None:
                        continue
                    diff_z = (m_val * sq_f) * float(1 << wz) - z_raw.astype(np.float64)
                    bias_z_center = round(0.5 * (float(diff_z.min()) + float(diff_z.max())))
                    # Sweep signed bias_z (folded into `_correct` as `(3<<wz) + 1 - bias_z`)
                    # to cancel the strictly one-sided `-1.5 * err_y0^2` Newton-Raphson bias.
                    for wp in range(23, 30):
                        best_zb = (float("inf"), bias_z_center, 0)
                        for bias_z in range(bias_z_center - 35, bias_z_center + 6, 2):
                            corr = (3 << wz) - z_raw - bias_z
                            if int(corr.min()) < 0 or int(corr.max()) >= (1 << (wz + 2)):
                                continue
                            p_raw = _eval_product(y_rows, corr, wp, wz, wp + 1)
                            if p_raw is None:
                                continue
                            bias_p, err = _best_bias_p(p_raw, exact, wp)
                            if err < best_zb[0]:
                                best_zb = (err, bias_z, bias_p)
                        # Refine +/- 1 around best bias_z
                        for bias_z in (best_zb[1] - 1, best_zb[1] + 1):
                            corr = (3 << wz) - z_raw - bias_z
                            if int(corr.min()) < 0 or int(corr.max()) >= (1 << (wz + 2)):
                                continue
                            p_raw = _eval_product(y_rows, corr, wp, wz, wp + 1)
                            if p_raw is None:
                                continue
                            bias_p, err = _best_bias_p(p_raw, exact, wp)
                            if err < best_zb[0]:
                                best_zb = (err, bias_z, bias_p)
                        err, bias_z, bias_p = best_zb
                        if err >= tol * 0.96:
                            continue
                        cfg = InvSqrtConfig(
                            d, wc, wsq, wz, wp,
                            table=tbl_tuple,
                            free_c3_early=True,
                            lazy_alloc=True,
                            pebble_square=True,
                            pebble_horner=True,
                            bias_sq=bias_sq,
                            bias_z=bias_z,
                            bias_p=bias_p,
                        )
                        candidates.append((_proxy_pebbled_cost(args.n_p, cfg, err), err, cfg))

    candidates.sort(key=lambda t: t[0])
    print(f"Coarse scan done in {time.perf_counter()-t0:.1f}s: {len(candidates)} valid configs.", flush=True)
    # Stage 2: medium filter (100k points) across top 40 candidates
    xn_med = xnorm_unique[:: max(1, len(xnorm_unique) // 100_000)]
    med_ok = []
    for proxy, _, cfg in candidates[:40]:
        err = max_relative_error_fast(args.n_p, cfg, xn_med)
        if err is not None and err < tol * 1.02:
            med_ok.append((proxy, err, cfg))
    print(f"Stage 2 (100k pts): {len(med_ok)} passed. Checking top 12 on ALL {len(xnorm_unique):,} values...", flush=True)

    verified: list[tuple[float, float, InvSqrtConfig]] = []
    for idx, (_, _, cfg) in enumerate(med_ok[:12], 1):
        err = max_relative_error_fast(args.n_p, cfg, xnorm_unique)
        tag = f"2^{math.log2(err):.2f} ({err/tol*100:5.1f}%)" if err is not None else "OVF"
        print(
            f"  [{idx:2d}/{min(12, len(med_ok))}] d={cfg.delta_bits:2d} wc={cfg.coef_bits:2d} "
            f"wsq={cfg.square_bits:2d} wz={cfg.product_bits:2d} wp={cfg.result_bits:2d} "
            f"bias=({cfg.bias_sq:2d},{cfg.bias_z:2d},{cfg.bias_p:2d}) -> {tag}",
            flush=True,
        )
        if err is not None and err < tol * 0.995:
            verified.append((_proxy_pebbled_cost(args.n_p, cfg, err), err, cfg))

    verified.sort(key=lambda t: t[0])
    print(f"\nTop {min(args.top, len(verified))} exact-verified configs (tol = 2^-24 = {tol:.3e}):")
    for rank, (score, err, cfg) in enumerate(verified[: args.top], 1):
        print(
            f"  #{rank:2d} d={cfg.delta_bits:2d} wc={cfg.coef_bits:2d} "
            f"wsq={cfg.square_bits:2d} wz={cfg.product_bits:2d} wp={cfg.result_bits:2d} "
            f"bias=({cfg.bias_sq:2d},{cfg.bias_z:2d},{cfg.bias_p:2d}) | "
            f"max_err=2^{math.log2(err):.2f} ({err/tol*100:5.1f}% tol) | proxy={score:,.0f}"
        )

    if verified:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verified[0][2].to_dict(), indent=2) + "\n")
        print(f"\nSaved best config to {args.out}")


if __name__ == "__main__":
    main()
