"""Reproducible Apache-2.0 generator for `inv-003`: QROM Piecewise-Quadratic Horner.

Computes `1 / sqrt(M) ≈ c0(i) - d * (c1(i) - c2(i) * d)` on normalized `M in [1, 4)`
using:
  1. 4-qubit binary barrel shifter normalization (`s in 0..10`).
  2. Uniform intervals of width `h = 2^-frac_bits` on `[1, 4)` (address = top `2 + frac_bits` bits).
  3. Degree-2 Horner evaluation (`r1 = c1(i) - T(c2(i) * d)`, `p = c0(i) - T(d * r1)`),
     freeing `c2(i)` immediately after step 1 via `del_lookup` (only `~d1 + d2` additions
     instead of `O(d2^2)` pair terms, and ONLY 1 barrel shift + ~36 `Z_POW` rotations!).
  4. Per-interval exact minimax centering of `c0(i)` and `c1(i)` (zero-Toffoli Clifford
     bias folded directly into the lookup tables!).
  5. Optional Bennett pebbling of `r1` before extending `p` by `n_p` for the barrel shift.
"""

from __future__ import annotations

import argparse
import dataclasses
from fractions import Fraction
import json
import math
from pathlib import Path

import kickmix as km
import numpy as np

from src.invsqrt.qrom_poly import _barrel_normalize, _barrel_shift_left, _cuccaro_iadd, _cuccaro_isub


def _add_row_compact(
    builder: km.CircuitBuilder,
    inverse: bool,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
    use_cuccaro: bool = False,
) -> None:
    """`target += (-1 if inverse else +1) * control * sum(2^i src)` with minimal scratch."""
    if not terms:
        return
    low = min(i for _, i in terms)
    high_src = max(i for _, i in terms) + 1
    high_tgt = len(target)
    src_w = high_src - low
    tgt_w = high_tgt - low
    if tgt_w == 1:
        builder.ccx(control, terms[0][0], target[low])
        return
    scratch = builder.alloc_qubits(src_w)
    sources = km.array([q for q, _ in terms])
    products = km.array([scratch[i - low] for _, i in terms])
    builder.init_and(control, sources, products)
    if use_cuccaro:
        # Pad scratch logically to tgt_w only if needed; Cuccaro takes equal-length a, b.
        pad_w = tgt_w - src_w
        pad = builder.alloc_qubits(pad_w) if pad_w > 0 else None
        a_list = list(scratch) + (list(pad) if pad is not None else [])
        cin = builder.alloc_qubits(1)[0]
        if inverse:
            _cuccaro_isub(builder, a_list, list(target[low:high_tgt]), cin)
        else:
            _cuccaro_iadd(builder, a_list, list(target[low:high_tgt]), cin)
        builder.free(cin)
        if pad is not None:
            builder.free(pad)
    else:
        if inverse:
            builder.isub(scratch, target=target[low:high_tgt])
        else:
            builder.iadd(scratch, target=target[low:high_tgt])
    builder.del_and(control, sources, products)
    builder.free(scratch)


@dataclasses.dataclass(frozen=True)
class QromHornerConfig:
    frac_bits: int = 6       # Interval width h = 2^-frac_bits on [1, 4) (3 * 2^fb active intervals)
    w0: int = 27             # Fractional bits of c0 and p
    w1: int = 21             # Fractional bits of c1 and r1
    w2: int = 15             # Fractional bits of c2 (0 -> degree-1 linear!)
    d1_bits: int = 14        # Bits of d used in d * r1 (max = 20 - frac_bits)
    d2_bits: int = 12        # Bits of d used in d * c2 (max = 20 - frac_bits)
    pebble_r1: bool = False  # Uncompute r1 before barrel-shifting p (saves w1 qubits)
    use_cuccaro: bool = False
    dyadic: bool = False     # If True, normalize to M in [1, 2) using 5-bit binary e (2 * 2^fb intervals)
    bias_c1: int = 0         # Optional global signed offset on c1 (units of 2^-w1)
    bias_c0: int = 0         # Optional global signed offset on c0 (units of 2^-w0)
    # Deterministic per-interval tables derived from Chebyshev fit + zero-Toffoli truncation centering.


def _safe_init_lookup(builder: km.CircuitBuilder, table: list[int], address: km.array, target: km.array, start_idx: int = 0) -> None:
    """Load `target ^= table[address]` (skips `[0, start_idx)` via `unary_iteration`)."""
    if start_idx == 0:
        builder.init_lookup(table=table, address=address, target=target)
    else:
        with builder.unary_iteration(address, range(start_idx, len(table))) as it:
            for val, mq in it:
                v = table[val]
                if v:
                    builder.gf2_iadd(v, target=target, control=mq)


def _safe_del_lookup(builder: km.CircuitBuilder, table: list[int], address: km.array, target: km.array, start_idx: int = 0) -> None:
    """Uncompute `target ^= table[address]` safely (uses MBUC `del_lookup` when len(address) <= 9)."""
    if len(address) <= 9:
        builder.del_lookup(table=table, address=address, target=target)
    else:
        _safe_init_lookup(builder, table, address, target, start_idx=start_idx)


def _trunc_mul_np(x_norm: np.ndarray, d_width: int, d_bits: int, fb: int, operand: np.ndarray, op_bits: int, out_bits: int) -> np.ndarray:
    """Exact NumPy model of `T(d * operand)` in units of `2^-out_bits`."""
    acc = np.zeros_like(x_norm)
    dm = min(d_bits, d_width)
    for m in range(1, dm + 1):
        ctl = (x_norm >> (d_width - m)) & 1
        e = out_bits - op_bits - fb - m
        if e > -op_bits:
            acc += ctl * (operand << e if e >= 0 else operand >> -e)
    return acc


def fit_horner_tables(n_p: int, cfg: QromHornerConfig) -> tuple[list[int], list[int], list[int]]:
    """Compute Chebyshev quadratic/linear tables with deterministic midpoint truncation centering."""
    fb = cfg.frac_bits
    h = 2.0**-fb
    d_width = 2 * n_p - fb
    n_total = 4 << fb
    n_start = 1 << fb
    deg = 2 if (cfg.w2 > 0 and cfg.d2_bits > 0) else 1

    j = np.arange(deg + 1)
    nodes = 0.5 * h * (1.0 - np.cos((2 * j + 1) * math.pi / (2 * (deg + 1))))

    t0 = [0] * n_total
    t1 = [0] * n_total
    t2 = [0] * n_total

    # Exact average truncation loss of T(d * c) in units of 2^-out_bits:
    # Each truncated row (ctl=1 with prob 1/2, dropped fraction ~1/2) loses ~0.25 LSB on average.
    dm1 = min(cfg.d1_bits, d_width)
    trunc_rows_1 = sum(1 for m in range(1, dm1 + 1) if (cfg.w0 - cfg.w1 - fb - m) < 0)
    # Subtract from c0? Since p = c0 - T(d*r1), T is smaller than exact by ~loss, so p is too big by ~loss -> subtract!
    dm2 = min(cfg.d2_bits, d_width) if deg == 2 else 0
    trunc_rows_2 = sum(1 for m in range(1, dm2 + 1) if (cfg.w1 - cfg.w2 - fb - m) < 0) if deg == 2 else 0

    for addr in range(n_start, n_total):
        m0 = addr * h
        ys = 1.0 / np.sqrt(m0 + nodes)
        coeffs = np.polyfit(nodes, ys, deg)[::-1]
        c0 = float(coeffs[0])
        c1 = -float(coeffs[1])
        c2 = float(coeffs[2]) if deg == 2 else 0.0

        t2[addr] = max(0, round(c2 * (1 << cfg.w2))) if deg == 2 else 0
        t1[addr] = max(1, round(c1 * (1 << cfg.w1) - 0.25 * trunc_rows_2) + cfg.bias_c1)
        t0[addr] = max(1, round(c0 * (1 << cfg.w0) - 0.25 * trunc_rows_1) + cfg.bias_c0)

    return t0, t1, t2


def eval_horner_error(
    n_p: int,
    cfg: QromHornerConfig,
    x_norm: np.ndarray,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> tuple[float, float, float] | None:
    """Exact max relative error (and signed min/max) matching `build_qrom_horner_circuit`."""
    fb = cfg.frac_bits
    d_width = 2 * n_p - fb
    t0, t1, t2 = fit_horner_tables(n_p, cfg) if tables is None else tables
    addr = x_norm >> d_width
    c0 = np.asarray(t0, dtype=np.int64)[addr]
    c1 = np.asarray(t1, dtype=np.int64)[addr]

    if cfg.w2 > 0 and cfg.d2_bits > 0:
        c2 = np.asarray(t2, dtype=np.int64)[addr]
        r1 = c1 - _trunc_mul_np(x_norm, d_width, cfg.d2_bits, fb, c2, cfg.w2, cfg.w1)
        if int(r1.min()) < 0:
            return None
    else:
        r1 = c1

    p = c0 - _trunc_mul_np(x_norm, d_width, cfg.d1_bits, fb, r1, cfg.w1, cfg.w0)
    if int(p.min()) < 0:
        return None

    m_val = x_norm.astype(np.float64) / float(1 << (2 * n_p))
    exact = 1.0 / np.sqrt(m_val)
    approx = p.astype(np.float64) / float(1 << cfg.w0)
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), float(np.min(rel)), float(np.max(rel))


def build_qrom_horner_circuit(
    n_p: int,
    cfg: QromHornerConfig,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> km.Circuit:
    """Build deterministic QROM piecewise-quadratic Horner `invsqrt` circuit."""
    width = 2 * n_p + 2
    fb = cfg.frac_bits
    d_width = 2 * n_p - fb
    t0, t1, t2 = fit_horner_tables(n_p, cfg) if tables is None else tables
    use_deg2 = cfg.w2 > 0 and cfg.d2_bits > 0 and max(t2) > 0

    c0_w = max(v.bit_length() for v in t0)
    c1_w = max(v.bit_length() for v in t1)
    c2_w = max(v.bit_length() for v in t2) if use_deg2 else 0
    dm1 = min(cfg.d1_bits, d_width)
    dm2 = min(cfg.d2_bits, d_width) if use_deg2 else 0

    builder = km.CircuitBuilder()
    x = builder.create_quantum_register(width, name="x")
    s = builder.alloc_qubits(n_p.bit_length())  # 4 for n_p=10
    _barrel_normalize(builder, False, x, s)
    addr = x[d_width:]  # length 2 + fb

    start_idx = 1 << fb

    def _compute_r1() -> km.array:
        r1 = builder.alloc_qubits(c1_w)
        _safe_init_lookup(builder, t1, addr, r1, start_idx=start_idx)
        if use_deg2:
            c2 = builder.alloc_qubits(c2_w)
            _safe_init_lookup(builder, t2, addr, c2, start_idx=start_idx)
            for m in range(1, dm2 + 1):
                e = cfg.w1 - cfg.w2 - fb - m
                terms = [(c2[j], j + e) for j in range(max(0, -e), c2_w) if j + e < c1_w]
                if terms:
                    _add_row_compact(builder, True, x[d_width - m], terms, r1, cfg.use_cuccaro)
            _safe_del_lookup(builder, t2, addr, c2, start_idx=start_idx)
            builder.free(c2)
        return r1

    def _uncompute_r1(r1: km.array) -> None:
        if use_deg2:
            c2 = builder.alloc_qubits(c2_w)
            _safe_init_lookup(builder, t2, addr, c2, start_idx=start_idx)
            for m in range(dm2, 0, -1):
                e = cfg.w1 - cfg.w2 - fb - m
                terms = [(c2[j], j + e) for j in range(max(0, -e), c2_w) if j + e < c1_w]
                if terms:
                    _add_row_compact(builder, False, x[d_width - m], terms, r1, cfg.use_cuccaro)
            _safe_del_lookup(builder, t2, addr, c2, start_idx=start_idx)
            builder.free(c2)
        _safe_del_lookup(builder, t1, addr, r1, start_idx=start_idx)
        builder.free(r1)

    def _apply_d_r1(inv: bool, r1: km.array, p: km.array) -> None:
        rng = range(dm1, 0, -1) if inv else range(1, dm1 + 1)
        for m in rng:
            e = cfg.w0 - cfg.w1 - fb - m
            terms = [(r1[j], j + e) for j in range(max(0, -e), c1_w) if j + e < c0_w]
            if terms:
                _add_row_compact(builder, not inv, x[d_width - m], terms, p, cfg.use_cuccaro)

    r1 = _compute_r1()
    p = builder.alloc_qubits(c0_w)
    _safe_init_lookup(builder, t0, addr, p, start_idx=start_idx)
    _apply_d_r1(False, r1, p)

    if cfg.pebble_r1:
        _uncompute_r1(r1)
        r1 = None  # type: ignore[assignment]

    # Extend p by n_p clean top qubits, barrel-shift left by s, phase ONCE, unshift!
    top = builder.alloc_qubits(n_p)
    y1 = km.array(list(p) + list(top))
    _barrel_shift_left(builder, False, y1, s)
    total_f = cfg.w0 + n_p
    for j in range(len(y1)):
        exp_turns = j - total_f
        if exp_turns >= 0:
            continue
        builder.z_pow(y1[j], Fraction(2) ** (exp_turns + 1))
    _barrel_shift_left(builder, True, y1, s)
    builder.free(top)

    if cfg.pebble_r1:
        r1 = _compute_r1()

    _apply_d_r1(True, r1, p)
    _safe_del_lookup(builder, t0, addr, p, start_idx=start_idx)
    builder.free(p)
    _uncompute_r1(r1)

    _barrel_normalize(builder, True, x, s)
    builder.free(s)
    return builder.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build inv-003 QROM piecewise-quadratic Horner circuit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    args = parser.parse_args()
    cfg = QromHornerConfig(**json.loads(args.config.read_text()))
    c = build_qrom_horner_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(args.out), format="kmb")
    st = c.operation_statistics()
    print(f"Wrote {args.out}: Q={c.num_qubits}, T={st.num_toffoli_like:,}, t_like={st.num_t_like}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}")


if __name__ == "__main__":
    main()
