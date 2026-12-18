"""Reproducible Apache-2.0 generator for `inv-003`: QROM Piecewise-Quadratic Direct Phasing.

Architecture (built from scratch, 100% Apache-2.0):
1. Normalize `x` (22 qubits) in place by leading zero pairs `s` in `0..10` using a
   4-qubit binary barrel shifter (4 qubits instead of 10 unary flags), yielding
   `x_norm = x * 2^(2s)` so `M = x_norm / 2^(2 n_p) in [1, 4)` and
   `1 / sqrt(x) = 2^(s - n_p) / sqrt(M)`.
2. Partition `M in [1, 4)` into uniform sub-intervals of width `h = 2^-frac_bits`
   (indexed by the top `2 + frac_bits` bits of `x_norm`, with offset `d in [0, h)`).
   On each interval `i`, approximate:
       1 / sqrt(M)  ≈  c0(i) - c1(i) * d + c2(i) * d^2
   via Chebyshev-node quadratic interpolation (plus optional degree-1 linear mode when
   `w2 == 0`).
3. Apply the three additive phase terms sequentially (separate-term phasing) so no
   two polynomial coefficients or accumulators are live at the same time:
     - Term 0: `p0 = c0(i)` (loaded via `init_lookup`, barrel-shifted by `s`, phased, uncomputed).
     - Term 1: `p1 = c1(i) * d` (negated phase `Z_POW`, uncomputed).
     - Term 2: `p2 = c2(i) * d^2` (positive phase `Z_POW`, uncomputed).
   Uses an optional in-place Cuccaro ripple-carry controlled adder (only 1 ancilla instead
   of `2*w` for `scratch + Gidney carries`) to minimize `Q * C`.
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


@dataclasses.dataclass(frozen=True)
class QromPolyConfig:
    frac_bits: int = 7          # Interval width h = 2^-frac_bits on [1, 4)
    w0: int = 27                # Fractional bits of c0
    w1: int = 21                # Fractional bits of c1 * d (effective c1 width = w1 - frac_bits? No: p1 precision = 2^-w1)
    w2: int = 15                # Fractional bits of c2 * d^2 (0 disables quadratic term)
    c1_bits: int = 19           # Bit width of stored |c1(i)| (units of 2^-c1_bits, since |c1| <= 0.5)
    c2_bits: int = 13           # Bit width of stored |c2(i)| (units of 2^-c2_bits, since |c2| <= 0.375)
    d1_bits: int = 14           # Number of low bits of d used in c1 * d
    d2_bits: int = 7            # Number of low bits of d used in c2 * d^2
    bias_p0: int = 0            # Signed Clifford offset folded into c0 table (units of 2^-w0)
    use_cuccaro: bool = True    # Use low-ancilla in-place controlled adder for c1*d and c2*d^2
    # Note: c0, c1, c2 tables are derived deterministically from fit_tables(cfg).


def fit_tables(cfg: QromPolyConfig) -> tuple[list[int], list[int], list[int]]:
    """Compute Chebyshev-node quadratic (or linear) integer tables for `M in [1, 4)`.

    Address `addr = floor(M * 2^frac_bits)` ranges over `0 .. 4 * 2^frac_bits - 1`.
    Valid normalized addresses are `addr >= 2^frac_bits` (`M in [1, 4)`).
    Entries for `addr < 2^frac_bits` are 0 (unreachable for valid `x >= 1`).
    """
    fb = cfg.frac_bits
    h = 2.0**-fb
    n_total = 4 << fb
    n_start = 1 << fb
    deg = 2 if (cfg.w2 > 0 and cfg.c2_bits > 0 and cfg.d2_bits > 0) else 1
    j = np.arange(deg + 1)
    nodes = 0.5 * h * (1.0 - np.cos((2 * j + 1) * math.pi / (2 * (deg + 1))))

    t0 = [0] * n_total
    t1 = [0] * n_total
    t2 = [0] * n_total
    for addr in range(n_start, n_total):
        m0 = addr * h
        ys = 1.0 / np.sqrt(m0 + nodes)
        # polyfit returns descending powers: [c2, c1, c0] or [c1, c0]
        coeffs = np.polyfit(nodes, ys, deg)[::-1]
        c0 = float(coeffs[0])
        c1 = -float(coeffs[1])  # positive magnitude since d/dM (M^-1/2) < 0
        c2 = float(coeffs[2]) if deg == 2 else 0.0
        # For M=1, c0 can be slightly above 1.0 (e.g. 1.0000001); clamp to < 2^w0 (no integer bit needed if clamped,
        # or give p0 w0+1 bits; we give p0 w0+1 bits so c0 in [0, 2) never overflows).
        t0[addr] = max(0, round(c0 * (1 << cfg.w0)) + cfg.bias_p0)
        t1[addr] = max(0, round(c1 * (1 << cfg.c1_bits)))
        t2[addr] = max(0, round(c2 * (1 << cfg.c2_bits)))
    return t0, t1, t2


def eval_qrom_poly_error(n_p: int, cfg: QromPolyConfig, x_norm: np.ndarray) -> tuple[float, float, float]:
    """Exact max relative error (and signed min/max relative error) matching the circuit."""
    width = 2 * n_p + 2
    fb = cfg.frac_bits
    d_width = 2 * n_p - fb  # bits below address
    t0, t1, t2 = fit_tables(cfg)
    t0a = np.array(t0, dtype=np.int64)
    t1a = np.array(t1, dtype=np.int64)
    t2a = np.array(t2, dtype=np.int64)

    addr = x_norm >> d_width
    p0 = t0a[addr]  # units of 2^-w0

    # Term 1: p1 = T(c1 * d) in units of 2^-w1
    # d has bits m = 1..min(d1_bits, d_width) representing weight 2^-(fb + m)
    c1 = t1a[addr]
    p1 = np.zeros_like(x_norm)
    for m in range(1, min(cfg.d1_bits, d_width) + 1):
        bit_pos = d_width - m
        ctl = (x_norm >> bit_pos) & 1
        e = cfg.w1 - cfg.c1_bits - fb - m
        p1 += ctl * (c1 << e if e >= 0 else c1 >> -e)

    # Term 2: p2 = T(c2 * d^2) in units of 2^-w2
    p2 = np.zeros_like(x_norm)
    if cfg.w2 > 0 and cfg.c2_bits > 0 and cfg.d2_bits > 0:
        c2 = t2a[addr]
        # d_trunc = sum_{m=1..dm} d_m * 2^-(fb + m)
        dm = min(cfg.d2_bits, d_width)
        d_bits = [(x_norm >> (d_width - m)) & 1 for m in range(1, dm + 1)]
        # Accumulate diagonal (m=l, weight -2*fb - 2*m) and off-diagonal (m<l, weight -2*fb - m - l + 1)
        for m in range(1, dm + 1):
            e_diag = cfg.w2 - cfg.c2_bits - 2 * fb - 2 * m
            if e_diag > -cfg.c2_bits:
                p2 += d_bits[m - 1] * (c2 << e_diag if e_diag >= 0 else c2 >> -e_diag)
            for l in range(m + 1, dm + 1):
                e_off = cfg.w2 - cfg.c2_bits - 2 * fb - m - l + 1
                if e_off > -cfg.c2_bits:
                    p2 += (d_bits[m - 1] & d_bits[l - 1]) * (c2 << e_off if e_off >= 0 else c2 >> -e_off)

    m_val = x_norm.astype(np.float64) / float(1 << (2 * n_p))
    exact = 1.0 / np.sqrt(m_val)
    approx = p0.astype(np.float64) / float(1 << cfg.w0) - p1.astype(np.float64) / float(1 << cfg.w1)
    if cfg.w2 > 0:
        approx = approx + p2.astype(np.float64) / float(1 << cfg.w2)
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), float(np.min(rel)), float(np.max(rel))


# --- Low-level circuit primitives ---

def _barrel_normalize(builder: km.CircuitBuilder, inverse: bool, x: km.array, s: km.array) -> None:
    """In-place normalize `x` (width=22) left by `2*s` pairs using 4-bit binary `s` (`0..10`).

    Each stage `b` in `(3, 2, 1, 0)` checks whether the top `2 * 2^b` bits of `x` are all 0.
    If so, sets `s[b]` and rotates `x` left by `2 * 2^b` (shifting zeros from top to bottom).
    """
    n = len(x)
    stages = list(range(len(s) - 1, -1, -1))
    if inverse:
        stages = list(reversed(stages))
    for b in stages:
        shift = 2 << b  # 16, 8, 4, 2
        if shift >= n:
            continue
        top = x[n - shift :]
        if not inverse:
            builder.x(top)
            builder.multi_controlled_x(top, s[b])
            builder.x(top)
            builder.left_rotate(x, shift, control=s[b])
        else:
            builder.right_rotate(x, shift, control=s[b])
            builder.x(top)
            builder.multi_controlled_x(top, s[b])
            builder.x(top)


def _barrel_shift_left(builder: km.CircuitBuilder, inverse: bool, reg: km.array, s: km.array) -> None:
    """Shift `reg` left by `s` bits (where top `max_s` bits of `reg` start at |0>)."""
    stages = list(range(len(s) - 1, -1, -1))
    if inverse:
        stages = list(reversed(stages))
    for b in stages:
        shift = 1 << b
        if not inverse:
            builder.left_rotate(reg, shift, control=s[b])
        else:
            builder.right_rotate(reg, shift, control=s[b])


def _cuccaro_iadd(builder: km.CircuitBuilder, a: list[km.q], b: list[km.q], cin: km.q) -> None:
    """In-place `b += a (mod 2^n)` using Cuccaro's ripple-carry adder (1 ancilla `cin`)."""
    n = len(b)
    assert len(a) == n
    if n == 0:
        return
    if n == 1:
        builder.cx(a[0], b[0])
        return

    def maj(x: km.q, y: km.q, z: km.q) -> None:
        builder.cx(z, y)
        builder.cx(z, x)
        builder.ccx(x, y, z)

    def uma(x: km.q, y: km.q, z: km.q) -> None:
        builder.ccx(x, y, z)
        builder.cx(z, x)
        builder.cx(x, y)

    maj(cin, b[0], a[0])
    for i in range(1, n - 1):
        maj(a[i - 1], b[i], a[i])
    builder.cx(a[n - 2], b[n - 1])
    builder.cx(a[n - 1], b[n - 1])
    for i in range(n - 2, 0, -1):
        uma(a[i - 1], b[i], a[i])
    uma(cin, b[0], a[0])


def _cuccaro_isub(builder: km.CircuitBuilder, a: list[km.q], b: list[km.q], cin: km.q) -> None:
    """In-place `b -= a (mod 2^n)` via two's complement `~((~b) + a)`."""
    if not b:
        return
    builder.x(km.array(b))
    _cuccaro_iadd(builder, a, b, cin)
    builder.x(km.array(b))


def _add_row_gidney(
    builder: km.CircuitBuilder,
    inverse: bool,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
) -> None:
    if not terms:
        return
    low = min(i for _, i in terms)
    high = len(target)
    width = high - low
    scratch = builder.alloc_qubits(width)
    sources = km.array([q for q, _ in terms])
    products = km.array([scratch[i - low] for _, i in terms])
    builder.init_and(control, sources, products)
    if inverse:
        builder.isub(scratch, target=target[low:high])
    else:
        builder.iadd(scratch, target=target[low:high])
    builder.del_and(control, sources, products)
    builder.free(scratch)


def _add_row_cuccaro(
    builder: km.CircuitBuilder,
    inverse: bool,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
) -> None:
    """Low-ancilla `target += control * sum(2^i src)` using Cuccaro adder (1 carry ancilla)."""
    if not terms:
        return
    low = min(i for _, i in terms)
    high = len(target)
    width = high - low
    if width == 1:
        # Single-bit addition mod 2 is just CCX!
        q0, _ = terms[0]
        builder.ccx(control, q0, target[low])
        return
    scratch = builder.alloc_qubits(width)
    cin = builder.alloc_qubits(1)[0]
    sources = km.array([q for q, _ in terms])
    products = km.array([scratch[i - low] for _, i in terms])
    builder.init_and(control, sources, products)
    if inverse:
        _cuccaro_isub(builder, list(scratch), list(target[low:high]), cin)
    else:
        _cuccaro_iadd(builder, list(scratch), list(target[low:high]), cin)
    builder.del_and(control, sources, products)
    builder.free(cin)
    builder.free(scratch)


def _add_row(
    builder: km.CircuitBuilder,
    inverse: bool,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
    use_cuccaro: bool,
) -> None:
    if use_cuccaro:
        _add_row_cuccaro(builder, inverse, control, terms, target)
    else:
        _add_row_gidney(builder, inverse, control, terms, target)


def _phase_shifted_register(
    builder: km.CircuitBuilder,
    reg: km.array,
    s: km.array,
    frac_bits_of_reg: int,
    n_p: int,
    sign: int,
) -> None:
    """Phase by `sign * (reg / 2^frac_bits_of_reg) * 2^(s - n_p)` turns."""
    # reg * 2^s has weight 2^-(frac_bits_of_reg + n_p) per LSB.
    # Extend reg by n_p clean top qubits, barrel-shift left by s, phase, unshift, free.
    top = builder.alloc_qubits(n_p)
    ext = km.array(list(reg) + list(top))
    _barrel_shift_left(builder, False, ext, s)
    total_f = frac_bits_of_reg + n_p
    for j in range(len(ext)):
        exp_turns = j - total_f
        if exp_turns >= 0:
            continue  # integer turns = global phase 1
        # z_pow takes half-turns: 2 * 2^exp_turns = 2^(exp_turns + 1)
        builder.z_pow(ext[j], Fraction(sign) * (Fraction(2) ** (exp_turns + 1)))
    _barrel_shift_left(builder, True, ext, s)
    builder.free(top)


def build_qrom_poly_circuit(n_p: int, cfg: QromPolyConfig) -> km.Circuit:
    """Build deterministic QROM piecewise-quadratic direct-phasing `invsqrt` circuit."""
    width = 2 * n_p + 2
    fb = cfg.frac_bits
    d_width = 2 * n_p - fb
    t0, t1, t2 = fit_tables(cfg)

    builder = km.CircuitBuilder()
    x = builder.create_quantum_register(width, name="x")
    s_bits = (n_p).bit_length()  # 4 for n_p=10
    s = builder.alloc_qubits(s_bits)

    _barrel_normalize(builder, False, x, s)
    addr = x[d_width:]  # length 2 + fb

    # --- Term 0: +c0(i) ---
    p0_bits = max(v.bit_length() for v in t0)
    p0 = builder.alloc_qubits(p0_bits)
    builder.init_lookup(table=t0, address=addr, target=p0)
    _phase_shifted_register(builder, p0, s, cfg.w0, n_p, sign=+1)
    builder.del_lookup(table=t0, address=addr, target=p0)
    builder.free(p0)

    # --- Term 1: -c1(i) * d ---
    c1_w = max(1, max(v.bit_length() for v in t1))
    # Max value of c1 * d < 0.5 * 2^-fb = 2^-(fb + 1), so needs w1 - fb bits (plus 1 guard).
    p1_bits = max(1, cfg.w1 - fb + 1)
    dm1 = min(cfg.d1_bits, d_width)
    c1 = builder.alloc_qubits(c1_w)
    builder.init_lookup(table=t1, address=addr, target=c1)
    p1 = builder.alloc_qubits(p1_bits)
    for m in range(1, dm1 + 1):
        ctl = x[d_width - m]
        e = cfg.w1 - cfg.c1_bits - fb - m
        terms = [(c1[j], j + e) for j in range(max(0, -e), c1_w) if j + e < p1_bits]
        _add_row(builder, False, ctl, terms, p1, cfg.use_cuccaro)
    # Free c1 BEFORE extending p1 by n_p for barrel shift!
    builder.del_lookup(table=t1, address=addr, target=c1)
    builder.free(c1)

    _phase_shifted_register(builder, p1, s, cfg.w1, n_p, sign=-1)

    # Uncompute p1 (reload c1 briefly)
    c1 = builder.alloc_qubits(c1_w)
    builder.init_lookup(table=t1, address=addr, target=c1)
    for m in range(dm1, 0, -1):
        ctl = x[d_width - m]
        e = cfg.w1 - cfg.c1_bits - fb - m
        terms = [(c1[j], j + e) for j in range(max(0, -e), c1_w) if j + e < p1_bits]
        _add_row(builder, True, ctl, terms, p1, cfg.use_cuccaro)
    builder.free(p1)
    builder.del_lookup(table=t1, address=addr, target=c1)
    builder.free(c1)

    # --- Term 2: +c2(i) * d^2 ---
    if cfg.w2 > 0 and cfg.c2_bits > 0 and cfg.d2_bits > 0:
        c2_w = max(1, max(v.bit_length() for v in t2))
        p2_bits = max(1, cfg.w2 - 2 * fb + 1)
        dm2 = min(cfg.d2_bits, d_width)
        c2 = builder.alloc_qubits(c2_w)
        builder.init_lookup(table=t2, address=addr, target=c2)
        p2 = builder.alloc_qubits(p2_bits)
        pair_anc = builder.alloc_qubits(1)[0]

        def _apply_term2(inv: bool) -> None:
            for m in range(1, dm2 + 1):
                bm = x[d_width - m]
                e_diag = cfg.w2 - cfg.c2_bits - 2 * fb - 2 * m
                terms = [(c2[j], j + e_diag) for j in range(max(0, -e_diag), c2_w) if j + e_diag < p2_bits]
                if terms:
                    _add_row(builder, inv, bm, terms, p2, cfg.use_cuccaro)
                for l in range(m + 1, dm2 + 1):
                    e_off = cfg.w2 - cfg.c2_bits - 2 * fb - m - l + 1
                    terms = [(c2[j], j + e_off) for j in range(max(0, -e_off), c2_w) if j + e_off < p2_bits]
                    if terms:
                        bl = x[d_width - l]
                        builder.init_and(bm, bl, pair_anc)
                        _add_row(builder, inv, pair_anc, terms, p2, cfg.use_cuccaro)
                        builder.del_and(bm, bl, pair_anc)

        _apply_term2(False)
        builder.free(pair_anc)
        builder.del_lookup(table=t2, address=addr, target=c2)
        builder.free(c2)

        _phase_shifted_register(builder, p2, s, cfg.w2, n_p, sign=+1)

        c2 = builder.alloc_qubits(c2_w)
        builder.init_lookup(table=t2, address=addr, target=c2)
        pair_anc = builder.alloc_qubits(1)[0]
        _apply_term2(True)
        builder.free(pair_anc)
        builder.free(p2)
        builder.del_lookup(table=t2, address=addr, target=c2)
        builder.free(c2)

    _barrel_normalize(builder, True, x, s)
    builder.free(s)
    return builder.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build inv-003 QROM piecewise-quadratic circuit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    args = parser.parse_args()
    cfg = QromPolyConfig(**json.loads(args.config.read_text()))
    c = build_qrom_poly_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(args.out), format="kmb")
    st = c.operation_statistics()
    print(f"Wrote {args.out}: Q={c.num_qubits}, T={st.num_toffoli_like:,}, t_like={st.num_t_like}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}")


if __name__ == "__main__":
    main()
