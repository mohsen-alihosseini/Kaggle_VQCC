"""Reproducible Apache-2.0 generator for `inv-004`: Dyadic Chunked-QROM Quadratic Direct Phasing.

Key architectural upgrades over `inv-003` (Q=104, T=4,442, score=488,040):
1. **Dyadic `[1, 2)` normalization** via a 5-qubit binary barrel shifter:
   `x_norm = x * 2^e` with `e in 0..21` so `M = x_norm / 2^21 in [1, 2)` (top bit `x_norm[21]`
   is always 1 and does not need to be addressed!).
   Write `e = 2 * s + parity` (`s = e[1:5]` in `0..10`, `parity = e[0]` in `{0, 1}`).
   Then:
       1 / sqrt(x) = 2^s * (2^((parity - 21) / 2) / sqrt(M))
   Wait: for `e = 21 - k` (where `k = floor(log2 x)`):
       - `e = 0` (`k=21`, `x in [2^21, 2^22)`): `1/sqrt(x) = 2^-10.5 / sqrt(M)`
       - `e = 1` (`k=20`, `x in [2^20, 2^21)`): `1/sqrt(x) = 2^-10 / sqrt(M)`
       - In general: `1/sqrt(x) = 2^(s - 10) * scale(parity) / sqrt(M)`,
         where `scale(0) = 1 / sqrt(2)` and `scale(1) = 1.0`!
   Absorbing `scale(parity)` into the Chebyshev polynomial table gives `2 * 2^fb` active
   intervals with **zero wasted entries** (e.g. `fb = 6` -> 7-bit address = 128 entries,
   `init_lookup = 126` CCX, `del_lookup = 18` CCX — nearly 2x cheaper than `inv-003`!).
2. **Separate-term phasing with chunked `c1(i)` accumulation:**
   - Term 0: `p0 = c0(i)` loaded via `init_lookup`, barrel-shifted by `s`, phased, freed.
   - Term 1+2: Accumulate `p1 = c1_chunk0(i)*d + c1_chunk1(i)*d + ... - c2(i)*d^2` into a
     single compact `p1` register (only `~w0 - fb` bits, NOT `w0`!), loading & freeing each
     small coefficient chunk sequentially so peak `Q` stays around `~55-75`, then ONE single
     barrel shift and ONE set of negated `Z_POW` rotations!
3. **Chunked-adder workaround for kickmix's unequal-width controlled-iadd overhead:**
   When adding a `k`-bit register into an `n`-bit target (`k < n`) controlled by `ctl`,
   uses `init_and` + unconditional `iadd` whenever `k + n < 2*n` and within qubit budget,
   or `iadd(src, target=tgt, control=ctl)` otherwise.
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

from src.invsqrt.qrom_poly import _barrel_shift_left


@dataclasses.dataclass(frozen=True)
class DyadicQromConfig:
    frac_bits: int = 6       # Interval width h = 2^-fb on M in [1, 2) (2 * 2^fb entries)
    w0: int = 27             # Fractional bits of c0 (units of 2^-w0)
    w1: int = 28             # Fractional bits of p1 accumulator (units of 2^-w1)
    c1_bits: int = 21        # Precision of |c1(i)| (units of 2^-c1_bits)
    c2_bits: int = 14        # Precision of |c2(i)| (units of 2^-c2_bits; 0 disables quadratic)
    d1_bits: int = 15        # Low bits of d used in c1 * d (max = 21 - fb)
    d2_bits: int = 12        # Low bits of d used in c2 * d^2 (max = 21 - fb)
    d2_sq_bits: int = 12     # Bit width of truncated d^2 (units of 2^-(2*fb + d2_sq_bits))
    c1_chunks: int = 2       # Split c1(i) into this many sequential chunks (1, 2, or 3)
    bias_c0: int = 0         # Global signed offset on c0 (units of 2^-w0)
    bias_p1: int = 0         # Optional signed offset folded into c0/p1
    max_and_scratch: int = 10  # Use init_and+iadd only when len(src) <= this (keeps Q low)


def _dyadic_barrel_normalize(builder: km.CircuitBuilder, inverse: bool, x: km.array, e: km.array) -> None:
    """In-place normalize `x` (width=22) left by `e` bits (`0..21`) so `x[21] == 1`."""
    n = len(x)
    stages = list(range(len(e) - 1, -1, -1))
    if inverse:
        stages = list(reversed(stages))
    for b in stages:
        shift = 1 << b  # 16, 8, 4, 2, 1
        if shift >= n:
            continue
        top = x[n - shift :]
        if not inverse:
            builder.x(top)
            builder.multi_controlled_x(top, e[b])
            builder.x(top)
            builder.left_rotate(x, shift, control=e[b])
        else:
            builder.right_rotate(x, shift, control=e[b])
            builder.x(top)
            builder.multi_controlled_x(top, e[b])
            builder.x(top)


def _chunk_slices(total_bits: int, n_chunks: int) -> list[tuple[int, int]]:
    """Return `(lo, hi)` bit slices partitioning `0..total_bits` into `n_chunks` pieces."""
    if n_chunks <= 1:
        return [(0, total_bits)]
    base = total_bits // n_chunks
    rem = total_bits % n_chunks
    slices = []
    cur = 0
    for i in range(n_chunks):
        w = base + (1 if i < rem else 0)
        if w > 0:
            slices.append((cur, cur + w))
            cur += w
    return slices


def fit_dyadic_tables(cfg: DyadicQromConfig) -> tuple[list[int], list[int], list[int]]:
    """Compute Chebyshev-node quadratic tables on `M in [1, 2)` for `parity in {0, 1}`.

    Address `addr = (idx << 1) | parity` where `idx in 0..(2^fb - 1)` and `parity = e[0]`.
    `scale(0) = 1 / sqrt(2)` (`e` even), `scale(1) = 1.0` (`e` odd).
    """
    fb = cfg.frac_bits
    h = 2.0**-fb
    n_idx = 1 << fb
    n_total = 2 * n_idx
    deg = 2 if (cfg.c2_bits > 0 and cfg.d2_bits > 0) else 1
    j = np.arange(deg + 1)
    nodes = 0.5 * h * (1.0 - np.cos((2 * j + 1) * math.pi / (2 * (deg + 1))))

    t0 = [0] * n_total
    t1 = [0] * n_total
    t2 = [0] * n_total
    scales = (1.0 / math.sqrt(2.0), 1.0)

    for idx in range(n_idx):
        m0 = 1.0 + idx * h
        ys_base = 1.0 / np.sqrt(m0 + nodes)
        for parity in (0, 1):
            addr = (idx << 1) | parity
            ys = scales[parity] * ys_base
            coeffs = np.polyfit(nodes, ys, deg)[::-1]
            c0 = float(coeffs[0])
            c1 = -float(coeffs[1])
            c2 = float(coeffs[2]) if deg == 2 else 0.0
            t0[addr] = max(1, round(c0 * (1 << cfg.w0)) + cfg.bias_c0)
            t1[addr] = max(0, round(c1 * (1 << cfg.c1_bits)))
            t2[addr] = max(0, round(c2 * (1 << cfg.c2_bits))) if deg == 2 else 0
    return t0, t1, t2


def normalize_dyadic_unique(n_p: int) -> tuple[np.ndarray, np.ndarray]:
    """Return unique `(x_norm, parity)` pairs for all `x in [1, 3*(2^n_p - 2)^2]`.

    For any `x`, `x_norm = x << e` has bit `2*n_p + 1` set, and `parity = e & 1`.
    Relative error depends ONLY on `(x_norm, parity)` (independent of `s = e >> 1`).
    """
    width = 2 * n_p + 2
    max_x = 3 * (2**n_p - 2) ** 2
    xs = np.arange(1, max_x + 1, dtype=np.int64)
    # Leading zeros `e = (width - 1) - floor(log2(x))`
    e = (width - 1) - np.floor(np.log2(xs)).astype(np.int64)
    x_norm = xs << e
    parity = e & 1
    keys = np.unique((x_norm << 1) | parity)
    return keys >> 1, keys & 1


def eval_dyadic_error(
    n_p: int,
    cfg: DyadicQromConfig,
    x_norm: np.ndarray,
    parity: np.ndarray,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> tuple[float, float, float] | None:
    """Exact max relative error (and signed min/max) matching `build_dyadic_qrom_circuit`."""
    width = 2 * n_p + 2
    frac_total = width - 1  # 21
    fb = cfg.frac_bits
    d_width = frac_total - fb  # 15 for fb=6
    t0, t1, t2 = fit_dyadic_tables(cfg) if tables is None else tables

    idx = (x_norm >> d_width) & ((1 << fb) - 1)
    addr = (idx << 1) | parity
    c0 = np.asarray(t0, dtype=np.int64)[addr]
    c1 = np.asarray(t1, dtype=np.int64)[addr]

    # d register is x_norm[0 : d_width], representing d = sum_{m=0..d_width-1} d_m * 2^(m - frac_total).
    # We use the top `dm1` bits of d: `d_val = x_norm & mask`, i.e. bits `d_width - dm1 .. d_width - 1`.
    dm1 = min(cfg.d1_bits, d_width)
    d_shift = d_width - dm1
    d_int = (x_norm >> d_shift) & ((1 << dm1) - 1)  # units of 2^(d_shift - frac_total) = 2^-(fb + dm1)

    p1 = np.zeros_like(x_norm)
    # Loop over bits of each chunk of c1 (adding shifted d_int into p1)
    for lo, hi in _chunk_slices(cfg.c1_bits, cfg.c1_chunks):
        for r in range(lo, hi):
            ctl = (c1 >> r) & 1
            # Bit r of c1 has weight 2^(r - c1_bits); d_int has weight 2^-(fb + dm1).
            # Product weight in units of 2^-w1: shift = w1 + (r - c1_bits) - (fb + dm1).
            e_sh = cfg.w1 + r - cfg.c1_bits - fb - dm1
            if e_sh > -dm1:
                p1 += ctl * (d_int << e_sh if e_sh >= 0 else d_int >> -e_sh)

    # Term 2: subtract T(c2 * d^2) from p1 (in units of 2^-w1)
    if cfg.c2_bits > 0 and cfg.d2_bits > 0:
        c2 = np.asarray(t2, dtype=np.int64)[addr]
        dm2 = min(cfg.d2_bits, d_width)
        d2_bits_arr = [(x_norm >> (d_width - m)) & 1 for m in range(1, dm2 + 1)]
        # Compute d^2 in units of 2^-(2*fb + d2_sq_bits)
        dsq = np.zeros_like(x_norm)
        for m in range(1, dm2 + 1):
            ed = cfg.d2_sq_bits - 2 * m
            if ed >= 0:
                dsq += d2_bits_arr[m - 1] << ed
            for l in range(m + 1, dm2 + 1):
                eo = cfg.d2_sq_bits - (m + l - 1)
                if eo >= 0:
                    dsq += (d2_bits_arr[m - 1] & d2_bits_arr[l - 1]) << eo
        for r in range(cfg.c2_bits):
            ctl = (c2 >> r) & 1
            # Bit r of c2 has weight 2^(r - c2_bits); dsq has weight 2^-(2*fb + d2_sq_bits).
            e_sh = cfg.w1 + r - cfg.c2_bits - 2 * fb - cfg.d2_sq_bits
            if e_sh > -cfg.d2_sq_bits:
                p1 -= ctl * (dsq << e_sh if e_sh >= 0 else dsq >> -e_sh)

    if int(p1.min()) < 0:
        return None

    m_val = x_norm.astype(np.float64) / float(1 << frac_total)
    scale = np.where(parity == 0, 1.0 / math.sqrt(2.0), 1.0)
    exact = scale / np.sqrt(m_val)
    approx = c0.astype(np.float64) / float(1 << cfg.w0) - p1.astype(np.float64) / float(1 << cfg.w1)
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), float(np.min(rel)), float(np.max(rel))


def build_dyadic_qrom_circuit(
    n_p: int,
    cfg: DyadicQromConfig,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> km.Circuit:
    """Build deterministic dyadic chunked-QROM quadratic `invsqrt` circuit."""
    width = 2 * n_p + 2
    frac_total = width - 1  # 21
    fb = cfg.frac_bits
    d_width = frac_total - fb
    t0, t1, t2 = fit_dyadic_tables(cfg) if tables is None else tables
    use_deg2 = cfg.c2_bits > 0 and cfg.d2_bits > 0 and max(t2) > 0

    b = km.CircuitBuilder()
    x = b.create_quantum_register(width, name="x")
    e_reg = b.alloc_qubits(5)  # e in 0..21: e[0]=parity, e[1:5]=s (0..10)
    _dyadic_barrel_normalize(b, False, x, e_reg)

    parity = e_reg[0]
    s = e_reg[1:]  # 4 qubits (0..10)
    addr = km.array([parity] + list(x[d_width : d_width + fb]))  # 1 + fb qubits!

    def _safe_del(tbl: list[int], target: km.array) -> None:
        if len(addr) <= 9:
            b.del_lookup(table=tbl, address=addr, target=target)
        else:
            b.init_lookup(table=tbl, address=addr, target=target)

    def _add_shifted_ctl(subtract: bool, ctl: km.q, src: km.array, shift_e: int, tgt: km.array) -> None:
        j0 = max(0, -shift_e)
        low = j0 + shift_e
        j1 = min(len(src), len(tgt) - shift_e)
        if j0 >= j1:
            return
        sub_src = src[j0:j1]
        sub_tgt = tgt[low:]
        k = len(sub_src)
        n = len(sub_tgt)
        if n == 1:
            b.ccx(ctl, sub_src[0], sub_tgt[0])
            return
        # Avoid kickmix's unequal-width controlled-iadd slowdown by using init_and + iadd for small k
        # (only when k <= max_and_scratch so we don't inflate peak Q).
        if k <= cfg.max_and_scratch and k < n:
            sc = b.alloc_qubits(k)
            b.init_and(ctl, sub_src, sc)
            if subtract:
                b.isub(sc, target=sub_tgt)
            else:
                b.iadd(sc, target=sub_tgt)
            b.del_and(ctl, sub_src, sc)
            b.free(sc)
        else:
            if subtract:
                b.isub(sub_src, target=sub_tgt, control=ctl)
            else:
                b.iadd(sub_src, target=sub_tgt, control=ctl)

    def _shift_and_phase(reg: km.array, reg_fb: int, sign: int) -> None:
        top = b.alloc_qubits(n_p)
        ext = km.array(list(reg) + list(top))
        _barrel_shift_left(b, False, ext, s)
        total_f = reg_fb + n_p
        for j in range(len(ext)):
            et = j - total_f
            if et < 0:
                b.z_pow(ext[j], Fraction(sign) * (Fraction(2) ** (et + 1)))
        _barrel_shift_left(b, True, ext, s)
        b.free(top)

    # --- Term 0: +c0(addr) ---
    p0_w = max(v.bit_length() for v in t0)
    p0 = b.alloc_qubits(p0_w)
    b.init_lookup(table=t0, address=addr, target=p0)
    _shift_and_phase(p0, cfg.w0, sign=+1)
    _safe_del(t0, p0)
    b.free(p0)

    # --- Term 1 + 2: p1 = sum_chunks c1_chunk(addr)*d - c2(addr)*d^2 ---
    # Max |c1 * d| <= 0.5 * 2^-fb = 2^-(fb + 1), so p1 fits in w1 - fb bits (plus 1 guard? Exact: < 2^-(fb+1)).
    p1_w = max(1, cfg.w1 - fb)
    p1 = b.alloc_qubits(p1_w)

    dm1 = min(cfg.d1_bits, d_width)
    d_shift = d_width - dm1
    d_reg = x[d_shift : d_shift + dm1]
    slices = _chunk_slices(cfg.c1_bits, cfg.c1_chunks)

    def _apply_c1(inv: bool) -> None:
        seq = list(reversed(slices)) if inv else slices
        for lo, hi in seq:
            cw = hi - lo
            mask = (1 << cw) - 1
            sub_tbl = [(v >> lo) & mask for v in t1]
            if max(sub_tbl) == 0:
                continue
            chunk = b.alloc_qubits(cw)
            b.init_lookup(table=sub_tbl, address=addr, target=chunk)
            rng = range(cw - 1, -1, -1) if inv else range(cw)
            for idx_bit in rng:
                r = lo + idx_bit
                e_sh = cfg.w1 + r - cfg.c1_bits - fb - dm1
                _add_shifted_ctl(inv, chunk[idx_bit], d_reg, e_sh, p1)
            _safe_del(sub_tbl, chunk)
            b.free(chunk)

    def _apply_c2(inv: bool) -> None:
        if not use_deg2:
            return
        dm2 = min(cfg.d2_bits, d_width)
        dsq = b.alloc_qubits(cfg.d2_sq_bits)
        # Compute dsq := T(d^2): diagonal CX first into clean dsq, then doubled cross terms.
        for m in range(1, dm2 + 1):
            ed = cfg.d2_sq_bits - 2 * m
            if ed >= 0:
                b.cx(x[d_width - m], dsq[ed])
        for m in range(1, dm2 + 1):
            bm = x[d_width - m]
            terms = [(x[d_width - l], cfg.d2_sq_bits - (m + l - 1)) for l in range(m + 1, dm2 + 1) if cfg.d2_sq_bits - (m + l - 1) >= 0]
            if terms:
                terms_asc = sorted(terms, key=lambda t: t[1])
                low = terms_asc[0][1]
                sub_src = km.array([q for q, _ in terms_asc])
                b.iadd(sub_src, target=dsq[low:], control=bm)

        c2_w = max(v.bit_length() for v in t2)
        c2 = b.alloc_qubits(c2_w)
        b.init_lookup(table=t2, address=addr, target=c2)
        rng = range(c2_w - 1, -1, -1) if inv else range(c2_w)
        for r in rng:
            e_sh = cfg.w1 + r - cfg.c2_bits - 2 * fb - cfg.d2_sq_bits
            # Forward subtracts c2 * d^2 from p1; inverse adds it back.
            _add_shifted_ctl(not inv, c2[r], dsq, e_sh, p1)
        _safe_del(t2, c2)
        b.free(c2)

        # Uncompute dsq: cross-term subtractions first, then diagonal CX.
        for m in range(dm2, 0, -1):
            bm = x[d_width - m]
            terms = [(x[d_width - l], cfg.d2_sq_bits - (m + l - 1)) for l in range(m + 1, dm2 + 1) if cfg.d2_sq_bits - (m + l - 1) >= 0]
            if terms:
                terms_asc = sorted(terms, key=lambda t: t[1])
                low = terms_asc[0][1]
                sub_src = km.array([q for q, _ in terms_asc])
                b.isub(sub_src, target=dsq[low:], control=bm)
        for m in range(dm2, 0, -1):
            ed = cfg.d2_sq_bits - 2 * m
            if ed >= 0:
                b.cx(x[d_width - m], dsq[ed])
        b.free(dsq)

    _apply_c1(False)
    _apply_c2(False)
    _shift_and_phase(p1, cfg.w1, sign=-1)
    _apply_c2(True)
    _apply_c1(True)
    b.free(p1)

    _dyadic_barrel_normalize(b, True, x, e_reg)
    b.free(e_reg)
    return b.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build inv-004 dyadic chunked-QROM circuit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    args = parser.parse_args()
    cfg = DyadicQromConfig(**json.loads(args.config.read_text()))
    c = build_dyadic_qrom_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(args.out), format="kmb")
    st = c.operation_statistics()
    print(f"Wrote {args.out}: Q={c.num_qubits}, T={st.num_toffoli_like:,}, t_like={st.num_t_like}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}")


if __name__ == "__main__":
    main()
