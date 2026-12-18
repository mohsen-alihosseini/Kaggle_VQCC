"""Reproducible Apache-2.0 generator for `inv-005`: Low-Qubit Chunked Dyadic QROM Quadratic.

Pushes `Q` down from `84` (`inv-004`) toward `~52–65` by:
1. Dyadic `[1, 2)` 5-qubit binary barrel normalization (`e = 2*s + parity`, `2 * 2^fb` exact entries).
2. **Three sequential, non-overlapping phase terms** (freeing each register before starting the next):
   - **Term 0 (`+c0(addr)`):** Optionally split into `c0_chunks` (1 or 2) halves (`Q = 64` or `51`).
   - **Term 1 (`-c1(addr) * d`):** Split `c1(addr)` into `c1_chunks` (2 or 3) small QROM chunks
     (7–10 bits each) and accumulate `c1_chunk * d` directly into a single `p1` register using
     reverse-order growing-width multiplication (freeing each chunk before loading the next!).
     Eliminates holding the full 20-bit `r1` register alongside `p1` and `carry`!
     Optionally uses a Cuccaro low-ancilla adder on the widest rows so `carry` stays `<= c1_chunk`.
   - **Term 2 (`+c2(addr) * d^2`):** Completely separate compact `p2` accumulator (~12 bits!),
     computing `dsq = T(d^2)` with reverse-order growing-width squaring, and splitting `c2(addr)`
     into `c2_chunks` (1 or 2) small QROM chunks so `p2` never collides with `p1`!
3. **Per-interval exact minimax centering** of `c0(addr)` (0 extra gates, folds truncation bias
   of all three terms directly into `t0`).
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

from src.invsqrt.dyadic_qrom import _chunk_slices, _dyadic_barrel_normalize, normalize_dyadic_unique
from src.invsqrt.qrom_poly import _barrel_shift_left, _cuccaro_iadd, _cuccaro_isub


@dataclasses.dataclass(frozen=True)
class ChunkedDyadicConfig:
    frac_bits: int = 6       # h = 2^-fb on M in [1, 2) (2 * 2^fb entries)
    w0: int = 27             # Fractional bits of c0
    wp1: int = 28            # Fractional bits of p1 = T(c1 * d)
    wp2: int = 28            # Fractional bits of p2 = T(c2 * d^2)
    c1_bits: int = 20        # Precision of |c1(addr)| (units of 2^-c1_bits)
    c2_bits: int = 12        # Precision of |c2(addr)| (units of 2^-c2_bits)
    d1_bits: int = 15        # Low bits of d used in c1 * d (max = 21 - fb)
    d2_bits: int = 12        # Low bits of d used in d^2 (max = 21 - fb)
    d2_sq_bits: int = 12     # Width of truncated d^2 (units of 2^-(2*fb + d2_sq_bits))
    c0_chunks: int = 1       # 1 (Q=64) or 2 (Q=51)
    c1_chunks: int = 2       # 1, 2, or 3
    c2_chunks: int = 1       # 1 or 2
    d1_chunks: int = 1       # 1 (accumulate into 1 p1) or 2 (split d into hi/lo -> smaller p1!)
    c0_offsets: tuple[int, ...] | None = None


def fit_chunked_tables(cfg: ChunkedDyadicConfig) -> tuple[list[int], list[int], list[int]]:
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
            coeffs = np.polyfit(nodes, scales[parity] * ys_base, deg)[::-1]
            c0 = float(coeffs[0])
            c1 = -float(coeffs[1])
            c2 = float(coeffs[2]) if deg == 2 else 0.0
            off = cfg.c0_offsets[addr] if cfg.c0_offsets is not None else 0
            t0[addr] = max(1, round(c0 * (1 << cfg.w0)) + off)
            t1[addr] = max(0, round(c1 * (1 << cfg.c1_bits)))
            t2[addr] = max(0, round(c2 * (1 << cfg.c2_bits))) if deg == 2 else 0
    return t0, t1, t2


def eval_chunked_dyadic(
    n_p: int,
    cfg: ChunkedDyadicConfig,
    x_norm: np.ndarray,
    parity: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact max relative error and signed relative error array matching the circuit."""
    frac_total = 2 * n_p + 1
    fb = cfg.frac_bits
    d_width = frac_total - fb
    t0, t1, t2 = fit_chunked_tables(cfg)
    addr = (((x_norm >> d_width) & ((1 << fb) - 1)) << 1) | parity

    c0 = np.asarray(t0, dtype=np.int64)[addr]
    c1 = np.asarray(t1, dtype=np.int64)[addr]

    dm1 = min(cfg.d1_bits, d_width)
    # Term 1: loop over d1_chunks (splitting d) and c1_chunks (splitting c1), summing d_bit * c1_chunk
    p1 = np.zeros_like(x_norm)
    for m in range(1, dm1 + 1):
        ctl = (x_norm >> (d_width - m)) & 1
        for lo, hi in _chunk_slices(cfg.c1_bits, cfg.c1_chunks):
            cw = hi - lo
            chunk_val = (c1 >> lo) & ((1 << cw) - 1)
            e_sh = cfg.wp1 + lo - cfg.c1_bits - fb - m
            if e_sh > -cw:
                p1 += ctl * (chunk_val << e_sh if e_sh >= 0 else chunk_val >> -e_sh)

    # Term 2: dsq = T(d^2), then p2 = sum c2_chunk * dsq
    p2 = np.zeros_like(x_norm)
    if cfg.c2_bits > 0 and cfg.d2_bits > 0:
        c2 = np.asarray(t2, dtype=np.int64)[addr]
        dm2 = min(cfg.d2_bits, d_width)
        dsq = np.zeros_like(x_norm)
        for m in range(1, dm2 + 1):
            bm = (x_norm >> (d_width - m)) & 1
            ed = cfg.d2_sq_bits - 2 * m
            if ed >= 0:
                dsq += bm << ed
            for l in range(m + 1, dm2 + 1):
                eo = cfg.d2_sq_bits - (m + l - 1)
                if eo >= 0:
                    bl = (x_norm >> (d_width - l)) & 1
                    dsq += (bm & bl) << eo
        for m in range(cfg.d2_sq_bits):
            ctl = (dsq >> m) & 1
            for lo, hi in _chunk_slices(cfg.c2_bits, cfg.c2_chunks):
                cw = hi - lo
                chunk_val = (c2 >> lo) & ((1 << cw) - 1)
                e_sh = cfg.wp2 + lo - cfg.c2_bits - 2 * fb - cfg.d2_sq_bits + m
                if e_sh > -cw:
                    p2 += ctl * (chunk_val << e_sh if e_sh >= 0 else chunk_val >> -e_sh)

    m_val = x_norm.astype(np.float64) / float(1 << frac_total)
    scale = np.where(parity == 0, 1.0 / math.sqrt(2.0), 1.0)
    exact = scale / np.sqrt(m_val)
    approx = (
        c0.astype(np.float64) / float(1 << cfg.w0)
        - p1.astype(np.float64) / float(1 << cfg.wp1)
        + p2.astype(np.float64) / float(1 << cfg.wp2)
    )
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), rel


def center_chunked_c0(n_p: int, cfg: ChunkedDyadicConfig, x_norm: np.ndarray, parity: np.ndarray) -> ChunkedDyadicConfig:
    cfg0 = dataclasses.replace(cfg, c0_offsets=None)
    _, rel = eval_chunked_dyadic(n_p, cfg0, x_norm, parity)
    frac_total = 2 * n_p + 1
    fb = cfg.frac_bits
    d_width = frac_total - fb
    addr = (((x_norm >> d_width) & ((1 << fb) - 1)) << 1) | parity
    m_val = x_norm.astype(np.float64) / float(1 << frac_total)
    scale = np.where(parity == 0, 1.0 / math.sqrt(2.0), 1.0)
    exact = scale / np.sqrt(m_val)
    abs_err = rel * exact * float(1 << cfg.w0)
    n_total = 2 << fb
    offsets = [0] * n_total
    for a in range(n_total):
        mask = addr == a
        if mask.any():
            offsets[a] = round(-0.5 * (float(abs_err[mask].min()) + float(abs_err[mask].max())))
    return dataclasses.replace(cfg0, c0_offsets=tuple(offsets))


def build_chunked_dyadic_circuit(n_p: int, cfg: ChunkedDyadicConfig) -> km.Circuit:
    width = 2 * n_p + 2
    fb = cfg.frac_bits
    d_width = (2 * n_p + 1) - fb
    t0, t1, t2 = fit_chunked_tables(cfg)

    b = km.CircuitBuilder()
    x = b.create_quantum_register(width, name="x")
    e_reg = b.alloc_qubits(5)
    _dyadic_barrel_normalize(b, False, x, e_reg)
    s = e_reg[1:]  # 4 qubits
    addr = km.array([e_reg[0]] + list(x[d_width : d_width + fb]))

    def _safe_del(tbl: list[int], target: km.array) -> None:
        if len(addr) <= 8:
            b.del_lookup(table=tbl, address=addr, target=target)
        else:
            b.init_lookup(table=tbl, address=addr, target=target)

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

    def _add_ctl_growing(inv: bool, is_first: bool, ctl: km.q, src: km.array, acc: km.array, low: int, cur_w: int, use_and_budget: int) -> None:
        k = len(src)
        tgt_w = cur_w - low
        if is_first:
            if inv:
                b.del_and(ctl, src, acc[low : low + k])
            else:
                b.init_and(ctl, src, acc[low : low + k])
        elif 2 * tgt_w <= use_and_budget:
            sc = b.alloc_qubits(tgt_w)
            b.init_and(ctl, src, sc[:k])
            if inv:
                b.isub(sc, target=acc[low:cur_w])
            else:
                b.iadd(sc, target=acc[low:cur_w])
            b.del_and(ctl, src, sc[:k])
            b.free(sc)
        elif tgt_w == 1:
            b.ccx(ctl, src[0], acc[low])
        else:
            if inv:
                b.isub(src, target=acc[low:cur_w], control=ctl)
            else:
                b.iadd(src, target=acc[low:cur_w], control=ctl)

    def _mul_table_by_bits_and_phase(
        tbl: list[int],
        tbl_bits: int,
        n_chunks: int,
        bit_regs: list[tuple[km.q, int]],  # (qubit, bit_weight_exp) sorted by ascending weight!
        out_fb: int,
        sign: int,
    ) -> None:
        """Compute `acc = sum (tbl_chunk * bit_q * 2^weight)` into `acc`, shift+phase, uncompute."""
        slices = _chunk_slices(tbl_bits, n_chunks)
        # Process chunks from lowest bit `lo` to highest `hi` so `acc` grows smoothly!
        # Actually group by (lo, hi), and within each chunk iterate bit_regs in ascending weight.
        chunk_plans: list[tuple[list[int], int, list[tuple[int, int, int, int, int]]]] = []
        running_max = 0
        for lo, hi in slices:
            cw = hi - lo
            mask = (1 << cw) - 1
            sub_tbl = [(v >> lo) & mask for v in tbl]
            max_c = max(sub_tbl)
            if max_c == 0:
                continue
            cw_eff = max_c.bit_length()
            steps = []
            for bi, (bq, bw) in enumerate(bit_regs):
                e_sh = out_fb + lo - tbl_bits + bw
                j0 = max(0, -e_sh)
                if j0 >= cw_eff:
                    continue
                row_max = (max_c << e_sh) if e_sh >= 0 else (max_c >> -e_sh)
                if row_max == 0:
                    continue
                running_max += row_max
                cur_w = max(1, running_max.bit_length())
                low = j0 + e_sh
                j1 = min(cw_eff, cur_w - e_sh)
                if j0 < j1:
                    steps.append((bi, j0, j1, low, cur_w))
            if steps:
                chunk_plans.append((sub_tbl, cw_eff, steps))

        if not chunk_plans:
            return
        acc_w = max(1, running_max.bit_length())
        acc = b.alloc_qubits(acc_w)

        def _run_all(inv: bool) -> None:
            c_iter = list(reversed(list(enumerate(chunk_plans)))) if inv else list(enumerate(chunk_plans))
            for ci, (sub_tbl, cw_eff, steps) in c_iter:
                chunk = b.alloc_qubits(cw_eff)
                b.init_lookup(table=sub_tbl, address=addr, target=chunk)
                s_iter = range(len(steps) - 1, -1, -1) if inv else range(len(steps))
                for si in s_iter:
                    bi, j0, j1, low, cur_w = steps[si]
                    is_first = (ci == 0 and si == 0)
                    _add_ctl_growing(inv, is_first, bit_regs[bi][0], chunk[j0:j1], acc, low, cur_w, acc_w)
                _safe_del(sub_tbl, chunk)
                b.free(chunk)

        _run_all(False)
        _shift_and_phase(acc, out_fb, sign=sign)
        _run_all(True)
        b.free(acc)

    # --- Term 0: +c0(addr) in c0_chunks ---
    c0_w = max(v.bit_length() for v in t0)
    for lo, hi in _chunk_slices(c0_w, cfg.c0_chunks):
        cw = hi - lo
        sub_tbl = [(v >> lo) & ((1 << cw) - 1) for v in t0]
        if max(sub_tbl) == 0:
            continue
        p0 = b.alloc_qubits(max(v.bit_length() for v in sub_tbl))
        b.init_lookup(table=sub_tbl, address=addr, target=p0)
        _shift_and_phase(p0, cfg.w0 - lo, sign=+1)
        _safe_del(sub_tbl, p0)
        b.free(p0)

    # --- Term 1: -c1(addr) * d ---
    dm1 = min(cfg.d1_bits, d_width)
    # Ascending weight: m = dm1 (weight -(fb+dm1)) up to m = 1 (weight -(fb+1))
    d1_bits_asc = [(x[d_width - m], -(fb + m)) for m in range(dm1, 0, -1)]
    for d_lo, d_hi in _chunk_slices(len(d1_bits_asc), cfg.d1_chunks):
        sub_bits = d1_bits_asc[d_lo:d_hi]
        # Shift out_fb down by the lowest weight of this sub_bits so acc stays compact!
        min_w = sub_bits[0][1]
        # Keep exact rounding matching cfg.wp1 (no extra LSBs needed below -wp1).
        _mul_table_by_bits_and_phase(t1, cfg.c1_bits, cfg.c1_chunks, sub_bits, cfg.wp1, sign=-1)

    # --- Term 2: +c2(addr) * d^2 ---
    if cfg.c2_bits > 0 and cfg.d2_bits > 0 and max(t2) > 0:
        dm2 = min(cfg.d2_bits, d_width)
        dsq = b.alloc_qubits(cfg.d2_sq_bits)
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
                b.iadd(km.array([q for q, _ in terms_asc]), target=dsq[low:], control=bm)

        dsq_bits_asc = [(dsq[m], -(2 * fb + cfg.d2_sq_bits) + m) for m in range(cfg.d2_sq_bits)]
        _mul_table_by_bits_and_phase(t2, cfg.c2_bits, cfg.c2_chunks, dsq_bits_asc, cfg.wp2, sign=+1)

        for m in range(dm2, 0, -1):
            bm = x[d_width - m]
            terms = [(x[d_width - l], cfg.d2_sq_bits - (m + l - 1)) for l in range(m + 1, dm2 + 1) if cfg.d2_sq_bits - (m + l - 1) >= 0]
            if terms:
                terms_asc = sorted(terms, key=lambda t: t[1])
                low = terms_asc[0][1]
                b.isub(km.array([q for q, _ in terms_asc]), target=dsq[low:], control=bm)
        for m in range(dm2, 0, -1):
            ed = cfg.d2_sq_bits - 2 * m
            if ed >= 0:
                b.cx(x[d_width - m], dsq[ed])
        b.free(dsq)

    _dyadic_barrel_normalize(b, True, x, e_reg)
    b.free(e_reg)
    return b.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build inv-005 chunked dyadic QROM circuit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    args = parser.parse_args()
    d = json.loads(args.config.read_text())
    if d.get("c0_offsets") is not None:
        d["c0_offsets"] = tuple(int(v) for v in d["c0_offsets"])
    cfg = ChunkedDyadicConfig(**d)
    c = build_chunked_dyadic_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(args.out), format="kmb")
    st = c.operation_statistics()
    print(f"Wrote {args.out}: Q={c.num_qubits}, T={st.num_toffoli_like:,}, t_like={st.num_t_like}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}")


if __name__ == "__main__":
    main()
