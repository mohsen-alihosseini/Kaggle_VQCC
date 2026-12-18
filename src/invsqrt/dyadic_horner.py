"""Reproducible Apache-2.0 generator for `inv-004`: Dyadic QROM Quadratic Horner.

Combines the strictly winning pieces from `inv-003` and `dyadic_qrom`:
1. Dyadic `[1, 2)` normalization via 5-qubit binary barrel shifter (`e = 2*s + parity`),
   giving `2 * 2^fb` exact intervals with zero wasted entries (`fb = 6` -> 7-bit addr = 128
   entries, `init_lookup = 126` CCX, `del_lookup = 18` CCX).
2. Degree-2 Horner (`r1 = c1(addr) - T(d * c2(addr))`, `p1 = T(d * r1)`), keeping `c2` freed
   before allocating `p1`.
3. Separate-term phasing (`p0 = c0(addr)` phased & freed first; then `p1 = T(d * r1)` with
   negated phase — `p1` is only `w1 - fb` bits instead of `w0`!).
4. Hybrid controlled adder: uses `init_and` + unconditional `iadd` when `k <= max_and_scratch`
   (avoiding `kickmix`'s unequal-width controlled-iadd overhead of 54 CCX for 8->21), and
   native `iadd(..., control=ctl)` otherwise.
5. Per-interval exact minimax centering of `c0(addr)` (0 extra gates, shrinks `w0/w1/w2`).
   Can also fuse `c0` into `p` (`separate_c0=False`) or run with `use_cuccaro=True`.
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

from src.invsqrt.dyadic_qrom import _dyadic_barrel_normalize, normalize_dyadic_unique
from src.invsqrt.qrom_poly import _barrel_shift_left, _cuccaro_iadd, _cuccaro_isub


@dataclasses.dataclass(frozen=True)
class DyadicHornerConfig:
    frac_bits: int = 6       # Interval width h = 2^-fb on M in [1, 2) (2 * 2^fb entries)
    w0: int = 27             # Fractional bits of c0
    w1: int = 21             # Fractional bits of c1 and r1
    w2: int = 14             # Fractional bits of c2
    wp: int = 28             # Fractional bits of p1 = T(d * r1) (or p if separate_c0=False)
    d1_bits: int = 15        # Low bits of d in d * r1 (max = 21 - fb)
    d2_bits: int = 12        # Low bits of d in d * c2 (max = 21 - fb)
    separate_c0: bool = True
    max_and_scratch: int = 8 # Use init_and+iadd when len(src) <= this and k < n
    use_cuccaro: bool = False
    c0_offsets: tuple[int, ...] | None = None  # Optional per-interval centered offsets on t0


def _trunc_mul_dyadic_np(x_norm: np.ndarray, d_width: int, d_bits: int, fb: int, operand: np.ndarray, op_bits: int, out_bits: int) -> np.ndarray:
    acc = np.zeros_like(x_norm)
    dm = min(d_bits, d_width)
    for m in range(1, dm + 1):
        ctl = (x_norm >> (d_width - m)) & 1
        e = out_bits - op_bits - fb - m
        if e > -op_bits:
            acc += ctl * (operand << e if e >= 0 else operand >> -e)
    return acc


def fit_dyadic_horner_tables(n_p: int, cfg: DyadicHornerConfig) -> tuple[list[int], list[int], list[int]]:
    fb = cfg.frac_bits
    h = 2.0**-fb
    d_width = (2 * n_p + 1) - fb
    n_idx = 1 << fb
    n_total = 2 * n_idx
    deg = 2 if (cfg.w2 > 0 and cfg.d2_bits > 0) else 1
    j = np.arange(deg + 1)
    nodes = 0.5 * h * (1.0 - np.cos((2 * j + 1) * math.pi / (2 * (deg + 1))))

    dm1 = min(cfg.d1_bits, d_width)
    trunc1 = sum(1 for m in range(1, dm1 + 1) if (cfg.wp - cfg.w1 - fb - m) < 0)
    dm2 = min(cfg.d2_bits, d_width) if deg == 2 else 0
    trunc2 = sum(1 for m in range(1, dm2 + 1) if (cfg.w1 - cfg.w2 - fb - m) < 0) if deg == 2 else 0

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
            t2[addr] = max(0, round(c2 * (1 << cfg.w2))) if deg == 2 else 0
            t1[addr] = max(1, round(c1 * (1 << cfg.w1) - 0.25 * trunc2))
            off = cfg.c0_offsets[addr] if cfg.c0_offsets is not None else 0
            t0[addr] = max(1, round((c0 - 0.25 * trunc1 / (1 << cfg.wp)) * (1 << cfg.w0)) + off)
    return t0, t1, t2


def eval_dyadic_horner(
    n_p: int,
    cfg: DyadicHornerConfig,
    x_norm: np.ndarray,
    parity: np.ndarray,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> tuple[float, np.ndarray] | None:
    """Return `(max_rel_err, signed_rel_err_array)` or `None` on underflow."""
    frac_total = 2 * n_p + 1
    fb = cfg.frac_bits
    d_width = frac_total - fb
    t0, t1, t2 = fit_dyadic_horner_tables(n_p, cfg) if tables is None else tables
    idx = (x_norm >> d_width) & ((1 << fb) - 1)
    addr = (idx << 1) | parity

    c0 = np.asarray(t0, dtype=np.int64)[addr]
    c1 = np.asarray(t1, dtype=np.int64)[addr]
    if cfg.w2 > 0 and cfg.d2_bits > 0:
        c2 = np.asarray(t2, dtype=np.int64)[addr]
        r1 = c1 - _trunc_mul_dyadic_np(x_norm, d_width, cfg.d2_bits, fb, c2, cfg.w2, cfg.w1)
        if int(r1.min()) < 0:
            return None
    else:
        r1 = c1

    p1 = _trunc_mul_dyadic_np(x_norm, d_width, cfg.d1_bits, fb, r1, cfg.w1, cfg.wp)
    m_val = x_norm.astype(np.float64) / float(1 << frac_total)
    scale = np.where(parity == 0, 1.0 / math.sqrt(2.0), 1.0)
    exact = scale / np.sqrt(m_val)
    approx = c0.astype(np.float64) / float(1 << cfg.w0) - p1.astype(np.float64) / float(1 << cfg.wp)
    if not cfg.separate_c0 and int((c0 - p1).min()) < 0:
        return None
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), rel


def center_c0_per_interval(n_p: int, cfg: DyadicHornerConfig, x_norm: np.ndarray, parity: np.ndarray) -> DyadicHornerConfig | None:
    """Compute exact per-interval integer offset for `t0[addr]` (0 extra gates!)."""
    cfg0 = dataclasses.replace(cfg, c0_offsets=None)
    res = eval_dyadic_horner(n_p, cfg0, x_norm, parity)
    if res is None:
        return None
    _, rel = res
    frac_total = 2 * n_p + 1
    fb = cfg.frac_bits
    d_width = frac_total - fb
    addr = (((x_norm >> d_width) & ((1 << fb) - 1)) << 1) | parity
    m_val = x_norm.astype(np.float64) / float(1 << frac_total)
    scale = np.where(parity == 0, 1.0 / math.sqrt(2.0), 1.0)
    exact = scale / np.sqrt(m_val)
    abs_err = rel * exact * float(1 << cfg.w0)  # in units of 2^-w0

    n_total = 2 << fb
    offsets = [0] * n_total
    for a in range(n_total):
        mask = addr == a
        if mask.any():
            offsets[a] = round(-0.5 * (float(abs_err[mask].min()) + float(abs_err[mask].max())))
    return dataclasses.replace(cfg0, c0_offsets=tuple(offsets))


def build_dyadic_horner_circuit(
    n_p: int,
    cfg: DyadicHornerConfig,
    tables: tuple[list[int], list[int], list[int]] | None = None,
) -> km.Circuit:
    width = 2 * n_p + 2
    fb = cfg.frac_bits
    d_width = (2 * n_p + 1) - fb
    t0, t1, t2 = fit_dyadic_horner_tables(n_p, cfg) if tables is None else tables
    use_deg2 = cfg.w2 > 0 and cfg.d2_bits > 0 and max(t2) > 0

    c0_w = max(v.bit_length() for v in t0)
    c1_w = max(v.bit_length() for v in t1)
    c2_w = max(v.bit_length() for v in t2) if use_deg2 else 0
    dm1 = min(cfg.d1_bits, d_width)
    dm2 = min(cfg.d2_bits, d_width) if use_deg2 else 0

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

    def _add_shifted(subtract: bool, ctl: km.q, src: km.array, shift_e: int, tgt: km.array) -> None:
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
        if cfg.use_cuccaro:
            sc = b.alloc_qubits(k)
            b.init_and(ctl, sub_src, sc)
            pad = b.alloc_qubits(n - k) if n > k else None
            a_list = list(sc) + (list(pad) if pad is not None else [])
            cin = b.alloc_qubits(1)[0]
            if subtract:
                _cuccaro_isub(b, a_list, list(sub_tgt), cin)
            else:
                _cuccaro_iadd(b, a_list, list(sub_tgt), cin)
            b.free(cin)
            if pad is not None:
                b.free(pad)
            b.del_and(ctl, sub_src, sc)
            b.free(sc)
        elif k <= cfg.max_and_scratch and k < n:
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

    def _plan_growing_mul(dm: int, src_w: int, max_src: int, shift_base: int) -> tuple[int, list[tuple[int, int, int, int, int]]]:
        """Plan reverse-order `m = dm..1` accumulation steps `(m, j0, j1, low, cur_w)`."""
        steps: list[tuple[int, int, int, int, int]] = []
        running_max = 0
        for m in range(dm, 0, -1):
            e_sh = shift_base - m
            j0 = max(0, -e_sh)
            if j0 >= src_w:
                continue
            row_max = (max_src << e_sh) if e_sh >= 0 else (max_src >> -e_sh)
            if row_max == 0:
                continue
            running_max += row_max
            cur_w = max(1, running_max.bit_length())
            low = j0 + e_sh
            j1 = min(src_w, cur_w - e_sh)
            if j0 < j1:
                steps.append((m, j0, j1, low, cur_w))
        return max(1, running_max.bit_length()), steps

    def _run_growing_mul(inv: bool, src: km.array, acc: km.array, steps: list[tuple[int, int, int, int, int]], anc_budget: int) -> None:
        order = range(len(steps) - 1, -1, -1) if inv else range(len(steps))
        for i_s in order:
            m, j0, j1, low, cur_w = steps[i_s]
            sub_src = src[j0:j1]
            k = len(sub_src)
            tgt_w = cur_w - low
            ctl = x[d_width - m]
            if i_s == 0:
                if inv:
                    b.del_and(ctl, sub_src, acc[low : low + k])
                else:
                    b.init_and(ctl, sub_src, acc[low : low + k])
            elif 2 * tgt_w <= anc_budget:
                sc = b.alloc_qubits(tgt_w)
                b.init_and(ctl, sub_src, sc[:k])
                if inv:
                    b.isub(sc, target=acc[low:cur_w])
                else:
                    b.iadd(sc, target=acc[low:cur_w])
                b.del_and(ctl, sub_src, sc[:k])
                b.free(sc)
            else:
                if inv:
                    b.isub(sub_src, target=acc[low:cur_w], control=ctl)
                else:
                    b.iadd(sub_src, target=acc[low:cur_w], control=ctl)

    if cfg.separate_c0:
        p0 = b.alloc_qubits(c0_w)
        b.init_lookup(table=t0, address=addr, target=p0)
        _shift_and_phase(p0, cfg.w0, sign=+1)
        _safe_del(t0, p0)
        b.free(p0)

    def _sub_or_add_cuccaro(subtract: bool, small: km.array, big: km.array) -> None:
        """Low-ancilla `big -=/+ small` (1 carry ancilla instead of len(big)-1)."""
        pad_w = len(big) - len(small)
        pad = b.alloc_qubits(pad_w) if pad_w > 0 else None
        cin = b.alloc_qubits(1)[0]
        a_list = list(small) + (list(pad) if pad is not None else [])
        if subtract:
            _cuccaro_isub(b, a_list, list(big), cin)
        else:
            _cuccaro_iadd(b, a_list, list(big), cin)
        b.free(cin)
        if pad is not None:
            b.free(pad)

    r1 = b.alloc_qubits(c1_w)
    b.init_lookup(table=t1, address=addr, target=r1)
    tmp_w, tmp_steps = (0, [])
    if use_deg2:
        tmp_w, tmp_steps = _plan_growing_mul(dm2, c2_w, max(t2), cfg.w1 - cfg.w2 - fb)
        c2 = b.alloc_qubits(c2_w)
        b.init_lookup(table=t2, address=addr, target=c2)
        if tmp_steps:
            tmp = b.alloc_qubits(tmp_w)
            _run_growing_mul(False, c2, tmp, tmp_steps, tmp_w + cfg.max_and_scratch)
            _sub_or_add_cuccaro(True, tmp, r1)
            _run_growing_mul(True, c2, tmp, tmp_steps, tmp_w + cfg.max_and_scratch)
            b.free(tmp)
        _safe_del(t2, c2)
        b.free(c2)

    if cfg.separate_c0:
        p1_w, p1_steps = _plan_growing_mul(dm1, c1_w, max(t1), cfg.wp - cfg.w1 - fb)
        p1 = b.alloc_qubits(p1_w)
        _run_growing_mul(False, r1, p1, p1_steps, p1_w + cfg.max_and_scratch)
        _shift_and_phase(p1, cfg.wp, sign=-1)
        _run_growing_mul(True, r1, p1, p1_steps, p1_w + cfg.max_and_scratch)
        b.free(p1)
    else:
        assert cfg.w0 == cfg.wp
        p = b.alloc_qubits(c0_w)
        b.init_lookup(table=t0, address=addr, target=p)
        for m in range(1, dm1 + 1):
            _add_shifted(True, x[d_width - m], r1, cfg.wp - cfg.w1 - fb - m, p)
        _shift_and_phase(p, cfg.wp, sign=+1)
        for m in range(dm1, 0, -1):
            _add_shifted(False, x[d_width - m], r1, cfg.wp - cfg.w1 - fb - m, p)
        _safe_del(t0, p)
        b.free(p)

    if use_deg2:
        c2 = b.alloc_qubits(c2_w)
        b.init_lookup(table=t2, address=addr, target=c2)
        if tmp_steps:
            tmp = b.alloc_qubits(tmp_w)
            _run_growing_mul(False, c2, tmp, tmp_steps, tmp_w + cfg.max_and_scratch)
            _sub_or_add_cuccaro(False, tmp, r1)
            _run_growing_mul(True, c2, tmp, tmp_steps, tmp_w + cfg.max_and_scratch)
            b.free(tmp)
        _safe_del(t2, c2)
        b.free(c2)
    _safe_del(t1, r1)
    b.free(r1)

    _dyadic_barrel_normalize(b, True, x, e_reg)
    b.free(e_reg)
    return b.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build inv-004 dyadic QROM Horner circuit.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    args = parser.parse_args()
    d = json.loads(args.config.read_text())
    if d.get("c0_offsets") is not None:
        d["c0_offsets"] = tuple(int(v) for v in d["c0_offsets"])
    cfg = DyadicHornerConfig(**d)
    c = build_dyadic_horner_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(args.out), format="kmb")
    st = c.operation_statistics()
    print(f"Wrote {args.out}: Q={c.num_qubits}, T={st.num_toffoli_like:,}, t_like={st.num_t_like}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}")


if __name__ == "__main__":
    main()
