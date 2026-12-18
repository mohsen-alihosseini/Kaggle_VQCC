"""Reproducible Apache-2.0 generator for `inv-005`: In-Place Integer `isqrt` + 3-Term Taylor.

Inspired by the in-place `sqrt` decomposition idea (keeping every line of code 100% original
and Apache-2.0 compliant under Discussion #768065):

1. **Normalize `x` (`22` qubits)** to `x_norm = x * 2^(2s) in [2^20, 2^22)` via a 4-qubit
   binary barrel shifter (`s in 0..10`), so `1 / sqrt(x) = 2^(s - 10) * (1024 / sqrt(x_norm))`.
2. **In-place restoring integer square root (`22` -> `12 + 10 = 22` qubits, ~180 CCX!):**
   Transforms `x_norm` completely in place into:
     - `r_off = isqrt(x_norm) - 1024` (`10` qubits, `0..1023`, since `r in [1024, 2047]`)
     - `rem = x_norm - r^2` (`12` qubits, `0..4092`)
   At every step `k = 9..0`, `rem[12 + k]` becomes strictly `|0>` and is immediately freed,
   so `x_norm` consumes **zero** net extra qubits!
3. **3-term Taylor expansion (`3.90%` truncation error vs `2^-24` tolerance!):**
       1024 / sqrt(r^2 + rem)  ≈  t0(r) - rem * (b(r) - rem * c(r))
   where:
     - `t0(r) = 1024 / r` (`max = 1`): split `r_off = (i << 3) | j` (`i` = 7 bits = 128 QROM
       entries, `j` = ONLY 3 bits!), evaluated via degree-2 quadratic `a0(i) - j * (a1(i) - j * a2(i))`
       (only 3 + 3 = 6 tiny additions!).
     - `t12 = rem * (b(r) - rem * c(r))` (`max = 2^-10` — only ~16 bits wide!):
       - `b(r) = 512 / r^3` via `ki = 7` or `8` QROM + linear in `j` (only 2–3 bits!).
       - `c(r) = 384 / r^5` (`max t2 = 2^-19.4` — only ~7 bits wide!) via tiny QROM on top bits of `r`.
       - Both `t1` and `t2` combine into ONE compact `~16`-bit register `p1` (only 1 barrel shift!).
4. **Per-interval exact minimax centering** on `a0` / `t0` (0 extra gates).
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
from src.invsqrt.search import normalize_xs


@dataclasses.dataclass(frozen=True)
class IsqrtTaylorConfig:
    # t0(r) = 1024 / r using ki0 top bits of r_off (128 entries for ki0=7), kj0 = 10 - ki0 low bits
    ki0: int = 7
    w0: int = 27             # Fractional bits of t0 (a0)
    wa1: int = 27            # Fractional bits of a1 * j (in units of 2^-wa1)
    wa2: int = 27            # Fractional bits of a2 * j^2 (in units of 2^-wa2)
    # b(r) = 512 / r^3 using ki1 top bits of r_off (256 entries for ki1=8), kj1 = 10 - ki1 low bits
    ki1: int = 8
    wb: int = 38             # b(r) stored in units of 2^-wb (max b = 512/1024^3 = 2^-21, so ~17 bits)
    wb1: int = 44            # linear slope |b'(r)| stored in units of 2^-wb1
    # c(r) = 384 / r^5 using ki2 top bits of r_off (16 entries for ki2=4)
    ki2: int = 4
    rem2_bits: int = 5       # Top bits of rem used in rem * c(r) (rem is 12 bits)
    wc: int = 56             # c(r) stored in units of 2^-wc (max c = 384/1024^5 ~ 2^-41.4, so ~15 bits)
    # p1 = rem * b_eff in units of 2^-wp1 (max p1 = 2^-10, so wp1 - 10 bits!)
    wp1: int = 27
    separate_a0: bool = True # Phase a0 separately from -j*(a1 - j*a2)
    a0_chunks: int = 1       # 1 (Q~63) or 2 (Q~50)
    b_chunks: int = 2        # Split b_eff into 1 or 2 chunks when multiplying by rem? (Or keep 17-bit b_eff)
    a0_offsets: tuple[int, ...] | None = None


def _inplace_isqrt_22(builder: km.CircuitBuilder, inverse: bool, x: km.array) -> tuple[km.array, km.array]:
    """In-place reversible `x_norm (22 bits, in [2^20, 2^22)) -> (rem (12 bits), r_off (10 bits))`.

    Wait: on forward pass returns `(x[0:12], x[12:22])` where `x[0:12]` holds `rem = x_norm - r^2`
    and `x[12:22]` holds `r_off = r - 1024` (little-endian, so `x[12 + k] = r_k` for `k = 0..9`).
    Zero net extra qubits! Uses 1 temporary `trial` comparator borrow/flag per step (and frees `x[12+k]`).
    """
    assert len(x) == 22
    if not inverse:
        # Initial r = 1024 (r_10 = 1). Subtract 1024^2 = 2^20 from x[20:22].
        # x[20:22] is in {1, 2, 3} -> subtract 1 in place (1 CX + 1 X, 0 CCX!).
        builder.x(x[20])
        builder.cx(x[20], x[21])

        # Compute r_9 down to r_0.
        # At step k, rem lives in x[0 : 13 + k], and r_{k+1}..r_9 already live in x[13+k : 22].
        # We test rem[2k : 13 + k] >= trial, where trial = (1 << (11 - k)) + 2 * r_hi + 1
        # Wait: let's check bit positions of trial = 2 * r * 2^k + 2^(2k):
        #   r = 2^10 + sum_{j=k+1}^{9} r_j 2^j
        #   2 * r * 2^k + 2^(2k) = 2^(2k) * [ 2^(11 - k) + sum_{j=k+1}^{9} r_j 2^(j - k + 1) + 1 ]
        # Wait: trial_hi = 1 + 2 * (r_hi << 1) + 2^(11 - k) = [bit 0 = 1, bit 1 = 0, bit 2..10-k = r_{k+1..9}, bit 11-k = 1]!
        # Let's check k=9: trial = 2*1024*512 + 512^2 = 2^20 + 2^18 = 2^18 * (4 + 1) = 2^18 * (101_2).
        #   bit 0 = 1, bit 1 = 0, bit 2 = 1. (Matches: 11 - 9 = 2, no r_j bits!)
        # Let's check k=8: trial = 2*(1024 + 512*r_9)*256 + 256^2 = 2^16 * (8 + 4*r_9 + 1) = 2^16 * (1, r_9, 0, 1)_2.
        #   bit 0 = 1, bit 1 = 0, bit 2 = r_9, bit 3 = 1. (Matches: 11 - 8 = 3!)
        # Length of rem[2k : 13 + k] is 13 - k bits; trial_hi fits in 12 - k bits (MSB at 11 - k).
        for k in range(9, -1, -1):
            w_rem = 13 - k
            w_tri = 12 - k
            rem_slice = x[2 * k : 13 + k]
            # Equal-length trial_hi register (top bit stays |0> so flip_if_less_than matches len).
            tri = builder.alloc_qubits(w_rem)
            builder.x(tri[0])
            builder.x(tri[w_tri - 1])
            for j in range(k + 1, 10):
                builder.cx(x[12 + j], tri[j - k + 1])

            # Subtract tri from rem_slice in place (with borrow bit into r_k_tmp):
            # If rem_slice >= tri, borrow = 0 -> r_k = 1, keep subtracted rem_slice!
            # If rem_slice < tri,  borrow = 1 -> r_k = 0, add tri back!
            r_k_tmp = builder.alloc_qubits(1)[0]
            builder.flip_if_less_than(rem_slice, tri, target=r_k_tmp)
            builder.x(r_k_tmp)  # r_k_tmp = (rem_slice >= tri)
            builder.isub(tri, target=rem_slice, control=r_k_tmp)

            # Uncompute and free tri
            for j in range(k + 1, 10):
                builder.cx(x[12 + j], tri[j - k + 1])
            builder.x(tri[w_tri - 1])
            builder.x(tri[0])
            builder.free(tri)

            # Now x[12 + k] is GUARANTEED |0>! Swap r_k_tmp into x[12 + k] and free r_k_tmp!
            builder.swap(r_k_tmp, x[12 + k])
            builder.free(r_k_tmp)
    else:
        for k in range(10):
            w_rem = 13 - k
            w_tri = 12 - k
            r_k_tmp = builder.alloc_qubits(1)[0]
            builder.swap(r_k_tmp, x[12 + k])

            rem_slice = x[2 * k : 13 + k]
            tri = builder.alloc_qubits(w_rem)
            builder.x(tri[0])
            builder.x(tri[w_tri - 1])
            for j in range(k + 1, 10):
                builder.cx(x[12 + j], tri[j - k + 1])

            builder.iadd(tri, target=rem_slice, control=r_k_tmp)
            builder.x(r_k_tmp)
            builder.flip_if_less_than(rem_slice, tri, target=r_k_tmp)
            builder.free(r_k_tmp)

            for j in range(k + 1, 10):
                builder.cx(x[12 + j], tri[j - k + 1])
            builder.x(tri[w_tri - 1])
            builder.x(tri[0])
            builder.free(tri)

        builder.cx(x[20], x[21])
        builder.x(x[20])

    return x[0:12], x[12:22]


def fit_isqrt_tables(cfg: IsqrtTaylorConfig) -> dict[str, list[int]]:
    # t0(r) = 1024 / r on r = 1024 + (i << kj0) + j
    kj0 = 10 - cfg.ki0
    n0 = 1 << cfg.ki0
    step0 = 1 << kj0
    a0, a1, a2 = [0] * n0, [0] * n0, [0] * n0
    js0 = np.arange(step0, dtype=np.float64)
    for i in range(n0):
        r0 = 1024 + i * step0
        ys = 1024.0 / (r0 + js0)
        c = np.polyfit(js0, ys, 2)[::-1]  # [c0, c1, c2]
        off = cfg.a0_offsets[i] if cfg.a0_offsets is not None else 0
        a0[i] = max(1, round(float(c[0]) * (1 << cfg.w0)) + off)
        a1[i] = max(0, round(-float(c[1]) * (1 << cfg.wa1)))
        a2[i] = max(0, round(float(c[2]) * (1 << cfg.wa2)))

    # b(r) = 512 / r^3 on r = 1024 + (i << kj1) + j
    kj1 = 10 - cfg.ki1
    n1 = 1 << cfg.ki1
    step1 = 1 << kj1
    b0, b1 = [0] * n1, [0] * n1
    js1 = np.arange(step1, dtype=np.float64)
    for i in range(n1):
        r0 = 1024 + i * step1
        ys = 512.0 / (r0 + js1) ** 3
        c = np.polyfit(js1, ys, 1)[::-1]
        b0[i] = max(0, round(float(c[0]) * (1 << cfg.wb)))
        b1[i] = max(0, round(-float(c[1]) * (1 << cfg.wb1)))

    # c(r) = 384 / r^5 on r_off top ki2 bits
    kj2 = 10 - cfg.ki2
    n2 = 1 << cfg.ki2
    step2 = 1 << kj2
    c_tbl = [0] * n2
    for i in range(n2):
        r_mid = 1024 + i * step2 + 0.5 * (step2 - 1)
        c_tbl[i] = max(0, round((384.0 / r_mid**5) * (1 << cfg.wc)))

    return {"a0": a0, "a1": a1, "a2": a2, "b0": b0, "b1": b1, "c": c_tbl}


def eval_isqrt_taylor(cfg: IsqrtTaylorConfig, x_norm: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact max relative error matching `build_isqrt_taylor_circuit`."""
    r = np.floor(np.sqrt(x_norm.astype(np.float64))).astype(np.int64)
    rem = x_norm - r * r
    r_off = r - 1024
    tbls = fit_isqrt_tables(cfg)

    kj0 = 10 - cfg.ki0
    i0 = r_off >> kj0
    j0 = r_off & ((1 << kj0) - 1)
    a0 = np.asarray(tbls["a0"], dtype=np.int64)[i0]
    a1 = np.asarray(tbls["a1"], dtype=np.int64)[i0]
    a2 = np.asarray(tbls["a2"], dtype=np.int64)[i0]
    # Exact t0_corr = j0 * a1 - j0^2 * a2 (small integers!)
    t0_val = a0 / float(1 << cfg.w0) - (j0 * a1) / float(1 << cfg.wa1) + (j0 * j0 * a2) / float(1 << cfg.wa2)

    kj1 = 10 - cfg.ki1
    i1 = r_off >> kj1
    j1 = r_off & ((1 << kj1) - 1)
    b0 = np.asarray(tbls["b0"], dtype=np.int64)[i1]
    b1 = np.asarray(tbls["b1"], dtype=np.int64)[i1]
    # b_eff in units of 2^-wb: b0 - T(j1 * b1 >> (wb1 - wb))
    sh_b1 = cfg.wb - cfg.wb1  # <= 0
    b_corr = np.zeros_like(x_norm)
    for m in range(kj1):
        ctl = (j1 >> m) & 1
        e = sh_b1 + m
        b_corr += ctl * (b1 << e if e >= 0 else b1 >> -e)

    kj2 = 10 - cfg.ki2
    i2 = r_off >> kj2
    c_val = np.asarray(tbls["c"], dtype=np.int64)[i2]
    # rem_top = rem >> (12 - rem2_bits), weight 2^(12 - rem2_bits)
    rem_shift = 12 - cfg.rem2_bits
    c_corr = np.zeros_like(x_norm)
    for m in range(cfg.rem2_bits):
        ctl = (rem >> (rem_shift + m)) & 1
        e = cfg.wb - cfg.wc + rem_shift + m
        c_corr += ctl * (c_val << e if e >= 0 else c_val >> -e)

    b_eff = np.maximum(0, b0 - b_corr - c_corr)

    # p1 = T(rem * b_eff) in units of 2^-wp1
    p1 = np.zeros_like(x_norm)
    for m in range(12):
        ctl = (rem >> m) & 1
        e = cfg.wp1 - cfg.wb + m
        p1 += ctl * (b_eff << e if e >= 0 else b_eff >> -e)

    exact = 1024.0 / np.sqrt(x_norm.astype(np.float64))
    approx = t0_val - p1.astype(np.float64) / float(1 << cfg.wp1)
    rel = (approx - exact) / exact
    return float(np.max(np.abs(rel))), rel


def center_a0(cfg: IsqrtTaylorConfig, x_norm: np.ndarray) -> IsqrtTaylorConfig:
    cfg0 = dataclasses.replace(cfg, a0_offsets=None)
    _, rel = eval_isqrt_taylor(cfg0, x_norm)
    r = np.floor(np.sqrt(x_norm.astype(np.float64))).astype(np.int64)
    i0 = (r - 1024) >> (10 - cfg.ki0)
    exact = 1024.0 / np.sqrt(x_norm.astype(np.float64))
    abs_err = rel * exact * float(1 << cfg.w0)
    n0 = 1 << cfg.ki0
    offs = [0] * n0
    for i in range(n0):
        m = i0 == i
        if m.any():
            offs[i] = round(-0.5 * (float(abs_err[m].min()) + float(abs_err[m].max())))
    return dataclasses.replace(cfg0, a0_offsets=tuple(offs))


def build_isqrt_taylor_circuit(n_p: int, cfg: IsqrtTaylorConfig) -> km.Circuit:
    assert n_p == 10
    tbls = fit_isqrt_tables(cfg)
    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, name="x")
    s = b.alloc_qubits(4)
    _barrel_normalize(b, False, x, s)
    rem, r_off = _inplace_isqrt_22(b, False, x)

    def _safe_del(tbl: list[int], addr: km.array, tgt: km.array) -> None:
        if len(addr) <= 8:
            b.del_lookup(table=tbl, address=addr, target=tgt)
        else:
            b.init_lookup(table=tbl, address=addr, target=tgt)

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

    def _plan_and_run_mul(
        inv: bool,
        src: km.array,
        max_src: int,
        acc: km.array,
        bit_regs: list[tuple[km.q, int]],
        shift_base: int,
        anc_budget: int,
    ) -> None:
        # Build step plan in ascending shift order
        src_w = len(src)
        steps = []
        rmax = 0
        for bi, (bq, bw) in enumerate(bit_regs):
            e_sh = shift_base + bw
            j0 = max(0, -e_sh)
            if j0 >= src_w:
                continue
            rm = (max_src << e_sh) if e_sh >= 0 else (max_src >> -e_sh)
            if rm == 0:
                continue
            rmax += rm
            cur_w = min(len(acc), max(1, rmax.bit_length()))
            low = j0 + e_sh
            j1 = min(src_w, cur_w - e_sh)
            if j0 < j1:
                steps.append((bi, j0, j1, low, cur_w))
        order = range(len(steps) - 1, -1, -1) if inv else range(len(steps))
        for si in order:
            bi, j0, j1, low, cur_w = steps[si]
            sub_src = src[j0:j1]
            k = len(sub_src)
            tgt_w = cur_w - low
            ctl = bit_regs[bi][0]
            if si == 0:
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
            elif tgt_w == 1:
                b.ccx(ctl, sub_src[0], acc[low])
            else:
                if inv:
                    b.isub(sub_src, target=acc[low:cur_w], control=ctl)
                else:
                    b.iadd(sub_src, target=acc[low:cur_w], control=ctl)

    # --- Term 0a: +a0(i0) (128-entry QROM, optional 2-chunk split) ---
    kj0 = 10 - cfg.ki0
    i0_reg = r_off[kj0:]
    j0_reg = r_off[:kj0]
    a0_w = max(v.bit_length() for v in tbls["a0"])
    base_cw = a0_w // cfg.a0_chunks
    rem_cw = a0_w % cfg.a0_chunks
    cur = 0
    for ci in range(cfg.a0_chunks):
        cw = base_cw + (1 if ci < rem_cw else 0)
        sub_t = [(v >> cur) & ((1 << cw) - 1) for v in tbls["a0"]]
        if max(sub_t) > 0:
            p0 = b.alloc_qubits(max(v.bit_length() for v in sub_t))
            b.init_lookup(table=sub_t, address=i0_reg, target=p0)
            _shift_and_phase(p0, cfg.w0 - cur, sign=+1)
            _safe_del(sub_t, i0_reg, p0)
            b.free(p0)
        cur += cw

    # --- Term 0b: -j0 * a1(i0) (only kj0 = 3 additions!) ---
    max_a1 = max(tbls["a1"])
    a1_w = max(1, max_a1.bit_length())
    p_a1_w = max(1, (((1 << kj0) - 1) * max_a1).bit_length())
    a1 = b.alloc_qubits(a1_w)
    b.init_lookup(table=tbls["a1"], address=i0_reg, target=a1)
    p_a1 = b.alloc_qubits(p_a1_w)
    j0_bits = [(j0_reg[m], m) for m in range(kj0)]
    _plan_and_run_mul(False, a1, max_a1, p_a1, j0_bits, 0, p_a1_w)
    _shift_and_phase(p_a1, cfg.wa1, sign=-1)
    _plan_and_run_mul(True, a1, max_a1, p_a1, j0_bits, 0, p_a1_w)
    b.free(p_a1)
    _safe_del(tbls["a1"], i0_reg, a1)
    b.free(a1)

    # --- Term 0c: +j0^2 * a2(i0) (tiny! max j0^2 = 49, a2 ~ 8 bits!) ---
    max_a2 = max(tbls["a2"])
    if max_a2 > 0:
        a2_w = max(1, max_a2.bit_length())
        j2_tbl = [v * v for v in range(1 << kj0)]
        j2_w = max(1, max(j2_tbl).bit_length())
        j2 = b.alloc_qubits(j2_w)
        b.init_lookup(table=j2_tbl, address=j0_reg, target=j2)
        a2 = b.alloc_qubits(a2_w)
        b.init_lookup(table=tbls["a2"], address=i0_reg, target=a2)
        p_a2_w = max(1, (max(j2_tbl) * max_a2).bit_length())
        p_a2 = b.alloc_qubits(p_a2_w)
        j2_bits = [(j2[m], m) for m in range(j2_w)]
        _plan_and_run_mul(False, a2, max_a2, p_a2, j2_bits, 0, p_a2_w)
        _shift_and_phase(p_a2, cfg.wa2, sign=+1)
        _plan_and_run_mul(True, a2, max_a2, p_a2, j2_bits, 0, p_a2_w)
        b.free(p_a2)
        _safe_del(tbls["a2"], i0_reg, a2)
        b.free(a2)
        b.del_lookup(table=j2_tbl, address=j0_reg, target=j2)
        b.free(j2)

    # --- Term 1+2: -rem * (b0(i1) - j1 * b1(i1) - rem_top * c(i2)) ---
    kj1 = 10 - cfg.ki1
    i1_reg = r_off[kj1:]
    j1_reg = r_off[:kj1]
    kj2 = 10 - cfg.ki2
    i2_reg = r_off[kj2:]

    max_b0 = max(tbls["b0"])
    b_w = max(1, max_b0.bit_length())
    b_eff = b.alloc_qubits(b_w)
    b.init_lookup(table=tbls["b0"], address=i1_reg, target=b_eff)

    def _apply_b_corr(inv: bool) -> None:
        max_b1 = max(tbls["b1"])
        if kj1 > 0 and max_b1 > 0:
            b1_w = max(1, max_b1.bit_length())
            b1 = b.alloc_qubits(b1_w)
            b.init_lookup(table=tbls["b1"], address=i1_reg, target=b1)
            for m in (range(kj1 - 1, -1, -1) if inv else range(kj1)):
                e = cfg.wb - cfg.wb1 + m
                j0 = max(0, -e)
                low = j0 + e
                j1 = min(b1_w, b_w - e)
                if j0 < j1:
                    if inv:
                        b.iadd(b1[j0:j1], target=b_eff[low:], control=j1_reg[m])
                    else:
                        b.isub(b1[j0:j1], target=b_eff[low:], control=j1_reg[m])
            _safe_del(tbls["b1"], i1_reg, b1)
            b.free(b1)

        max_c = max(tbls["c"])
        if cfg.rem2_bits > 0 and max_c > 0:
            c_w = max(1, max_c.bit_length())
            c_reg = b.alloc_qubits(c_w)
            b.init_lookup(table=tbls["c"], address=i2_reg, target=c_reg)
            rem_shift = 12 - cfg.rem2_bits
            for m in (range(cfg.rem2_bits - 1, -1, -1) if inv else range(cfg.rem2_bits)):
                e = cfg.wb - cfg.wc + rem_shift + m
                j0 = max(0, -e)
                low = j0 + e
                j1 = min(c_w, b_w - e)
                if j0 < j1:
                    if inv:
                        b.iadd(c_reg[j0:j1], target=b_eff[low:], control=rem[rem_shift + m])
                    else:
                        b.isub(c_reg[j0:j1], target=b_eff[low:], control=rem[rem_shift + m])
            _safe_del(tbls["c"], i2_reg, c_reg)
            b.free(c_reg)

    _apply_b_corr(False)

    # Multiply rem (12 bits) by b_eff (~17 bits) into p1 (~17 bits!)
    p1_max = 0
    for m in range(12):
        e = cfg.wp1 - cfg.wb + m
        if e > -b_w:
            p1_max += (max_b0 << e) if e >= 0 else (max_b0 >> -e)
    p1_w = max(1, p1_max.bit_length())
    p1 = b.alloc_qubits(p1_w)
    rem_bits = [(rem[m], m) for m in range(12)]
    _plan_and_run_mul(False, b_eff, max_b0, p1, rem_bits, cfg.wp1 - cfg.wb, p1_w)
    _shift_and_phase(p1, cfg.wp1, sign=-1)
    _plan_and_run_mul(True, b_eff, max_b0, p1, rem_bits, cfg.wp1 - cfg.wb, p1_w)
    b.free(p1)

    _apply_b_corr(True)
    _safe_del(tbls["b0"], i1_reg, b_eff)
    b.free(b_eff)

    _inplace_isqrt_22(b, True, x)
    _barrel_normalize(b, True, x, s)
    b.free(s)
    return b.finish_circuit()
