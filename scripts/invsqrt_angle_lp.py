"""Re-tune the non-Clifford Z_POW angles of an invsqrt circuit to maximise the verifier's min margin.

The official cost charges each non-Clifford rotation `0.56 log2(1/eps) + 5.3` T with
`eps = pi * M / 2^64 / n_rot`, where `M = min_x (tol(x) - |error(x)|)` in 2^-64-turn units. A
tunable gate `Z_POW q a` adds `a/2` turns whenever q = 1 (`f_j(x)`), so shifting angle j by
`D_j * 2^-63` half-turns shifts error(x) by exactly `sum_j D_j f_j(x)` units. We solve

    maximise t  subject to  |e0(x) + F(x) D| <= tol(x) - t   for every x in [1, max_x]

as an LP (HiGHS) by cutting planes, then rewrite the angles (exact dyadic decimals) and check every
x again in exact integer arithmetic. Gate firing bits f_j(x) and the baseline error e0(x) come from
kickmix itself (the circuit is cut just before each tunable gate), so the semantics are the
official simulator's. A second HMR seed on a sample of x checks that f_j and e0 are deterministic.

    python scripts/invsqrt_angle_lp.py circuit.kmb --out new.kmb [--report lp.json] [--max-x N]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import kickmix as km
import numpy as np

COMP = os.environ.get("VQCC_COMP")
VER = Path(COMP) / "verifiers" if COMP else Path(__file__).resolve().parents[1] / "data" / "verifiers"
sys.path.insert(0, str(VER))
from invsqrt.verify_submission_invsqrt import (  # noqa: E402
    ProblemSpecInvSqrt,
    from_bits,
    half_turns_to_units,
    reference_values,
    to_bits,
    validate_registers,
    z_pow_class,
)

_S: dict = {}


def frac_to_dec(fr: Fraction) -> str:
    """Exact decimal string of a dyadic rational."""
    n, d = fr.numerator, fr.denominator
    k = d.bit_length() - 1
    if d != 1 << k:
        raise ValueError(f"not dyadic: {fr}")
    digits = abs(n) * 5**k
    s = str(digits).rjust(k + 1, "0")
    out = (s[:-k] + "." + s[-k:]).rstrip("0").rstrip(".") if k else s
    return ("-" if n < 0 else "") + out


def worker(task):
    start, stop, seed = task
    segs, qarr, x_reg = _S["segs"], _S["qarr"], _S["x_reg"]
    target, width, max_x, B = _S["target"], _S["width"], _S["max_x"], _S["B"]
    J = len(qarr)
    sim = km.Simulator(batch_size=B, debug_print=False, counting_operations=False, seed=seed)
    n = stop - start
    npad = -(-n // B) * B
    e0 = np.empty(npad, np.int64)
    F = np.empty((npad, J), np.uint8)
    for s in range(start, start + npad, B):
        raw = np.arange(s, s + B, dtype=np.uint64) + np.uint64(1)
        xs = np.where(raw <= np.uint64(max_x), raw, np.uint64(1))
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, to_bits(xs, width))
        o = s - start
        for j in range(J):
            sim.do(segs[j])
            F[o:o + B, j] = sim.read_across_shots(qarr[j])[0]
        sim.do(segs[J])
        if not np.array_equal(from_bits(sim.read_across_shots(x_reg)), xs):
            raise AssertionError(f"x not restored near x={s + 1}")
        theta = np.array([half_turns_to_units(sim.read_shot_phase(i)) for i in range(B)], dtype=np.uint64)
        e0[o:o + B] = (theta - target[xs - np.uint64(1)]).view(np.int64)
    return start, e0[:n], F[:n]


def simulate(tasks, workers):
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(worker, tasks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=Path("angle_lp.json"))
    ap.add_argument("--max-x", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--init", type=int, default=8192, help="initial LP rows (smallest margins)")
    ap.add_argument("--add", type=int, default=4096, help="rows added per cutting-plane round")
    ap.add_argument("--check-every", type=int, default=16, help="second-seed check on 1 of N chunks")
    ap.add_argument("--drop-scan", action="store_true", help="also LP each case with one rotation removed")
    args = ap.parse_args()
    t0 = time.perf_counter()

    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    max_x = args.max_x or spec.max_x
    circ = km.Circuit.from_file(str(args.circuit))
    x_reg, _ = validate_registers(circ, spec)
    lines = str(circ).splitlines()
    tun = []
    for i, ln in enumerate(lines):
        t = ln.split()
        if t and t[0] == "Z_POW" and "if" not in t and z_pow_class(Fraction(t[2])) == "rotation":
            tun.append(i)
    depth = 0
    for i, ln in enumerate(lines):
        t = ln.split()
        if t and t[0] == "PUSH_CONDITION":
            depth += 1
        elif t and t[0] == "POP_CONDITION":
            depth -= 1
        elif i in tun and depth:
            raise SystemExit(f"tunable gate at line {i + 1} is inside a condition block")
    J = len(tun)
    qs = [int(lines[i].split()[1][1:]) for i in tun]
    angles = [Fraction(lines[i].split()[2]) for i in tun]
    cuts = [0] + tun + [len(lines)]
    segs = [km.Circuit("\n".join(lines[cuts[k]:cuts[k + 1]]) + "\n") for k in range(J + 1)]
    target, tol = reference_values(spec, np.arange(1, max_x + 1, dtype=np.uint64))
    _S.update(segs=segs, qarr=[km.array([km.q(q)]) for q in qs], x_reg=x_reg, target=target,
              width=spec.width, max_x=max_x, B=args.batch_size)
    print(f"{J} tunable rotations on qubits {sorted(set(qs))}; max_x={max_x}", flush=True)

    chunk = 64 * args.batch_size
    starts = list(range(0, max_x, chunk))
    workers = os.cpu_count() or 1
    res = simulate([(s, min(s + chunk, max_x), args.seed + k) for k, s in enumerate(starts)], workers)
    e0 = np.empty(max_x, np.int64)
    F = np.empty((max_x, J), np.uint8)
    for s, e, f in res:
        e0[s:s + len(e)] = e
        F[s:s + len(e)] = f
    print(f"baseline simulated in {time.perf_counter() - t0:.0f}s", flush=True)

    sample = starts[:: args.check_every]
    res2 = simulate([(s, min(s + chunk, max_x), 10_000_019 + k) for k, s in enumerate(sample)], workers)
    mism_e = sum(int((e0[s:s + len(e)] != e).sum()) for s, e, _ in res2)
    mism_f = sum(int((F[s:s + len(e)] != f).sum()) for s, e, f in res2)
    nchk = sum(len(e) for _, e, _ in res2)
    print(f"second-seed check on {nchk} x: error mismatches {mism_e}, firing mismatches {mism_f}", flush=True)

    tol_i = tol.astype(np.int64)
    marg0 = tol_i - np.abs(e0)
    M0 = int(marg0.min())
    print(f"baseline min margin {M0} units at x={int(np.argmin(marg0)) + 1}; "
          f"always-on gates {[j for j in range(J) if F[:, j].all()]}", flush=True)
    always_off = [j for j in range(J) if not F[:, j].any()]

    from scipy.optimize import linprog

    SC = float(1 << 20)
    Fi = F.astype(np.int64)

    def lp_max_margin(fixed: dict[int, int], quiet: bool = False):
        """Max min-margin over the free angles, with D_j fixed for j in `fixed`."""
        free = [j for j in range(J) if j not in fixed and j not in always_off]
        base = e0 + (Fi[:, list(fixed)] @ np.array(list(fixed.values()), np.int64) if fixed else 0)
        m0 = tol_i - np.abs(base)
        rows = set(np.argsort(m0)[: args.init].tolist())
        Ff = F[:, free].astype(np.float64)
        best = (int(m0.min()), np.zeros(J, np.int64))
        for it in range(60):
            idx = np.array(sorted(rows))
            A = Ff[idx]
            ones = np.ones((len(idx), 1))
            A_ub = np.vstack([np.hstack([A, ones]), np.hstack([-A, ones])])
            b_ub = np.concatenate([(tol_i[idx] - base[idx]) / SC, (tol_i[idx] + base[idx]) / SC])
            c = np.zeros(len(free) + 1)
            c[-1] = -1.0
            bnds = [(-(2.0**42) / SC, (2.0**42) / SC)] * len(free) + [(None, None)]
            lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
            if lp.status != 0:
                raise SystemExit(f"LP failed: {lp.message}")
            Dn = np.zeros(J, np.int64)
            Dn[free] = np.rint(lp.x[: len(free)] * SC).astype(np.int64)
            for j, v in fixed.items():
                Dn[j] = v
            m = tol_i - np.abs(e0 + Fi @ Dn)
            Mn = int(m.min())
            if not quiet:
                print(f"iter {it}: rows {len(idx)}  LP t={lp.x[-1] * SC:.6g}  exact min margin {Mn}", flush=True)
            if Mn > best[0]:
                best = (Mn, Dn.copy())
            if Mn >= lp.x[-1] * SC - 2 * J:
                break
            new = [i for i in np.argsort(m)[: 4 * args.add].tolist() if i not in rows][: args.add]
            if not new:
                break
            rows.update(new)
        return best

    best = lp_max_margin({})
    if args.drop_scan:
        def rot_t(M, nr):
            return nr * (0.56 * math.log2(1 / (math.pi * M / 2**64 / nr)) + 5.3) if M > 0 else float("inf")
        base_t = rot_t(best[0], J)
        scan = []
        drop_best = (0.0, None, None, None)
        for j in range(J):
            small = Fraction(angles[j]) % 2
            if small >= 1:
                small -= 2
            dj = -small * (1 << 63)
            if dj.denominator != 1:
                dj = round(dj)
            Mj, Dj = lp_max_margin({j: int(dj)}, quiet=True)
            gain = (base_t - rot_t(Mj, J - 1)) / 4 if Mj > 0 else float("-inf")
            if gain > drop_best[0]:
                drop_best = (gain, j, Mj, Dj)
            scan.append({"j": j, "line": tun[j] + 1, "qubit": qs[j], "angle_turns": float(small) / 2,
                         "fires": int(F[:, j].sum()), "margin": Mj, "toffoli_eq_gain": gain})
            print(f"drop {j:2d} (line {tun[j] + 1}, q{qs[j]}, {float(small) / 2:+.3e} turns): "
                  f"margin {Mj}  net Toffoli-eq gain {gain:+.3f}", flush=True)
        Path(args.report).with_suffix(".drop.json").write_text(json.dumps(scan, indent=1))
        gain, jb, Mb, Db = drop_best
        if jb is not None:
            out_lines = list(lines)
            for j, i in enumerate(tun):
                if j == jb:
                    out_lines[i] = None
                    continue
                a = (angles[j] + Fraction(int(Db[j]), 1 << 63)) % 2
                if z_pow_class(a) != "rotation":
                    raise SystemExit(f"angle {j} became {z_pow_class(a)}")
                out_lines[i] = f"Z_POW {lines[i].split()[1]} {frac_to_dec(a)}"
            dpath = args.out.with_name(args.out.stem + f"_drop{jb}" + args.out.suffix)
            km.Circuit("\n".join(x for x in out_lines if x is not None) + "\n").to_file(
                str(dpath), format="kmb" if dpath.suffix == ".kmb" else "kmx")
            print(f"best drop: rotation {jb} (line {tun[jb] + 1}), margin {Mb}, "
                  f"net Toffoli-eq gain {gain:+.3f} -> wrote {dpath}", flush=True)
        else:
            print("no single rotation can be dropped at a net gain", flush=True)

    M1, D = best
    n_rot = J
    gain_t = n_rot * 0.56 * math.log2(M1 / M0) if M1 > 0 else float("nan")
    new_angles = [(angles[j] + Fraction(int(D[j]), 1 << 63)) % 2 for j in range(J)]
    for j, i in enumerate(tun):
        t = lines[i].split()
        if z_pow_class(new_angles[j]) != "rotation":
            raise SystemExit(f"angle {j} became {z_pow_class(new_angles[j])}")
        lines[i] = f"Z_POW {t[1]} {frac_to_dec(new_angles[j])}"
    new = km.Circuit("\n".join(lines) + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new.to_file(str(args.out), format="kmb" if args.out.suffix == ".kmb" else "kmx")

    check = km.Circuit.from_file(str(args.out))
    back = [ln for ln in str(check).splitlines() if ln.startswith("Z_POW")]
    got = [Fraction(ln.split()[2]) for ln in back if "if" not in ln and z_pow_class(Fraction(ln.split()[2])) == "rotation"]
    exact = got == new_angles
    report = {
        "circuit": str(args.circuit), "out": str(args.out), "tunable": J, "max_x": max_x,
        "baseline_min_margin": M0, "new_min_margin": M1, "margin_ratio": M1 / M0,
        "eps_old": math.pi * M0 / 2**64 / n_rot, "eps_new": math.pi * M1 / 2**64 / n_rot,
        "t_saved_per_shot": gain_t, "toffoli_eq_saved": gain_t / 4,
        "second_seed_mismatch": {"error": mism_e, "firing": mism_f, "checked": nchk},
        "angles_roundtrip_exact": exact, "D_units": D.tolist(),
        "new_angles": [frac_to_dec(a) for a in new_angles], "seconds": time.perf_counter() - t0,
    }
    args.report.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("D_units", "new_angles")}, indent=1))


if __name__ == "__main__":
    main()
