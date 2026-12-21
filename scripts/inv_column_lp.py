"""Can the invsqrt rotations act on better functions of x? LP column generation over qubit values.

The verifier prices each of the n_rot fine rotations at 0.56 log2(1/eps) + 5.3 T with
eps = pi * M / 2^64 / n_rot and M = min_x (tol(x) - |error(x)|): doubling M saves about
n_rot * 0.56 / 4 = 4.6 Toffoli-eq per shot. `invsqrt_angle_lp.py` already maximises M over the
33 angles with each rotation on its fixed qubit. Here a rotation may act on any qubit at any
(unconditioned) cut point of the circuit: Z_POW q a there adds a/2 turns times the qubit's value,
a deterministic function of x. Candidate columns are the values of every qubit at every cut point.

    maximise t  s.t.  |e(x) + F(x) D + G(x) c| <= tol(x) - t   (x in rows)

D: shifts of the existing angles, c: angles of added columns. Columns are priced with the LP duals
(|sum (y+ - y-) g(x)|) and added greedily; the M(k) curve says what k extra (or replacing)
rotations could buy. Rows: the x with the smallest current margins (cutting planes over them).

    python scripts/inv_column_lp.py circuit.kmb --errors err.npy [--rows 262144] [--stride 200] --save cols.npz
    python scripts/inv_column_lp.py circuit.kmb --errors err.npy --load cols.npz --drop-scan 3 --drop-max 8
    python scripts/inv_column_lp.py circuit.kmb --errors err.npy --load cols.npz --swap-brute 6

--drop-scan removes each rotation (finest first) and re-adds columns greedily; --swap-brute tries every
1-for-1 swap with subset-row LP upper bounds (exact LP for any bound above the current margin).
--all (one LP with every column free) is slow at 65k rows: run it on a small --rows set.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import multiprocessing as mp
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import kickmix as km
import numpy as np

VER = Path(__file__).resolve().parents[1] / "data" / "verifiers"
sys.path.insert(0, str(VER))
from invsqrt.verify_submission_invsqrt import (  # noqa: E402
    ProblemSpecInvSqrt,
    half_turns_to_units,
    reference_values,
    to_bits,
    validate_registers,
    z_pow_class,
)

_S: dict = {}


def worker(task):
    """Simulate the x list; return packed qubit values (n, ncut) uint64 and the final phase error."""
    xs_all, seed = task
    segs, allq, x_reg, target, width, B = _S["segs"], _S["allq"], _S["x_reg"], _S["target"], _S["width"], _S["B"]
    nq = len(allq)
    ncut = len(segs) - 1
    sim = km.Simulator(batch_size=B, debug_print=False, counting_operations=False, seed=seed)
    n = len(xs_all)
    vals = np.zeros((n, ncut), np.uint64)
    err = np.zeros(n, np.int64)
    w = (np.uint64(1) << np.arange(nq, dtype=np.uint64))
    for s in range(0, n, B):
        xs = xs_all[s:s + B]
        m = len(xs)
        if m < B:
            xs = np.concatenate([xs, np.ones(B - m, np.uint64)])
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, to_bits(xs, width))
        for c in range(ncut):
            sim.do(segs[c])
            bits = sim.read_across_shots(allq).astype(np.uint64)      # (nq, B)
            vals[s:s + m, c] = (bits * w[:, None]).sum(axis=0)[:m]
        sim.do(segs[ncut])
        theta = np.array([half_turns_to_units(sim.read_shot_phase(i)) for i in range(B)], dtype=np.uint64)
        err[s:s + m] = (theta - target[xs - np.uint64(1)]).view(np.int64)[:m]
    return vals, err


def lp_once(A, E, tol):
    """max t s.t. |E + A d| <= tol - t on these rows only (an upper bound on the margin over all x)."""
    from scipy.optimize import linprog
    SC = max(float(1 << 20), float(np.abs(E).max()) / 1024.0)
    n, nv = A.shape
    one = np.ones((n, 1))
    A_ub = np.vstack([np.hstack([A, one]), np.hstack([-A, one])])
    b_ub = np.concatenate([(tol - E) / SC, (tol + E) / SC])
    c = np.zeros(nv + 1)
    c[-1] = -1.0
    lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (nv + 1), method="highs")
    return lp.x[-1] * SC if lp.status == 0 else float("nan")


def swap_worker(task):
    """Upper bounds for dropping rotation j and adding each column in cs (subset rows)."""
    j, cs = task
    A0, E, tol, G = _S["swapA"][j], _S["swapE"][j], _S["swapT"][j], _S["swapG"][j]
    return [(j, c, lp_once(np.hstack([A0, G[:, [c]]]), E, tol)) for c in cs]


def run(xs, seed, workers, chunk=8192):
    tasks = [(xs[i:i + chunk], seed + i) for i in range(0, len(xs), chunk)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        res = list(pool.map(worker, tasks))
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--errors", type=Path, required=True, help="errors.npy from inv_margin_profile.py")
    ap.add_argument("--rows", type=int, default=1 << 18)
    ap.add_argument("--stride", type=int, default=200, help="cut every N lines (at condition depth 0)")
    ap.add_argument("--add", type=int, default=40, help="columns to add greedily")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--load", type=Path, default=None, help="reuse a --save file instead of simulating")
    ap.add_argument("--drop-scan", type=int, default=0, help="drop each rotation, add up to N columns")
    ap.add_argument("--all", action="store_true", help="one LP with every candidate column free")
    ap.add_argument("--drop-max", type=int, default=0, help="drop-scan only the N finest rotations")
    ap.add_argument("--swap-brute", type=int, default=0, help="try every 1-for-1 swap for the N finest rotations")
    args = ap.parse_args()
    t0 = time.perf_counter()
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    circ = km.Circuit.from_file(str(args.circuit))
    x_reg, _ = validate_registers(circ, spec)
    nq = circ.num_qubits
    lines = str(circ).splitlines()
    tun, depth_at = [], []
    depth = 0
    for i, ln in enumerate(lines):
        depth_at.append(depth)
        t = ln.split()
        if t and t[0] == "PUSH_CONDITION":
            depth += 1
        elif t and t[0] == "POP_CONDITION":
            depth -= 1
        if t and t[0] == "Z_POW" and "if" not in t and z_pow_class(Fraction(t[2])) == "rotation":
            tun.append(i)
    target, tol = reference_values(spec, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    err_all = np.load(args.errors)
    marg = tol.astype(np.int64) - np.abs(err_all)
    M0 = int(marg.min())
    if args.load:
        z = np.load(args.load)
        rows_x, V, E, diff = z["rows_x"], z["V"], z["E"], z["diff"]
        cuts, tun, rot_q = z["cuts"].tolist(), z["tun"].tolist(), z["rot_q"].tolist()
        rot_cut = [cuts.index(i) for i in tun]
        print(f"loaded {args.load}: {len(rows_x)} rows, {len(cuts)} cuts", flush=True)
    else:
        cuts = sorted(set(tun) | {i for i in range(0, len(lines), args.stride) if depth_at[i] == 0} - {0})
        rot_cut = [cuts.index(i) for i in tun]
        rot_q = [int(lines[i].split()[1][1:]) for i in tun]
        bounds = [0] + cuts + [len(lines)]
        segs = [km.Circuit("\n".join(lines[bounds[k]:bounds[k + 1]]) + "\n") for k in range(len(bounds) - 1)]
        _S.update(segs=segs, allq=km.array([km.q(q) for q in range(nq)]), x_reg=x_reg, target=target,
                  width=spec.width, B=256)
        rows_x = np.sort(np.argsort(marg)[: args.rows]).astype(np.uint64) + np.uint64(1)
        print(f"{len(tun)} rotations, {len(cuts)} cuts, {nq} qubits; rows {len(rows_x)} "
              f"(margin <= {marg[rows_x.astype(np.int64) - 1].max() / M0:.2f} x global {M0})", flush=True)
        workers = os.cpu_count() or 1
        V, E = run(rows_x, 7, workers)
        print(f"simulated rows in {time.perf_counter() - t0:.0f}s", flush=True)
        assert np.array_equal(E, err_all[rows_x.astype(np.int64) - 1]), "phase error differs from errors.npy"
        # determinism: second seed on a sample
        samp = rows_x[:: 16]
        V2, _ = run(samp, 1_000_003, workers)
        diff = np.bitwise_or.reduce(V[:: 16] ^ V2, axis=0)          # per cut: qubits that ever differ
    # candidate columns: (cut, qubit) deterministic and not constant over rows
    nr = len(rows_x)
    cols, keys, seen = [], [], {}
    for c in range(len(cuts)):
        for q in range(nq):
            if (int(diff[c]) >> q) & 1:
                continue
            col = ((V[:, c] >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
            if col.all() or not col.any():
                continue
            h = hash(np.packbits(col).tobytes())
            if h in seen:
                continue
            seen[h] = len(cols)
            cols.append(col)
            keys.append((c, q))
    G = np.array(cols, np.uint8).T                                   # (nr, ncols)
    F = np.array([((V[:, rot_cut[j]] >> np.uint64(rot_q[j])) & np.uint64(1)).astype(np.uint8)
                  for j in range(len(tun))]).T
    print(f"{G.shape[1]} distinct deterministic candidate columns", flush=True)
    if args.save:
        np.savez(args.save, rows_x=rows_x, V=V, E=E, cuts=np.array(cuts), tun=np.array(tun),
                            rot_q=np.array(rot_q), diff=diff)

    from scipy.optimize import linprog
    E0 = E
    tol_r = tol[rows_x.astype(np.int64) - 1].astype(np.int64)

    def solve(colsel, init=8192, add=4096, Fx=None, Ex=None):
        """Max-margin LP over D (existing) + selected new columns, cutting planes over the rows."""
        Fx = F if Fx is None else Fx
        E = E0 if Ex is None else Ex
        A_all = np.hstack([Fx, G[:, colsel]]).astype(np.float64) if colsel else Fx.astype(np.float64)
        nv = A_all.shape[1]
        m0 = tol_r - np.abs(E)
        SC = max(float(1 << 20), float(np.abs(E).max()) / 1024.0)
        rows = set(np.argsort(m0)[:init].tolist())
        for it in range(80):
            idx = np.array(sorted(rows))
            A = A_all[idx]
            one = np.ones((len(idx), 1))
            A_ub = np.vstack([np.hstack([A, one]), np.hstack([-A, one])])
            b_ub = np.concatenate([(tol_r[idx] - E[idx]) / SC, (tol_r[idx] + E[idx]) / SC])
            c = np.zeros(nv + 1)
            c[-1] = -1.0
            bnd = [(None, None)] * (nv + 1)
            lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnd, method="highs")
            if lp.status != 0:                                      # retry without presolve, then IPM
                lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnd, method="highs-ds",
                             options={"presolve": False})
            if lp.status != 0:
                lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnd, method="highs-ipm")
            if lp.status != 0:
                raise SystemExit(f"LP failed: {lp.message}")
            d = lp.x[:nv] * SC
            m = tol_r - np.abs(E + A_all @ d)
            Mn = float(m.min())
            if Mn >= lp.x[-1] * SC - max(1e3, 1e-9 * SC):
                yd = np.zeros(nr)
                du = -lp.ineqlin.marginals
                yd[idx] = du[: len(idx)] - du[len(idx):]
                return Mn, d, yd
            new = [i for i in np.argsort(m)[: 4 * add].tolist() if i not in rows][:add]
            rows.update(new)
        raise SystemExit("cutting planes did not converge")

    if args.swap_brute:
        # Every 1-for-1 swap for the N finest rotations: drop j, add any one candidate column.
        ang = [Fraction(lines[i].split()[2]) % 2 for i in tun]
        ang = [a - 2 if a >= 1 else a for a in ang]
        a_units = [int(round(a * (1 << 63))) for a in ang]
        n33 = len(tun)
        fine = sorted(range(n33), key=lambda j: abs(ang[j]))[: args.swap_brute]
        sub = {}
        for j in fine:
            Ej = E0 - a_units[j] * F[:, j].astype(np.int64)
            m_cur, m_drop = tol_r - np.abs(E0), tol_r - np.abs(Ej)
            idx = np.union1d(np.argsort(m_cur)[:2048], np.argsort(m_drop)[:2048])
            sub[j] = idx
            _S.setdefault("swapA", {})[j] = np.delete(F, j, axis=1)[idx].astype(np.float64)
            _S.setdefault("swapE", {})[j] = Ej[idx].astype(np.float64)
            _S.setdefault("swapT", {})[j] = tol_r[idx].astype(np.float64)
            _S.setdefault("swapG", {})[j] = G[idx].astype(np.float64)
        ncol = G.shape[1]
        tasks = [(j, list(range(k, min(k + 64, ncol)))) for j in fine for k in range(0, ncol, 64)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count(),
                                                    mp_context=mp.get_context("fork")) as pool:
            res = [r for part in pool.map(swap_worker, tasks) for r in part]
        print(f"subset upper bounds for {len(fine)} rotations x {ncol} columns in "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
        for j in fine:
            ub = sorted(((m, c) for jj, c, m in res if jj == j and m == m), reverse=True)
            own = [m for m, c in ub if keys[c] == (rot_cut[j], rot_q[j])]
            top = [(m, c) for m, c in ub[:5]]
            line = (f"r{j:2d} ({float(ang[j]) / 2:+.2e} turns, q{rot_q[j]}): best UB x{ub[0][0] / M0:.4f}, "
                    f"own column UB x{own[0] / M0 if own else float('nan'):.4f}, "
                    f"{sum(m > M0 * 1.0001 for m, _ in ub)} columns with UB > x1.0001")
            exact = []
            for m, c in top:
                if m > M0 * 1.0001:
                    Me, _, _ = solve([c], Fx=np.delete(F, j, axis=1), Ex=E0 - a_units[j] * F[:, j].astype(np.int64))
                    exact.append(f"cut {keys[c][0]} q{keys[c][1]} UB x{m / M0:.4f} -> exact x{Me / M0:.4f}")
            print(line + ("; " + "; ".join(exact) if exact else ""), flush=True)
        return

    if args.drop_scan:
        ang = [Fraction(lines[i].split()[2]) % 2 for i in tun]
        ang = [a - 2 if a >= 1 else a for a in ang]
        a_units = [int(round(a * (1 << 63))) for a in ang]
        n33 = len(tun)
        order = sorted(range(n33), key=lambda j: abs(ang[j]))[: args.drop_max or n33]
        for j in order:
            Ej = E0 - a_units[j] * F[:, j].astype(np.int64)
            Fj = np.delete(F, j, axis=1)
            sel = []
            out = []
            for k in range(args.drop_scan):
                M, d, yd = solve(sel, Fx=Fj, Ex=Ej)
                out.append(M)
                nz = np.flatnonzero(np.abs(yd) > 1e-12)
                score = np.abs(yd[nz] @ G[nz].astype(np.float64))
                score[sel] = -1
                sel.append(int(np.argmax(score)))
            M, d, yd = solve(sel, Fx=Fj, Ex=Ej)
            out.append(M)
            gains = [n33 * 0.56 * math.log2(m / M0) / 4 if m > 0 else float("-inf") for m in out]
            print(f"drop {j:2d} (line {tun[j] + 1}, q{rot_q[j]}, {float(ang[j]) / 2:+.2e} turns): "
                  + "  ".join(f"+{k}: M x{m / M0:.3f}" for k, m in enumerate(out))
                  + f"   | swap 1-for-1 gain {gains[1]:+.2f}, drop1 add2 net "
                  f"{(gains[2] if len(gains) > 2 else float('nan')) - 7.15:+.2f}", flush=True)
        return

    M, d, yd = solve([])
    print(f"LP over existing angles on rows: M = {M:.6g} (global current {M0}); "
          f"x{M / M0:.3f}", flush=True)
    n33 = len(tun)
    if args.all:
        ang = [Fraction(lines[i].split()[2]) % 2 for i in tun]
        a_units = np.array([int(round((a - 2 if a >= 1 else a) * (1 << 63))) for a in ang], float)
        M, d, yd = solve(list(range(G.shape[1])))
        new = d[n33:]
        for thr in (1.0, 1 << 10, 1 << 20):
            keep = np.flatnonzero(np.abs(new) > thr)
            kept = int(np.sum(np.abs(a_units + d[:n33]) > thr))
            n = kept + len(keep)
            cost = (n * (0.56 * math.log2(max(n, 1) * 2**64 / (math.pi * M)) + 5.3)
                    - n33 * (0.56 * math.log2(n33 * 2**64 / (math.pi * M0)) + 5.3)) / 4
            print(f"  |angle| > 2^{math.log2(thr):.0f}: {kept}/{n33} old + {len(keep)} new = {n} rotations"
                  f" at M x{M / M0:.3f}: {-cost:+.2f} Toffoli-eq/shot", flush=True)
        order = np.argsort(-np.abs(new))[:15]
        print("  M(all columns free) = {:.6g} (x{:.3f}); biggest new angles: ".format(M, M / M0)
              + ", ".join(f"cut {keys[i][0]} (line {cuts[keys[i][0]] + 1}) q{keys[i][1]} "
                          f"{new[i] / 2**64:+.2e} turns" for i in order), flush=True)
        return
    sel = []
    for k in range(args.add):
        nz = np.flatnonzero(np.abs(yd) > 1e-12)
        score = np.abs(yd[nz] @ G[nz].astype(np.float64))
        score[sel] = -1
        best = int(np.argmax(score))
        sel.append(best)
        M, d, yd = solve(sel)
        c, q = keys[best]
        gain_rep = n33 * 0.56 * math.log2(M / M0) / 4
        n = n33 + len(sel)
        cost_add = (n * (0.56 * math.log2(n * 2**64 / (math.pi * M)) + 5.3)
                    - n33 * (0.56 * math.log2(n33 * 2**64 / (math.pi * M0)) + 5.3)) / 4
        print(f"+col {k + 1:2d}: cut {c} (line {cuts[c] + 1}) q{q}  price {score[best]:.3g}  M = {M:.6g} "
              f"(x{M / M0:.3f})  if added: {-cost_add:+.2f} Toffoli-eq/shot; "
              f"replacement bound: {gain_rep:+.2f}", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
