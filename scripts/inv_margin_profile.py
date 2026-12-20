"""Per-x phase error of an invsqrt circuit and where the rotation-synthesis margin binds.

Simulates every x in [1, max_x] once (phases are outcome-independent for a correct circuit),
stores error(x) in 2^-64-turn units (errors.npy, int64) and prints, per octave [2^k, 2^(k+1)),
the smallest margin tol(x) - |error(x)| and the largest |error|/tol. The verifier prices every
rotation with eps proportional to min_x margin(x), so the octaves whose margins sit near the
global minimum are the ones an accuracy fix must target.

    python scripts/inv_margin_profile.py circuit.kmb [--out errors.npy]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing as mp
import os
from pathlib import Path

import kickmix as km
import numpy as np

from fast_verify_invsqrt import (  # noqa: E402
    ProblemSpecInvSqrt,
    from_bits,
    half_turns_to_units,
    reference_values,
    to_bits,
    validate_registers,
)

_S: dict = {}


def work(task):
    start, stop = task
    c, xr, w, bs, mx = _S["c"], _S["x"], _S["w"], _S["bs"], _S["mx"]
    sim = km.Simulator(batch_size=bs, debug_print=False, seed=start + 1)
    out = []
    for s in range(start, stop, bs):
        raw = np.arange(s, s + bs, dtype=np.uint64) + np.uint64(1)
        xs = np.where(raw <= np.uint64(mx), raw, np.uint64(1))
        sim.clear_for_shot()
        sim.write_across_shots(xr, to_bits(xs, w))
        sim.do(c)
        theta = np.array([half_turns_to_units(sim.read_shot_phase(i)) for i in range(bs)], dtype=np.uint64)
        err = (theta - _S["target"][xs - np.uint64(1)]).view(np.int64)
        n = int(min(bs, mx - s))
        out.append(err[:n].copy())
    return start, np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--out", type=Path, default=Path("errors.npy"))
    ap.add_argument("--max-x", type=int, default=None)
    args = ap.parse_args()
    spec = ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    mx = args.max_x or spec.max_x
    c = km.Circuit.from_file(str(args.circuit))
    xr, _ = validate_registers(c, spec)
    target, tol = reference_values(spec, np.arange(1, mx + 1, dtype=np.uint64))
    _S.update(c=c, x=xr, w=spec.width, bs=256, mx=mx, target=target)
    chunk = 256 * 64
    tasks = [(s, min(s + chunk, mx)) for s in range(0, mx, chunk)]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as pool:
        parts = sorted(pool.map(work, tasks), key=lambda t: t[0])
    err = np.concatenate([p for _, p in parts])
    np.save(args.out, err)
    tolf = tol.astype(np.float64)
    a = np.abs(err).astype(np.float64)
    margin = tolf - a
    M = margin.min()
    print(f"global min margin {M:.6e} units at x={int(np.argmin(margin)) + 1}; worst |err|/tol {np.max(a / tolf):.6f}")
    xs = np.arange(1, mx + 1)
    for k in range(0, 22):
        sel = (xs >= 2 ** k) & (xs < 2 ** (k + 1))
        if not sel.any():
            continue
        mk = margin[sel]
        i = int(np.argmin(mk))
        print(f"  octave 2^{k:2d}: min margin {mk[i]:.4e} (x={int(xs[sel][i])}, x{mk[i] / M:7.2f} of global) "
              f"max |err|/tol {np.max(a[sel] / tolf[sel]):.5f}  tol range {tolf[sel].min():.3e}..{tolf[sel].max():.3e}")
    order = np.argsort(margin)[:25]
    print("25 smallest margins:", [(int(i) + 1, round(float(margin[i] / M), 3)) for i in order])
    for f in (2, 4, 8):
        print(f"x with margin < {f} x global: {int(np.sum(margin < f * M))}")


if __name__ == "__main__":
    main()
