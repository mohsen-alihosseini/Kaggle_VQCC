"""Can every peak step be freed with a free (CX-only) rebuild? (invsqrt, own analysis)

Combines the occupancy map with the per-step affine structure: wire q can be parked across peak
step t at no Toffoli cost when

  * q is occupied at t and untouched there (so the window is (prev_touch, next_touch)),
  * and its value is affine in the other wires at some step e' with t < e' <= next_touch(q, t),
    where the rebuild (CX gates) and the `Z q if b` repair are placed.

A wire that holds identically zero is trivially affine and is excluded by the occupancy test.

    python inv_free_cover.py circuit.kmx [--n 4096]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import load_lines, parse  # noqa: E402
from inv_wire_map import reads_writes, stratified  # noqa: E402
from inv_park_cost import ZeroHMR  # noqa: E402
from inv_affine_steps import kernel_support  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    nsteps = len(lines)
    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq = st.nq
    ALLM = (1 << (st.nwords * 64)) - 1

    nonzero = np.zeros((nsteps + 1, nq), dtype=bool)
    affine = np.zeros((nsteps + 1, nq), dtype=bool)
    written = np.zeros(nsteps + 1, dtype=bool)

    def snap(step):
        vals = [int.from_bytes(st.q[i].tobytes(), "little") for i in range(nq)]
        for i, v in enumerate(vals):
            nonzero[step, i] = v != 0
        sup = kernel_support([ALLM] + vals)
        for i in range(nq):
            affine[step, i] = bool(sup >> (i + 1) & 1)
        written[step] = True

    st.run(lambda step, op, qs, m, state: snap(step))
    snap(nsteps)
    for step in range(1, nsteps + 1):
        if not written[step]:
            nonzero[step], affine[step] = nonzero[step - 1], affine[step - 1]

    # structural liveness
    needed = np.zeros((nsteps + 1, nq), dtype=bool)
    cur = np.zeros(nq, dtype=bool)
    for step in range(nsteps - 1, -1, -1):
        op, toks, qs, cond = parse(lines[step])
        if op == "HMR":
            cur[qs[0]] = False
        else:
            for q in reads_writes(op, qs)[0]:
                cur[q] = True
        needed[step] = cur
    occ = nonzero[:nsteps] & needed[:nsteps]
    count = occ.sum(axis=1)
    peak = int(count.max())
    print(f"peak {peak} at {int((count == peak).sum())} steps (HMR outcomes forced to 0)")

    # next touch per wire
    touch = collections.defaultdict(set)
    for step, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        for q in set(qs):
            touch[q].add(step)
    nxt = np.full((nsteps + 1, nq), nsteps, dtype=np.int64)
    for q in range(nq):
        n = nsteps
        for s in range(nsteps, -1, -1):
            nxt[s, q] = n
            if s in touch[q]:
                n = s

    # free rebuild available after step t for wire q?
    # suffix scan: nextfree[t, q] = smallest e' > t with affine[e', q]
    nextfree = np.full((nsteps + 2, nq), nsteps + 1, dtype=np.int64)
    for q in range(nq):
        nf = nsteps + 1
        for s in range(nsteps, -1, -1):
            nextfree[s, q] = nf
            if affine[s, q]:
                nf = s

    peaksteps = np.flatnonzero(count == peak)
    coverable, witness = [], collections.Counter()
    for t in peaksteps:
        ok = False
        for q in range(nq):
            if not occ[t, q] or t in touch[q]:
                continue
            if nextfree[t + 1, q] <= nxt[t, q]:
                ok = True
                witness[q] += 1
        coverable.append(ok)
    coverable = np.array(coverable)
    print(f"peak steps with a FREE park available: {int(coverable.sum())} / {len(peaksteps)}")
    if witness:
        print("witness wires:", witness.most_common(10))

    # runs
    runs, s = [], None
    mark = count == peak
    for i, v in enumerate(mark):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, nsteps))
    bad = [r for r in runs if not all(coverable[np.searchsorted(peaksteps, t)] for t in range(*r))]
    print(f"{len(runs)} peak runs, {len(bad)} with an uncoverable step; first: {bad[:10]}")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "peak": peak, "peak_steps": int(len(peaksteps)),
            "free_coverable": int(coverable.sum()), "runs": len(runs), "bad_runs": bad,
        }))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
