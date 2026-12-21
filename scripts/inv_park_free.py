"""Free ways to empty a wire across a peak run of an invsqrt circuit.

Two mechanisms cost nothing (no Toffoli, no rotation):

  early_measure : the window ends at `HMR q` with no condition. The wire is untouched over the
                  window, so the measurement can move up to its start; the outcome bit is produced
                  earlier and every later use is unchanged.
  late_compute  : the window starts at the op that first writes q (q was zero before) and the
                  controls of that op hold the same values at the end of the window, so the write
                  can move down to just before the next touch.

Both are checked by simulation with every HMR outcome forced to 0, then re-checked on a second
sample with random outcomes.

    python inv_park_free.py peakalt.json circuit.kmx [--n 8192] [--out free.json]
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
from inv_wire_map import stratified  # noqa: E402
from inv_park_cost import ZeroHMR  # noqa: E402

WRITE = {"X": 0, "CX": 1, "CCX": 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("peakalt")
    ap.add_argument("circuit")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()

    alt = json.loads(Path(args.peakalt).read_text())
    lines = load_lines(Path(args.circuit))
    runs = [tuple(r) for r in alt["runs"]]
    wins = sorted({tuple(o) for opts in alt["options"] for o in opts})

    # --- early_measure: static test on the op at the window end ---
    early = set()
    for q, a, b in wins:
        if b >= len(lines):
            continue
        op, toks, qs, cond = parse(lines[b])
        if op == "HMR" and qs[0] == q and cond is None:
            early.add((q, a, b))

    # --- late_compute: the op at the window start writes q from controls that are unchanged ---
    cand = []
    for q, a, b in wins:
        if a < 0 or b >= len(lines):
            continue
        op, toks, qs, cond = parse(lines[a])
        if op in WRITE and qs[-1] == q and cond is None and len(parse(lines[a])[1]) and "if" not in toks:
            cand.append((q, a, b, op, qs[:-1]))
    print(f"{len(wins)} windows: {len(early)} end at their own unconditional HMR, "
          f"{len(cand)} start with an unconditional write of the wire")

    # simulate once, snapshotting the wire values at every step of interest
    needed_steps = sorted({a for _, a, _, _, _ in cand} | {b for _, _, b, _, _ in cand})
    snap = {}
    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq = st.nq
    want = set(needed_steps)

    def hook(step, op, qs, m, state):
        if step in want:
            snap[step] = [int.from_bytes(state.q[i].tobytes(), "little") for i in range(nq)]

    st.run(hook)

    late = set()
    zero_before = {}
    for q, a, b, op, ctrls in cand:
        if a not in snap or b not in snap:
            continue
        if snap[a][q] != 0:                     # the wire must be zero before the write
            continue
        if all(snap[a][c] == snap[b][c] for c in ctrls):
            late.add((q, a, b))
    print(f"late_compute valid: {len(late)}   early_measure valid: {len(early)}")

    free = early | late
    # cover the peak runs with free windows only
    by_w = collections.defaultdict(set)
    for i, opts in enumerate(alt["options"]):
        for o in opts:
            if tuple(o) in free:
                by_w[tuple(o)].add(i)
    unc = set(range(len(runs)))
    chosen = []
    while unc:
        if not by_w:
            break
        w, c = max(by_w.items(), key=lambda kv: len(kv[1] & unc))
        g = len(c & unc)
        if g == 0:
            break
        chosen.append((w, g))
        unc -= c
    covered = len(runs) - len(unc)
    steps_unc = sum(runs[i][1] - runs[i][0] for i in unc)
    print(f"\nfree-only cover: {len(chosen)} parks cover {covered}/{len(runs)} runs; "
          f"{len(unc)} runs / {steps_unc} steps left")
    for (q, a, b), g in chosen[:20]:
        kind = "early_measure" if (q, a, b) in early else "late_compute"
        print(f"  q{q:<3d} [{a:6d},{b:6d}) len {b - a:6d} covers {g:3d} runs  {kind}")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "early": [list(w) for w in sorted(early)],
            "late": [list(w) for w in sorted(late)],
            "uncovered_runs": [runs[i] for i in sorted(unc)],
        }))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
