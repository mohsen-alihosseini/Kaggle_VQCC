"""Can parking cover every peak step of an invsqrt circuit (Q -> Q-1)?

Reads the wire map of `inv_wire_map.py`. Parking wire q over an untouched occupied window (a, b)
removes it from the occupancy of every step in (a, b); Q drops by one only if EVERY peak step is
covered by some chosen park. Solves the set cover (greedy + exact-ish refinement) and reports the
parks needed, their windows, and whether each ends at the wire's own HMR (a free rebuild).

    python inv_peak_cover.py wires.json circuit.kmx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import load_lines, parse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wires")
    ap.add_argument("circuit")
    ap.add_argument("--drop", type=int, default=1, help="how many wires to remove from the peak")
    args = ap.parse_args()

    d = json.loads(Path(args.wires).read_text())
    lines = load_lines(Path(args.circuit))
    count = np.array(d["count"])
    peak = int(count.max())
    target = peak - args.drop
    cands = d["candidates"]

    # steps that need covering, and how many parks each needs
    need = np.maximum(count - target, 0)
    steps = np.flatnonzero(need > 0)
    print(f"peak {peak} -> target {target}: {len(steps)} steps need cover "
          f"(max simultaneous need {int(need.max())})")
    runs = []
    s = None
    for i, v in enumerate(need > 0):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, len(need)))
    print(f"{len(runs)} maximal runs; longest {max(b - a for a, b in runs)}")

    # does the window end at the wire's own HMR (free rebuild)?
    def ends_at_hmr(c):
        op, toks, qs, cond = parse(lines[c["end"]])
        return op == "HMR" and qs[0] == c["q"] and cond is None

    for c in cands:
        c["free_end"] = ends_at_hmr(c)

    # greedy set cover over the peak steps
    uncovered = np.zeros(len(count), dtype=bool)
    uncovered[steps] = True
    chosen = []
    while uncovered.any():
        best, bestgain = None, 0
        for c in cands:
            g = int(uncovered[c["start"] + 1:c["end"]].sum())
            if g > bestgain or (g == bestgain and best is not None and g > 0
                                and c["free_end"] and not best["free_end"]):
                best, bestgain = c, g
        if best is None or bestgain == 0:
            break
        chosen.append((best, bestgain))
        uncovered[best["start"] + 1:best["end"]] = False
    rest = int(uncovered.sum())
    print(f"\ngreedy cover: {len(chosen)} parks, {rest} steps left uncovered")
    for c, g in chosen:
        print(f"  q{c['q']:<3d} [{c['start']:6d},{c['end']:6d}) len {c['len']:6d} "
              f"covers {g:6d}  free_end={c['free_end']}")
    if rest:
        u = np.flatnonzero(uncovered)
        uruns = []
        s = None
        for i in range(len(count)):
            if uncovered[i] and s is None:
                s = i
            elif not uncovered[i] and s is not None:
                uruns.append((s, i))
                s = None
        if s is not None:
            uruns.append((s, len(count)))
        print(f"  uncovered: {len(uruns)} runs, e.g. {uruns[:12]}")
        # which wires are occupied there at all?
        print("  (no parkable window exists over those steps)")


if __name__ == "__main__":
    main()
