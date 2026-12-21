"""Per peak run, every wire that could be parked across it, with its maximal idle window.

A wire q can be parked across a run [s, e) of peak steps when it is occupied throughout and
untouched over the whole run; its window is then (last touch before s, first touch at/after e)
and the rebuild of its value happens at that window's end.

    python inv_peak_alt.py wires.json circuit.kmx [--drop 1]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from inv_wire_map import Sample, stratified  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wires")
    ap.add_argument("circuit")
    ap.add_argument("--drop", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()

    d = json.loads(Path(args.wires).read_text())
    lines = load_lines(Path(args.circuit))
    count = np.array(d["count"])
    nsteps = len(lines)
    peak = int(count.max())
    target = peak - args.drop

    nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
    touch = collections.defaultdict(list)
    for step, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        for q in set(qs):
            touch[q].append(step)
    nxt = np.full((nsteps + 1, nq), nsteps, dtype=np.int64)
    prv = np.full((nsteps + 1, nq), -1, dtype=np.int64)
    for q in range(nq):
        t = set(touch[q])
        n = nsteps
        for s in range(nsteps, -1, -1):
            nxt[s, q] = n
            if s in t:
                n = s
        p = -1
        for s in range(nsteps + 1):
            prv[s, q] = p
            if s in t:
                p = s

    # peak runs
    need = count > target
    runs, s = [], None
    for i, v in enumerate(need):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, nsteps))
    print(f"peak {peak}, target {target}: {int(need.sum())} steps in {len(runs)} runs")

    # recompute occupancy per wire (from the stored count we only have totals), so re-derive it
    occ = np.array(d.get("occupied", []), dtype=bool) if "occupied" in d else None

    alts = []
    windows = collections.Counter()
    for (s, e) in runs:
        opts = []
        for q in range(nq):
            # untouched across [s, e)?
            if nxt[s, q] < e:
                continue
            a, b = prv[s, q], nxt[s, q]
            opts.append((q, int(a), int(b)))
            windows[(q, int(a), int(b))] += (e - s)
        alts.append({"run": [s, e], "n": e - s, "options": opts})
    print(f"options per run: min {min(len(a['options']) for a in alts)}, "
          f"median {int(np.median([len(a['options']) for a in alts]))}, "
          f"max {max(len(a['options']) for a in alts)}")

    # greedy cover by distinct windows
    uncovered = {i for i in range(len(runs))}
    by_window = collections.defaultdict(set)
    for i, a in enumerate(alts):
        for (q, x, y) in a["options"]:
            by_window[(q, x, y)].add(i)
    chosen = []
    while uncovered:
        w, cov = max(by_window.items(), key=lambda kv: len(kv[1] & uncovered))
        gain = len(cov & uncovered)
        if gain == 0:
            break
        chosen.append((w, gain, sum(alts[i]["n"] for i in cov & uncovered)))
        uncovered -= cov
    print(f"\nminimum-ish cover: {len(chosen)} parks ({len(uncovered)} runs left)")
    for (q, a, b), g, st in chosen:
        print(f"  park q{q:<3d} window [{a:6d},{b:6d}) len {b - a:6d}: covers {g:3d} runs / {st:5d} steps")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "runs": [a["run"] for a in alts],
            "options": [a["options"] for a in alts],
            "cover": [[list(w), g, st] for w, g, st in chosen],
        }))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
