"""Verify that the invsqrt peak is the divider's full-adder carry step.

Template, at a run of peak steps starting at i (w is a wire that was zero):

    i-3: CX c a      i-2: CX c b      i-1: CCX a b w        (w = (a^c)(b^c))
    i  : CX c b      i+1: CX c a      i+2: CX c w           (w = MAJ(a,b,c))
    i+3: CX a b      i+4: CX c b                            (b = a^b^c, the sum bit)
    i+5: HMR c                                              (the old carry, erased by MBU)

The script matches the template structurally and then checks, by simulation, that w really holds
MAJ(a, b, c) and b the sum bit. Both carries are live exactly over the run, and
(a, b, c) -> (a, b, MAJ) is not injective (MAJ = ab+bc+ca is constant in c when a = b), so with
a and b preserved the new carry cannot be written onto the old carry's wire.

    python inv_carry_motif.py circuit.kmx peakalt.json [--n 4096]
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


def match(lines, i):
    """Return (a, b, c, w) if the full-adder template sits at run start i."""
    def p(k):
        return parse(lines[k])
    try:
        o = [p(i + k) for k in (-3, -2, -1, 0, 1, 2, 3, 4, 5)]
    except IndexError:
        return None
    ops = [x[0] for x in o]
    if ops != ["CX", "CX", "CCX", "CX", "CX", "CX", "CX", "CX", "HMR"]:
        return None
    if any(x[3] is not None for x in o):
        return None
    c1, a = o[0][2]
    c2, b = o[1][2]
    a2, b2, w = o[2][2]
    if c1 != c2 or {a, b} != {a2, b2}:
        return None
    if o[3][2] != [c1, b] or o[4][2] != [c1, a] or o[5][2] != [c1, w]:
        return None
    if o[6][2] != [a, b] or o[7][2] != [c1, b] or o[8][2][0] != c1:
        return None
    return a, b, c1, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("peakalt")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    runs = [tuple(r) for r in json.loads(Path(args.peakalt).read_text())["runs"]]
    five = [r for r in runs if r[1] - r[0] == 5]
    hits = {}
    for (s, e) in five:
        m = match(lines, s)
        if m:
            hits[s] = m
    print(f"{len(five)} five-step peak runs, {len(hits)} match the full-adder template")
    rest = [r for r in five if r[0] not in hits]
    if rest:
        print(f"  unmatched run starts: {[r[0] for r in rest][:10]}")

    # simulate and check the algebra at each matched run
    pre, post = {}, {}
    for s, (a, b, c, w) in hits.items():
        pre.setdefault(s - 3, []).append(s)
        post.setdefault(s + 5, []).append(s)
    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    snapA, snapB = {}, {}

    def hook(step, op, qs, m, state):
        if step in pre:
            for s in pre[step]:
                a, b, c, w = hits[s]
                snapA[s] = (int.from_bytes(state.q[a].tobytes(), "little"),
                            int.from_bytes(state.q[b].tobytes(), "little"),
                            int.from_bytes(state.q[c].tobytes(), "little"),
                            int.from_bytes(state.q[w].tobytes(), "little"))
        if step in post:
            for s in post[step]:
                a, b, c, w = hits[s]
                snapB[s] = (int.from_bytes(state.q[a].tobytes(), "little"),
                            int.from_bytes(state.q[b].tobytes(), "little"),
                            int.from_bytes(state.q[c].tobytes(), "little"),
                            int.from_bytes(state.q[w].tobytes(), "little"))

    st.run(hook)
    good = bad = wzero = 0
    for s in hits:
        if s not in snapA or s not in snapB:
            continue
        a0, b0, c0, w0 = snapA[s]
        a1, b1, c1, w1 = snapB[s]
        maj = (a0 & b0) ^ (b0 & c0) ^ (c0 & a0)
        summ = a0 ^ b0 ^ c0
        if w0 == 0:
            wzero += 1
        if w1 == maj and b1 == summ and a1 == a0 and c1 == c0:
            good += 1
        else:
            bad += 1
    print(f"algebra checked on {good + bad} runs: {good} are exactly "
          f"(a, b, c) -> (a, a^b^c, c, MAJ(a,b,c)), {bad} are not; "
          f"{wzero} had the target wire at zero beforehand")

    # how many distinct (c, w) carry-wire pairs, i.e. is it one ping-ponging pair?
    pairs = collections.Counter((min(c, w), max(c, w)) for (a, b, c, w) in hits.values())
    print("carry-wire pairs:", pairs.most_common())
    print("summand wires a,b seen:",
          sorted({x for (a, b, c, w) in hits.values() for x in (a, b)}))


if __name__ == "__main__":
    main()
