"""Fit the rebuild of a parked wire as a GF(2) polynomial in the other wires.

For each window (q, a, b): v = value of wire q over the window; at step b the other wires hold
y_1..y_35. A rebuild writes v into the (zeroed) wire q, so linear terms are free CX gates and each
degree-2 term is one CCX (1 Toffoli). This fits v = affine + sum of products, minimising the number
of products (greedy, then a local 1-swap pass), and reports the Toffoli cost.

    python inv_park_fit.py circuit.kmx --window q,a,b [--window ...] [--n 16384]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import load_lines  # noqa: E402
from inv_wire_map import stratified  # noqa: E402
from inv_park_cost import ZeroHMR, add_basis, reduce_basis  # noqa: E402


def fit(v, others, vals, ALLM, max_prod):
    """Greedy minimal set of products closing v over span{1, y_i}."""
    basis = []
    add_basis(ALLM, basis)
    for i in others:
        add_basis(vals[i], basis)
    if reduce_basis(v, basis) == 0:
        return []
    prods = []
    pv = {}
    for i, j in itertools.combinations(others, 2):
        r = reduce_basis(vals[i] & vals[j], basis)
        if r:
            pv[(i, j)] = r
    for _ in range(max_prod):
        r = reduce_basis(v, basis)
        if r == 0:
            break
        best = None
        for k, rv in pv.items():
            c = (r ^ reduce_basis(rv, basis)).bit_count()
            if best is None or c < best[0]:
                best = (c, k)
        if best is None:
            return None
        k = best[1]
        add_basis(pv[k], basis)
        prods.append(k)
    return prods if reduce_basis(v, basis) == 0 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--window", action="append", required=True)
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-prod", type=int, default=14)
    ap.add_argument("--out")
    args = ap.parse_args()

    wins = [tuple(int(t) for t in w.split(",")) for w in args.window]
    by_end = collections.defaultdict(list)
    for q, a, b in wins:
        by_end[b].append((q, a))

    lines = load_lines(Path(args.circuit))
    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq = st.nq
    ALLM = (1 << (st.nwords * 64)) - 1
    out = {}

    def score(step):
        vals = [int.from_bytes(st.q[i].tobytes(), "little") for i in range(nq)]
        for (q, a) in by_end[step]:
            others = [i for i in range(nq) if i != q]
            p = fit(vals[q], others, vals, ALLM, args.max_prod)
            out[(q, a, step)] = p
            n = "impossible" if p is None else f"{len(p)} Toffoli"
            print(f"  q{q:<3d} [{a:6d},{step:6d}) len {step - a:6d}  rebuild: {n}"
                  + (f"  {p}" if p else ""), flush=True)

    want = set(by_end)
    st.run(lambda step, op, qs, m, state: score(step) if step in want else None)
    if len(lines) in want:
        score(len(lines))
    if args.out:
        Path(args.out).write_text(json.dumps({f"{q},{a},{b}": v for (q, a, b), v in out.items()}))


if __name__ == "__main__":
    main()
