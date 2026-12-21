"""At which steps is some wire affine in the others? (invsqrt, own analysis)

A parked wire can be rebuilt for free at step t exactly when its value is affine in the other
wires there (CX gates only; the measurement's phase is repaid by `Z q if b` once the value is
back). Rather than testing each wire separately, this computes the GF(2) kernel of
{1, y_0 .. y_35} at every step: every wire in the support of a dependency is affine in the
others, and a full-rank step has none.

Because the parked value is constant over its idle window, the rebuild may sit at ANY step of the
window, so this gives, per wire, the complete set of free rebuild points.

    python inv_affine_steps.py circuit.kmx [--n 4096] [--out affine.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import load_lines  # noqa: E402
from inv_wire_map import stratified  # noqa: E402
from inv_park_cost import ZeroHMR  # noqa: E402


def kernel_support(vecs):
    """Wires in the support of some GF(2) dependency of [const, y_0, ...]; index 0 is the constant."""
    basis = []          # (pivot bit, vector, mask of originals)
    support = 0
    for idx, v in enumerate(vecs):
        r, mask = v, 1 << idx
        for piv, bv, bm in basis:
            if r >> piv & 1:
                r ^= bv
                mask ^= bm
        if r == 0:
            support |= mask
        else:
            basis.append((r.bit_length() - 1, r, mask))
    return support


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq, nsteps = st.nq, len(lines)
    ALLM = (1 << (st.nwords * 64)) - 1
    free = np.zeros((nsteps + 1, nq), dtype=bool)
    written = np.zeros(nsteps + 1, dtype=bool)

    def snap(step):
        vecs = [ALLM] + [int.from_bytes(st.q[i].tobytes(), "little") for i in range(nq)]
        sup = kernel_support(vecs)
        for i in range(nq):
            if sup >> (i + 1) & 1:
                free[step, i] = True
        written[step] = True

    st.run(lambda step, op, qs, m, state: snap(step))
    snap(nsteps)
    for step in range(1, nsteps + 1):
        if not written[step]:
            free[step] = free[step - 1]

    print(f"steps {nsteps}, wires {nq}, n={len(xs)}")
    anyfree = free[:nsteps].any(axis=1)
    print(f"steps with at least one affine-rebuildable wire: {int(anyfree.sum())} "
          f"({100 * anyfree.mean():.1f}%)")
    per = free[:nsteps].sum(axis=0)
    for q in range(nq):
        print(f"  q{q:<3d} affine at {int(per[q]):6d} steps")
    if args.out:
        np.save(Path(args.out).with_suffix(".npy"), free[:nsteps])
        Path(args.out).write_text(json.dumps({
            "circuit": args.circuit, "n": int(len(xs)), "nsteps": nsteps, "nq": nq,
            "per_wire": [int(v) for v in per], "npy": str(Path(args.out).with_suffix(".npy")),
        }))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
