"""What does it cost to rebuild a parked wire? (invsqrt, own analysis)

Parking wire q over an untouched window (a, b) frees it for the whole window; the price is
rebuilding its value v into the (then zero) wire just before b, out of the other wires' values
there. This scores the candidate windows of `inv_peak_alt.py`:

  determined : v is a function of the other wires at b     (necessary; otherwise impossible)
  affine     : v in span{1, y_i}                           -> 0 Toffolis (CX only)
  quad(k)    : v in span{1, y_i, y_i y_j}, k products      -> k Toffolis   (--quad, slower)

All HMR outcomes are forced to 0 (the branch every shot takes when no repair fires), so every wire
holds a pure function of x.

    python inv_park_cost.py peakalt.json circuit.kmx [--n 16384] [--quad] [--out cost.json]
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
from kmx_sim import load_lines, parse  # noqa: E402
from inv_wire_map import Sample, stratified  # noqa: E402


class ZeroHMR(Sample):
    """Sample with every HMR outcome forced to 0."""

    def apply(self, op, toks, qs, cond, m):
        if op == "HMR":
            bidx = int(toks[2][1:])
            self.bits[bidx] = self.bits[bidx] & ~m
            self.q[qs[0]] &= ~m
            self.taint[qs[0]] = cond is not None or len(self.stack) > 0
            return
        super().apply(op, toks, qs, cond, m)


def reduce_basis(r, basis):
    for piv, vec in basis:
        if r >> piv & 1:
            r ^= vec
    return r


def add_basis(vec, basis):
    r = reduce_basis(vec, basis)
    if r:
        basis.append((r.bit_length() - 1, r))
    return r != 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("peakalt")
    ap.add_argument("circuit")
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quad", action="store_true", help="also fit degree-2 rebuilds (slow)")
    ap.add_argument("--quad-top", type=int, default=60, help="windows (longest first) to fit")
    ap.add_argument("--max-prod", type=int, default=10)
    ap.add_argument("--out")
    args = ap.parse_args()

    alt = json.loads(Path(args.peakalt).read_text())
    lines = load_lines(Path(args.circuit))
    wins = sorted({tuple(o) for opts in alt["options"] for o in opts})
    by_end = collections.defaultdict(list)
    for q, a, b in wins:
        by_end[b].append((q, a))
    quad_set = set()
    if args.quad:
        quad_set = {w for w in sorted(wins, key=lambda w: -(w[2] - w[1]))[:args.quad_top]}
    print(f"{len(wins)} windows, {len(by_end)} distinct ends, n={args.n}, quad on {len(quad_set)}")

    rng = np.random.default_rng(args.seed)
    xs = stratified(rng, args.n)
    st = ZeroHMR(lines, xs, seed=args.seed)
    nq, n = st.nq, len(xs)
    res = {}

    def score(step):
        bits = np.unpackbits(st.q[:, :, None].view(np.uint8).reshape(nq, -1),
                             axis=1, bitorder="little")[:, :n].astype(np.int64)
        ints = [int.from_bytes(st.q[i].tobytes(), "little") for i in range(nq)]
        ALLM = (1 << (st.nwords * 64)) - 1
        for (q, a) in by_end[step]:
            others = [i for i in range(nq) if i != q]
            v = bits[q]
            # determined: no two samples agreeing on all other wires but differing in v
            key = np.zeros(n, dtype=np.int64)
            for s, i in enumerate(others[:62]):
                key |= bits[i] << s
            if len(others) > 62:                       # fold the rest in with a second key
                key2 = np.zeros(n, dtype=np.int64)
                for s, i in enumerate(others[62:]):
                    key2 |= bits[i] << s
                order = np.lexsort((key2, key))
                same = (key[order[1:]] == key[order[:-1]]) & (key2[order[1:]] == key2[order[:-1]])
            else:
                order = np.argsort(key, kind="stable")
                same = key[order[1:]] == key[order[:-1]]
            det = not bool(np.any(same & (v[order[1:]] != v[order[:-1]])))
            basis = []
            add_basis(ALLM, basis)
            for i in others:
                add_basis(ints[i], basis)
            aff = reduce_basis(ints[q], basis) == 0
            rec = {"det": det, "affine": aff, "prods": 0 if aff else None}
            if not aff and det and (q, a, step) in quad_set:
                r = reduce_basis(ints[q], basis)
                used = 0
                for _ in range(args.max_prod):
                    gain = None
                    for i, j in itertools.combinations(others, 2):
                        rr = reduce_basis(ints[i] & ints[j], basis)
                        if rr == 0:
                            continue
                        c = (r ^ rr).bit_count()
                        if gain is None or c < gain[0]:
                            gain, gv = (c, (i, j)), rr
                    if gain is None:
                        break
                    add_basis(gv, basis)
                    used += 1
                    r = reduce_basis(ints[q], basis)
                    if r == 0:
                        break
                rec["prods"] = used if r == 0 else None
            res[(q, a, step)] = rec

    want = set(by_end)

    def hook(step, op, qs, m, state):
        if step in want:
            score(step)

    st.run(hook)
    if len(lines) in want:
        score(len(lines))

    det = [k for k, v in res.items() if v["det"]]
    aff = [k for k, v in res.items() if v["affine"]]
    print(f"\ndetermined: {len(det)}/{len(res)}   affine (free rebuild): {len(aff)}")
    print("\nlongest windows with a determined value:")
    for k in sorted(det, key=lambda k: -(k[2] - k[1]))[:20]:
        q, a, b = k
        print(f"  q{q:<3d} [{a:6d},{b:6d}) len {b - a:6d}  affine={res[k]['affine']} prods={res[k]['prods']}")
    print("\nlongest affine (free) windows:")
    for k in sorted(aff, key=lambda k: -(k[2] - k[1]))[:20]:
        q, a, b = k
        print(f"  q{q:<3d} [{a:6d},{b:6d}) len {b - a:6d}")
    if args.out:
        Path(args.out).write_text(json.dumps({f"{q},{a},{b}": v for (q, a, b), v in res.items()}))
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
