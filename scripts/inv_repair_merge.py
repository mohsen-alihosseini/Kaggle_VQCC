"""Do different costly repairs rebuild the same values? (invsqrt, own analysis)

Each costly repair fires when its HMR outcome b_h is 1 and rebuilds intermediate values with
conditioned Toffolis (`CCX a b t if b_h`). If two repairs h1, h2 rebuild the same AND value v (the
product of the controls, as a function of x), v could be computed once under (b_h1 OR b_h2) and
shared: firing probability 0.75 instead of 0.5 + 0.5, i.e. 0.25 Toffoli/shot saved per shared AND
(classical OR of measurement bits is free).

For every costly HMR h this simulates the world where only b_h = 1 (all other outcomes 0) on a
bit-length stratified x sample and records the AND value of every conditioned CCX after h. Values
are keyed up to complement; clusters spanning two or more repairs are reported with their steps.

    python inv_repair_merge.py circuit.kmb hmr_cost.json [--window 4000]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from inv_repair_scan import WIDTH, stratified  # noqa: E402
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402


def key(v: np.ndarray, allm: np.ndarray) -> bytes:
    w = v if not (v[0] & np.uint64(1)) else v ^ allm   # canonical up to complement
    return hashlib.blake2b(w.tobytes(), digest_size=12).digest()


class Forced:
    """HMR outcomes: 1 on every shot for the HMR at step `one`, else 0."""

    def __init__(self, one: int):
        self.one = one
        self.cur = -1

    def integers(self, lo, hi, size=None, dtype=None):
        # kmx_sim draws an HMR outcome as integers(0, 2**63) ^ (integers(0, 2) << 63): all ones needs 0 in the second
        if self.cur == self.one and hi > 2:
            return np.full(size, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=dtype)
        return np.zeros(size, dtype=dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("hmr_cost")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--window", type=int, default=4000)
    ap.add_argument("--json")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    n = len(lines)
    cost = {int(k): v for k, v in json.load(open(args.hmr_cost)).items() if v > 0}
    stack, cond_at = [], [None] * n
    for s, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op == "PUSH_CONDITION":
            stack.append(c)
        elif op == "POP_CONDITION":
            stack.pop()
        else:
            cond_at[s] = tuple(stack) + ((c,) if c is not None else ())

    xs = stratified(np.random.default_rng(5), args.n)
    xa = np.asarray(xs, dtype=np.uint64)
    clusters: dict[bytes, list] = collections.defaultdict(list)
    for h in sorted(cost):
        bh = int(lines[h].split()[2][1:])
        st = State(lines, max_x=len(xs), width=WIDTH, seed=1)
        for i in range(WIDTH):
            st.q[i] = pack_bool(((xa >> np.uint64(i)) & np.uint64(1)).astype(bool), st.nwords)
        st.rng = rng = Forced(h)
        allm = st.ALL
        nrec = 0
        for s, ln in enumerate(lines):
            if s > h + args.window:
                break
            op, toks, qs, c = parse(ln)
            rng.cur = s
            m = None if op in ("PUSH_CONDITION", "POP_CONDITION") else st.mask(c)
            if s > h and op == "CCX" and bh in (cond_at[s] or ()) and m.any():
                v = st.q[qs[0]] & st.q[qs[1]]
                if v.any() and (v ^ allm).any():
                    clusters[key(v, allm)].append((h, s, ln))
                    nrec += 1
            st.apply(op, toks, qs, c, m)
        print(f"  hmr {h} (cost {cost[h]:.0f}): {nrec} conditioned ANDs", flush=True)

    multi = {k: v for k, v in clusters.items() if len({h for h, _, _ in v}) >= 2}
    tot_and = sum(len(v) for v in clusters.values())
    print(f"{tot_and} conditioned ANDs in {len(cost)} costly repairs, {len(clusters)} distinct values")
    print(f"values rebuilt by 2+ different repairs: {len(multi)}")
    save = 0.0
    for k, v in sorted(multi.items(), key=lambda kv: kv[1][0][1]):
        hs = sorted({h for h, _, _ in v})
        # sharing r repairs: separate cost r*0.5, shared 1 - 2^-r
        save += len(hs) * 0.5 - (1 - 0.5 ** len(hs))
        print(f"  repairs {hs}: " + "; ".join(f"step {s}: {ln}" for _, s, ln in v[:6]))
    print(f"upper bound on saving if every shared value could be computed once: {save:.2f} Toffoli/shot")
    if args.json:
        Path(args.json).write_text(json.dumps([[list(map(list, [(h, s) for h, s, _ in v]))] for v in multi.values()]))


if __name__ == "__main__":
    main()
