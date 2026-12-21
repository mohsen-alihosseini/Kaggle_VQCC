"""Wire occupancy of an invsqrt circuit: which wires hold a needed value at each step.

A wire is *occupied* at step t when its value is not identically zero over the sampled x AND it is
structurally needed (some later op reads it before an HMR clears it). Occupied-but-untouched runs
are *borrow candidates*: a wire that could be measured (HMR) and rebuilt later, freeing it in
between -- the mechanism behind Atakan Aldemir's borrowed carry wire in `2dc42c7a`.

    python inv_wire_map.py circuit.kmx [--n 4096] [--out wires.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402

MAX_X = 3_133_452
WIDTH = 22
NOQ = ("APPEND_TO_REGISTER", "REGISTER", "PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "NEG")


def stratified(rng, n):
    per = max(8, n // (2 * WIDTH))
    parts = []
    for L in range(1, WIDTH + 1):
        lo, hi = 1 << (L - 1), min((1 << L) - 1, MAX_X)
        parts.append(np.arange(lo, hi + 1) if hi - lo + 1 <= per
                     else rng.choice(np.arange(lo, hi + 1), per, replace=False))
    parts.append(np.array([MAX_X]))
    xs = np.unique(np.concatenate(parts))
    extra = rng.integers(1, MAX_X + 1, max(0, n - len(xs)))
    return np.unique(np.concatenate([xs, extra])).astype(np.uint64)


class Sample(State):
    def __init__(self, lines, xs, width=WIDTH, seed=1):
        self.lines = lines
        self.nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
        self.nwords = (len(xs) + 63) // 64
        self.ALL = pack_bool(np.ones(len(xs), dtype=bool), self.nwords)
        self.q = np.zeros((self.nq, self.nwords), dtype=np.uint64)
        for i in range(width):
            self.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), self.nwords)
        import collections
        self.rng = np.random.default_rng(seed)
        self.bits = collections.defaultdict(lambda: np.zeros(self.nwords, dtype=np.uint64))
        self.stack = []
        self.taint = np.zeros(self.nq, dtype=bool)


def reads_writes(op, qs):
    """(qubits read, qubits written) for one op."""
    if op in NOQ:
        return [], []
    if op == "X":
        return [], [qs[0]]
    if op == "CX":
        return [qs[0]], [qs[1]]
    if op == "CCX":
        return [qs[0], qs[1]], [qs[2]]
    if op in ("SWAP", "CSWAP"):
        return list(qs), list(qs[-2:])
    if op == "HMR":
        return [], []          # kills qs[0]; handled by the caller
    if op in ("Z", "CZ", "CCZ", "Z_POW"):
        return list(qs), []
    raise ValueError(op)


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
    nsteps = len(lines)
    st = Sample(lines, xs, seed=args.seed)
    nq = st.nq

    # ---- forward: is wire q identically zero just before each step? ----
    nonzero = np.zeros((nsteps + 1, nq), dtype=bool)
    written = np.zeros(nsteps + 1, dtype=bool)

    def hook(step, op, qs, m, state):
        nonzero[step] = [bool(np.any(state.q[i])) for i in range(nq)]
        written[step] = True

    st.run(hook)
    nonzero[nsteps] = [bool(np.any(st.q[i])) for i in range(nq)]
    written[nsteps] = True
    # the hook is not called for PUSH/POP_CONDITION, APPEND_TO_REGISTER, REGISTER: carry the
    # previous state forward (those ops change no qubit value)
    for step in range(1, nsteps + 1):
        if not written[step]:
            nonzero[step] = nonzero[step - 1]
    if not written[0]:
        first = next(i for i in range(nsteps + 1) if written[i])
        nonzero[0] = nonzero[first]

    # ---- backward: is wire q structurally needed at each step? ----
    needed = np.zeros((nsteps + 1, nq), dtype=bool)
    cur = np.zeros(nq, dtype=bool)
    for step in range(nsteps - 1, -1, -1):
        op, toks, qs, cond = parse(lines[step])
        if op == "HMR":
            cur[qs[0]] = False                       # the wire is cleared here: nothing before is needed
        else:
            r, _ = reads_writes(op, qs)
            for q in r:
                cur[q] = True
        needed[step] = cur
    occupied = nonzero[:nsteps] & needed[:nsteps]
    count = occupied.sum(axis=1)

    # ---- touches, for borrow candidates ----
    touch = {q: [] for q in range(nq)}
    for step, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        for q in set(qs):
            touch[q].append(step)

    peak = int(count.max())
    print(f"steps {nsteps}  wires {nq}  peak occupancy {peak}  "
          f"steps at peak {int((count == peak).sum())}  mean {count.mean():.2f}")
    hist = np.bincount(count, minlength=nq + 1)
    print("occupancy histogram:", {int(k): int(v) for k, v in enumerate(hist) if v})

    # borrow candidates: untouched runs where the wire stays occupied throughout
    cands = []
    for q in range(nq):
        t = touch[q]
        for a, b in zip(t, t[1:]):
            if b - a < 200:
                continue
            win = occupied[a + 1:b, q]
            if win.all():
                atpeak = int((count[a + 1:b] == peak).sum())
                cands.append({"q": q, "start": a, "end": b, "len": b - a, "peak_steps": atpeak})
    cands.sort(key=lambda c: -c["len"])
    print(f"\nborrow candidates (occupied, untouched, >=200 ops): {len(cands)}")
    for c in cands[:25]:
        print(f"  q{c['q']:<3d} [{c['start']:6d},{c['end']:6d}) len {c['len']:6d}  steps-at-peak {c['peak_steps']:6d}")

    # free wires: never occupied in a long run
    print("\nlongest free runs per wire (unoccupied):")
    for q in range(nq):
        col = occupied[:, q]
        best, run, s = (0, 0, 0), 0, 0
        for i, v in enumerate(col):
            if not v:
                if run == 0:
                    s = i
                run += 1
                if run > best[0]:
                    best = (run, s, i + 1)
            else:
                run = 0
        print(f"  q{q:<3d} free {int((~col).sum()):6d} steps, longest run {best[0]:6d} [{best[1]},{best[2]})")

    if args.out:
        Path(args.out).write_text(json.dumps({
            "circuit": args.circuit, "n": int(len(xs)), "peak": peak,
            "count": count.tolist(), "candidates": cands,
        }))
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
