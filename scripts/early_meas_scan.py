"""Recomputation chains that become removable once dead qubits are measured early.

recompute_scan.py counts a qubit as live while its value is nonzero. A qubit whose next touch is
its own terminal HMR is dead from its last touch on: moving that HMR up to the last touch (or to
the step where the HMR's condition bits are ready, if later) is an exact rewrite, since nothing
touches the qubit in between and the outcome bit is not read earlier. The wire is then free for
the rest of the window. Atakan Aldemir's "Cost Surface and Phase Checks" inverse (25090d7b) does
this once: q30 is measured early and holds a carry that was otherwise erased and rebuilt.

This scan reruns recompute_scan's chain detection (values a chain of Toffolis writes into a
qubit that equal a value destroyed earlier) and, for every chain, reports the peak in its window
under both counts. A chain is a candidate when the refined peak stays below the cap, i.e. one wire
is free at every step between the destruction and the recomputation. Its saving is the chain's
expected Toffolis per shot. A greedy packing then picks non-overlapping candidates.

    python early_meas_scan.py circuit.kmx [--samples 20000] [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np

from kmx_anf import ANFState, prob
from kmx_sim import load_lines, parse
from recompute_scan import READ_ONLY, fingerprint

NONQ = ("APPEND_TO_REGISTER", "REGISTER", "PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "NEG")


def prepass(lines):
    """Touch steps per qubit; for every HMR the step at which its condition bits are final."""
    nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
    touches = [[] for _ in range(nq)]
    last_write: dict[int, int] = {}
    stack: list[int] = []
    ready: dict[int, int] = {}
    for step, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op == "PUSH_CONDITION":
            stack.append(c)
            continue
        if op == "POP_CONDITION":
            stack.pop()
            continue
        if op == "BIT_INVERT":
            last_write[int(toks[1][1:])] = step
            continue
        if op in NONQ:
            continue
        for q in set(qs):
            touches[q].append(step)
        if op == "HMR":
            bits = list(stack) + ([c] if c is not None else [])
            ready[step] = max([last_write.get(b, -1) for b in bits], default=-1)
            last_write[int(toks[2][1:])] = step
    return nq, touches, ready


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--cap", type=int, default=36)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    t0 = time.time()
    lines = load_lines(args.circuit)
    nq, touches, ready = prepass(lines)
    rng = np.random.default_rng(11)
    xs = np.unique(np.concatenate([np.arange(1, 4097), rng.integers(1, args.max_x + 1, args.samples),
                                   np.arange(args.max_x - 4096, args.max_x + 1)]))
    init = {i: ((xs >> i) & 1).astype(bool) for i in range(args.width)}
    st = ANFState(lines, init=init, nshots=len(xs))
    ALL = st.ALL

    def comp(F):
        return ANFState.xor(F, {frozenset(): ALL})

    chain = [dict(start=-1, tof=0.0, clean=True, ops=[]) for _ in range(nq)]
    dead: dict[bytes, list] = collections.defaultdict(list)
    masks = []          # post-state of each step: bitmask of qubits with a nonzero value
    full_reset = {}     # HMR step -> the HMR leaves its qubit zero on every branch
    found = []

    def destroy(qb, step):
        if st.q[qb]:
            dead[fingerprint(st.q[qb])].append((step, qb))

    def mask():
        m = 0
        for i in range(nq):
            if st.q[i]:
                m |= 1 << i
        return m

    for step, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            masks.append(mask())
            continue
        C = st.cond(c) if op not in ("PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT") else None
        reads, writes = [], []
        if op == "X":
            writes = [qs[0]]
        elif op == "CX":
            reads, writes = [qs[0]], [qs[1]]
        elif op == "CCX":
            reads, writes = [qs[0], qs[1]], [qs[2]]
        elif op in READ_ONLY:
            reads = list(qs)
        elif op in ("SWAP", "CSWAP"):
            reads, writes = list(qs), list(qs[-2:])
        for r in reads:
            chain[r]["clean"] = False
        if op == "HMR" and C:
            destroy(qs[0], step)
        for w in writes:
            if C:
                destroy(w, step)
        st.apply(op, toks, qs, c)
        if op == "HMR":
            full_reset[step] = not st.q[qs[0]]
            if C:
                chain[qs[0]] = dict(start=step, tof=0.0, clean=True, ops=[])
        for w in writes:
            if not C:
                continue
            ch = chain[w]
            if op in ("SWAP", "CSWAP"):
                chain[w] = dict(start=step, tof=0.0, clean=False, ops=[])
                continue
            if op == "CCX":
                ch["tof"] += prob(C, st.nvars)
            ch["ops"].append(step)
            V = st.q[w]
            if not V:
                chain[w] = dict(start=step, tof=0.0, clean=True, ops=[])
                continue
            if not (ch["clean"] and ch["tof"] > 0):
                continue
            fpv, fpc = fingerprint(V), fingerprint(comp(V))
            for fp in (fpv, fpc):
                for s0, q0 in dead.get(fp, []):
                    if s0 < ch["ops"][0]:
                        found.append(dict(step=step, qubit=w, from_step=s0, from_qubit=q0, tof=ch["tof"],
                                          chain=ch["ops"][:]))
        masks.append(mask())
    print(f"ANF pass over {len(lines)} lines, {len(xs)} x: {time.time() - t0:.0f}s")

    # dead-but-unmeasured intervals: post-states t in [max(last touch, cond ready), e) for a full-reset HMR at e
    n = len(lines)
    deadmask = np.zeros(n, dtype=object)
    deadmask[:] = 0
    dead_steps = np.zeros(n, dtype=np.int64)
    intervals = []
    for q in range(nq):
        tl = touches[q]
        for a, e in zip(tl, tl[1:]):
            op = parse(lines[e])[0]
            if op != "HMR" or not full_reset.get(e):
                continue
            lo = max(a, ready[e])
            if lo >= e:
                continue
            intervals.append((q, lo, e))
            for t in range(lo, e):
                deadmask[t] |= 1 << q
    live = np.array([bin(m).count("1") for m in masks], dtype=np.int64)
    refined = np.array([bin(m & ~d).count("1") for m, d in zip(masks, deadmask)], dtype=np.int64)
    print(f"peak live {live.max()} at {int((live >= args.cap).sum())} steps; refined peak {refined.max()} "
          f"at {int((refined >= args.cap).sum())} steps; {len(intervals)} early-measure intervals, "
          f"{sum(e - lo for _, lo, e in intervals)} qubit-steps")

    best = {}
    for f in found:
        a, b = f["from_step"], f["chain"][0]
        f["peak"] = int(live[a:b].max()) if b > a else 0
        f["refined_peak"] = int(refined[a:b].max()) if b > a else 0
        f["steps_at_cap"] = int((refined[a:b] >= args.cap).sum())
        k = (f["step"], f["qubit"])
        if k not in best or (f["refined_peak"], -f["tof"]) < (best[k]["refined_peak"], -best[k]["tof"]):
            best[k] = f
    allc = sorted(best.values(), key=lambda f: -f["tof"])
    print(f"recomputation chains {len(allc)}, Toffolis/shot {sum(f['tof'] for f in allc):.3f}")
    cands = [f for f in allc if f["refined_peak"] < args.cap]
    print(f"candidates (refined peak < {args.cap}): {len(cands)}, Toffolis/shot {sum(f['tof'] for f in cands):.3f}")
    for f in cands[:40]:
        print(f"  line {f['step'] + 1} q{f['qubit']} tof {f['tof']:.3f} chain {[s + 1 for s in f['chain']][:6]} "
              f"value destroyed at line {f['from_step'] + 1} (q{f['from_qubit']}), span {f['chain'][0] - f['from_step']}, "
              f"peak {f['peak']} -> {f['refined_peak']}")
    near = [f for f in allc if f["refined_peak"] >= args.cap]
    print("closest misses (fewest steps at the cap):")
    for f in sorted(near, key=lambda f: (f["steps_at_cap"], -f["tof"]))[:20]:
        print(f"  line {f['step'] + 1} q{f['qubit']} tof {f['tof']:.3f} from line {f['from_step'] + 1} "
              f"span {f['chain'][0] - f['from_step']} steps at cap {f['steps_at_cap']}")
    room = args.cap - refined
    total, used = 0.0, []
    for f in sorted(cands, key=lambda f: -f["tof"] / max(1, f["chain"][0] - f["from_step"])):
        a, b = f["from_step"], f["chain"][0]
        if np.all(room[a:b] >= 1):
            room[a:b] -= 1
            total += f["tof"]
            used.append(f)
    print(f"greedy packing at Q={args.cap}: {len(used)} chains, ~{total:.3f} Toffolis/shot")
    if args.json:
        args.json.write_text(json.dumps(dict(candidates=cands, packed=used, intervals=intervals,
                                             misses=near[:200]), indent=0, default=int))


if __name__ == "__main__":
    main()
