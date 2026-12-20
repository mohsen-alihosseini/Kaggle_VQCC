"""Find values that a circuit computes with Toffolis although they already exist, or existed.

Runs the ANF value simulator (kmx_anf.ANFState) on a sample of x (fast; candidates are then
checked on the full domain), fingerprints every qubit value, and follows "chains": the writes
into a qubit since it was last zero, with no read of it in between. When a chain that used
Toffolis ends on a value that is
  dup     live in another qubit right now (or its complement): CX it over instead;
  recomp  destroyed earlier (overwritten or measured) at step s, and at most 35 qubits are
          live at every step since s: park the old value in a free qubit instead.
the chain's Toffolis are reported with their execution probability.

    python scripts/recompute_scan.py circuit.kmx [--samples 20000] [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from kmx_anf import ANFState, prob
from kmx_sim import load_lines, parse

READ_ONLY = ("Z", "CZ", "CCZ", "Z_POW")


def fingerprint(F: dict) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for m in sorted(F, key=lambda s: (len(s), sorted(s))):
        h.update(repr(sorted(m)).encode())
        h.update(F[m].tobytes())
    return h.digest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--cap", type=int, default=36)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    lines = load_lines(args.circuit)
    rng = np.random.default_rng(11)
    xs = np.unique(np.concatenate([np.arange(1, 4097), rng.integers(1, args.max_x + 1, args.samples),
                                   np.arange(args.max_x - 4096, args.max_x + 1)]))
    init = {i: ((xs >> i) & 1).astype(bool) for i in range(args.width)}
    st = ANFState(lines, init=init, nshots=len(xs))
    nq = st.nq
    ALL = st.ALL

    def comp(F):  # complement
        return ANFState.xor(F, {frozenset(): ALL})

    chain = [dict(start=-1, tof=0.0, clean=True, ops=[]) for _ in range(nq)]
    dead: dict[bytes, list] = collections.defaultdict(list)  # fp -> [(step, qubit)]
    live_count = []
    found = []

    def destroy(qb, step):
        if st.q[qb]:
            dead[fingerprint(st.q[qb])].append((step, qb))

    for step, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            live_count.append(sum(1 for i in range(nq) if st.q[i]))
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
            reads = list(qs)
            writes = list(qs[-2:])
        elif op == "HMR":
            reads = []
        for r in reads:
            chain[r]["clean"] = False
        if op == "HMR" and C:
            destroy(qs[0], step)
        for w in writes:
            if C:
                destroy(w, step)
        st.apply(op, toks, qs, c)
        if op == "HMR" and C:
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
            others = [i for i in range(nq) if i != w and st.q[i]]
            dup = [i for i in others if fingerprint(st.q[i]) in (fpv, fpc)]
            if dup:
                found.append(dict(kind="dup", step=step, qubit=w, with_qubit=dup[0], tof=ch["tof"], chain=ch["ops"][:]))
                continue
            for fp in (fpv, fpc):
                for s0, q0 in dead.get(fp, []):
                    if s0 >= ch["ops"][0]:
                        continue
                    window = live_count[s0:ch["ops"][0]]
                    peak = max(window) if window else 0
                    found.append(dict(kind="recomp", step=step, qubit=w, from_step=s0, from_qubit=q0,
                                      peak=int(peak), tof=ch["tof"], chain=ch["ops"][:]))
        live_count.append(sum(1 for i in range(nq) if st.q[i]))

    usable = [f for f in found if f["kind"] == "dup" or f["peak"] < args.cap]
    allrec = {}
    for f in found:
        k = (f["step"], f["qubit"])
        if k not in allrec or f["tof"] > allrec[k]["tof"]:
            allrec[k] = f
    print(f"all recomputation chains {len(allrec)}, Toffolis per shot ~ {sum(f['tof'] for f in allrec.values()):.3f}")
    for f in sorted(allrec.values(), key=lambda f: -f["tof"])[:25]:
        n36 = sum(1 for v in live_count[f.get("from_step", f["step"]):f["chain"][0]] if v >= args.cap)
        print(f"   line {f['step'] + 1} q{f['qubit']} tof {f['tof']:.3f} chain {[s + 1 for s in f['chain']][:6]} from {f.get('from_step', -2) + 1} span {f['chain'][0] - f.get('from_step', 0)} steps-at-cap {n36}")
    print(f"chains ending on an existing/earlier value: {len(found)}; usable (dup, or peak < {args.cap}): {len(usable)}")
    best = {}
    for f in usable:
        k = (f["step"], f["qubit"])
        if k not in best or f["tof"] > best[k]["tof"]:
            best[k] = f
    tot = sum(f["tof"] for f in best.values())
    print(f"distinct chains {len(best)}, Toffolis per shot inside them ~ {tot:.3f}")
    for f in sorted(best.values(), key=lambda f: -f["tof"])[:60]:
        extra = f" from line {f['from_step'] + 1} q{f['from_qubit']} peak {f['peak']}" if f["kind"] == "recomp" else f" = q{f['with_qubit']}"
        print(f"  {f['kind']:6} line {f['step'] + 1} q{f['qubit']}: tof {f['tof']:.3f} chain lines {[s + 1 for s in f['chain']][:8]}{extra}")
    for extra in (0, 1, 2, 3, 4):
        tot_e, n_e = packing(found, live_count, args.cap, extra)
        print(f"Q = {args.cap + extra}: keep {n_e} recomputed values alive, saving ~{tot_e:.2f} Toffolis/shot")
    if args.json:
        args.json.write_text(json.dumps(sorted(best.values(), key=lambda f: -f["tof"]), indent=0))



def packing(found, live_count, cap, extra):
    """Greedy: keep recomputed values alive in spare qubits when Q = cap + extra."""
    room = np.array([cap + extra - v for v in live_count], dtype=np.int64)
    best = {}
    for f in found:
        if f["kind"] != "recomp":
            continue
        k = (f["step"], f["qubit"])
        span = f["chain"][0] - f["from_step"]
        if k not in best or (f["tof"], -span) > (best[k]["tof"], -(best[k]["chain"][0] - best[k]["from_step"])):
            best[k] = f
    cands = sorted(best.values(), key=lambda f: -(f["tof"] / max(1, f["chain"][0] - f["from_step"])))
    total, used = 0.0, 0
    for f in cands:
        a, b = f["from_step"], f["chain"][0]
        if np.all(room[a:b] >= 1):
            room[a:b] -= 1
            total += f["tof"]
            used += 1
    return total, used


if __name__ == "__main__":
    main()
