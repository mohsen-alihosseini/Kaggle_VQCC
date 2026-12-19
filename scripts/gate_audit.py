"""Find Toffoli-like gates (and rotations) that act trivially on every reachable state; remove them.

Modes:
  invsqrt circuit.kmb                      shots = every x in [1, 3133452]
  loader  angle_k_K.kmb --npz submission.npz --k K
                                           shots = every address in both directions (outputs start
                                           at words[K-1] forward, words[K] reverse)

Uses the exact symbolic simulator in kmx_anf.py: each qubit is an ANF over the random measurement
outcomes with coefficients bit-packed over every x in [1, max_x]. For each gate, under its classical
condition C, the firing function is tested as an ANF identity, so a reduction holds for every x and
every outcome pattern:

  never   - C*(a&b) == 0                               -> delete
  impl    - C*(a&b) == C*a  (CCZ: == a pair / single)  -> CX / CZ / Z / SWAP (Clifford, free)
  affine  - C*(a&b) == XOR of C*q_i (+ C)              -> CX fan-in / Z products (free)

Z_POW whose qubit is 0 whenever it executes is deleted (saves a rotation).
Reductions are exact on every reachable state, so they compose; --apply writes the reduced circuit.

    python scripts/gate_audit.py invsqrt circuit.kmb [--apply out.kmb] [--max-x N]
    python scripts/gate_audit.py loader angle_k_3.kmb --npz submission.npz --k 3 --apply out.kmb
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from kmx_anf import ANFState, prob
from kmx_sim import load_lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["invsqrt", "loader"])
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--npz", type=Path, help="loader mode: dfthcsos submission.npz (angle_words)")
    ap.add_argument("--k", type=int, help="loader mode: loader index")
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--no-affine", action="store_true")
    ap.add_argument("--ops", default="CCX,CCZ,CSWAP,Z_POW")
    ap.add_argument("--kinds", default="never,impl,affine,dead")
    ap.add_argument("--apply", type=Path, help="write reduced circuit (.kmx or .kmb)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    lines = load_lines(args.circuit)
    if args.mode == "invsqrt":
        st = ANFState(lines, args.max_x, args.width)
    else:
        words = np.load(args.npz)["angle_words"].astype(np.int64)
        L = words.shape[0]
        k = args.k
        fwd = words[:, 5 * (k - 1):5 * k] if k > 0 else np.zeros((L, 5), dtype=np.int64)
        rev = words[:, 5 * k:5 * k + 5]
        start = np.concatenate([fwd, rev])            # (2L, 5) initial output words
        addr = np.concatenate([np.arange(L), np.arange(L)])
        init = {j: (addr >> j) & 1 for j in range(11)}
        for w in range(5):
            for j in range(7):
                init[11 + 7 * w + j] = (start[:, w] >> j) & 1
        st = ANFState(lines, init=init, nshots=2 * L)
    nq = st.nq
    found: dict[int, tuple] = {}
    audited = collections.Counter()
    keep_ops, keep_kinds = set(args.ops.split(",")), set(args.kinds.split(","))

    def suffix(step):
        toks = lines[step].split()
        return (" " + " ".join(toks[toks.index("if"):])) if "if" in toks else ""

    def on_op(step, op, qs, c, s: ANFState):
        if op not in keep_ops:
            return
        C = s.cond(c)
        if not C:
            found[step] = ("dead", [], 0.0)
            return
        w = prob(C, s.nvars)
        sfx = suffix(step)
        q = s.q
        Cq = lambda F: s.cmul_q(C, F)  # noqa: E731
        Cone = s.const(C)
        rep = None
        if op == "Z_POW":
            if not Cq(q[qs[0]]):
                rep = ("never", [])
            if rep:
                found[step] = (rep[0], rep[1], w)
            return
        audited[op] += 1
        if op == "CCX":
            a, b, t = qs
            g = Cq(s.mul(q[a], q[b]))
            if not g:
                rep = ("never", [])
            elif s.equal(g, Cq(q[a])):
                rep = ("impl", [f"CX q{a} q{t}{sfx}"])
            elif s.equal(g, Cq(q[b])):
                rep = ("impl", [f"CX q{b} q{t}{sfx}"])
            elif not args.no_affine:
                others = [i for i in range(nq) if i != t and q[i]]
                S = s.solve([Cq(q[i]) for i in others] + [Cone], g)
                if S is not None:
                    ops = [f"CX q{others[i]} q{t}{sfx}" for i in S if i < len(others)]
                    if len(others) in S:
                        ops.append(f"X q{t}{sfx}")
                    rep = ("affine", ops)
        elif op == "CCZ":
            a, b, cc = qs
            g = Cq(s.mul(s.mul(q[a], q[b]), q[cc]))
            if not g:
                rep = ("never", [])
            else:
                for x, y in ((a, b), (a, cc), (b, cc)):
                    if s.equal(g, Cq(s.mul(q[x], q[y]))):
                        rep = ("impl", [f"CZ q{x} q{y}{sfx}"])
                        break
                if rep is None:
                    for x in (a, b, cc):
                        if s.equal(g, Cq(q[x])):
                            rep = ("impl", [f"Z q{x}{sfx}"])
                            break
                if rep is None and not args.no_affine:
                    zq = [i for i in range(nq) if q[i]]
                    S = s.solve([Cq(q[i]) for i in zq] + [Cone], g)
                    if S is not None:
                        ops = [f"Z q{zq[i]}{sfx}" for i in S if i < len(zq)]
                        if len(zq) in S:
                            ops.append(f"NEG{sfx}")
                        rep = ("affine", ops)
        elif op == "CSWAP":
            cc, a, b = qs
            ab = s.xor(q[a], q[b])
            d = Cq(s.mul(q[cc], ab))
            if not d:
                rep = ("never", [])
            elif s.equal(d, Cq(ab)):
                rep = ("impl", [f"SWAP q{a} q{b}{sfx}"])
            elif not args.no_affine:
                others = [i for i in range(nq) if i not in (a, b) and q[i]]
                S = s.solve([Cq(q[i]) for i in others] + [Cone], d)
                if S is not None:
                    ops = []
                    for i in S:
                        if i < len(others):
                            ops += [f"CX q{others[i]} q{a}{sfx}", f"CX q{others[i]} q{b}{sfx}"]
                    if len(others) in S:
                        ops += [f"X q{a}{sfx}", f"X q{b}{sfx}"]
                    rep = ("affine", ops)
        if rep is not None:
            found[step] = (rep[0], rep[1], w)

    st.run(on_op)
    found = {k: v for k, v in found.items() if v[0] in keep_kinds}

    kinds = collections.Counter()
    saved = collections.Counter()
    for step, (kind, ops, w) in found.items():
        op = lines[step].split()[0]
        kinds[(op, kind)] += 1
        saved[(op, kind)] += w
    print(f"symbolic vars {st.nvars}, max ANF terms {st.max_terms}; audited {dict(audited)}")
    for k in sorted(kinds):
        print(f"  {k[0]:6} {k[1]:7} count={kinds[k]:5d}  expected executions saved/shot={saved[k]:.3f}")
    tof = sum(v for (op, kind), v in saved.items() if op in ("CCX", "CCZ", "CSWAP"))
    rot = sum(1 for s_, v in found.items() if lines[s_].startswith("Z_POW") and v[2] > 0)
    print(f"Toffoli-like saved per shot ~ {tof:.3f}; Z_POW removed: {rot}")
    if args.json:
        args.json.write_text(json.dumps({str(s_): [lines[s_]] + list(v) for s_, v in sorted(found.items())}, indent=0))
    if args.apply:
        out = []
        for step, ln in enumerate(lines):
            out.extend(found[step][1] if step in found else [ln])
        text = "\n".join(out) + "\n"
        if args.apply.suffix == ".kmx":
            args.apply.write_text(text)
        else:
            import kickmix as km

            km.Circuit(text).to_file(str(args.apply), format="kmb")
        print("wrote", args.apply, "ops", len(lines), "->", len(out))


if __name__ == "__main__":
    main()
