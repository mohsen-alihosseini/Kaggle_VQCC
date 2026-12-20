"""Exact audit for Toffolis that a measurement or Clifford phases can replace (invsqrt).

Two rewrites are checked at every Toffoli-like gate, exactly over all x in [1, max_x] and all
measurement outcomes (ANF values from kmx_anf.ANFState):

  rebuild  CCX a b t [cond C] whose target afterwards is affine in the other qubits:
           C*t_after == C*(XOR_i q_i [+ 1]).  Then
               PUSH C; HMR t m; CX q_i t ...; [X t]; Z t if m; CZ a b if m; POP
           is equal: the HMR leaves (-1)^(m t_before), t_before = L + a b under C, and the two
           conditional phases cancel it. Saves P(C) Toffolis per shot.
  quad     CCZ a b c [cond C] whose phase C*a*b*c is a quadratic form of the current qubits:
           C*abc == C*(XOR q_i q_j + XOR q_k [+ 1]).  Replaced by CZ / Z / NEG under C.

The systems are solved on a random projection of the x axis first (cheap); a candidate is then
checked exactly on every x before it is reported. Values are unchanged by both rewrites, so all
reported rewrites compose; --apply writes the rewritten circuit.

    python scripts/meas_audit.py circuit.kmb [--apply out.kmb] [--json out.json] [--max-x N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from kmx_anf import EMPTY, ANFState, prob
from kmx_sim import load_lines, parse


def project(F: dict, cols: np.ndarray, monos: dict) -> np.ndarray:
    """Bits of ANF F at sampled x columns, one block per monomial in `monos`."""
    w, b = cols // 64, cols % 64
    out = np.zeros(len(monos) * len(cols), dtype=np.uint8)
    for m, a in F.items():
        k = monos[m]
        out[k * len(cols):(k + 1) * len(cols)] = (a[w] >> b.astype(np.uint64)) & np.uint64(1)
    return out


def gf2_solve(A: np.ndarray, y: np.ndarray):
    """x with A^T x = y over GF(2) (rows of A are the vectors), or None. Dense uint8 elimination."""
    n = A.shape[0]
    M = np.concatenate([A, np.eye(n, dtype=np.uint8)], axis=1)
    piv_cols = []
    r = 0
    ncol = A.shape[1]
    for col in range(ncol):
        if r == n:
            break
        nz = np.flatnonzero(M[r:, col])
        if not len(nz):
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, col])
        rows = rows[rows != r]
        M[rows] ^= M[r]
        piv_cols.append(col)
        r += 1
    # express y in the row space
    v = y.copy()
    combo = np.zeros(n, dtype=np.uint8)
    for i, col in enumerate(piv_cols):
        if v[col]:
            v ^= M[i, :ncol]
            combo ^= M[i, ncol:]
    if v.any():
        return None
    return np.flatnonzero(combo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--samples", type=int, default=3000, help="projected x columns")
    ap.add_argument("--apply", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--no-quad", action="store_true")
    args = ap.parse_args()

    lines = load_lines(args.circuit)
    st = ANFState(lines, args.max_x, args.width)
    rng = np.random.default_rng(7)
    cols = np.sort(rng.choice(args.max_x, size=min(args.samples, args.max_x), replace=False))
    next_bit = 1 + max([int(t[1:]) for ln in lines for t in ln.split() if t[0] == "b" and t[1:].isdigit()] + [0])
    found: dict[int, tuple] = {}
    stats = {"CCX": 0, "CCZ": 0}
    t0 = time.time()

    def suffix(step):
        toks = lines[step].split()
        return toks[toks.index("if") + 1] if "if" in toks else None

    def solve(rows: list[dict], g: dict):
        monos = {}
        for F in rows + [g]:
            for m in F:
                monos.setdefault(m, len(monos))
        A = np.stack([project(F, cols, monos) for F in rows]) if rows else np.zeros((0, 1), np.uint8)
        y = project(g, cols, monos)
        S = gf2_solve(A, y)
        if S is None:
            return None
        acc: dict = {}
        for i in S:
            ANFState.xor_into(acc, rows[i])
        return list(S) if ANFState.equal(acc, g) else "projection-only"

    def on_op(step, op, qs, c, s: ANFState):
        nonlocal next_bit
        if op not in ("CCX", "CCZ"):
            return
        C = s.cond(c)
        if not C:
            return
        q = s.q
        Cq = lambda F: s.cmul_q(C, F)  # noqa: E731
        live = [i for i in range(s.nq) if q[i]]
        if op == "CCX":
            stats["CCX"] += 1
            a, b, t = qs
            after = s.xor(Cq(q[t]), Cq(s.mul(q[a], q[b])))
            others = [i for i in live if i != t]
            S = solve([Cq(q[i]) for i in others] + [s.const(C)], after)
            if S is None:
                return
            if S == "projection-only":
                print(f"  line {step + 1}: projection-only candidate (rebuild) {lines[step]}")
                return
            m = next_bit
            next_bit += 1
            cc = suffix(step)
            ops = ([f"PUSH_CONDITION if {cc}"] if cc is not None else []) + [f"HMR q{t} b{m}"]
            ops += [f"CX q{others[i]} q{t}" for i in S if i < len(others)]
            if len(others) in S:
                ops.append(f"X q{t}")
            ops += [f"Z q{t} if b{m}", f"CZ q{a} q{b} if b{m}"]
            ops += ["POP_CONDITION"] if cc is not None else []
            found[step] = ("rebuild", ops, prob(C, s.nvars))
            print(f"  line {step + 1}: rebuild  P={found[step][2]:.3f}  {lines[step]}  -> L={[others[i] for i in S if i < len(others)]}{'+1' if len(others) in S else ''}", flush=True)
        elif op == "CCZ" and not args.no_quad:
            stats["CCZ"] += 1
            a, b, cz = qs
            g = Cq(s.mul(s.mul(q[a], q[b]), q[cz]))
            if not g:
                return
            labels, rows = [], []
            for i, j in itertools.combinations(live, 2):
                F = Cq(s.mul(q[i], q[j]))
                if F:
                    labels.append(("CZ", i, j))
                    rows.append(F)
            for i in live:
                labels.append(("Z", i))
                rows.append(Cq(q[i]))
            labels.append(("NEG",))
            rows.append(s.const(C))
            S = solve(rows, g)
            if S is None:
                return
            if S == "projection-only":
                print(f"  line {step + 1}: projection-only candidate (quad) {lines[step]}")
                return
            cc = suffix(step)
            sfx = f" if {cc}" if cc is not None else ""
            ops = []
            for i in S:
                lab = labels[i]
                ops.append(f"CZ q{lab[1]} q{lab[2]}{sfx}" if lab[0] == "CZ" else f"Z q{lab[1]}{sfx}" if lab[0] == "Z" else f"NEG{sfx}")
            found[step] = ("quad", ops, prob(C, s.nvars))
            print(f"  line {step + 1}: quad  P={found[step][2]:.3f}  {lines[step]}  -> {ops}", flush=True)

    st.run(on_op)
    saved = sum(v[2] for v in found.values())
    print(f"audited {stats}; rewrites {len(found)}; Toffolis saved per shot ~ {saved:.3f}; {time.time() - t0:.0f}s")
    if args.json:
        args.json.write_text(json.dumps({str(k + 1): [lines[k]] + list(v) for k, v in sorted(found.items())}, indent=0))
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
        print("wrote", args.apply, len(lines), "->", len(out), "lines")


if __name__ == "__main__":
    main()
