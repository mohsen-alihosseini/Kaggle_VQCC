"""Exact symbolic value simulator for kickmix circuits.

Each qubit value is a Boolean function of the input x and of the random measurement outcomes
r_0, r_1, ... (one per HMR). It is stored in algebraic normal form over the outcomes:

    value(x, r) = XOR over monomials M of  coeff_M(x) * prod_{k in M} r_k

with coeff_M bit-packed over every x in [1, max_x]. Classical bits are ANFs over the outcomes
with constant coefficients. Because the ANF of a Boolean function is unique, an identity between
two values holds for *every* x and *every* outcome pattern iff their ANFs are equal; this makes
gate-reduction and rank checks exhaustive (no sampling of outcomes).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kmx_sim import load_lines, pack_bool, parse

EMPTY = frozenset()


class ANFState:
    def __init__(self, lines: list[str], max_x: int = 0, width: int = 0, init: dict | None = None, nshots: int = 0):
        """Shots are x = 1..max_x on qubits 0..width-1 (invsqrt), or, with `init`, `nshots` shots whose
        initial value of qubit i is the bool array init[i] (all other qubits start at 0)."""
        self.lines = lines
        self.nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
        n = nshots if init is not None else max_x
        self.nwords = (n + 63) // 64
        self.ALL = pack_bool(np.ones(n, dtype=bool), self.nwords)
        self.q: list[dict] = [dict() for _ in range(self.nq)]
        if init is None:
            xs = np.arange(1, max_x + 1, dtype=np.uint64)
            init = {i: ((xs >> np.uint64(i)) & np.uint64(1)).astype(bool) for i in range(width)}
        for i, b in init.items():
            v = pack_bool(np.asarray(b, dtype=bool), self.nwords)
            if np.any(v):
                self.q[i][EMPTY] = v
        self.bits: dict[int, frozenset] = {}  # bit -> set of monomials (coefficient 1)
        self.stack: list[frozenset] = []
        self.nvars = 0
        self.max_terms = 0

    # ---- x-independent ANFs (sets of monomials) ----
    @staticmethod
    def cmul(A: frozenset, B: frozenset) -> frozenset:
        out: set = set()
        for a in A:
            for b in B:
                out ^= {a | b}
        return frozenset(out)

    def cond(self, c) -> frozenset:
        C = frozenset({EMPTY})
        for s in self.stack:
            C = self.cmul(C, s)
        if c is not None:
            C = self.cmul(C, self.bits.get(c, frozenset()))
        return C

    # ---- qubit ANFs (dict monomial -> packed array) ----
    def const(self, C: frozenset) -> dict:
        return {m: self.ALL.copy() for m in C}

    @staticmethod
    def xor_into(F: dict, G: dict) -> None:
        for m, a in G.items():
            if m in F:
                r = F[m] ^ a
                if np.any(r):
                    F[m] = r
                else:
                    del F[m]
            else:
                F[m] = a.copy()

    @staticmethod
    def xor(F: dict, G: dict) -> dict:
        out = {m: a.copy() for m, a in F.items()}
        ANFState.xor_into(out, G)
        return out

    @staticmethod
    def mul(F: dict, G: dict) -> dict:
        out: dict = {}
        for m1, a1 in F.items():
            for m2, a2 in G.items():
                p = a1 & a2
                if np.any(p):
                    ANFState.xor_into(out, {m1 | m2: p})
        return out

    def cmul_q(self, C: frozenset, F: dict) -> dict:
        out: dict = {}
        for m1 in C:
            for m2, a in F.items():
                self.xor_into(out, {m1 | m2: a})
        return out

    @staticmethod
    def equal(F: dict, G: dict) -> bool:
        if F.keys() != G.keys():
            return False
        return all(np.array_equal(F[m], G[m]) for m in F)

    def is_x_only(self, F: dict) -> bool:
        return all(m == EMPTY for m in F)

    # ---- simulation ----
    def apply(self, op, toks, qs, c):
        if op == "PUSH_CONDITION":
            self.stack.append(self.bits.get(c, frozenset()) if c is not None else frozenset({EMPTY}))
            return
        if op == "POP_CONDITION":
            self.stack.pop()
            return
        if op in ("Z", "CZ", "CCZ", "Z_POW", "NEG", "APPEND_TO_REGISTER", "REGISTER"):
            return
        C = self.cond(c)
        q = self.q
        if op == "BIT_INVERT":
            b = int(toks[1][1:])
            self.bits[b] = frozenset(set(self.bits.get(b, frozenset())) ^ set(C))
            return
        if not C:
            return
        if op == "X":
            self.xor_into(q[qs[0]], self.const(C))
        elif op == "CX":
            self.xor_into(q[qs[1]], self.cmul_q(C, q[qs[0]]))
        elif op == "CCX":
            self.xor_into(q[qs[2]], self.cmul_q(C, self.mul(q[qs[0]], q[qs[1]])))
        elif op == "SWAP":
            a, b = qs
            d = self.cmul_q(C, self.xor(q[a], q[b]))
            self.xor_into(q[a], d)
            self.xor_into(q[b], d)
        elif op == "CSWAP":
            cc, a, b = qs
            d = self.cmul_q(C, self.mul(q[cc], self.xor(q[a], q[b])))
            self.xor_into(q[a], d)
            self.xor_into(q[b], d)
        elif op == "HMR":
            t = qs[0]
            b = int(toks[2][1:])
            r = frozenset({frozenset({self.nvars})})
            self.nvars += 1
            # qubit: reset where C holds -> q ^= C*q
            self.xor_into(q[t], self.cmul_q(C, q[t]))
            # bit: C*r xor (1 xor C)*old
            old = self.bits.get(b, frozenset())
            new = set(self.cmul(C, r)) ^ set(old) ^ set(self.cmul(C, old))
            self.bits[b] = frozenset(new)
        else:
            raise ValueError(f"unknown op {op!r}")
        for i in qs:
            self.max_terms = max(self.max_terms, len(q[i]))

    def run(self, on_op=None):
        for step, ln in enumerate(self.lines):
            op, toks, qs, c = parse(ln)
            if on_op is not None and op not in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER", "BIT_INVERT"):
                on_op(step, op, qs, c, self)
            self.apply(op, toks, qs, c)

    # ---- linear algebra over ANF vectors ----
    @staticmethod
    def solve(rows: list[dict], g: dict):
        """Indices S with XOR(rows[S]) == g as ANFs, or None."""
        monos = sorted({m for r in rows for m in r} | set(g), key=lambda s: (len(s), sorted(s)))
        idx = {m: i for i, m in enumerate(monos)}
        if not monos:
            return []
        nw = len(next(iter(next((r for r in rows if r), g).values()))) if (any(rows) or g) else 0

        def vec(F):
            v = np.zeros((len(monos), nw), dtype=np.uint64)
            for m, a in F.items():
                v[idx[m]] = a
            return v.ravel()

        basis = []
        for i, r in enumerate(rows):
            v = vec(r)
            combo = 1 << i
            for pw, pb, bv, bc in basis:
                if v[pw] & pb:
                    v ^= bv
                    combo ^= bc
            nz = np.flatnonzero(v)
            if len(nz):
                w = nz[0]
                word = int(v[w])
                basis.append((w, np.uint64(word & -word), v, combo))
        v = vec(g)
        combo = 0
        for pw, pb, bv, bc in basis:
            if v[pw] & pb:
                v ^= bv
                combo ^= bc
        if np.any(v):
            return None
        return [i for i in range(len(rows)) if combo >> i & 1]

    @staticmethod
    def rank(rows: list[dict]) -> int:
        monos = sorted({m for r in rows for m in r}, key=lambda s: (len(s), sorted(s)))
        if not monos:
            return 0
        idx = {m: i for i, m in enumerate(monos)}
        nw = len(next(iter(next(r for r in rows if r).values())))
        basis = []
        for r in rows:
            v = np.zeros((len(monos), nw), dtype=np.uint64)
            for m, a in r.items():
                v[idx[m]] = a
            v = v.ravel()
            for pw, pb, bv in basis:
                if v[pw] & pb:
                    v ^= bv
            nz = np.flatnonzero(v)
            if len(nz):
                w = nz[0]
                word = int(v[w])
                basis.append((w, np.uint64(word & -word), v))
        return len(basis)


def prob(C: frozenset, nvars: int, samples: int = 4096, seed: int = 0) -> float:
    """P(C = 1) for uniformly random outcomes (Monte Carlo; for reporting only)."""
    if not C:
        return 0.0
    rng = np.random.default_rng(seed)
    used = sorted({k for m in C for k in m})
    if not used:
        return float(len(C) % 2)
    R = rng.integers(0, 2, size=(samples, len(used)), dtype=np.uint8).astype(bool)
    col = {k: i for i, k in enumerate(used)}
    val = np.zeros(samples, dtype=bool)
    for m in C:
        t = np.ones(samples, dtype=bool)
        for k in m:
            t &= R[:, col[k]]
        val ^= t
    return float(val.mean())


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    a = ap.parse_args()
    st = ANFState(load_lines(a.circuit), a.max_x, a.width)
    st.run()
    print("vars", st.nvars, "max terms per qubit", st.max_terms)
    print("final non-zero qubits:", [i for i in range(st.nq) if st.q[i]])
    print("final qubits depending on outcomes:", [i for i in range(st.nq) if not st.is_x_only(st.q[i])])
