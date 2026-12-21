"""SAT search for a rank-R bilinear algorithm for multiplication in F_{q^n} over F_q, q in {2, 4}.

Brent equations sum_r a_r[i] b_r[j] c_r[k] = T[i][j][k] (T = multiplication mod an irreducible f), with
F4 elements as two bits (lo + hi*w, w^2 = w + 1), products encoded with AND gates, sums as chained XORs.
Symmetry breaking: a_r and b_r normalized (first nonzero coordinate 1), term 0 fixed to a_0 = b_0 = e_0
(valid: x -> alpha*x acts transitively on nonzero linear forms), optional lex order on the a_r.

    python sat_rank.py --q 4 --n 5 --f 1 0 0 0 2 --R 11 --solver kissat404 --out sol.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time

MUL4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]


def tensor(q: int, n: int, f: list[int]) -> list[list[list[int]]]:
    """T[i][j] = coefficient list of t^(i+j) mod f (f monic, low->high, length n)."""
    mul = MUL4 if q == 4 else [[0, 0], [0, 1]]
    T = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            r = [0] * (2 * n - 1)
            r[i + j] = 1
            for k in range(2 * n - 2, n - 1, -1):
                c = r[k]
                if c:
                    for d in range(n):
                        r[k - n + d] ^= mul[c][f[d]]
                    r[k] ^= c   # leading coefficient of monic f
            T[i][j] = r[:n]
    return T


class CNF:
    def __init__(self):
        self.nv = 0
        self.cl: list[list[int]] = []

    def var(self) -> int:
        self.nv += 1
        return self.nv

    def AND(self, x: int, y: int) -> int:
        z = self.var()
        self.cl += [[-z, x], [-z, y], [z, -x, -y]]
        return z

    def xor_eq(self, xs: list[int], parity: int, chunk: int = 4) -> None:
        """XOR of literals xs == parity, chained in chunks with Tseitin outputs."""
        xs = list(xs)
        while len(xs) > chunk:
            head, xs = xs[:chunk - 1], xs[chunk - 1:]
            t = self.var()
            self._xor_direct(head + [t], 0)     # t = XOR(head)
            xs.append(t)
        self._xor_direct(xs, parity)

    def _xor_direct(self, xs: list[int], parity: int) -> None:
        k = len(xs)
        if k == 0:
            if parity:
                self.cl.append([])
            return
        for signs in itertools.product((0, 1), repeat=k):
            # forbid assignments with wrong parity: assignment bits = signs
            if sum(signs) % 2 != parity:
                self.cl.append([(-x if s else x) for x, s in zip(xs, signs)])


def build(q: int, n: int, f: list[int], R: int, lex: bool, fix0: bool, sym: bool = False):
    cnf = CNF()
    w = 2 if q == 4 else 1
    A = [[[cnf.var() for _ in range(w)] for _ in range(n)] for _ in range(R)]
    B = A if sym else [[[cnf.var() for _ in range(w)] for _ in range(n)] for _ in range(R)]
    C = [[[cnf.var() for _ in range(w)] for _ in range(n)] for _ in range(R)]
    T = tensor(q, n, f)

    def mul(u, v):
        if w == 1:
            return [cnf.AND(u[0], v[0])]
        a00, a11, a01, a10 = cnf.AND(u[0], v[0]), cnf.AND(u[1], v[1]), cnf.AND(u[0], v[1]), cnf.AND(u[1], v[0])
        return [[a00, a11], [a01, a10, a11]]   # lists of terms to XOR for lo, hi

    def xor_var(terms):
        if len(terms) == 1:
            return terms[0]
        t = cnf.var()
        cnf._xor_direct(list(terms) + [t], 0)
        return t

    # p[r][i][j] = a_r[i] * b_r[j] as bits
    P = [[[None] * n for _ in range(n)] for _ in range(R)]
    for r in range(R):
        for i in range(n):
            for j in range(n):
                if sym and j < i:
                    continue
                m = mul(A[r][i], B[r][j])
                P[r][i][j] = m if w == 1 else [xor_var(m[0]), xor_var(m[1])]
    for i in range(n):
        for j in range(n):
            if sym and j < i:
                continue
            for k in range(n):
                tv = T[i][j][k]
                lo_terms, hi_terms = [], []
                for r in range(R):
                    m = mul(P[r][i][j], C[r][k])
                    if w == 1:
                        lo_terms += m
                    else:
                        lo_terms += m[0]
                        hi_terms += m[1]
                cnf.xor_eq(lo_terms, tv & 1)
                if w == 2:
                    cnf.xor_eq(hi_terms, tv >> 1)
    # normalization of a_r, b_r: first nonzero coordinate equals 1
    if w == 2:
        for V in ((A,) if sym else (A, B)):
            for r in range(R):
                z = None   # z: all previous coordinates zero
                for i in range(n):
                    lo, hi = V[r][i]
                    if z is None:
                        cnf.cl.append([-hi])            # coordinate 0: if nonzero it is 1
                    else:
                        cnf.cl.append([-z, -hi])
                    nz = cnf.var()                      # nz_i <-> previous all zero and this zero
                    if z is None:
                        cnf.cl += [[-nz, -lo], [-nz, -hi], [nz, lo, hi]]
                    else:
                        cnf.cl += [[-nz, z], [-nz, -lo], [-nz, -hi], [nz, -z, lo, hi]]
                    z = nz
    if fix0:
        for i in range(n):
            for b in range(w):
                for V in ((A,) if sym else (A, B)):
                    v = V[0][i][b]
                    cnf.cl.append([v] if (i == 0 and b == 0) else [-v])
    if lex:
        # a_1 <= a_2 <= ... <= a_{R-1} lexicographically on the bit strings (terms 1..R-1; term 0 fixed)
        for r in range(1, R - 1):
            x = [bit for crd in A[r] for bit in crd]
            y = [bit for crd in A[r + 1] for bit in crd]
            eq = None
            for xi, yi in zip(x, y):
                # if prefix equal, then xi <= yi
                cnf.cl.append(([-eq] if eq else []) + [-xi, yi])
                e2 = cnf.var()   # e2 -> prefix equal and xi == yi
                base = [-e2] if True else []
                if eq:
                    cnf.cl.append([-e2, eq])
                cnf.cl += [[-e2, -xi, yi], [-e2, xi, -yi]]
                # e2 <- eq and xi==yi
                cnf.cl += [([-eq] if eq else []) + [xi, yi, e2], ([-eq] if eq else []) + [-xi, -yi, e2]]
                eq = e2
    return cnf, A, B, C, T


def decode(model, A, B, C, w):
    s = set(v for v in model if v > 0)
    def val(bits):
        return sum((1 << t) for t, b in enumerate(bits) if b in s)
    return [[[val(x) for x in V[r]] for V in (A, B, C)] for r in range(len(A))]


def check(sol, T, q, n):
    mul = MUL4 if q == 4 else [[0, 0], [0, 1]]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                acc = 0
                for a, b, c in sol:
                    acc ^= mul[mul[a[i]][b[j]]][c[k]]
                if acc != T[i][j][k]:
                    return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--solver", default="kissat404")
    ap.add_argument("--lex", action="store_true")
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--no-fix0", action="store_true")
    ap.add_argument("--dimacs")
    ap.add_argument("--out")
    args = ap.parse_args()
    t0 = time.time()
    cnf, A, B, C, T = build(args.q, args.n, args.f, args.R, args.lex, not args.no_fix0, args.sym)
    print(f"vars {cnf.nv} clauses {len(cnf.cl)} built in {time.time() - t0:.1f}s", flush=True)
    if args.dimacs:
        with open(args.dimacs, "w") as fh:
            fh.write(f"p cnf {cnf.nv} {len(cnf.cl)}\n")
            for c in cnf.cl:
                fh.write(" ".join(map(str, c)) + " 0\n")
        return
    from pysat.solvers import Solver
    with Solver(name=args.solver, bootstrap_with=cnf.cl) as s:
        ok = s.solve()
        print(f"{'SAT' if ok else 'UNSAT'} in {time.time() - t0:.1f}s", flush=True)
        if ok:
            sol = decode(s.get_model(), A, B, C, 2 if args.q == 4 else 1)
            sol = [t for t in sol if any(t[0]) and any(t[1]) and any(t[2])]
            good = check(sol, T, args.q, args.n)
            print(f"verified {good}, nonzero terms {len(sol)}")
            if args.out:
                json.dump(dict(q=args.q, n=args.n, f=args.f, terms=sol), open(args.out, "w"))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
