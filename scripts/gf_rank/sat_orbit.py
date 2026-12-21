"""SAT search for Frobenius-invariant bilinear algorithms for multiplication in F_{4^n} over F_4.

sigma: x -> x^4 is F4-linear on F_{4^n} (matrix S on the polynomial basis mod f) and preserves multiplication, so
images of a term (a, b, c) are (a S^-k, b S^-k, S^k c). A scheme is a union of sigma-orbits: for each orbit size
s | n, one base term with sigma^s fixing each factor exactly, plus its s images. Only base terms are variables;
images are F2-linear functions of their bits (XOR constraints). Optional --sym sets b = a.

    python sat_orbit.py --n 6 --f 1 0 0 1 1 2 --orbits 6 6 1 --sym
"""

from __future__ import annotations

import argparse
import json
import time

from sat_rank import CNF, MUL4, check, tensor

INV4 = [0, 1, 3, 2]


def matmul4(A, B):
    n, m, p = len(A), len(B), len(B[0])
    out = [[0] * p for _ in range(n)]
    for i in range(n):
        for k in range(m):
            if A[i][k]:
                for j in range(p):
                    out[i][j] ^= MUL4[A[i][k]][B[k][j]]
    return out


def inv4(M):
    n = len(M)
    A = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(i for i in range(c, n) if A[i][c])
        A[c], A[p] = A[p], A[c]
        iv = INV4[A[c][c]]
        A[c] = [MUL4[iv][x] for x in A[c]]
        for i in range(n):
            if i != c and A[i][c]:
                f = A[i][c]
                A[i] = [x ^ MUL4[f][y] for x, y in zip(A[i], A[c])]
    return [row[n:] for row in A]


def frob_matrix(n, f):
    """S[:, i] = coordinates of t^(4i) mod f."""
    S = [[0] * n for _ in range(n)]
    for i in range(n):
        r = [0] * (4 * n)
        r[4 * i] = 1
        for k in range(len(r) - 1, n - 1, -1):
            c = r[k]
            if c:
                for d in range(n):
                    r[k - n + d] ^= MUL4[c][f[d]]
                r[k] ^= c
        for j in range(n):
            S[j][i] = r[j]
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    ap.add_argument("--orbits", type=int, nargs="+", required=True)
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--solver", default="cadical195")
    ap.add_argument("--out")
    args = ap.parse_args()
    n, f = args.n, args.f
    S = frob_matrix(n, f)
    Sinv = inv4(S)
    T = tensor(4, n, f)
    cnf = CNF()

    def newvec():
        return [[cnf.var(), cnf.var()] for _ in range(n)]

    def lin(M, vec, row_action):
        """F4-linear image of a vector of (lo, hi) bit pairs: row_action -> v M (row vector), else M v."""
        out = []
        for i in range(n):
            lo_terms, hi_terms = [], []
            for j in range(n):
                m = M[j][i] if row_action else M[i][j]
                if not m:
                    continue
                lo, hi = vec[j]
                # m * (lo + hi w): 1 -> (lo, hi); w -> (hi, lo^hi); w^2 -> (lo^hi, lo)
                if m == 1:
                    lo_terms += [lo]; hi_terms += [hi]
                elif m == 2:
                    lo_terms += [hi]; hi_terms += [lo, hi]
                else:
                    lo_terms += [lo, hi]; hi_terms += [lo]
            pair = []
            for terms in (lo_terms, hi_terms):
                # cancel duplicates (x ^ x = 0)
                cnt = {}
                for t in terms:
                    cnt[t] = cnt.get(t, 0) ^ 1
                terms = [t for t, c in cnt.items() if c]
                if not terms:
                    z = cnf.var(); cnf.cl.append([-z]); pair.append(z)
                elif len(terms) == 1:
                    pair.append(terms[0])
                else:
                    z = cnf.var(); cnf.xor_eq(terms + [z], 0); pair.append(z)
            out.append(pair)
        return out

    def equal(u, v):
        for (a, b), (c, d) in zip(u, v):
            cnf.cl += [[-a, c], [a, -c], [-b, d], [b, -d]]

    terms = []   # list of (A, B, C) bit-vectors for all R terms
    bases = []
    for s in args.orbits:
        assert n % s == 0
        a = newvec(); b = a if args.sym else newvec(); c = newvec()
        bases.append((a, b, c))
        cur = (a, b, c)
        for k in range(s):
            terms.append(cur)
            na = lin(Sinv, cur[0], True)
            nb = na if args.sym else lin(Sinv, cur[1], True)
            nc = lin(S, cur[2], False)
            cur = (na, nb, nc)
        # closure: sigma^s fixes the base term factorwise
        equal(cur[0], a); equal(cur[2], c)
        if not args.sym:
            equal(cur[1], b)
    R = len(terms)

    def mul(u, v):
        return [[cnf.AND(u[0], v[0]), cnf.AND(u[1], v[1])],
                [cnf.AND(u[0], v[1]), cnf.AND(u[1], v[0]), cnf.AND(u[1], v[1])]]

    def xor_var(ts):
        if len(ts) == 1:
            return ts[0]
        z = cnf.var(); cnf._xor_direct(list(ts) + [z], 0); return z

    for i in range(n):
        for j in range(n):
            if args.sym and j < i:
                continue
            P = []
            for (A, B, C) in terms:
                m = mul(A[i], B[j])
                P.append([xor_var(m[0]), xor_var(m[1])])
            for k in range(n):
                lo_t, hi_t = [], []
                for p, (A, B, C) in zip(P, terms):
                    m = mul(p, C[k])
                    lo_t += m[0]; hi_t += m[1]
                cnf.xor_eq(lo_t, T[i][j][k] & 1)
                cnf.xor_eq(hi_t, T[i][j][k] >> 1)
    # normalize base a (and b): first nonzero coordinate 1 (scalars can move to c: sigma commutes with F4 scalars)
    for (a, b, c) in bases:
        for V in ((a,) if args.sym else (a, b)):
            z = None
            for i in range(n):
                lo, hi = V[i]
                cnf.cl.append([-hi] if z is None else [-z, -hi])
                nz = cnf.var()
                if z is None:
                    cnf.cl += [[-nz, -lo], [-nz, -hi], [nz, lo, hi]]
                else:
                    cnf.cl += [[-nz, z], [-nz, -lo], [-nz, -hi], [nz, -z, lo, hi]]
                z = nz
    t0 = time.time()
    print(f"n={n} orbits {args.orbits} (R={R}) sym={args.sym}: vars {cnf.nv} clauses {len(cnf.cl)}", flush=True)
    from pysat.solvers import Solver
    with Solver(name=args.solver, bootstrap_with=cnf.cl) as sv:
        ok = sv.solve()
        print(f"{'SAT' if ok else 'UNSAT'} in {time.time() - t0:.1f}s", flush=True)
        if ok:
            pos = set(v for v in sv.get_model() if v > 0)
            val = lambda vec: [(1 if lo in pos else 0) | (2 if hi in pos else 0) for lo, hi in vec]
            sol = [(val(A), val(B), val(C)) for A, B, C in terms]
            sol = [t for t in sol if any(t[0]) and any(t[1]) and any(t[2])]
            print(f"verified {check(sol, T, 4, n)}, nonzero terms {len(sol)}")
            if args.out:
                json.dump(dict(n=n, f=f, orbits=args.orbits, terms=sol), open(args.out, "w"))


if __name__ == "__main__":
    main()
