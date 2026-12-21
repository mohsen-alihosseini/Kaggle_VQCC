"""Exhaustive check of symmetric Frobenius-invariant schemes for F_{4^n} multiplication, orbit type n + n + 1.

xy = sum_{o=1,2} sum_k a_o(S^-k x) a_o(S^-k y) S^k c_o + Tr4(x) Tr4(y) lam. For fixed (a_1, a_2) the unknowns
(c_1, c_2, lam) enter linearly, so a scheme exists iff T lies in the F4-span of 2n + 1 symmetric tensors.
a_1 runs over sigma-orbit representatives of projective forms, a_2 over all forms.

    python brute_661.py --n 6 --f 1 0 0 1 1 2
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
from numba import njit

from sat_orbit import frob_matrix, inv4, matmul4
from sat_rank import MUL4, tensor

M4 = np.array(MUL4, dtype=np.uint8)
I4 = np.array([0, 1, 3, 2], dtype=np.uint8)


@njit(cache=True)
def reduce_basis(rows, mul, inv):
    """Row-reduce (in place copy) over F4; return reduced rows (pivot = 1) and pivot columns."""
    R = rows.copy()
    nr, nc = R.shape
    piv = np.full(nr, -1, np.int64)
    rk = 0
    for c in range(nc):
        p = -1
        for i in range(rk, nr):
            if R[i, c]:
                p = i
                break
        if p < 0:
            continue
        tmp = R[rk].copy(); R[rk] = R[p]; R[p] = tmp
        iv = inv[R[rk, c]]
        for j in range(nc):
            R[rk, j] = mul[iv, R[rk, j]]
        for i in range(nr):
            if i != rk and R[i, c]:
                f = R[i, c]
                for j in range(nc):
                    R[i, j] ^= mul[f, R[rk, j]]
        piv[rk] = c
        rk += 1
        if rk == nr:
            break
    return R[:rk], piv[:rk]


@njit(cache=True)
def reduce_vec(v, basis, piv, mul):
    w = v.copy()
    for l in range(basis.shape[0]):
        c = piv[l]
        f = w[c]
        if f:
            for j in range(w.shape[0]):
                w[j] ^= mul[f, basis[l, j]]
    return w


@njit(cache=True)
def scan(Ball, v0, Tv, reps, mul, inv):
    """Ball[a] = (n, D) tensors B_{a, e_m}; returns list of (a1, a2) with T in span."""
    na, n, D = Ball.shape
    hits = []
    for ia in range(reps.shape[0]):
        a1 = reps[ia]
        rows = np.zeros((n + 1, D), np.uint8)
        rows[:n] = Ball[a1]
        rows[n] = v0
        basis, piv = reduce_basis(rows, mul, inv)
        t = reduce_vec(Tv, basis, piv, mul)
        for a2 in range(na):
            M = np.zeros((n + 1, D), np.uint8)
            for m in range(n):
                M[m] = reduce_vec(Ball[a2, m], basis, piv, mul)
            M[n] = t
            b2, p2 = reduce_basis(M[:n], mul, inv)
            r = reduce_vec(t, b2, p2, mul)
            ok = True
            for j in range(D):
                if r[j]:
                    ok = False
                    break
            if ok:
                hits.append((a1, a2))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    args = ap.parse_args()
    n, f = args.n, args.f
    S = frob_matrix(n, f)
    Si = inv4(S)
    T = tensor(4, n, f)
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    D = len(pairs) * n
    Tv = np.array([T[i][j][k] for i, j in pairs for k in range(n)], np.uint8)
    # projective forms: first nonzero coordinate 1
    forms = []
    for co in itertools.product(range(4), repeat=n):
        nz = [x for x in co if x]
        if nz and nz[0] == 1:
            forms.append(list(co))
    idx = {tuple(a): i for i, a in enumerate(forms)}

    def norm(a):
        nz = next(x for x in a if x)
        iv = [0, 1, 3, 2][nz]
        return tuple(MUL4[iv][x] for x in a)

    Spow = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
    Sipow = [[[1 if i == j else 0 for j in range(n)] for i in range(n)]]
    for _ in range(n - 1):
        Spow.append(matmul4(S, Spow[-1]))
        Sipow.append(matmul4(Sipow[-1], Si))
    # sigma-orbit representatives of projective forms
    seen, reps = set(), []
    for a in forms:
        if tuple(a) in seen:
            continue
        reps.append(idx[tuple(a)])
        for k in range(n):
            seen.add(norm(matmul4([a], Sipow[k])[0]))
    Ball = np.zeros((len(forms), n, D), np.uint8)
    for ai, a in enumerate(forms):
        imgs = [matmul4([a], Sipow[k])[0] for k in range(n)]      # a S^-k
        for m in range(n):
            vec = np.zeros(D, np.uint8)
            for k in range(n):
                ck = [Spow[k][r][m] for r in range(n)]            # S^k e_m
                ak = imgs[k]
                for p, (i, j) in enumerate(pairs):
                    s = MUL4[ak[i]][ak[j]]
                    if s:
                        for r in range(n):
                            vec[p * n + r] ^= MUL4[s][ck[r]]
            Ball[ai, m] = vec
    # fixed term: Tr4(x) Tr4(y) * 1, Tr4 as row vector = sum_k e_0^T-free: compute from S: tr(x) = sum_k (S^k x)_coords of constant
    # Tr4 functional: x -> coefficient of t^0 in sum_k S^k x is not Tr4 in general; build it from the fixed vector of S^-1 instead
    # fixed forms: a S^-1 = a
    fixed = [a for a in forms if tuple(matmul4([a], Si)[0]) == tuple(a)]
    assert len(fixed) == 1, fixed
    tr = fixed[0]
    v0 = np.zeros(D, np.uint8)
    for p, (i, j) in enumerate(pairs):
        v0[p * n + 0] = MUL4[tr[i]][tr[j]]      # output = constant 1 (coordinate t^0); lam scales it
    t0 = time.time()
    hits = scan(Ball, v0, Tv, np.array(reps, np.int64), M4, I4)
    print(f"n={n}: {len(forms)} forms, {len(reps)} sigma-orbit reps; {len(hits)} (a1, a2) pairs give a scheme "
          f"({time.time() - t0:.1f}s)")
    for a1, a2 in hits[:10]:
        print("  a1", forms[a1], "a2", forms[a2])


if __name__ == "__main__":
    main()
