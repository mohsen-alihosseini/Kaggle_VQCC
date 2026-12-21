"""Orbit-ansatz search for bilinear multiplication algorithms in F_{4^n} over F_4.

Field F_{2^(2n)} via log tables; F4 = {0, 1, w, w^2} inside it; F4-linear forms are x -> Tr4(beta x).
Ansatz: R terms a_r(x) = Tr4(beta_r x), b_r(y) = Tr4(beta'_r y), with (beta_r, beta'_r) running over the orbit(s)
of a cyclic group (x, y) -> (gamma x, delta y). The outputs c_r are free: the algorithm exists iff the slices
of multiplication lie in the F4-span of the rank-1 forms a_r (x) b_r (tested by rank over F4).

    python orbit_ansatz.py --n 6 --R 13
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

MODS = {4: 0b10011, 6: 0b1000011, 8: 0x11D, 10: 0b10000001001, 12: 0b1000001010011}   # primitive; 12 is the verifier's


class Field:
    def __init__(self, m: int):
        self.m = m
        self.N = (1 << m) - 1
        mod = MODS[m]
        self.exp = [0] * (2 * self.N)
        self.log = [0] * (self.N + 1)
        x = 1
        for i in range(self.N):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x >> m:
                x ^= mod
        for i in range(self.N, 2 * self.N):
            self.exp[i] = self.exp[i - self.N]
        assert len(set(self.exp[:self.N])) == self.N, "modulus not primitive"

    def mul(self, a, b):
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def pw(self, a, e):
        if a == 0:
            return 0
        return self.exp[(self.log[a] * e) % self.N]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--R", type=int, required=True)
    args = ap.parse_args()
    n, R = args.n, args.R
    F = Field(2 * n)
    N = F.N
    assert N % R == 0, "R must divide 4^n - 1"
    w = F.exp[N // 3]                       # primitive cube root of unity: F4 = {0, 1, w, w^2}
    f4 = [0, 1, w, F.mul(w, w)]
    code = {v: i for i, v in enumerate(f4)}  # F4 element -> code 0..3 (1, w, w^2 = w + 1)

    def tr4(x):
        s, y = 0, x
        for _ in range(n):
            s ^= y
            y = F.pw(y, 4)
        return s

    # F4-basis of F_{4^n}: 1, g, ..., g^(n-1) for a generator g of F_{4^n} over F4 (primitive element works)
    g = F.exp[1]
    basis = [F.exp[i] for i in range(n)]
    # check basis is F4-independent: all 4^n combinations distinct
    combos = set()
    for co in itertools.product(range(4), repeat=n):
        v = 0
        for c, e in zip(co, basis):
            v ^= F.mul(f4[c], e)
        combos.add(v)
    assert len(combos) == 4 ** n, "basis not F4-independent"
    coord = {}
    for co in itertools.product(range(4), repeat=n):
        v = 0
        for c, e in zip(co, basis):
            v ^= F.mul(f4[c], e)
        coord[v] = co

    # multiplication slices: T[k] (n x n over F4) with xy = sum_k (x^T T_k y) e_k
    T = np.zeros((n, n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            T[:, i, j] = coord[F.mul(basis[i], basis[j])]

    MUL = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]])
    INV = [0, 1, 3, 2]

    def rank4(rows):
        M = [list(r) for r in rows]
        rk, ncol = 0, len(M[0]) if M else 0
        for c in range(ncol):
            p = next((i for i in range(rk, len(M)) if M[i][c]), None)
            if p is None:
                continue
            M[rk], M[p] = M[p], M[rk]
            iv = INV[M[rk][c]]
            M[rk] = [MUL[iv][x] for x in M[rk]]
            for i in range(len(M)):
                if i != rk and M[i][c]:
                    f = M[i][c]
                    M[i] = [x ^ MUL[f][y] for x, y in zip(M[i], M[rk])]
            rk += 1
        return rk

    def form_vec(beta):
        """coefficients of x -> Tr4(beta x) on the basis (F4 codes)"""
        return [code[tr4(F.mul(beta, e))] for e in basis]

    mu = [F.exp[(N // R) * k] for k in range(R)]     # R-th roots of unity
    slices = [T[k].reshape(-1).tolist() for k in range(n)]
    rT = rank4(slices)
    hits = 0
    tried = 0
    for gi, di in itertools.product(range(R), repeat=2):
        gam, dl = mu[gi], mu[di]
        terms = []
        for r in range(R):
            a = form_vec(F.pw(gam, r))
            b = form_vec(F.pw(dl, r))
            terms.append([MUL[x][y] for x in a for y in b])
        tried += 1
        rM = rank4(terms)
        rMT = rank4(terms + slices)
        if rMT == rM:
            hits += 1
            print(f"FOUND: gamma = mu^{gi}, delta = mu^{di}: span rank {rM} contains all {rT} slices")
    print(f"n={n} R={R}: {tried} (gamma, delta) pairs tried, {hits} valid single-orbit algorithms")


if __name__ == "__main__":
    main()
