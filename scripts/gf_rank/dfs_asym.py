"""Exact search for asymmetric rank-R multiplication algorithms in F_{4^n} over F_4 that are invariant under the
Frobenius sigma (x -> x^4) acting on pairs (a_r, b_r), for every orbit type with at most one orbit of full size n.
(Types with two full orbits, n + n + 1, are done by hash_661.py.)

A scheme with pairs (a_r, b_r) exists iff W = span(slices) lies in span{a_r b_r^T}; modulo W the images span at
most R - n dims. Schemes with one full orbit O: O is fixed up to the normalizer of sigma (x -> lam x on the a side,
x -> mu x on the b side, with lam^3, mu^3 in F4*, and the swap a <-> b), then a depth-first search adds small
orbits (sizes < n) under the R - n bound. Schemes with no full orbit: depth-first over the small orbits alone.

    python dfs_asym.py --n 6 --f 1 0 0 1 1 2 --R 13
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import Counter

import numpy as np

from brute_661 import I4, M4, reduce_basis, reduce_vec
from dfs_sym import dfs
from hash_661 import all_images, pair_orbits
from sat_orbit import frob_matrix, inv4, matmul4
from sat_rank import MUL4, tensor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--skip-small", action="store_true", help="skip the no-full-orbit phase")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1, help="process full-orbit classes part::parts")
    ap.add_argument("--first", type=str, default=None,
                    help="control: put the class of the symmetric pair orbit (a, a) of this form (e.g. 101021) first")
    args = ap.parse_args()
    n, f, R = args.n, args.f, args.R
    S = frob_matrix(n, f)
    Si = inv4(S)
    T = tensor(4, n, f)
    Wm = np.array([[T[i][j][k] for i in range(n) for j in range(n)] for k in range(n)], np.uint8)
    Wb, Wp = reduce_basis(Wm, M4, I4)

    def norm(a):
        nz = next(x for x in a if x)
        iv = [0, 1, 3, 2][nz]
        return tuple(MUL4[iv][x] for x in a)

    forms = [co for co in itertools.product(range(4), repeat=n) if any(co) and next(x for x in co if x) == 1]
    fid = {a: i for i, a in enumerate(forms)}
    nf = len(forms)
    nxt = np.array([fid[norm(matmul4([list(a)], Si)[0])] for a in forms], np.int64)
    F = np.array(forms, np.uint8)
    IMG = all_images(F, Wb, Wp, M4)
    orb_id, orb_list, orb_len = pair_orbits(nxt)
    no = orb_len.shape[0]
    print(f"n={n} R={R}: {nf} forms, {no} pair orbits, sizes {dict(sorted(Counter(orb_len.tolist()).items()))}",
          flush=True)

    # normalizer generators acting on forms: multiplication maps a -> a o lam with lam^(4-1) in F4*
    def fmul(x, y):
        r = [0] * n
        for i in range(n):
            if x[i]:
                for j in range(n):
                    if y[j]:
                        pr = MUL4[x[i]][y[j]]
                        for k in range(n):
                            if T[i][j][k]:
                                r[k] ^= MUL4[pr][T[i][j][k]]
        return tuple(r)

    def fpow(x, e):
        r = tuple([1] + [0] * (n - 1))
        while e:
            if e & 1:
                r = fmul(r, x)
            x = fmul(x, x)
            e >>= 1
        return r

    lam_perms = []
    for lam in itertools.product(range(4), repeat=n):
        if not any(lam):
            continue
        pw = fpow(lam, 3)
        if pw[0] and not any(pw[1:]):
            M = [[0] * n for _ in range(n)]
            for k in range(n):
                for j in range(n):
                    v = 0
                    for i in range(n):
                        v ^= MUL4[lam[i]][T[i][j][k]]
                    M[k][j] = v
            lam_perms.append(np.array([fid[norm(matmul4([list(a)], M)[0])] for a in forms], np.int64))
    ident = np.arange(nf)
    # generators on pairs: (lam, id), (id, lam), swap
    pair_gens = [(p, ident, False) for p in lam_perms] + [(ident, p, False) for p in lam_perms] + [(ident, ident, True)]
    full = np.nonzero(orb_len == n)[0]
    small = np.nonzero(orb_len < n)[0]
    parent = np.arange(no)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for pa, pb, sw in pair_gens:
        for o in full:
            x, y = orb_list[o, 0]
            x2, y2 = (pb[y], pa[x]) if sw else (pa[x], pb[y])
            o2 = orb_id[x2, y2]
            # the generator must map whole orbits to orbits
            for k in range(1, orb_len[o]):
                xx, yy = orb_list[o, k]
                xx2, yy2 = (pb[yy], pa[xx]) if sw else (pa[xx], pb[yy])
                assert orb_id[xx2, yy2] == o2
            parent[find(o)] = find(o2)
    reps = sorted({find(o) for o in full})
    if args.first:
        a = fid[tuple(int(c) for c in args.first)]
        r0 = find(orb_id[a, a])
        reps = [r0] + [r for r in reps if r != r0]
    reps = reps[args.part::args.parts]
    print(f"normalizer: {len(lam_perms)} multipliers per side + swap; {len(reps)} classes of full orbits; "
          f"{small.shape[0]} small orbits", flush=True)

    def full_rows(o):
        return np.array([[M4[F[orb_list[o, k, 0]][i], F[orb_list[o, k, 1]][j]] for i in range(n) for j in range(n)]
                         for k in range(orb_len[o])], np.uint8)
    full_cache = {}

    def build(lst):
        for o in lst:
            if o not in full_cache:
                full_cache[o] = full_rows(o)
        build.full = np.concatenate([full_cache[o] for o in lst])
        imgs = np.concatenate([IMG[orb_list[o, :orb_len[o], 0], orb_list[o, :orb_len[o], 1]] for o in lst])
        size = orb_len[lst].astype(np.int64)
        off = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
        return imgs, size, off

    def verify(sel):
        mats = np.array([[M4[F[orb_list[o, k, 0]][i], F[orb_list[o, k, 1]][j]] for i in range(n) for j in range(n)]
                         for o in sel for k in range(orb_len[o])], np.uint8)
        Rb, Rp = reduce_basis(mats, M4, I4)
        return Rb.shape[0], all(not reduce_vec(Wm[k], Rb, Rp, M4).any() for k in range(n))

    t0 = time.time()
    found = 0
    ncand = 0
    nodes = 0
    hits = np.full((100000, R + 2), -1, np.int64)
    # no full orbit
    lst = [int(o) for o in small]
    imgs, size, off = build(lst)
    nh, vis = (0, 0) if args.skip_small else dfs(imgs, size, off, R, R - n, M4, I4, hits, 0, 100000, len(lst),
                                                  build.full, n)
    nodes += vis
    for h in hits[:min(nh, 100000)]:
        sel = [lst[o] for o in h if o >= 0]
        rk, ok = verify(sel)
        ncand += 1
        if ok:
            found += 1
            print("  SCHEME (small orbits only) sizes", [int(orb_len[o]) for o in sel], "rank", rk)
    print(f"no full orbit: {nh} candidates, {vis} nodes ({time.time() - t0:.0f}s)", flush=True)
    # exactly one full orbit (fixed up to the normalizer)
    for ri, rep in enumerate(reps):
        lst = [int(rep)] + [int(o) for o in small]
        imgs, size, off = build(lst)
        nh, vis = dfs(imgs, size, off, R, R - n, M4, I4, hits, 0, 100000, 1, build.full, n)
        nodes += vis
        ncand += nh
        for h in hits[:min(nh, 100000)]:
            sel = [lst[o] for o in h if o >= 0]
            rk, ok = verify(sel)
            if ok:
                found += 1
                if found <= 5:
                    print("  SCHEME sizes", [int(orb_len[o]) for o in sel], "rank", rk, flush=True)
        if ri % 2000 == 0 or (args.first and ri < 3):
            print(f"  rep {ri}/{len(reps)}: candidates {ncand}, schemes {found}, nodes {nodes} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"n={n} R={R}: {found} sigma-invariant schemes with at most one full orbit "
          f"({ncand} candidates, {nodes} nodes, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
