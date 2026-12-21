# Bilinear-rank search for finite-field multiplication (own tools)

Flip-graph search (Kauers & Moosbauer moves) with generalized reductions, a pool of best-rank schemes and
plus transitions. Built to test whether the DQI decoder's GF(2^12) multiplications (42 ANDs each) can be cheaper.

- `flip2.c`: multiplication in GF(2^n) over GF(2). `flip2 n modulus seed target maxsec walklen pluses [scheme]`
- `flip4.c`: multiplication in GF(4^n) over GF(4) (tower route: rank r over GF(4) gives 3r ANDs over GF(2)).
  `flip4 n f0..f_{n-1} seed target maxsec walklen pluses` (f monic irreducible over GF(4), codes 0,1,w=2,w^2=3)
- `flipg.c`: any GF(2) tensor given as entry list (`na nb nc K` then `i j k` lines), optional start scheme.
- `../dqi_mul_tensor.py`: groups a decoder slice's Toffolis into multiplications and extracts each group's tensor.

Build: `gcc -O3 -march=native -o flip2 flip2.c` (same for the others).

## Exact searches (Python + numba + python-sat)

All work over GF(4) with forms as coefficient vectors (codes 0, 1, w = 2, w^2 = 3) and use one test: a scheme with
pairs (a_r, b_r) exists iff the slice space W of the multiplication tensor lies in span{a_r b_r^T}. Modulo W the
R rank-1 images then span at most R - n dims, which is the pruning bound.

- `sat_rank.py`: Brent equations over GF(4) as CNF (two bits per element), symmetry breaking, kissat / CaDiCaL.
- `sat_orbit.py`: the same, restricted to schemes invariant under the Frobenius sigma: x -> x^4 (one base term
  per orbit, `--orbits 5 5 1`); reproduces mu_4(5) = 11 in about 4 minutes.
- `orbit_ansatz.py`: single-orbit ansatz a_r = Tr(gamma^r x) with gamma an R-th root of unity.
- `brute_661.py`, `brute_orbits.py`: exhaustive symmetric (b = a) schemes over sigma-invariant form sets.
- `dfs_sym.py`: depth-first search over orbits of sigma^s for symmetric schemes; `--canon` fixes the first
  orbit up to the normalizer (x -> lam x with lam^(4^s - 1) in GF(4)*, and sigma).
- `dfs_sym2.py`: the same for GF(2^n) over GF(2) (Frobenius x -> x^2).
- `hash_661.py`: asymmetric sigma-invariant schemes of type n + n + 1 (sigma-invariant spans compared by hash,
  low-dimension orbits cross-checked on packed bit planes). `--all-cross` is the positive control.
- `dfs_asym.py`: asymmetric sigma-invariant schemes with at most one full orbit; the full orbit is fixed up to
  x -> lam x on either side and the swap a <-> b. `--first FORM` puts a chosen class first (control).

Example: `python dfs_sym.py --n 6 --f 1 0 0 1 1 2 --R 13 --s 2 --canon`.
