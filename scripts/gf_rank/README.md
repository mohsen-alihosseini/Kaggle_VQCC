# Bilinear-rank search for finite-field multiplication (own tools)

Flip-graph search (Kauers & Moosbauer moves) with generalized reductions, a pool of best-rank schemes and
plus transitions. Built to test whether the DQI decoder's GF(2^12) multiplications (42 ANDs each) can be cheaper.

- `flip2.c`: multiplication in GF(2^n) over GF(2). `flip2 n modulus seed target maxsec walklen pluses [scheme]`
- `flip4.c`: multiplication in GF(4^n) over GF(4) (tower route: rank r over GF(4) gives 3r ANDs over GF(2)).
  `flip4 n f0..f_{n-1} seed target maxsec walklen pluses` (f monic irreducible over GF(4), codes 0,1,w=2,w^2=3)
- `flipg.c`: any GF(2) tensor given as entry list (`na nb nc K` then `i j k` lines), optional start scheme.
- `../dqi_mul_tensor.py`: groups a decoder slice's Toffolis into multiplications and extracts each group's tensor.

Build: `gcc -O3 -march=native -o flip2 flip2.c` (same for the others).
