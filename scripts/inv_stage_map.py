"""Stage map of an invsqrt kmx: what the qubits hold, and where the Toffolis go.

Simulates a sample of x with kmx_sim and, at the requested steps, names every qubit whose value over the sample equals
a bit (or its complement) of a candidate integer function of x: x, the normalisation shift k (leading zero pairs, xn =
x << 2k), xn, rn = isqrt(xn), rn4 = isqrt(xn << 8), the root remainders, and floor(2^P / sqrt(xn)). `--toffolis`
adds the exact mean executed Toffolis per line range over all x.

    python inv_stage_map.py circuit.kmx --steps 1000 2000 9000 12000 [--toffolis 0 892 5600 10500 11624 34300]
"""
from __future__ import annotations

import argparse
import collections
import sys
from math import isqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmx_sim import State, load_lines, pack_bool  # noqa: E402


class Sample(State):
    """kmx_sim.State over an explicit list of x values."""

    def __init__(self, lines, xs, width=22, seed=1):
        self.lines = lines
        self.nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
        self.nwords = (len(xs) + 63) // 64
        self.ALL = pack_bool(np.ones(len(xs), dtype=bool), self.nwords)
        self.q = np.zeros((self.nq, self.nwords), dtype=np.uint64)
        for i in range(width):
            self.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), self.nwords)
        self.rng = np.random.default_rng(seed)
        self.bits = collections.defaultdict(lambda: np.zeros(self.nwords, dtype=np.uint64))
        self.stack = []
        self.taint = np.zeros(self.nq, dtype=bool)


def unpack(words, n):
    return ((words[:, :, None] >> np.arange(64, dtype=np.uint64)) & np.uint64(1)).astype(bool).reshape(
        words.shape[0], -1)[:, :n]


def candidates(X, width=22):
    bl = np.array([int(v).bit_length() for v in X])
    k = (width - bl) // 2
    xn = X << (2 * k)
    rn = np.array([isqrt(int(v)) for v in xn])
    rn4 = np.array([isqrt(int(v) << 8) for v in xn])
    c = {'x': X, 'k': k, 'xn': xn, 'rn': rn, 'sn': xn - rn * rn, 'rn4': rn4, 'sn4': (xn << 8) - rn4 * rn4}
    for P in (32, 40, 48):
        c[f'inv{P}'] = np.array([isqrt((1 << (2 * P)) // int(v)) for v in xn])
    return c


def table(c, nbits=48):
    t = {}
    for name, v in c.items():
        v = v.astype(np.int64)
        for b in range(nbits):
            col = ((v >> b) & 1).astype(bool)
            if col.all() or (~col).all():
                continue
            t.setdefault(col.tobytes(), f'{name}[{b}]')
            t.setdefault((~col).tobytes(), f'~{name}[{b}]')
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('circuit', type=Path)
    ap.add_argument('--steps', type=int, nargs='+', default=[])
    ap.add_argument('--samples', type=int, default=20000)
    ap.add_argument('--max-x', type=int, default=3133452)
    ap.add_argument('--toffolis', type=int, nargs='*', help='line boundaries for the exact per-range Toffoli split')
    a = ap.parse_args()
    lines = load_lines(a.circuit)
    if a.steps:
        xs = np.unique(np.random.default_rng(0).integers(1, a.max_x + 1, a.samples)).astype(np.uint64)
        want, out, k = sorted(a.steps), {}, [0]

        def on_op(step, op, qs, m, st):
            while k[0] < len(want) and step >= want[k[0]]:
                out[want[k[0]]] = unpack(st.q, len(xs))
                k[0] += 1
        S = Sample(lines, xs)
        S.run(on_op)
        t = table(candidates(xs.astype(np.int64)))
        for s in want:
            st = out[s]
            print(s, ' '.join(f'q{q}={t.get(st[q].tobytes(), "?")}' for q in range(st.shape[0]) if st[q].any()))
    if a.toffolis is not None:
        acc = np.zeros(len(lines))

        def count(step, op, qs, m, st):
            if op in ('CCX', 'CCZ', 'CSWAP'):
                acc[step] = st.frac(m)
        State(lines, a.max_x, 22, seed=1).run(count)
        bounds = sorted(set([0] + a.toffolis + [len(lines)]))
        for lo, hi in zip(bounds, bounds[1:]):
            print(f'lines {lo:6d}-{hi:6d}  Toffolis/shot {acc[lo:hi].sum():9.3f}')
        print(f'total {acc.sum():.3f}')


if __name__ == '__main__':
    main()
