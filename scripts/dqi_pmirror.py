"""Partial mirror pairs in a DQI state dump (`dqi_trace_compare.py --dump`).

For each forward checkpoint i in [--lo, --hi] find the reverse checkpoint j (> --mid) that shares the most
non-constant qubit columns over the passing shots (same qubit, same bit in every passing shot). On those qubits count
each failing shot's mismatches: pairs whose failing shots still match lie outside the divergence, pairs that mismatch
bracket it. Unlike `dqi_mirror.py` this does not need whole-state equality, so it also pairs stages whose scratch
layouts differ.

    python dqi_pmirror.py states.npz --nfail 8 --lo 82e6 --hi 104.8e6 --mid 104.6e6 [--stride 5] [--min 50]
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('--nfail', type=int, required=True, help='the first NFAIL shots of the batch are failing inputs')
    ap.add_argument('--lo', type=float, default=82e6)
    ap.add_argument('--hi', type=float, default=104.8e6)
    ap.add_argument('--mid', type=float, default=104.6e6)
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--min', type=int, default=50, help='print pairs with at least this many mirror qubits')
    a = ap.parse_args()
    d = np.load(a.npz)
    cuts, st = d['cuts'], d['states']
    nq = int(d['nsyn']) + len(d['anc'])
    allb = np.unpackbits(st, axis=2)[:, :, :nq]
    P, F = np.arange(a.nfail, allb.shape[1]), np.arange(a.nfail)
    cols = np.packbits(allb[:, P, :], axis=1)
    h = np.zeros((len(cuts), nq), np.uint64)
    for b in range(cols.shape[1]):
        h = h * np.uint64(1099511628211) ^ cols[:, b, :].astype(np.uint64)
    const = allb[:, P, :].min(1) == allb[:, P, :].max(1)
    fwd = np.flatnonzero((cuts >= a.lo) & (cuts <= a.hi))
    rev = np.flatnonzero(cuts > a.mid)
    for i in fwd[::a.stride]:
        eq = (h[rev] == h[i][None, :]) & ~const[i][None, :]
        best = int(np.argmax(eq.sum(1)))
        bits = np.flatnonzero(eq[best])
        if len(bits) < a.min:
            continue
        mm = (allb[i][F][:, bits] != allb[rev[best]][F][:, bits]).sum(1)
        print(f'{cuts[i] / 1e6:8.3f}M <-> {cuts[rev[best]] / 1e6:8.3f}M  mirror qubits {len(bits):3d}  '
              f'failing mismatches {mm}')


if __name__ == '__main__':
    main()
