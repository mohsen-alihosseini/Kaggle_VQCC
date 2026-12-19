"""Classical Berlekamp-Massey trace of DQI syndromes (S_i = sum_j e_j alpha^{(i+1) j}, i = 0..n-1).

For every shot it reports the discrepancy pattern of BM over GF(2^12): steps with a zero
discrepancy before the locator is complete ("accidental" zeros, n < 2k), runs of consecutive
zeros, length-change (L) irregularities, plus the error positions / values. Compares failing shots
(from dqi_failure_hunt.py JSON) against a reference sample of passing shots drawn the same way.

    python dqi_bm_trace.py hunt_a.json [hunt_b.json ...] [--ref 20000]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

import kickmix as km
from dqi import verify_submission_dqi as V

SPEC = V.ProblemSpecDQI.benchmark_instance()
T = V.FieldTables(km.GF2Field(SPEC.degree))
ORDER = T.order


def mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(T.antilog[(T.log[a] + T.log[b]) % ORDER])


def inv(a: int) -> int:
    return int(T.antilog[(-T.log[a]) % ORDER])


def bm(S: list[int]):
    """Berlekamp-Massey; returns (locator C, L, discrepancies, L history)."""
    C, B, L, m, b = [1], [1], 0, 1, 1
    ds, Ls = [], []
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= mul(C[i], S[n - i])
        ds.append(d)
        if d == 0:
            m += 1
        else:
            coef = mul(d, inv(b))
            newC = C + [0] * max(0, len(B) + m - len(C))
            for i, bi in enumerate(B):
                newC[i + m] ^= mul(coef, bi)
            if 2 * L <= n:
                B, L, b, m = C, n + 1 - L, d, 1
            else:
                m += 1
            C = newC
        Ls.append(L)
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C, L, ds, Ls


def features(S: list[int], k: int, positions=None, values=None) -> dict:
    C, L, ds, Ls = bm(S)
    acc = [n for n in range(min(2 * k, len(ds))) if ds[n] == 0]
    runs, cur = [], 0
    for n in range(min(2 * k, len(ds))):
        cur = cur + 1 if ds[n] == 0 else 0
        if cur:
            runs.append(cur)
    irregular = sum(1 for n in range(1, len(Ls)) if Ls[n] - Ls[n - 1] not in (0, 1))
    f = {'k': k, 'L': L, 'deg': len(C) - 1, 'accidental_zero_steps': acc, 'max_zero_run': max(runs, default=0),
         'L_jumps_gt1': irregular, 'zero_discrepancies_after_2k': sum(1 for d in ds[2 * k:] if d == 0)}
    if positions is not None:
        f['min_pos'], f['max_pos'] = min(positions, default=-1), max(positions, default=-1)
        f['has_pos0'] = 0 in positions
        f['min_gap'] = int(np.min(np.diff(sorted(positions)))) if len(positions) > 1 else -1
        f['value_one'] = sum(1 for v in values if v == 1)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hunts', nargs='+')
    ap.add_argument('--ref', type=int, default=5000, help='passing reference shots to profile')
    a = ap.parse_args()
    fails = []
    for h in a.hunts:
        d = json.load(open(h))
        for salt, s in d.get('salts', {}).items():
            fails += [dict(f, salt=salt) for f in s['failures']]
        for k, s in (d.items() if 'salts' not in d else []):
            fails += [dict(f, salt=f'weight{k}') for f in s['failures']]
    print(f'{len(fails)} failing shots')
    for f in fails:
        ft = features(f['syndromes'], f['weight'], f['positions'], f['values'])
        print(f"{f['salt']:>10} {f['kind']:5} k={f['weight']:2d} dirty={f.get('dirty_ancillas')} "
              f"changedS={f.get('changed_syndrome_registers', [])[:5]}  BM: L={ft['L']} acc0={ft['accidental_zero_steps']} "
              f"maxrun={ft['max_zero_run']} Ljump>1={ft['L_jumps_gt1']}  pos[{ft['min_pos']},{ft['max_pos']}] "
              f"pos0={ft['has_pos0']} mingap={ft['min_gap']} val1={ft['value_one']}")
    # reference profile of the same distribution
    rng = np.random.default_rng(1)
    wp = V.optimal_dqi_weights(SPEC.m, SPEC.max_errors, SPEC.degree, SPEC.r) ** 2
    stats = Counter()
    for _ in range(a.ref):
        k = int(rng.choice(len(wp), p=wp))
        pos = rng.choice(SPEC.m, size=k, replace=False)
        vals = rng.integers(1, ORDER, size=k, endpoint=True)
        rows = np.arange(1, SPEC.n + 1)[:, None]
        S = np.bitwise_xor.reduce(T.antilog[(T.log[vals][None, :] + rows * pos[None, :]) % ORDER], axis=1).tolist()
        ft = features(S, k, pos.tolist(), vals.tolist())
        stats['acc0>=1'] += bool(ft['accidental_zero_steps'])
        stats['maxrun>=2'] += ft['max_zero_run'] >= 2
        stats['Ljump'] += ft['L_jumps_gt1'] > 0
        stats['pos0'] += ft['has_pos0']
        stats['mingap1'] += ft['min_gap'] == 1
        stats['L!=k'] += ft['L'] != k
    print('reference rates over', a.ref, 'shots:', {k: v / a.ref for k, v in stats.items()})


if __name__ == '__main__':
    main()
