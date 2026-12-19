"""Mirror-pair analysis of a DQI state dump (from `dqi_trace_compare.py --dump`).

A compute/uncompute circuit revisits states: for every passing shot the full state (or the syndrome part) at
checkpoint i equals the one at a later checkpoint j. Such (i, j) pairs, found from the passing shots, are
invariants of a correct run. A failing shot breaks some of them; the innermost broken pair (largest i before the
midpoint, smallest j after it) brackets the step where the uncompute stops being the inverse of the compute.

    python dqi_mirror.py states.npz --nfail 8
"""
from __future__ import annotations

import argparse
import collections
import hashlib

import numpy as np


def sig(block: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(block).tobytes(), digest_size=16).digest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('--nfail', type=int, required=True, help='the first NFAIL shots of the batch are failing inputs')
    ap.add_argument('--part', choices=('full', 'syn', 'work'), default='full')
    a = ap.parse_args()
    d = np.load(a.npz)
    cuts, st = d['cuts'], d['states']
    nsyn = int(d['nsyn'])
    sb = nsyn // 8
    sl = {'full': slice(None), 'syn': slice(0, sb), 'work': slice(sb, None)}[a.part]
    n, shots, _ = st.shape
    nf = a.nfail
    good = np.arange(nf, shots)
    # drop passing shots that themselves end wrong (none expected)
    end_ok = (st[-1, good, :sb] == st[0, good, :sb]).all(axis=1)
    good = good[end_ok]
    print(f'{n} checkpoints, ops {cuts[0]}..{cuts[-1]}; {len(good)} passing shots; part={a.part}')

    # where do the syndrome registers differ from the input (fraction of passing shots), coarse profile
    changed = (st[:, good, :sb] != st[0, good, :sb][None]).any(axis=2).mean(axis=1)
    first = int(np.argmax(changed > 0))
    last = int(n - 1 - np.argmax(changed[::-1] > 0))
    print(f'syndrome registers modified from checkpoint {first} (op {cuts[first]:,}) to {last} (op {cuts[last]:,})')

    sigs = [sig(st[i][good][:, sl]) for i in range(n)]
    groups = collections.defaultdict(list)
    for i, s in enumerate(sigs):
        groups[s].append(i)
    rep = [g for g in groups.values() if len(g) > 1]
    pairs = [(g[k], g[k + 1]) for g in rep for k in range(len(g) - 1) if g[k + 1] - g[k] > 1]
    print(f'{len(rep)} repeated states, {len(pairs)} non-adjacent revisits (pairs i<j with equal passing states)')
    # failing shots
    for f in range(nf):
        broken = [(i, j) for i, j in pairs if not np.array_equal(st[i, f, sl], st[j, f, sl])]
        kept = [(i, j) for i, j in pairs if np.array_equal(st[i, f, sl], st[j, f, sl])]
        # also: first checkpoint where the failing shot's full state differs from every passing-shot "class"?
        fend = not np.array_equal(st[-1, f, :sb], st[0, f, :sb])
        msg = f'fail {f}: ends wrong={fend}; breaks {len(broken)} / {len(pairs)} revisit pairs'
        if broken:
            inner = max(broken, key=lambda p: p[0])
            outer = min(broken, key=lambda p: p[0])
            span = min(broken, key=lambda p: p[1] - p[0])
            msg += (f'; latest-start broken pair ops ({cuts[inner[0]]:,}, {cuts[inner[1]]:,}), '
                    f'earliest-start ({cuts[outer[0]]:,}, {cuts[outer[1]]:,}), '
                    f'shortest ({cuts[span[0]]:,}, {cuts[span[1]]:,})')
            # pairs kept that nest inside the shortest broken one
            inside = [p for p in kept if span[0] <= p[0] and p[1] <= span[1]]
            if inside:
                msg += f'; {len(inside)} kept pairs nested inside it'
        print(msg)
        # first checkpoint where the failing shot's syndrome part diverges from its own "expected" stationarity:
        # checkpoints where ALL passing shots keep syndrome registers unchanged across the segment
    stat = np.array([np.array_equal(st[i, good, :sb], st[i + 1, good, :sb]) for i in range(n - 1)])
    for f in range(nf):
        moved = [i for i in range(n - 1) if stat[i] and not np.array_equal(st[i, f, :sb], st[i + 1, f, :sb])]
        if moved:
            print(f'fail {f}: syndrome part changes in {len(moved)} segments where every passing shot keeps it; '
                  f'first ops [{cuts[moved[0]]:,}, {cuts[moved[0] + 1]:,})')


if __name__ == '__main__':
    main()
