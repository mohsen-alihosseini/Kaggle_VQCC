"""Per-HMR repair cost for invsqrt: Toffolis executed when only that HMR's outcome is 1, minus the all-zero run.

One simulated shot per HMR (63 per pass); the all-zero run is the branch every shot takes when no
repair fires. Sum of costs / 2 is the expected repair overhead per shot.

    python inv_hmr_cost.py circuit.kmb out.json
"""
import sys, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np
from kmx_sim import load_lines, State, parse
lines = load_lines(sys.argv[1])
hmr_steps = [i for i, l in enumerate(lines) if l.startswith('HMR')]
print(len(hmr_steps), 'HMRs')
ONE = np.uint64(1)
cost = {}
for chunk in range(0, len(hmr_steps), 63):
    batch = hmr_steps[chunk:chunk + 63]
    pat = {h: np.array([ONE << np.uint64(i + 1)], dtype=np.uint64) for i, h in enumerate(batch)}
    st = State(lines, max_x=64, width=22, seed=1)
    counts = np.zeros(64)
    cur = [0]
    orig = st.apply
    def apply(op, toks, qs, cond, m, st=st):
        if op == 'HMR':
            bidx = int(toks[2][1:])
            r = pat.get(cur[0], np.zeros(1, dtype=np.uint64))
            st.bits[bidx] = (st.bits[bidx] & ~m) | (r & m)
            st.q[qs[0]] &= ~m
            return
        orig(op, toks, qs, cond, m)
    st.apply = apply
    def on_op(step, op, qs, m, s):
        cur[0] = step
        if op in ('CCX', 'CCZ', 'CSWAP'):
            w = int(m[0])
            if w:
                counts[:] += [(w >> i) & 1 for i in range(64)]
    st.run(on_op)
    for i, h in enumerate(batch):
        cost[h] = counts[i + 1] - counts[0]
    base = counts[0]
print('all-zero baseline', base)
nz = {h: c for h, c in cost.items() if c != 0}
print('HMRs with nonzero fire cost:', len(nz), ' sum/2 =', sum(nz.values()) / 2)
json.dump({str(h): c for h, c in nz.items()}, open(sys.argv[2], 'w'))
import collections
print(sorted(collections.Counter(nz.values()).items()))
