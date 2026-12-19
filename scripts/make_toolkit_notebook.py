"""Write the public "VQCC circuit toolkit" notebook (inspect / price / diff .kmb circuits) and its Kaggle metadata.

    python scripts/make_toolkit_notebook.py --out notebooks/public/vqcc-circuit-toolkit [--public]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SLUG = 'vqcc-circuit-toolkit-inspect-price-diff'
TITLE = 'VQCC circuit toolkit: inspect, price, diff'
SOURCES = ['manwithacat/the-real-150k-was-the-friends-we-made', 'anazemcev/q26z-alder19']

CELLS = []


def md(text):
    CELLS.append(('markdown', text.strip('\n')))


def code(text):
    CELLS.append(('code', text.strip('\n')))


md(r'''
# VQCC circuit toolkit: inspect, price and diff `.kmb` circuits

A small toolkit I used while auditing the public 33.64 frontier. It reads kickmix `.kmb` files straight from their
columns with numpy, so it needs no simulator and handles the 1 GB DQI circuit in seconds:

1. **Inspect** every circuit in any attached `submission.zip`: qubits, bits, operations, Toffoli-like gates
   (static count, conditioned or not), measure-resets, rotations. Cross-checked against kickmix's own statistics.
2. **Price** a submission with the leaderboard's formulas, and see what each DQI failure costs on the leaderboard
   (the repetition factor from the verifier's Clopper–Pearson bound).
3. **Diff** two circuits op by op: which regions a new version rewrote and how many Toffolis each rewrite saved.

Inputs: the competition data and two public notebook outputs, the 33.64 frontier submission and the Gauge-Prox V32
DQI it descends from. Attach any other `submission.zip` as an input and it is picked up automatically.

**Credits.** The circuits are the community's work, not mine: Syed Asad Ali's generators and DQI decoder lineage
(Apache-2.0), Atakan Aldemir's invsqrt V26 and DQI region rebuilds, the Gauge-Prox / two-window DQI lineage
(ViberTeam, youichwada and others), Kozykorpesh's chemistry refit, and manwithacat and anazemcev, whose notebooks
publish the inputs used here. The analysis code below is mine (Apache-2.0).
''')

code(r'''
import io, math, os, struct, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

INPUT = Path(os.environ.get('VQCC_INPUT', '/kaggle/input'))
COMP = next(INPUT.rglob('verify_submission_dqi.py')).parents[2]       # competition data: verifiers/, kickmix/
sys.path[:0] = [str(COMP / 'verifiers'), str(COMP / 'kickmix')]

ZIPS = {z.parent.name: z for z in sorted(INPUT.rglob('submission.zip')) if zipfile.is_zipfile(z)}
for name, z in ZIPS.items():
    with zipfile.ZipFile(z) as arc:
        size = sum(i.file_size for i in arc.infolist())
        print(f'{name}: {len(arc.namelist())} files, {size / 1e9:.2f} GB uncompressed')
''')

md(r'''
## 1. Reading a `.kmb` (version 2) without a simulator

| Offset / column | Content |
|---|---|
| 0–15 | magic |
| 16–31 | `u32` version (2), `num_qubits`, `num_bits`, `num_registers` |
| 32–103 | `u64` counts |
| then | registers (16-byte header + payload each) |
| column 1 | one `u8` opcode per operation; bit 7 = classically conditioned (and `129` = `PUSH_CONDITION`) |
| columns 2–4 | the three qubits of every 3-qubit gate (`CCZ`, `CCX`, `CSWAP`), `u32` each |
| columns 5–6 | the two qubits of every 2-qubit gate (`CZ`, `CX`, `SWAP`) |
| column 7 | the qubit of every 1-qubit gate and every `HMR` (measure-reset) |
| column 8 | the classical bit of every bit op (`BIT_STORE0/1`, `BIT_INVERT`) and `HMR` |
| column 9 | the condition bit of every conditioned op and `PUSH_CONDITION` |
| column 10 | `Z_POW` angles, 16 bytes each |

The opcode's category is `(opcode & 127) >> 4`: 0 control (`NEG`, conditions), 1 one-qubit, 2 two-qubit,
3 Toffoli-like, 4 bit ops, 5 measure-reset. Each operand column is consumed in op order by the categories that use it,
so any op's operands are found by counting.
''')

code(r'''
OPCODES = {0: 'NEG', 1: 'POP_CONDITION', 16: 'Z', 17: 'X', 18: 'R', 19: 'Z_POW', 32: 'CZ', 33: 'CX', 34: 'SWAP',
           48: 'CCZ', 49: 'CCX', 50: 'CSWAP', 64: 'BIT_STORE0', 65: 'BIT_STORE1', 66: 'BIT_INVERT', 80: 'HMR'}
USE = {2: (3,), 3: (3,), 4: (3,), 5: (2,), 6: (2,), 7: (1, 5), 8: (4, 5)}   # column -> op categories reading it
MIX = {c: np.uint64(k) for c, k in zip(range(1, 10), (
    0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5, 0x94D049BB133111EB,
    0xBF58476D1CE4E5B9, 0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53))}


class Kmb:
    """A version-2 .kmb read straight from its columns."""

    def __init__(self, raw: bytes):
        version, self.num_qubits, self.num_bits, nreg = struct.unpack_from('<4I', raw, 16)
        assert version == 2, f'expected a version-2 .kmb, got {version}'
        i = 104
        for _ in range(nreg):
            i += 16 + struct.unpack_from('<Q', raw, i + 8)[0]
        self.cols, self.num_angles = {}, 0
        while i < len(raw):
            tag, n = struct.unpack_from('<QQ', raw, i)
            i += 16
            if tag == 1:
                self.ops = np.frombuffer(raw, np.uint8, n, i)
            elif 2 <= tag <= 9:
                self.cols[tag] = np.frombuffer(raw, '<u4', n // 4, i)
            elif tag == 10:
                self.num_angles = n // 16
            i += n
        self.n = len(self.ops)
        self.cat = (self.ops & 127) >> 4

    def histogram(self) -> dict:
        counts = np.bincount(self.ops, minlength=256)
        out = {}
        for op in np.flatnonzero(counts):
            name = 'PUSH_CONDITION' if op == 129 else OPCODES.get(int(op) & 127, f'op{int(op) & 127}')
            out[name] = out.get(name, 0) + int(counts[op])
        return out

    def summary(self) -> dict:
        cond = self.ops >= 128
        tof = self.cat == 3
        return dict(qubits=self.num_qubits, bits=self.num_bits, ops=self.n, toffoli_like=int(tof.sum()),
                    toffoli_conditioned=int((tof & cond).sum()), measure_resets=int((self.cat == 5).sum()),
                    z_pow=self.num_angles, conditioned_ops=int(cond.sum()))

    def hashes(self) -> np.ndarray:
        """64-bit hash of every op: opcode and all its operands."""
        h = self.ops.astype(np.uint64) * MIX[1]
        for c in range(2, 10):
            mask = (self.ops >= 128) if c == 9 else np.isin(self.cat, USE[c])
            assert int(mask.sum()) == len(self.cols[c]), f'column {c} does not match the opcodes'
            v = np.zeros(self.n, np.uint64)
            v[mask] = self.cols[c].astype(np.uint64) + np.uint64(1)
            h += v * MIX[c]
        return h


def read_member(zip_name: str, member: str) -> bytes:
    with zipfile.ZipFile(ZIPS[zip_name]) as arc:
        return arc.read(member)
''')

md(r'''
### Every circuit in every attached submission
''')

code(r'''
rows, hists = [], {}
for name in ZIPS:
    with zipfile.ZipFile(ZIPS[name]) as arc:
        members = sorted(m for m in arc.namelist() if m.endswith('.kmb'))
    for m in members:
        t = time.time()
        k = Kmb(read_member(name, m))
        rows.append(dict(submission=name, file=m, **k.summary(), seconds=round(time.time() - t, 1)))
        hists[name, m] = k.histogram()
        del k
table = pd.DataFrame(rows)
pd.set_option('display.width', 200)
table
''')

code(r'''
# Cross-check against kickmix's own operation statistics (exact names and counts).
try:
    import kickmix as km
except ImportError as e:
    km = None
    print('kickmix not importable here:', e)
if km is not None:
    first = 'the-real-150k-was-the-friends-we-made' if 'the-real-150k-was-the-friends-we-made' in ZIPS else next(iter(ZIPS))
    for m in ('invsqrt.kmb', 'dfthcsos/angle_k_0.kmb', 'dqi.kmb'):
        st = km.Circuit.from_file(io.BytesIO(read_member(first, m)), format='kmb').operation_statistics()
        ours = {k: v for k, v in hists[first, m].items() if k != 'NEG' or v}
        theirs = dict(st.items())
        same = all(ours.get(k, 0) == v for k, v in theirs.items()) and sum(ours.values()) == st.num_instructions
        print(f'{m}: kickmix {st.num_toffoli_like:,} Toffoli-like, {st.num_instructions:,} instructions; '
              f'per-opcode counts {"match" if same else "DIFFER"}')
        print('   ', theirs)
''')

md(r'''
## 2. Pricing a submission

The leaderboard score is the geometric mean over the three tasks of `reference cost / your cost`, with (from the
verifiers' docstrings):

* **invsqrt**: `Q × (mean Toffolis + T/4)`, where non-Clifford `Z_POW` rotations are priced at
  `0.56 log2(1/eps) + 5.3` T each and `eps` is whatever tolerance the worst input leaves over.
* **dqi**: `R(eps+) × Q² × mean Toffolis`, where `R` grows with the one-sided Clopper–Pearson upper bound `eps+` on
  the failure rate seen in 102,400 shots. Zero failures still give `R = 1.19126`.
* **dfthcsos**: `lambda_eff × Toffolis × Q`.

Below: the public frontier priced from its verified costs, and what each DQI failure in the leaderboard's draw costs.
''')

code(r'''
from dqi import verify_submission_dqi as V      # the official verifier module from the competition data

REF = {'invsqrt': 2076774.233715282, 'dqi': 24439463583672.93, 'dfthcsos': 3355599588.3155375}
SHOTS = 102_400


def lb_score(costs: dict) -> float:
    return math.exp(sum(math.log(REF[t] / costs[t]) for t in REF) / 3)


def dqi_cost(q: int, mean_toffolis: float, failures: int) -> float:
    eps = V.clopper_pearson_upper_bound(failures, SHOTS)
    return V.repetition_overhead(eps) * q * q * mean_toffolis


# Official-verifier costs of the 33.64372 frontier files: invsqrt V26 (SHA f926b359...), DQI 52c16613..., chemistry
# refit (lambda_eff 46.86214, 12,862 Toffolis, Q 405). Other public zips may carry slightly different invsqrt builds.
frontier = {'invsqrt': 60_075.997, 'dqi': dqi_cost(900, 316_059.2, 0), 'dfthcsos': 46.86214 * 12_862 * 405}
for t, c in frontier.items():
    print(f'{t:9s} cost {c:.6g}  ratio {REF[t] / c:7.3f}x')
print(f'score {lb_score(frontier):.5f}')

rows = []
for k in range(7):
    eps = V.clopper_pearson_upper_bound(k, SHOTS)
    costs = dict(frontier, dqi=dqi_cost(900, 316_059.2, k))
    rows.append(dict(dqi_failures=k, eps_plus=eps, R=V.repetition_overhead(eps), score=lb_score(costs),
                     change=lb_score(costs) - lb_score(frontier)))
pd.DataFrame(rows).style.format({'eps_plus': '{:.3e}', 'R': '{:.5f}', 'score': '{:.5f}', 'change': '{:+.5f}'})
''')

md(r'''
(The leaderboard shows 33.64372 for this submission: its own DQI draw had a slightly lower mean Toffoli count.)
One DQI failure in the draw costs about 0.05 on a 33.64 submission and each further one about 0.04, the same as
about 1,450 extra mean Toffolis per shot (0.46%), since the score moves with the cube root of each cost:
''')

code(r'''
base = lb_score(frontier)
for dT in (1, 10, 100, 1000):
    print(f'+{dT:>4} mean DQI Toffolis per shot: {lb_score(dict(frontier, dqi=dqi_cost(900, 316_059.2 + dT, 0))) - base:+.5f}')
''')

md(r'''
## 3. Diffing two circuits op by op

Every op is hashed together with all its operands. A linear scan finds the first mismatch, then a block of the next
1,500 hashes of A is searched for in B to resynchronise, and the match is walked back to the exact end of the
rewrite. The result is the list of rewritten regions, each with its Toffoli-like count before and after. Here, the
Gauge-Prox V32 DQI against the 33.64 frontier DQI that was derived from it:
''')

code(r'''
def first_mismatch(hA, i, hB, j, chunk=1 << 23):
    n = min(len(hA) - i, len(hB) - j)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        neq = np.flatnonzero(hA[i + s:i + e] != hB[j + s:j + e])
        if len(neq):
            return s + int(neq[0])
    return n


def diff(hA, hB, probe=1500, step=40, reach=300_000, window=600_000):
    """Regions (a0, a1, b0, b1): B[b0:b1] replaces A[a0:a1]; everything else is identical."""
    regions, i, j = [], 0, 0
    while True:
        k = first_mismatch(hA, i, hB, j)
        i, j = i + k, j + k
        if i >= len(hA) and j >= len(hB):
            return regions
        if i >= len(hA) or j >= len(hB):
            regions.append((i, len(hA), j, len(hB)))
            return regions
        found = None
        for s in range(0, reach, step):
            p = i + s
            if p + probe > len(hA):
                break
            blk, seg = hA[p:p + probe], hB[j:j + window]
            for c in np.flatnonzero(seg == blk[0]):
                q = j + int(c)
                if q + probe <= len(hB) and np.array_equal(hB[q:q + probe], blk):
                    found = (p, q)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f'no resync after mismatch at A[{i}] / B[{j}]')
        p, q = found
        while p > i and q > j and hA[p - 1] == hB[q - 1]:
            p, q = p - 1, q - 1
        regions.append((i, p, j, q))
        i, j = p, q


A_NAME, B_NAME = 'q26z-alder19', 'the-real-150k-was-the-friends-we-made'
if A_NAME in ZIPS and B_NAME in ZIPS:
    t = time.time()
    A, B = Kmb(read_member(A_NAME, 'dqi.kmb')), Kmb(read_member(B_NAME, 'dqi.kmb'))
    regions = diff(A.hashes(), B.hashes())
    print(f'hashed and diffed {A.n:,} vs {B.n:,} ops in {time.time() - t:.0f}s')
    rows = [dict(region=r, ops_A=f'{a0:,}:{a1:,}', ops_B=f'{b0:,}:{b1:,}', len_A=a1 - a0, len_B=b1 - b0,
                 toffoli_A=int((A.cat[a0:a1] == 3).sum()), toffoli_B=int((B.cat[b0:b1] == 3).sum()))
            for r, (a0, a1, b0, b1) in enumerate(regions)]
    d = pd.DataFrame(rows)
    d['toffoli_change'] = d.toffoli_B - d.toffoli_A
    print(f'static Toffoli-like: {int((A.cat == 3).sum()):,} -> {int((B.cat == 3).sum()):,} '
          f'({int(d.toffoli_change.sum()):+d} over {len(d)} regions)')
    display(d)
else:
    print('attach both notebooks to run the diff example')
''')

md(r'''
## Notes

* The static count above is an upper bound: conditioned gates count only when they execute, so the verifiers report a
  per-shot mean below it (about 316,059 against 318,855 for the frontier DQI).
* The DQI test inputs are seeded from the circuit's hash plus a secret salt, so any change to the DQI circuit gets a
  fresh draw, and invsqrt's cost (about 60,076) moves by about ±0.03 with any change because its mean Toffoli count
  is sampled too. Leaderboard moves of that size from cosmetic edits are noise, not gains.
* Exact audits of the frontier (no removable Toffolis in invsqrt, no droppable DQI qubit, no cheap loader
  re-synthesis in dfthcsos) are summarised in the discussion thread linked from this notebook's description.
''')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('notebooks/public/vqcc-circuit-toolkit'))
    ap.add_argument('--public', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = []
    for kind, text in CELLS:
        cell = {'cell_type': kind, 'metadata': {}, 'source': text.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {'cells': cells,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 4}
    (a.out / f'{SLUG}.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'mohsenavr/{SLUG}', 'title': TITLE, 'code_file': f'{SLUG}.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': not a.public, 'enable_gpu': False, 'enable_tpu': False,
            'enable_internet': False, 'dataset_sources': [], 'kernel_sources': SOURCES,
            'competition_sources': ['google-verifiable-quantum-circuit-compilation'], 'model_sources': []}
    (a.out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
