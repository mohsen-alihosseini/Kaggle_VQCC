"""Replay recorded failing DQI inputs on several circuits (differential test across a circuit lineage).

For every `submission.zip` found under the given roots (and every plain .kmb given), extracts `dqi.kmb` to a
temporary file, then simulates each recorded failing input (from dqi_failure_hunt.py JSON files) as one batch of 256
copies under one simulator seed. A circuit that passes an input another circuit fails tells which rewrite introduced
the failure.

    python dqi_diff_replay.py --fails a.json b.json --roots /kaggle/input --out diff.json [--kmb extra.kmb ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

import dqi_failure_hunt as H
from dqi import verify_submission_dqi as V


def load_fails(paths):
    fails = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        for salt, s in d['salts'].items():
            fails += [dict(f, src=salt) for f in s['failures']]
    return fails


def replay_inputs(r, fails, workers=4):
    """Simulate each failing input as BATCH copies on Runner r (simulator seed 977 + index)."""
    def job(fi):
        f = fails[fi]
        syn = np.tile(np.array(f['syndromes'], np.int64), (H.BATCH, 1))
        mb = np.tile(np.array(f['mbuc'], np.int64), (H.BATCH, 1))
        ph = np.full(H.BATCH, sum(int(v & f['mbuc'][p]).bit_count()
                                  for p, v in zip(f['positions'], f['values'])) & 1 == 1)
        val, phe, diff, junk, tof = r.simulate(syn, mb, ph, 977 + fi)
        return fi, int(val.sum()), int(phe.sum()), int(tof)

    res = V._run_parallel(job, list(range(len(fails))), workers)
    return [{'value_fail': v, 'phase_fail': p, 'toffoli_per_shot': tof / H.BATCH} for fi, v, p, tof in sorted(res)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def circuits(roots, kmbs, loose=False):
    """submission.zip members under roots; with `loose`, also every plain dqi*.kmb over 100 MB (datasets)."""
    for root in roots:
        for z in sorted(Path(root).rglob('submission.zip')):
            if not zipfile.is_zipfile(z):
                continue
            with zipfile.ZipFile(z) as arc:
                if 'dqi.kmb' not in arc.namelist():
                    continue
                tmp = Path(tempfile.mkdtemp(dir='/kaggle/working' if Path('/kaggle/working').exists() else None))
                arc.extract('dqi.kmb', tmp)
            yield str(z.parent.name), tmp / 'dqi.kmb', True
        if loose:
            for k in sorted(Path(root).rglob('*.kmb')):
                if k.name.startswith('dqi') and k.stat().st_size > 100_000_000:
                    yield str(k.parent.relative_to(root)), k, False
    for k in kmbs:
        yield Path(k).stem, Path(k), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fails', nargs='+', required=True)
    ap.add_argument('--roots', nargs='*', default=[])
    ap.add_argument('--kmb', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--loose', action='store_true', help='also replay plain dqi*.kmb files found under --roots')
    a = ap.parse_args()
    fails = load_fails(a.fails)
    print(f'{len(fails)} failing inputs', flush=True)
    out = {'fails': [{k: f[k] for k in ('src', 'kind', 'weight', 'shot')} for f in fails], 'circuits': {}}
    seen = set()
    for label, path, temp in circuits(a.roots, a.kmb, a.loose):
        t0 = time.time()
        digest = sha256(path)
        if digest in seen:
            print(f'{label}: duplicate {digest[:8]}, skipped', flush=True)
            if temp:
                path.unlink()
            continue
        seen.add(digest)
        r = H.Runner(str(path))
        stats = r.circuit.operation_statistics()
        rows = replay_inputs(r, fails, a.workers)
        out['circuits'][f'{label}:{digest[:8]}'] = {
            'sha256': digest, 'num_qubits': r.circuit.num_qubits, 'max_toffoli': stats.num_toffoli_like,
            'results': rows}
        print(f'{label} {digest[:8]} Q={r.circuit.num_qubits} Tmax={stats.num_toffoli_like}: '
              + ' '.join(f"{x['value_fail']}/{x['phase_fail']}" for x in rows) + f'  ({time.time() - t0:.0f}s)', flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        del r
        if temp:
            path.unlink()


if __name__ == '__main__':
    main()
