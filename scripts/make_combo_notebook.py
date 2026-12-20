"""Build a Kaggle notebook that assembles a submission from parts of mounted public outputs.

Every circuit member is pinned by SHA-256 and taken from whichever mounted input holds it
(a submission.zip, or an already-extracted tree). The chemistry table is chosen at run time:
every mounted submission.npz / refit.npz is verified with the official dfthcsos verifier
against the pinned loaders and the cheapest PASS is kept. The pinned invsqrt and DQI files are
then run through the official verifiers (default salt, the one the public LB matches), the
geometric-mean score is computed with the reference costs, and submission.zip is written only
if all three tasks PASS.

    python scripts/make_combo_notebook.py --slug vqcc-sub011-build \
        --pin invsqrt.kmb=25090d7b... --pin dqi.kmb=52c16613... \
        --kernel-source atakanaldemir/qcc-cost-surface-and-phase-checks \
        --kernel-source kozykappa/vqcc-33-6470800742-lb-chemistry-refinement \
        --out-dir <push dir>
    kaggle kernels push -p <push dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LOADERS = {
    "dfthcsos/angle_k_0.kmb": "5bca5b7a58ae80089e03bf8783ed163392e353bef1d5cf0b2fe5e08b708a37dc",
    "dfthcsos/angle_k_1.kmb": "afe31dc6d40fa28b8f9c8f65d7b6fc887301cd45ac1316aafecd086a5a765cfd",
    "dfthcsos/angle_k_2.kmb": "2273bfebe81d52c20016b2a86d12456c8bdd941c540e0b24b769fdbc090eaef6",
    "dfthcsos/angle_k_3.kmb": "6621eac21cddfff6b4e86e788a9e8feef1c59b2760df5e3a7b14a4f5aa3f10c1",
    "dfthcsos/angle_k_4.kmb": "15a2330bf1c0cc04a708c3f01c909ff63eb5841fed7e73b83d59163052b155a2",
    "dfthcsos/angle_k_5.kmb": "f896c00de0edacae474de61a318a09ef4a9b4e009f1012088609ecb1d391c329",
    "dfthcsos/angle_k_6.kmb": "29bf1b51036385e7d99ed81113912c29630f2aff7c8afeefec4fdf1a93f5ed9a",
    "dfthcsos/angle_k_7.kmb": "2537d3fa0f328ba7a974719b6dddfa39368dfb485d799767e9805973118a3fbd",
    "dfthcsos/angle_k_8.kmb": "7d534d5933291ba6d32cc2972b9f50f45d8b6b590f6ee0498781b9879812a03b",
    "dfthcsos/angle_k_9.kmb": "9d40a82c915fffaefa8ea27ec80958451f560897d5f9a389d5da268add4ce176",
    "dfthcsos/angle_k_10.kmb": "4ad6d88632e14af9146c3e895b52f54646a4b89c02567b4a5e1e26dd4ca0e4a2",
    "dfthcsos/angle_k_11.kmb": "afe2d900f55bf0e259653df9a1656d41f1ff866ec8ba5941c946de044da224af",
    "dfthcsos/angle_k_12.kmb": "21c479b4f8dbd4cd1fac4c8bc67b1b600207e06eefe6947eef06b76bd1b7445e",
    "dfthcsos/angle_k_13.kmb": "88502ccdbb2195003a6440a5f906e8293270a0875954212d7469362086060e15",
    "dfthcsos/angle_k_14.kmb": "0c795ad2435783b5279f2bbc912b6a6b58358a8067d9738f11fed8b6ad8866c4",
}
REF = {"invsqrt": 2076774.233715282, "dqi": 24439463583672.93, "dfthcsos": 3355599588.3155375}

CODE = r'''import hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

PINS = __PINS__
REF = __REF__
SKIP_INV = __SKIP_INV__
mount = Path('/kaggle/input')
comp = next(mount.rglob('verify_submission_dqi.py')).parents[2]
VER, KM = comp / 'verifiers', comp / 'kickmix'
stage = Path('/tmp/stage'); stage.mkdir(exist_ok=True)
work = Path('/kaggle/working')

def sha_stream(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

# ---- index every .kmb / .npz under the mounts by SHA-256 (zips and extracted trees) ----
found, npz = {}, {}
t = time.time()
for p in sorted(mount.rglob('*')):
    if not p.is_file() or comp in p.parents: continue
    if p.suffix == '.zip' and zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as arc:
            for n in arc.namelist():
                if n.endswith('.kmb') or n.endswith('.npz'):
                    with arc.open(n) as f: h = sha_stream(f)
                    found.setdefault(h, ('zip', p, n))
                    if n.endswith('.npz'): npz.setdefault(h, ('zip', p, n))
    elif p.suffix in ('.kmb', '.npz'):
        with open(p, 'rb') as f: h = sha_stream(f)
        found.setdefault(h, ('file', p, None))
        if p.suffix == '.npz': npz.setdefault(h, ('file', p, None))
print(f'indexed {len(found)} files in {time.time() - t:.0f}s; {len(npz)} npz candidates')

def fetch(h, dest):
    kind, p, n = found[h]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if kind == 'zip':
        with zipfile.ZipFile(p) as arc, arc.open(n) as f, open(dest, 'wb') as g: shutil.copyfileobj(f, g, 1 << 22)
    else:
        shutil.copyfile(p, dest)
    with open(dest, 'rb') as f: assert sha_stream(f) == h

missing = {k: v for k, v in PINS.items() if v not in found}
assert not missing, missing
for k, h in PINS.items():
    fetch(h, stage / k); print('pinned', k, h[:8], 'from', found[h][1])

def run(args, timeout=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(VER), str(KM)]))
    t = time.time()
    p = subprocess.run([sys.executable] + args, cwd=VER, env=env, capture_output=True, text=True, timeout=timeout)
    out = p.stdout
    for i, ch in enumerate(out):
        if ch != '{': continue
        try: r = json.JSONDecoder().raw_decode(out[i:])[0]
        except ValueError: continue
        if isinstance(r, dict) and 'status' in r:
            r['_elapsed'] = round(time.time() - t, 1)
            return r
    raise RuntimeError((out + p.stderr)[-2000:])

report = {'pins': PINS}
# ---- chemistry: every candidate table against the pinned loaders, keep the cheapest PASS ----
chem = {}
for h in sorted(npz):
    d = Path(f'/tmp/chem_{h[:8]}'); d.mkdir(exist_ok=True)
    for k in PINS:
        if k.startswith('dfthcsos/'): shutil.copyfile(stage / k, d / Path(k).name)
    fetch(h, d / 'submission.npz')
    try:
        r = run(['dfthcsos/verify.py', str(d)])
    except Exception as e:
        r = {'status': 'ERROR', 'error': str(e)[-300:]}
    chem[h] = {k: r.get(k) for k in ('status', 'score', 'lambda_eff', 'toffoli_count', 'num_qubits', 'metrics', 'error')}
    chem[h]['source'] = str(found[h][1])
    print('chem', h[:8], r.get('status'), r.get('score'), r.get('lambda_eff'), found[h][1])
ok = {h: c for h, c in chem.items() if c['status'] == 'PASS'}
best = min(ok, key=lambda h: ok[h]['score'])
fetch(best, stage / 'dfthcsos/submission.npz')
report['chem_candidates'] = chem
report['dfthcsos'] = dict(ok[best], sha256=best)
print('chosen chemistry', best[:8], ok[best]['score'])

# ---- official invsqrt and DQI verifiers, default salt ----
def strip(r): return {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
if SKIP_INV:
    report['invsqrt'] = SKIP_INV
else:
    r = run(['invsqrt/verify_submission_invsqrt.py', str(stage / 'invsqrt.kmb'), '--max-workers', str(os.cpu_count())])
    report['invsqrt'] = strip(r); print(json.dumps(report['invsqrt'], indent=1))
r = run(['dqi/verify_submission_dqi.py', str(stage / 'dqi.kmb'), '--max-workers', str(os.cpu_count())])
report['dqi'] = strip(r); print(json.dumps(report['dqi'], indent=1))
assert all(report[t]['status'] == 'PASS' for t in REF), {t: report[t]['status'] for t in REF}
costs = {t: report[t]['score'] for t in REF}
gm = (REF['invsqrt'] / costs['invsqrt'] * REF['dqi'] / costs['dqi'] * REF['dfthcsos'] / costs['dfthcsos']) ** (1 / 3)
report['costs'] = costs; report['gm_default_salt'] = gm
print('COSTS', costs); print('GM_DEFAULT_SALT', repr(gm))

# ---- package ----
dest = work / 'submission.zip'
members = sorted(set(PINS) | {'dfthcsos/submission.npz'})
with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as out:
    for k in members: out.write(stage / k, k)
with zipfile.ZipFile(dest) as z:
    assert sorted(z.namelist()) == members
    for k in members:
        want = best if k == 'dfthcsos/submission.npz' else PINS[k]
        with z.open(k) as f: assert sha_stream(f) == want, k
with open(dest, 'rb') as f: report['archive_sha256'] = sha_stream(f)
(work / 'combo_report.json').write_text(json.dumps(report, indent=1, default=str))
shutil.rmtree(stage)
print('wrote', dest, report['archive_sha256'])
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--pin", action="append", default=[], help="member=sha256 (invsqrt.kmb, dqi.kmb)")
    ap.add_argument("--kernel-source", action="append", default=[])
    ap.add_argument("--dataset-source", action="append", default=[])
    ap.add_argument("--skip-inv", default=None,
                    help="JSON of an earlier official invsqrt result for these exact bytes (skips the 12 min run)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    pins = dict(p.split("=", 1) for p in args.pin)
    assert {"invsqrt.kmb", "dqi.kmb"} <= set(pins), pins
    pins.update(LOADERS)
    skip = json.loads(args.skip_inv) if args.skip_inv else None
    src = (CODE.replace("__PINS__", json.dumps(pins, indent=1)).replace("__REF__", repr(REF))
           .replace("__SKIP_INV__", repr(skip)))
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                   "source": src.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.slug}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {
        "id": f"mohsenavr/{args.slug}", "title": args.slug, "code_file": f"{args.slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": args.dataset_source, "kernel_sources": args.kernel_source,
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"], "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
