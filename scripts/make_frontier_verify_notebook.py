"""Build a Kaggle notebook that re-verifies the public 33.6437 frontier portfolio and re-emits it.

Input: the output of kozykappa/vqcc-33-6437204459-lb-third-eigenvector-swap (Apache-2.0 lineage,
original circuit builder Syed Asad Ali). The notebook pins all 18 file hashes, runs the official
chemistry verifier (two seeds), a full-domain invsqrt check (all 3,133,452 x, embedded from
scripts/fast_verify_invsqrt.py) and the official DQI verifier, then copies the byte-identical
submission.zip to /kaggle/working.

    python scripts/make_frontier_verify_notebook.py --out-dir <push dir>
    kaggle kernels push -p <push dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_KERNEL = "kozykappa/vqcc-33-6437204459-lb-third-eigenvector-swap"
SLUG = "vqcc-frontier-verify"

PINS = {
    "dfthcsos/angle_k_0.kmb": "5bca5b7a58ae80089e03bf8783ed163392e353bef1d5cf0b2fe5e08b708a37dc",
    "dfthcsos/angle_k_1.kmb": "afe31dc6d40fa28b8f9c8f65d7b6fc887301cd45ac1316aafecd086a5a765cfd",
    "dfthcsos/angle_k_10.kmb": "4ad6d88632e14af9146c3e895b52f54646a4b89c02567b4a5e1e26dd4ca0e4a2",
    "dfthcsos/angle_k_11.kmb": "afe2d900f55bf0e259653df9a1656d41f1ff866ec8ba5941c946de044da224af",
    "dfthcsos/angle_k_12.kmb": "21c479b4f8dbd4cd1fac4c8bc67b1b600207e06eefe6947eef06b76bd1b7445e",
    "dfthcsos/angle_k_13.kmb": "88502ccdbb2195003a6440a5f906e8293270a0875954212d7469362086060e15",
    "dfthcsos/angle_k_14.kmb": "0c795ad2435783b5279f2bbc912b6a6b58358a8067d9738f11fed8b6ad8866c4",
    "dfthcsos/angle_k_2.kmb": "2273bfebe81d52c20016b2a86d12456c8bdd941c540e0b24b769fdbc090eaef6",
    "dfthcsos/angle_k_3.kmb": "6621eac21cddfff6b4e86e788a9e8feef1c59b2760df5e3a7b14a4f5aa3f10c1",
    "dfthcsos/angle_k_4.kmb": "15a2330bf1c0cc04a708c3f01c909ff63eb5841fed7e73b83d59163052b155a2",
    "dfthcsos/angle_k_5.kmb": "f896c00de0edacae474de61a318a09ef4a9b4e009f1012088609ecb1d391c329",
    "dfthcsos/angle_k_6.kmb": "29bf1b51036385e7d99ed81113912c29630f2aff7c8afeefec4fdf1a93f5ed9a",
    "dfthcsos/angle_k_7.kmb": "2537d3fa0f328ba7a974719b6dddfa39368dfb485d799767e9805973118a3fbd",
    "dfthcsos/angle_k_8.kmb": "7d534d5933291ba6d32cc2972b9f50f45d8b6b590f6ee0498781b9879812a03b",
    "dfthcsos/angle_k_9.kmb": "9d40a82c915fffaefa8ea27ec80958451f560897d5f9a389d5da268add4ce176",
    "dfthcsos/submission.npz": "90c4a533db338e1131ee72019a3f78ecbfc39d594e81459c567d636f60d858e8",
    "dqi.kmb": "52c16613d889092c5937286a5695a327f1a294c956f85ae341ce6ffb4e54c340",
    "invsqrt.kmb": "f926b359206ae809acbf7fd62ea7c4f178004359bb5292421210dd84182d5452",
}

INTRO = f"""# VQCC — verify & re-emit the public 33.6437 frontier

Original circuit builder **Syed Asad Ali** ([syed3000/vqcc-own-circuit-portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio), Apache-2.0).
Portfolio assembled in [{SOURCE_KERNEL}](https://www.kaggle.com/code/{SOURCE_KERNEL}) from Atakan Aldemir's inverse V26,
Youich Wada's V6 DQI decoder and Kydyrbek Kozykorpesh's chemistry refit (lineage and notices in that notebook).

This notebook changes no circuit. It pins all 18 file hashes, reruns the official verifiers on Kaggle and copies the
byte-identical `submission.zip` to the output.
"""

SETUP = f"""import hashlib, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

PINS = {json.dumps(PINS, indent=1)}
mount = Path('/kaggle/input')
comp = next(mount.rglob('verify_submission_dqi.py')).parents[2]
VER, KM = comp / 'verifiers', comp / 'kickmix'
stage = Path('/tmp/stage'); stage.mkdir(exist_ok=True)

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

src_zip = None
for z in mount.rglob('submission.zip'):
    if zipfile.is_zipfile(z) and set(PINS) <= set(zipfile.ZipFile(z).namelist()):
        src_zip = z; break
if src_zip is not None:
    with zipfile.ZipFile(src_zip) as arc:
        for k in PINS: arc.extract(k, stage)
else:  # Kaggle may mount the zip already extracted
    for d in mount.rglob('dqi.kmb'):
        if all((d.parent / k).is_file() for k in PINS):
            for k in PINS:
                (stage / k).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(d.parent / k, stage / k)
            break
bad = {{k: sha(stage / k) for k in PINS if not (stage / k).is_file() or sha(stage / k) != PINS[k]}}
assert not bad, bad
print('source', src_zip, '| all 18 hashes match')
print(sys.version)
"""

RUN = """def run(args, timeout=None):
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
            assert p.returncode == 0 and r['status'] == 'PASS', str(r)[:800]
            return r
    raise RuntimeError((out + p.stderr)[-2000:])

report = {}
"""

CHEM = """for seed in [None, 777]:
    r = run(['dfthcsos/verify.py', str(stage / 'dfthcsos')] + ([] if seed is None else ['--seed', str(seed)]))
    report[f'dfthcsos_seed_{seed}'] = {k: r[k] for k in ('status', 'score', 'num_qubits', 'toffoli_count', 'lambda_eff', '_elapsed')}
    print(report[f'dfthcsos_seed_{seed}'])
"""

INV = """fast = Path('/tmp/fast_verify_invsqrt.py')
fast.write_text(FAST_SRC)
r = run([str(fast), str(stage / 'invsqrt.kmb')])
report['invsqrt_full_domain'] = r
print(json.dumps(r, indent=1))
assert r['verified_x'] == 3133452
"""

DQI = """r = run(['dqi/verify_submission_dqi.py', str(stage / 'dqi.kmb'), '--max-workers', str(os.cpu_count())])
report['dqi'] = {k: v for k, v in r.items() if not isinstance(v, (list, dict)) or k == 'status'}
print(json.dumps(report['dqi'], indent=1))
"""

PACK = """dest = Path('/kaggle/working/submission.zip')
if src_zip is not None:
    shutil.copyfile(src_zip, dest)
else:
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as out:
        for k in sorted(PINS): out.write(stage / k, k)
with zipfile.ZipFile(dest) as z:
    assert set(z.namelist()) == set(PINS)
    for k in PINS:
        with z.open(k) as f: assert hashlib.file_digest(f, 'sha256').hexdigest() == PINS[k], k
report['archive_sha256'] = sha(dest)
Path('/kaggle/working/frontier_verify_report.json').write_text(json.dumps(report, indent=1, default=str))
shutil.rmtree(stage)
print('wrote', dest, report['archive_sha256'])
"""


def cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    fast_src = (ROOT / "scripts" / "fast_verify_invsqrt.py").read_text()
    nb = {
        "cells": [
            cell("markdown", INTRO),
            cell("code", SETUP),
            cell("code", RUN + f"FAST_SRC = {fast_src!r}\n"),
            cell("markdown", "## Chemistry (official verifier, default seed and 777)"),
            cell("code", CHEM),
            cell("markdown", "## Inverse square root: all 3,133,452 inputs, 1 shot each"),
            cell("code", INV),
            cell("markdown", "## DQI (official verifier, default 102,400 shots)"),
            cell("code", DQI),
            cell("markdown", "## Package"),
            cell("code", PACK),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {
        "id": f"mohsenavr/{SLUG}",
        "title": SLUG,
        "code_file": f"{SLUG}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "kernel_sources": [SOURCE_KERNEL],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
