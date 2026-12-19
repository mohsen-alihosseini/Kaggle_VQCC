"""Run local scripts on Kaggle (CPU or GPU) and pull the results back.

Embeds the given source files in a private notebook, extracts small circuit files from any
submission.zip attached as input into /kaggle/working/inputs/, runs one shell command with the
competition's verifiers and kickmix on PYTHONPATH, then pushes, waits and downloads the outputs.

    python scripts/kaggle_run.py --slug vqcc-run-liveness \
        --file scripts/liveness_invsqrt.py \
        --cmd "python src/liveness_invsqrt.py inputs/invsqrt.kmb --exact" \
        --kernel-source mohsenavr/vqcc-frontier-verify --out /tmp/out
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
USER = "mohsenavr"
COMP = "google-verifiable-quantum-circuit-compilation"

SETUP = r'''import os, subprocess, sys, zipfile, time
from pathlib import Path
mount = Path('/kaggle/input')
comp = next(mount.rglob('verify_submission_dqi.py')).parents[2]
work = Path('/kaggle/working'); (work / 'inputs').mkdir(exist_ok=True); (work / 'src').mkdir(exist_ok=True)
EXTRACT = {extract!r}
for z in mount.rglob('submission.zip'):
    if not zipfile.is_zipfile(z): continue
    with zipfile.ZipFile(z) as arc:
        for k in arc.namelist():
            if k in EXTRACT or (k.startswith('dfthcsos/') and 'dfthcsos' in EXTRACT):
                arc.extract(k, work / 'inputs')
    print('extracted from', z); break
for name, text in FILES.items():
    p = work / 'src' / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(work / 'src'), str(comp / 'verifiers'), str(comp / 'kickmix')]),
           VQCC_COMP=str(comp), PYTHONUNBUFFERED='1')
t = time.time()
p = subprocess.Popen(CMD, shell=True, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
rc = p.wait()
print(f'[runner] exit {rc} after {time.time() - t:.1f}s', flush=True)
for k in ('inputs',):
    import shutil; shutil.rmtree(work / k, ignore_errors=True)
assert rc == 0
'''


def build(args) -> Path:
    files = {Path(f).name if not args.keep_paths else f: (ROOT / f if not Path(f).is_absolute() else Path(f)).read_text()
             for f in args.file}
    src = f"FILES = {files!r}\nCMD = {args.cmd!r}\n" + SETUP.replace("{extract!r}", repr(args.extract))
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                   "source": src.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    d = Path(args.push_dir or f"/tmp/claude-1000/s/727244711412/scratchpad/push_{args.slug}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{args.slug}.ipynb").write_text(json.dumps(nb))
    meta = {
        "id": f"{USER}/{args.slug}", "title": args.slug, "code_file": f"{args.slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": args.gpu, "enable_tpu": False, "enable_internet": args.internet,
        "dataset_sources": args.dataset_source, "kernel_sources": args.kernel_source,
        "competition_sources": [COMP], "model_sources": [],
    }
    if args.gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--file", action="append", default=[], help="source file to embed (repeatable)")
    ap.add_argument("--keep-paths", action="store_true", help="keep relative paths of embedded files")
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--extract", nargs="*", default=["invsqrt.kmb"], help="members of submission.zip to extract")
    ap.add_argument("--kernel-source", action="append", default=[])
    ap.add_argument("--dataset-source", action="append", default=[])
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--internet", action="store_true")
    ap.add_argument("--push-dir")
    ap.add_argument("--out", help="download outputs here after completion")
    ap.add_argument("--pattern", default=None, help="regex of output files to download (default all)")
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()

    d = build(args)
    r = subprocess.run([KAGGLE, "kernels", "push", "-p", str(d)], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    if r.returncode or "successfully" not in r.stdout:
        sys.exit(1)
    if args.no_wait:
        return
    time.sleep(20)
    while True:
        s = subprocess.run([KAGGLE, "kernels", "status", f"{USER}/{args.slug}"], capture_output=True, text=True).stdout
        if any(k in s for k in ("COMPLETE", "ERROR", "CANCEL")):
            print(s.strip())
            break
        time.sleep(20)
    if args.out:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        cmd = [KAGGLE, "kernels", "output", f"{USER}/{args.slug}", "-p", str(out), "-o"]
        if args.pattern:
            cmd += ["--file-pattern", args.pattern]
        subprocess.run(cmd, capture_output=True, text=True)
        log = out / f"{args.slug}.log"
        if log.exists():
            try:
                print("".join(e.get("data", "") for e in json.loads(log.read_text()))[-6000:])
            except ValueError:
                print(log.read_text()[-6000:])


if __name__ == "__main__":
    main()
