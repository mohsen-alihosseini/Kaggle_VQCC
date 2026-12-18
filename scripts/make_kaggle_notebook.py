"""Generate a self-contained, Apache-2.0 Kaggle notebook for `inv-001` submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def strip_main_guard(src: str) -> str:
    marker = 'if __name__ == "__main__":'
    idx = src.find(marker)
    return src[:idx].rstrip() + "\n" if idx != -1 else src


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a self-contained Kaggle submission notebook.")
    parser.add_argument("--config", type=Path, default=ROOT / "src" / "invsqrt" / "best_inv002.json")
    parser.add_argument("--out", type=Path, default=ROOT / "notebooks" / "vqcc_inv002_submit.ipynb")
    parser.add_argument("--label", type=str, default="inv-002")
    parser.add_argument("--mode", choices=("nr", "qrom-horner", "dyadic-horner"), default="nr")
    parser.add_argument("--summary", type=str, default="Chebyshev cubics + zero-Toffoli rounding bias + tight widths + pebbling.")
    parser.add_argument("--check-cheb-match", action="store_true")
    args = parser.parse_args()

    cfg_src = args.config.read_text().strip()
    if args.mode == "nr":
        src_cells = [
            code_cell(strip_main_guard((ROOT / "src" / "invsqrt" / "search.py").read_text())),
            code_cell(
                strip_main_guard((ROOT / "src" / "invsqrt" / "generator.py").read_text()).replace(
                    "from src.invsqrt.search import InvSqrtConfig\n", ""
                )
            ),
        ]
        build_snippet = (
            f"CFG_DICT = json.loads({json.dumps(cfg_src)})\n"
            "cfg = InvSqrtConfig.from_dict(CFG_DICT)\n"
            + ("assert cfg.table == fit_chebyshev_cubics(cfg.coef_bits), 'Chebyshev table mismatch'\n\n" if args.check_cheb_match else "\n")
            + "t0 = time.perf_counter()\n"
            "circuit = build_invsqrt_circuit(10, cfg)\n"
        )
    elif args.mode == "qrom-horner":
        poly_src = strip_main_guard((ROOT / "src" / "invsqrt" / "qrom_poly.py").read_text())
        horner_src = strip_main_guard((ROOT / "src" / "invsqrt" / "qrom_horner.py").read_text()).replace(
            "from src.invsqrt.qrom_poly import _barrel_normalize, _barrel_shift_left, _cuccaro_iadd, _cuccaro_isub\n",
            "",
        )
        src_cells = [code_cell(poly_src), code_cell(horner_src)]
        build_snippet = (
            f"CFG_DICT = json.loads({json.dumps(cfg_src)})\n"
            "cfg = QromHornerConfig(**CFG_DICT)\n"
            "t0 = time.perf_counter()\n"
            "circuit = build_qrom_horner_circuit(10, cfg)\n"
        )
    else:
        poly_src = strip_main_guard((ROOT / "src" / "invsqrt" / "qrom_poly.py").read_text())
        dq_src = strip_main_guard((ROOT / "src" / "invsqrt" / "dyadic_qrom.py").read_text()).replace(
            "from src.invsqrt.qrom_poly import _barrel_shift_left\n", ""
        )
        dh_src = (
            strip_main_guard((ROOT / "src" / "invsqrt" / "dyadic_horner.py").read_text())
            .replace("from src.invsqrt.dyadic_qrom import _dyadic_barrel_normalize, normalize_dyadic_unique\n", "")
            .replace("from src.invsqrt.qrom_poly import _barrel_shift_left, _cuccaro_iadd, _cuccaro_isub\n", "")
        )
        src_cells = [code_cell(poly_src), code_cell(dq_src), code_cell(dh_src)]
        build_snippet = (
            f"CFG_DICT = json.loads({json.dumps(cfg_src)})\n"
            "if CFG_DICT.get('c0_offsets') is not None:\n"
            "    CFG_DICT['c0_offsets'] = tuple(int(v) for v in CFG_DICT['c0_offsets'])\n"
            "cfg = DyadicHornerConfig(**CFG_DICT)\n"
            "t0 = time.perf_counter()\n"
            "circuit = build_dyadic_horner_circuit(10, cfg)\n"
        )

    cells = [
        md_cell(
            f"# Google Quantum AI — VQCC: `{args.label}` Submission (Apache-2.0)\n\n"
            "Self-contained, reproducible generator for **Benchmark I (`invsqrt`)**:\n"
            f"- {args.summary}\n"
            "- Keeps official reference `dqi.kmb` and `dfthcsos/` for the other two tasks.\n"
            "- Licensed under **Apache-2.0** (compatible with Discussion #768065).\n"
        ),
        code_cell(
            "import json, os, shutil, sys, time, zipfile\n"
            "from pathlib import Path\n\n"
            "candidates = [\n"
            "    Path('/kaggle/input/google-verifiable-quantum-circuit-compilation'),\n"
            "    Path('/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation'),\n"
            "    Path('data'),\n"
            "]\n"
            "DATA_DIR = next((p for p in candidates if (p / 'sample_submission').is_dir()), None)\n"
            "if DATA_DIR is None and Path('/kaggle/input').is_dir():\n"
            "    hits = sorted(Path('/kaggle/input').glob('**/sample_submission'))\n"
            "    if hits:\n"
            "        DATA_DIR = hits[0].parent\n"
            "assert DATA_DIR is not None, f'Competition data not found. /kaggle/input contents: {list(Path(\"/kaggle/input\").glob(\"*\")) if Path(\"/kaggle/input\").is_dir() else []}'\n"
            "import importlib, importlib.util, subprocess\n"
            "sys.path.insert(0, str(DATA_DIR / 'verifiers'))\n"
            "def _load_kickmix():\n"
            "    try:\n"
            "        import kickmix as _km\n"
            "        if hasattr(_km, 'CircuitBuilder'):\n"
            "            return _km\n"
            "    except ImportError:\n"
            "        pass\n"
            "    sys.modules.pop('kickmix', None)\n"
            "    so_path = DATA_DIR / 'kickmix' / 'kickmix.so'\n"
            "    if so_path.is_file():\n"
            "        try:\n"
            "            spec = importlib.util.spec_from_file_location('kickmix', str(so_path))\n"
            "            mod = importlib.util.module_from_spec(spec)\n"
            "            sys.modules['kickmix'] = mod\n"
            "            spec.loader.exec_module(mod)\n"
            "            if hasattr(mod, 'CircuitBuilder'):\n"
            "                return mod\n"
            "        except Exception as e:\n"
            "            print('kickmix.so load failed:', e)\n"
            "            sys.modules.pop('kickmix', None)\n"
            "    try:\n"
            "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'kickmix'])\n"
            "        import kickmix as _km\n"
            "        if hasattr(_km, 'CircuitBuilder'):\n"
            "            return _km\n"
            "    except Exception as e:\n"
            "        print('pip install kickmix failed:', e)\n"
            "    raise RuntimeError(f'Could not load kickmix. Python={sys.version}, so={so_path.exists()}')\n"
            "km = _load_kickmix()\n"
            "print('DATA_DIR:', DATA_DIR, '| python:', sys.version.split()[0], '| kickmix:', getattr(km, '__file__', 'ok'))\n"
        ),
        *src_cells,
        code_cell(
            build_snippet
            + "out_kmb = Path('/kaggle/working/invsqrt.kmb') if Path('/kaggle/working').exists() else Path('build/invsqrt_nb.kmb')\n"
            "out_kmb.parent.mkdir(parents=True, exist_ok=True)\n"
            "circuit.to_file(str(out_kmb), format='kmb')\n"
            "st = circuit.operation_statistics()\n"
            "print(f'Built {out_kmb} in {time.perf_counter()-t0:.2f}s: Q={circuit.num_qubits}, T={st.num_toffoli_like:,}, rots={st.num_z_pow(min_clifford_hierarchy_level=4)}')\n"
        ),
        code_cell(
            "# Verify against the official verifier (65,536-shot fast check; increase max_x / shots_per_x for deeper checks)\n"
            "import dataclasses\n"
            "from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt, verify\n\n"
            "spec = dataclasses.replace(ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1), max_x=65536)\n"
            "res = verify(km.Circuit.from_file(str(out_kmb)), spec, batch_size=256)\n"
            "print(json.dumps(res, indent=2))\n"
        ),
        code_cell(
            "# Package submission.zip directly from Kaggle input (no 865 MB upload needed!)\n"
            "sample = DATA_DIR / 'sample_submission'\n"
            "sub_zip = out_kmb.parent / 'submission.zip'\n"
            "t0 = time.perf_counter()\n"
            "with zipfile.ZipFile(sub_zip, 'w', compression=zipfile.ZIP_STORED) as zf:\n"
            "    zf.write(out_kmb, arcname='invsqrt.kmb', compress_type=zipfile.ZIP_DEFLATED)\n"
            "    zf.write(sample / 'dqi.kmb', arcname='dqi.kmb', compress_type=zipfile.ZIP_STORED)\n"
            "    dft_dir = sample / 'dfthcsos'\n"
            "    for p in sorted(dft_dir.iterdir()):\n"
            "        if p.is_file():\n"
            "            zf.write(p, arcname=f'dfthcsos/{p.name}', compress_type=zipfile.ZIP_STORED)\n"
            "print(f'Wrote {sub_zip} ({sub_zip.stat().st_size / 1024**2:.1f} MB) in {time.perf_counter()-t0:.1f}s')\n"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_nb = args.out
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {out_nb} ({out_nb.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
