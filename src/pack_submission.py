"""Validate and package a VQCC submission .zip archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import zipfile

CIRCUIT_EXTS = (".kmb", ".kmx")
ANGLE_RE = re.compile(r"^angle_k_(\d+)\.(kmb|kmx)$")


def _find_single_circuit(directory: Path, stem: str) -> Path:
    matches = [directory / f"{stem}{ext}" for ext in CIRCUIT_EXTS if (directory / f"{stem}{ext}").is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one of {stem}.kmb or {stem}.kmx in {directory}, found {len(matches)}"
        )
    return matches[0]


def validate_build_dir(build_dir: Path) -> list[tuple[Path, str]]:
    """Return list of (src_path, archive_name) or raise if layout is invalid."""
    if not build_dir.is_dir():
        raise FileNotFoundError(f"Build directory does not exist: {build_dir}")

    invsqrt = _find_single_circuit(build_dir, "invsqrt")
    dqi = _find_single_circuit(build_dir, "dqi")

    dft_dir = build_dir / "dfthcsos"
    if not dft_dir.is_dir():
        raise FileNotFoundError(f"Missing dfthcsos/ directory in {build_dir}")

    npz = dft_dir / "submission.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"Missing {npz}")

    angles: dict[int, Path] = {}
    for entry in sorted(dft_dir.iterdir()):
        if not entry.is_file():
            continue
        m = ANGLE_RE.match(entry.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx in angles:
            raise ValueError(f"Duplicate angle circuit index {idx}: {angles[idx].name} and {entry.name}")
        angles[idx] = entry

    if not angles:
        raise FileNotFoundError(f"No angle_k_<n>.kmb/.kmx files found in {dft_dir}")

    expected = set(range(len(angles)))
    if set(angles.keys()) != expected:
        raise ValueError(f"angle_k indices must be contiguous 0..{len(angles) - 1}, got {sorted(angles.keys())}")

    files: list[tuple[Path, str]] = [
        (invsqrt, invsqrt.name),
        (dqi, dqi.name),
        (npz, "dfthcsos/submission.npz"),
    ]
    for idx in range(len(angles)):
        p = angles[idx]
        files.append((p, f"dfthcsos/{p.name}"))
    return files


def pack_submission(build_dir: Path, out_zip: Path) -> Path:
    files = validate_build_dir(build_dir)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files:
            zf.write(src, arcname=arcname)
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and zip a VQCC submission.")
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out = pack_submission(args.build_dir, args.out)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Wrote valid submission: {out} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
