"""Copy a submission.zip, replacing some members, and check the result.

    python scripts/repack_submission.py --base submission.zip --replace invsqrt.kmb=new.kmb --out out.zip

Unreplaced members are copied byte-for-byte (decompressed content checked by SHA-256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def sha_member(z: zipfile.ZipFile, name: str) -> str:
    h = hashlib.sha256()
    with z.open(name) as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--replace", action="append", default=[], help="member=path")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    repl = dict(r.split("=", 1) for r in args.replace)
    with zipfile.ZipFile(args.base) as src, zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as dst:
        names = src.namelist()
        missing = set(repl) - set(names)
        assert not missing, f"not in base: {missing}"
        for n in names:
            if n in repl:
                dst.write(repl[n], n)
            else:
                with src.open(n) as f, dst.open(n, "w", force_zip64=True) as g:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        g.write(chunk)
    report = {}
    with zipfile.ZipFile(args.base) as src, zipfile.ZipFile(args.out) as out:
        assert out.namelist() == src.namelist()
        for n in out.namelist():
            new = sha_member(out, n)
            if n in repl:
                assert new == hashlib.sha256(Path(repl[n]).read_bytes()).hexdigest()
            else:
                assert new == sha_member(src, n), n
            report[n] = new
    print(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
