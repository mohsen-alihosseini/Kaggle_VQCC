"""Dump a kickmix circuit to gzipped text (.kmx.gz) so it can be analysed without kickmix.

    python kmb_text.py inputs/invsqrt.kmb --out invsqrt.kmx.gz
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kmb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = Path(args.kmb)
    h = hashlib.sha256(src.read_bytes()).hexdigest()
    import kickmix as km

    text = str(km.Circuit.from_file(str(src)))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
    print(f"{src.name} sha256={h} ops={len(lines)} nq={nq} chars={len(text)}")
    with gzip.open(args.out, "wt") as f:
        f.write(f"# source {src.name} sha256 {h}\n")
        f.write("\n".join(lines) + "\n")
    print("wrote", args.out, Path(args.out).stat().st_size, "bytes")


if __name__ == "__main__":
    main()
