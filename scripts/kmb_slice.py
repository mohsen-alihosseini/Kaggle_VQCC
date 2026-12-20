"""Write op ranges of a .kmb circuit as human-readable .kmx text (for reading gate patterns).

Each range a:b is widened to the nearest cut points outside PUSH_CONDITION blocks (kmb_segments.py).

    python kmb_slice.py dqi.kmb 92250000:92290000 114000000:114040000 --out-dir slices
"""
from __future__ import annotations

import argparse
import os

from kmb_segments import Segmenter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("ranges", nargs="+")
    ap.add_argument("--out-dir", default="slices")
    args = ap.parse_args()
    seg = Segmenter(args.circuit)
    d = seg.depth_before
    n = len(seg)
    os.makedirs(args.out_dir, exist_ok=True)
    for r in args.ranges:
        a, b = (int(float(x)) for x in r.split(":"))
        while a > 0 and d[a] != 0:
            a -= 1
        while b < n and d[b] != 0:
            b += 1
        path = os.path.join(args.out_dir, f"slice_{a}_{b}.kmx")
        seg.segment(a, b).to_file(path, format="kmx")
        print("wrote", path, os.path.getsize(path), "bytes", flush=True)


if __name__ == "__main__":
    main()
