"""Fast full-domain local verifier for `invsqrt` (1 shot per x, padded to batch_size=256).

Uses the exact reference values, register validation, and cost formula from the official
`data/verifiers/invsqrt/verify_submission_invsqrt.py`, while padding the final batch so
SIMD batch_size=256 works with `shots_per_x=1` (~3.13M shots instead of 200M).
Always run the official verifier with `--shots-per-x 64` before final submission!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data" / "verifiers"))
from invsqrt.verify_submission_invsqrt import (  # noqa: E402
    ProblemSpecInvSqrt,
    T_PER_TOFFOLI,
    from_bits,
    half_turns_to_units,
    reference_values,
    rotation_t_count,
    to_bits,
    validate_registers,
)

_STATE: dict = {}


def _worker(task: tuple[int, int, int]) -> tuple[int, tuple[float, int], int, int, int]:
    start, stop, sim_seed = task
    circuit = _STATE["circuit"]
    x_reg = _STATE["x_reg"]
    scratch = _STATE["scratch"]
    target = _STATE["target"]
    tol = _STATE["tol"]
    width = _STATE["width"]
    max_x = _STATE["max_x"]
    batch_size = _STATE["batch_size"]

    sim = km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True, seed=sim_seed)
    min_margin = 1 << 64
    worst = (-1.0, 0)
    for s in range(start, stop, batch_size):
        raw = np.arange(s, s + batch_size, dtype=np.uint64) + np.uint64(1)
        valid = raw <= np.uint64(max_x)
        xs = np.where(valid, raw, np.uint64(1))
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, to_bits(xs, width))
        sim.do(circuit)

        if not np.array_equal(from_bits(sim.read_across_shots(x_reg)), xs):
            raise AssertionError(f"x was not restored in batch starting at x={s+1}.")
        if len(scratch):
            dirty = sim.read_across_shots(scratch).any(axis=1)
            if dirty.any():
                raise AssertionError(f"Scratch qubit {scratch[int(np.argmax(dirty))]} did not return to |0>.")

        theta = np.array([half_turns_to_units(sim.read_shot_phase(i)) for i in range(batch_size)], dtype=np.uint64)
        allowed = tol[xs - np.uint64(1)]
        error = (theta - target[xs - np.uint64(1)]).view(np.int64)
        used = np.abs(error).view(np.uint64)
        bad = np.flatnonzero((used > allowed) & valid)
        if len(bad):
            i = int(bad[0])
            raise AssertionError(
                f"x={xs[i]}: phase error {error[i] / 2**64:.3e} turns exceeds tolerance {allowed[i] / 2**64:.3e}."
            )
        ratio = np.divide(used, allowed, out=np.zeros(batch_size), where=(allowed > 0) & valid)
        min_margin = min(min_margin, int((allowed[valid] - used[valid]).min()))
        rmax = float(ratio[valid].max())
        worst = max(worst, (rmax, -int(xs[(ratio == rmax) & valid].min())))

    st = sim.operation_statistics()
    return (
        min_margin,
        worst,
        int(st.num_toffoli_like),
        int(st.num_t_like),
        int(st.num_z_pow(min_clifford_hierarchy_level=4)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("circuit_file", type=Path)
    parser.add_argument("--n-p", type=int, default=10)
    parser.add_argument("--max-x", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    spec = ProblemSpecInvSqrt.for_n_p(args.n_p, shots_per_x=1)
    max_x = args.max_x if args.max_x is not None else spec.max_x
    circuit = km.Circuit.from_file(str(args.circuit_file))
    x_reg, scratch = validate_registers(circuit, spec)
    target, tol = reference_values(spec, np.arange(1, max_x + 1, dtype=np.uint64))

    _STATE.update(
        circuit=circuit,
        x_reg=x_reg,
        scratch=scratch,
        target=target,
        tol=tol,
        width=spec.width,
        max_x=max_x,
        batch_size=args.batch_size,
    )

    chunk = 64 * args.batch_size
    starts = list(range(0, max_x, chunk))
    tasks = [(s, min(s + chunk, max_x), args.seed + i) for i, s in enumerate(starts)]
    cpus = min(len(tasks), os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpus, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(_worker, tasks))

    min_margin = min(r[0] for r in results)
    worst = max(r[1] for r in results)
    padded_shots = sum(math.ceil((stop - start) / args.batch_size) * args.batch_size for start, stop, _ in tasks)
    toffoli_count = sum(r[2] for r in results) / padded_shots
    t_base = sum(r[3] for r in results) / padded_shots
    n_rot = sum(r[4] for r in results) / padded_shots
    eps = math.pi * min_margin / 2**64 / n_rot if n_rot else None
    t_count = t_base + (n_rot * (0.56 * math.log2(1 / eps) + 5.3) if n_rot else 0)
    toffolis = toffoli_count + t_count / T_PER_TOFFOLI
    out = {
        "status": "PASS",
        "score": circuit.num_qubits * toffolis,
        "toffoli_equivalent": toffolis,
        "toffoli_count": toffoli_count,
        "t_count": t_base,
        "rotation_count": n_rot,
        "rotation_eps": eps,
        "num_qubits": circuit.num_qubits,
        "verified_x": max_x,
        "worst_error_over_tolerance": worst[0],
        "worst_x": -worst[1],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
