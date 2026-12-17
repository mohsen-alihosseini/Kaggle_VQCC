"""Reproducible Apache-2.0 generator for Benchmark I (`invsqrt`).

Implements normalized cubic-Horner + single Newton-Raphson phasing for `1 / sqrt(x)`
with configurable bit widths, custom 4-interval cubic coefficients, and qubit-saving
memory management (early Clifford uncomputation of `c3`, lazy register allocation,
reusing `scratch` space for `y1`'s denormalization extension, and optional Bennett
pebbling of `horner` intermediates and `square`).

Also includes an independent QROM + Newton-Raphson architecture (`build_qrom_nr_circuit`)
or standard NR (`build_nr_circuit`), both deterministically emitting `.kmb`/`.kmx`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import kickmix as km

from src.invsqrt.search import InvSqrtConfig


def _and(
    builder: km.CircuitBuilder,
    inverse: bool,
    control1: km.q | km.array,
    control2: km.q | km.array,
    target: km.q | km.array,
) -> None:
    if inverse:
        builder.del_and(control1, control2, target)
    else:
        builder.init_and(control1, control2, target)


def _add_row(
    builder: km.CircuitBuilder,
    inverse: bool,
    control: km.q,
    terms: list[tuple[km.q, int]],
    target: km.array,
    scratch: km.array,
    subtract: bool = False,
) -> None:
    sources = km.array([q for q, _ in terms])
    products = km.array([scratch[i] for _, i in terms])
    low = min(i for _, i in terms)
    builder.init_and(control, sources, products)
    if subtract != inverse:
        builder.isub(scratch[low : len(target)], target=target[low:])
    else:
        builder.iadd(scratch[low : len(target)], target=target[low:])
    builder.del_and(control, sources, products)


def _flag_zero_pair(builder: km.CircuitBuilder, inverse: bool, x: km.array, flag: km.q) -> None:
    top_pair = x[-2:]
    builder.x(top_pair)
    _and(builder, inverse, top_pair[0], top_pair[1], flag)
    builder.x(top_pair)


def _normalize(builder: km.CircuitBuilder, inverse: bool, x: km.array, flags: km.array) -> None:
    for k in reversed(range(len(flags))) if inverse else range(len(flags)):
        lanes = (x[2 * k :: 2], x[2 * k + 1 :: 2])
        if inverse:
            for lane in lanes:
                builder.right_rotate(lane, 1, control=flags[k])
            _flag_zero_pair(builder, inverse, x, flags[k])
        else:
            _flag_zero_pair(builder, inverse, x, flags[k])
            for lane in lanes:
                builder.left_rotate(lane, 1, control=flags[k])


def _select_interval(builder: km.CircuitBuilder, inverse: bool, x: km.array, selectors: km.array) -> None:
    width = len(x)
    top, second, third = x[width - 1], x[width - 2], x[width - 3]
    builder.x(top)
    _and(builder, inverse, top, third, selectors[0])
    builder.x(top)
    _and(builder, inverse, top, km.array([second, third]), selectors[1:])


def _xor_coef(
    builder: km.CircuitBuilder,
    table: list[list[int]],
    j: int,
    x: km.array,
    selectors: km.array,
    reg: km.array,
) -> None:
    """Clifford self-inverse XOR of interval coefficient `j` into `reg`."""
    top, t_a, t_b = x[len(x) - 1], selectors[0], selectors[1]
    for control, value in (
        (True, table[0][j]),
        (top, table[0][j] ^ table[2][j]),
        (t_a, table[0][j] ^ table[1][j]),
        (t_b, table[2][j] ^ table[3][j]),
    ):
        builder.gf2_iadd(value, target=reg, control=control)


def _delta_terms(cfg: InvSqrtConfig, x: km.array, selectors: km.array) -> list[tuple[km.q, int]]:
    width = len(x)
    delta = [(selectors[2], 1)]
    delta += [(x[width - 2 - m], m) for m in range(2, min(cfg.delta_bits, width - 2) + 1)]
    return delta


def _horner_step(
    builder: km.CircuitBuilder,
    inverse: bool,
    delta: list[tuple[km.q, int]],
    acc: km.array,
    mult: km.array,
    scratch: km.array,
) -> None:
    wc = len(mult)
    for control, m in delta:
        if m < wc:
            _add_row(
                builder,
                inverse,
                control,
                [(mult[i], i - m) for i in range(m, wc)],
                acc,
                scratch,
                subtract=True,
            )


def _square(builder: km.CircuitBuilder, inverse: bool, y0: km.array, square: km.array, scratch: km.array) -> None:
    wc, wsq = len(y0), len(square)
    y = {k: y0[wc - k] for k in range(1, wc + 1)}
    diagonal = [k for k in range(1, wc + 1) if 2 * k <= wsq]
    controls = km.array([y[k] for k in diagonal])
    targets = km.array([square[wsq - 2 * k] for k in diagonal])
    if not inverse:
        builder.cx(controls, targets)
    for k in range(1, wc + 1):
        terms = [(y[l], wsq - (k + l - 1)) for l in range(k + 1, wc + 1) if k + l - 1 <= wsq]
        if terms:
            _add_row(builder, inverse, y[k], terms, square, scratch)
    if inverse:
        builder.cx(controls, targets)


def _multiply_m(builder: km.CircuitBuilder, inverse: bool, x: km.array, square: km.array, z: km.array, scratch: km.array) -> None:
    width, wsq, wz = len(x), len(square), len(z) - 2
    for i in range(width):
        e = wz - wsq + i - width + 2
        terms = [(square[j], j + e) for j in range(max(0, -e), wsq) if j + e < len(z)]
        if terms:
            _add_row(builder, inverse, x[i], terms, z, scratch)


def _correct(builder: km.CircuitBuilder, inverse: bool, z: km.array, bias_z: int = 0) -> None:
    """Computes `z := (3 << wz) - z - bias_z` (mod 2^(wz+2)) in two's complement (supports signed `bias_z`)."""
    constant = ((3 << (len(z) - 2)) + 1 - bias_z) % (1 << len(z))
    if inverse:
        builder.isub(constant, target=z)
        builder.x(z)
    else:
        builder.x(z)
        builder.iadd(constant, target=z)


def _multiply_y0(builder: km.CircuitBuilder, inverse: bool, y0: km.array, z: km.array, p: km.array, scratch: km.array) -> None:
    wc, wz, wp = len(y0), len(z) - 2, len(p) - 1
    for k in range(1, wc + 1):
        e = wp - wz - k
        terms = [(z[j], j + e) for j in range(max(0, -e), wz + 2) if j + e < len(p)]
        if terms:
            _add_row(builder, inverse, y0[wc - k], terms, p, scratch)


def _denormalize(builder: km.CircuitBuilder, inverse: bool, flags: km.array, y1: km.array) -> None:
    wp = len(y1) - len(flags) - 1
    for k in reversed(range(len(flags))) if inverse else range(len(flags)):
        lane = y1[k : k + wp + 2]
        if inverse:
            builder.right_rotate(lane, 1, control=flags[k])
        else:
            builder.left_rotate(lane, 1, control=flags[k])


def _phase_by_bits(builder: km.CircuitBuilder, y: km.array) -> None:
    f = len(y)
    for j in range(f):
        builder.z_pow(y[j], Fraction(2) ** (j - f + 1))


def _compute_y0_horner(
    builder: km.CircuitBuilder,
    cfg: InvSqrtConfig,
    table: list[list[int]],
    x: km.array,
    selectors: km.array,
    scratch: km.array,
) -> tuple[km.array, km.array | None, km.array | None]:
    """Compute `y0` (returning `(y0, c1, c2)` where `c1`/`c2` are `None` if pebbled)."""
    wc = cfg.coef_bits
    delta = _delta_terms(cfg, x, selectors)

    c3 = builder.alloc_qubits(wc)
    c2 = builder.alloc_qubits(wc)
    _xor_coef(builder, table, 3, x, selectors, c3)
    _xor_coef(builder, table, 2, x, selectors, c2)
    _horner_step(builder, False, delta, c2, c3, scratch)

    if cfg.free_c3_early or cfg.pebble_horner:
        _xor_coef(builder, table, 3, x, selectors, c3)
        builder.free(c3)
        c3 = None

    c1 = builder.alloc_qubits(wc)
    _xor_coef(builder, table, 1, x, selectors, c1)
    _horner_step(builder, False, delta, c1, c2, scratch)

    c0 = builder.alloc_qubits(wc)
    _xor_coef(builder, table, 0, x, selectors, c0)
    _horner_step(builder, False, delta, c0, c1, scratch)

    if cfg.pebble_horner:
        # Uncompute c1 (r2) and c2 (r1) so only y0 (c0) remains live during NR.
        _horner_step(builder, True, delta, c1, c2, scratch)
        _xor_coef(builder, table, 1, x, selectors, c1)
        builder.free(c1)

        c3_tmp = builder.alloc_qubits(wc)
        _xor_coef(builder, table, 3, x, selectors, c3_tmp)
        _horner_step(builder, True, delta, c2, c3_tmp, scratch)
        _xor_coef(builder, table, 3, x, selectors, c3_tmp)
        _xor_coef(builder, table, 2, x, selectors, c2)
        builder.free(c3_tmp)
        builder.free(c2)
        return c0, None, None

    if c3 is not None:
        # Keep c3 alive only when free_c3_early is explicitly disabled (reference behavior).
        return c0, (c1, c3), c2  # type: ignore[return-value]
    return c0, c1, c2


def _uncompute_y0_horner(
    builder: km.CircuitBuilder,
    cfg: InvSqrtConfig,
    table: list[list[int]],
    x: km.array,
    selectors: km.array,
    scratch: km.array,
    c0: km.array,
    c1: km.array | None,
    c2: km.array | None,
) -> None:
    wc = cfg.coef_bits
    delta = _delta_terms(cfg, x, selectors)

    c3: km.array | None = None
    if cfg.pebble_horner:
        # Recompute c2 (r1) and c1 (r2) to invert c0 (y0).
        c3_tmp = builder.alloc_qubits(wc)
        c2 = builder.alloc_qubits(wc)
        _xor_coef(builder, table, 3, x, selectors, c3_tmp)
        _xor_coef(builder, table, 2, x, selectors, c2)
        _horner_step(builder, False, delta, c2, c3_tmp, scratch)
        _xor_coef(builder, table, 3, x, selectors, c3_tmp)
        builder.free(c3_tmp)

        c1 = builder.alloc_qubits(wc)
        _xor_coef(builder, table, 1, x, selectors, c1)
        _horner_step(builder, False, delta, c1, c2, scratch)
    elif isinstance(c1, tuple):
        c1, c3 = c1

    assert c1 is not None and c2 is not None
    _horner_step(builder, True, delta, c0, c1, scratch)
    _xor_coef(builder, table, 0, x, selectors, c0)
    builder.free(c0)

    _horner_step(builder, True, delta, c1, c2, scratch)
    _xor_coef(builder, table, 1, x, selectors, c1)
    builder.free(c1)

    if c3 is None:
        c3 = builder.alloc_qubits(wc)
        _xor_coef(builder, table, 3, x, selectors, c3)
    _horner_step(builder, True, delta, c2, c3, scratch)
    _xor_coef(builder, table, 2, x, selectors, c2)
    _xor_coef(builder, table, 3, x, selectors, c3)
    builder.free(c2)
    builder.free(c3)


def build_invsqrt_circuit(n_p: int, cfg: InvSqrtConfig) -> km.Circuit:
    """Build deterministic `invsqrt` circuit with memory-optimized register lifetime."""
    width = 2 * n_p + 2
    table = cfg.coefficient_table()
    builder = km.CircuitBuilder()

    x = builder.create_quantum_register(width, name="x")
    flags = builder.alloc_qubits(n_p)
    _normalize(builder, False, x, flags)

    selectors = builder.alloc_qubits(3)
    _select_interval(builder, False, x, selectors)

    # Scratch sized lazily per stage when lazy_alloc=True.
    max_scratch = max(cfg.coef_bits, cfg.square_bits, cfg.product_bits + 2, cfg.result_bits + 1)
    scratch = builder.alloc_qubits(cfg.coef_bits if cfg.lazy_alloc else max_scratch)

    y0, c1, c2 = _compute_y0_horner(builder, cfg, table, x, selectors, scratch)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.square_bits)
    square = builder.alloc_qubits(cfg.square_bits)
    if cfg.bias_sq:
        builder.gf2_iadd(cfg.bias_sq, target=square)
    _square(builder, False, y0, square, scratch)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.product_bits + 2)
    z = builder.alloc_qubits(cfg.product_bits + 2)
    _multiply_m(builder, False, x, square, z, scratch)

    if cfg.pebble_square:
        if cfg.lazy_alloc:
            builder.free(scratch)
            scratch = builder.alloc_qubits(cfg.square_bits)
        _square(builder, True, y0, square, scratch)
        if cfg.bias_sq:
            builder.gf2_iadd(cfg.bias_sq, target=square)
        builder.free(square)
        square = None  # type: ignore[assignment]

    _correct(builder, False, z, cfg.bias_z)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.result_bits + 1)
    p = builder.alloc_qubits(cfg.result_bits + 1)
    if cfg.bias_p:
        builder.gf2_iadd(cfg.bias_p, target=p)
    _multiply_y0(builder, False, y0, z, p, scratch)

    # Free `scratch` before allocating the top `n_p` qubits of `y1` (zero overlap!).
    if cfg.lazy_alloc:
        builder.free(scratch)
    y1_top = builder.alloc_qubits(n_p)
    y1 = km.array(list(p) + list(y1_top))
    _denormalize(builder, False, flags, y1)

    _phase_by_bits(builder, y1)

    # Reverse pipeline
    _denormalize(builder, True, flags, y1)
    builder.free(y1_top)
    if cfg.lazy_alloc:
        scratch = builder.alloc_qubits(cfg.result_bits + 1)

    _multiply_y0(builder, True, y0, z, p, scratch)
    if cfg.bias_p:
        builder.gf2_iadd(cfg.bias_p, target=p)
    builder.free(p)

    _correct(builder, True, z, cfg.bias_z)

    if cfg.pebble_square:
        if cfg.lazy_alloc:
            builder.free(scratch)
            scratch = builder.alloc_qubits(cfg.square_bits)
        square = builder.alloc_qubits(cfg.square_bits)
        if cfg.bias_sq:
            builder.gf2_iadd(cfg.bias_sq, target=square)
        _square(builder, False, y0, square, scratch)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.product_bits + 2)
    _multiply_m(builder, True, x, square, z, scratch)
    builder.free(z)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.square_bits)
    _square(builder, True, y0, square, scratch)
    if cfg.bias_sq:
        builder.gf2_iadd(cfg.bias_sq, target=square)
    builder.free(square)

    if cfg.lazy_alloc:
        builder.free(scratch)
        scratch = builder.alloc_qubits(cfg.coef_bits)
    _uncompute_y0_horner(builder, cfg, table, x, selectors, scratch, y0, c1, c2)

    builder.free(scratch)
    _select_interval(builder, True, x, selectors)
    builder.free(selectors)
    _normalize(builder, True, x, flags)
    builder.free(flags)

    return builder.finish_circuit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an invsqrt kickmix circuit from a JSON config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-p", type=int, default=10)
    parser.add_argument("--format", choices=("kmb", "kmx"), default="kmb")
    args = parser.parse_args()

    cfg = InvSqrtConfig.from_dict(json.loads(args.config.read_text()))
    circuit = build_invsqrt_circuit(args.n_p, cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    circuit.to_file(str(args.out), format=args.format)
    st = circuit.operation_statistics()
    print(
        f"Wrote {args.out}: Q={circuit.num_qubits}, T={st.num_toffoli_like:,}, "
        f"t_like={st.num_t_like}, z_pow>=4={st.num_z_pow(min_clifford_hierarchy_level=4)}"
    )


if __name__ == "__main__":
    main()
