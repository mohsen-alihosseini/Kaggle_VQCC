from pathlib import Path
import math
import zipfile

import pytest

from src.scoring import (
    dfthcsos_cost,
    dfthcsos_lambda_eff,
    dqi_cost,
    dqi_repetition_factor,
    invsqrt_cost,
    overall_score,
)
from src.pack_submission import pack_submission, validate_build_dir


def test_invsqrt_cost():
    assert math.isclose(invsqrt_cost(100, 1000, 400), 110_000.0)


def test_dqi_cost_zero_error():
    assert math.isclose(dqi_repetition_factor(0.0), 1.0)
    assert math.isclose(dqi_cost(10, 50, 0.0), 5_000.0)


def test_dqi_cost_invalid_eps():
    with pytest.raises(ValueError):
        dqi_repetition_factor(0.0625)


def test_dfthcsos_cost():
    lam_eff = dfthcsos_lambda_eff(e_gap=2.0, lam=5.0)
    assert math.isclose(lam_eff, 4.0)
    assert math.isclose(dfthcsos_cost(10, 20, lam_eff), 800.0)


def test_overall_score_geom_mean():
    assert math.isclose(overall_score((50.0, 25.0, 100.0), (100.0, 100.0, 100.0)), 2.0)


def test_pack_submission_valid(tmp_path: Path):
    build = tmp_path / "build"
    (build / "dfthcsos").mkdir(parents=True)
    (build / "invsqrt.kmb").write_bytes(b"inv")
    (build / "dqi.kmx").write_bytes(b"dqi")
    (build / "dfthcsos" / "submission.npz").write_bytes(b"npz")
    (build / "dfthcsos" / "angle_k_0.kmb").write_bytes(b"a0")
    (build / "dfthcsos" / "angle_k_1.kmx").write_bytes(b"a1")

    out = pack_submission(build, tmp_path / "sub.zip")
    with zipfile.ZipFile(out) as zf:
        assert sorted(zf.namelist()) == [
            "dfthcsos/angle_k_0.kmb",
            "dfthcsos/angle_k_1.kmx",
            "dfthcsos/submission.npz",
            "dqi.kmx",
            "invsqrt.kmb",
        ]


def test_pack_submission_rejects_gap(tmp_path: Path):
    build = tmp_path / "build"
    (build / "dfthcsos").mkdir(parents=True)
    (build / "invsqrt.kmb").write_bytes(b"inv")
    (build / "dqi.kmb").write_bytes(b"dqi")
    (build / "dfthcsos" / "submission.npz").write_bytes(b"npz")
    (build / "dfthcsos" / "angle_k_0.kmb").write_bytes(b"a0")
    (build / "dfthcsos" / "angle_k_2.kmb").write_bytes(b"a2")

    with pytest.raises(ValueError, match="contiguous"):
        validate_build_dir(build)
