"""Regressões de integridade para calibração e importação PCD."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from ot128.calibration import AngleCorrection
from ot128.io import load_pcd
from ot128.ptc_cli import save_verified_angle_correction


WS = Path(__file__).resolve().parents[1]


def _angle_body(
    newline: str = "\n", *, overrides: dict[tuple[int, str], str] | None = None
) -> str:
    overrides = overrides or {}
    rows = ["Channel,Elevation,Azimuth"]
    for channel in range(1, 129):
        elevation = overrides.get((channel, "elevation"), f"{channel / 10:.3f}")
        azimuth = overrides.get((channel, "azimuth"), f"{-channel / 100:.3f}")
        rows.append(f"{channel},{elevation},{azimuth}")
    return newline.join(rows) + newline


def _signed(body: str, digest: str | None = None) -> str:
    newline = "\r\n" if body.endswith("\r\n") else "\n"
    digest = digest or hashlib.sha256(body.encode("utf-8")).hexdigest()
    return body + digest + newline


def test_angle_correction_validates_exact_sha_with_crlf(tmp_path: Path):
    body = _angle_body("\r\n")
    text = _signed(body)
    path = tmp_path / "angles.csv"
    path.write_bytes(text.encode("utf-8"))

    correction = AngleCorrection.from_csv(path)

    assert correction.sha256 == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert np.isfinite(correction.elevation_deg).all()
    assert np.isfinite(correction.azimuth_deg).all()


def test_angle_correction_rejects_incorrect_sha():
    body = _angle_body()
    text = _signed(body, "0" * 64)

    with pytest.raises(ValueError, match="SHA-256.*não confere"):
        AngleCorrection.from_csv_text(text)


def test_angle_correction_remains_compatible_without_sha():
    body = _angle_body()

    assert AngleCorrection.from_csv_text(body).sha256 is None
    with pytest.raises(ValueError, match="SHA-256 ausente ou malformada"):
        AngleCorrection.from_csv_text(body, require_sha=True)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("elevation", "", "elevação"),
        ("azimuth", "", "azimute"),
        ("elevation", "nan", "elevação"),
        ("azimuth", "NaN", "azimute"),
        ("elevation", "inf", "elevação"),
        ("azimuth", "-inf", "azimute"),
    ],
)
def test_angle_correction_rejects_missing_and_nonfinite_values(
    field: str, value: str, message: str
):
    text = _angle_body(overrides={(17, field): value})

    with pytest.raises(ValueError, match=message):
        AngleCorrection.from_csv_text(text)


def test_real_downloaded_angle_correction_still_loads():
    paths = sorted((WS / "config/calibration").glob("OT128_*_angle_correction.csv"))
    assert paths, "arquivo real de calibração não encontrado"

    for path in paths:
        correction = AngleCorrection.from_csv(path)
        assert correction.sha256 is not None
        assert np.isfinite(correction.elevation_deg).all()
        assert np.isfinite(correction.azimuth_deg).all()


def test_ptc_save_does_not_touch_destination_when_sha_is_invalid(tmp_path: Path):
    body = _angle_body()
    invalid_responses = [
        body,
        body + "f" * 63 + "\n",
        _signed(body, "0" * 64),
    ]

    for index, text in enumerate(invalid_responses):
        destination = tmp_path / f"existing-{index}.csv"
        destination.write_bytes(b"keep-this-file")

        with pytest.raises(ValueError, match="SHA-256"):
            save_verified_angle_correction(text, destination)

        assert destination.read_bytes() == b"keep-this-file"


def test_ptc_save_writes_only_after_complete_validation(tmp_path: Path):
    body = _angle_body()
    text = _signed(body)
    destination = tmp_path / "new" / "angles.csv"

    correction = save_verified_angle_correction(text, destination)

    assert correction.sha256 == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert destination.read_bytes() == text.encode("utf-8")


@pytest.mark.parametrize(
    "contents",
    [
        b"",
        b"# only a comment\n",
        b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n",
    ],
)
def test_load_pcd_rejects_eof_before_data(tmp_path: Path, contents: bytes):
    path = tmp_path / "truncated.pcd"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match="fim do arquivo antes do cabeçalho DATA"):
        load_pcd(path)
