from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smallblind.cli import main


def _run_cli(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    """Run the CLI with the given argv, returning the exit code."""
    monkeypatch.setattr(sys, "argv", ["smallblind", *argv])
    try:
        main()
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception:  # noqa: BLE001
        return 1
    return 0


def _make_png(path: Path) -> None:
    img = Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8))
    img.save(path)


def test_cli_missing_input_exits_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    code = _run_cli([], monkeypatch)
    assert code == 1


def test_cli_nonexistent_input_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = _run_cli(["-i", str(tmp_path / "nope.png")], monkeypatch)
    assert code == 1


def test_cli_runs_and_writes_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "input.png"
    _make_png(input_path)

    code = _run_cli(["-i", str(input_path)], monkeypatch)
    assert code == 0

    expected = tmp_path / "input_deuteranopia.png"
    assert expected.exists()
    with Image.open(expected) as img:
        assert img.mode in ("RGB", "RGBA")


def test_cli_custom_output_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "input.png"
    _make_png(input_path)
    output_path = tmp_path / "custom_out.png"

    code = _run_cli(["-i", str(input_path), "-o", str(output_path)], monkeypatch)
    assert code == 0
    assert output_path.exists()


def test_cli_different_cvd_types(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "input.png"
    _make_png(input_path)

    for cvd in ("protanopia", "deuteranopia", "tritanopia"):
        code = _run_cli(["-i", str(input_path), "-t", cvd], monkeypatch)
        assert code == 0
        assert (tmp_path / f"input_{cvd}.png").exists()


def test_cli_verbose_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)

    input_path = tmp_path / "input.png"
    _make_png(input_path)

    code = _run_cli(["-i", str(input_path), "-v"], monkeypatch)
    assert code == 0

    captured = capsys.readouterr()
    assert "Saved simulated image to:" in captured.out


def test_cli_severity_option(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "input.png"
    _make_png(input_path)

    code = _run_cli(
        ["-i", str(input_path), "-t", "deuteranomaly", "-s", "0.3"], monkeypatch
    )
    assert code == 0
    assert (tmp_path / "input_deuteranomaly.png").exists()


def test_cli_help_flag_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    code = _run_cli(["--help"], monkeypatch)
    assert code == 0


def test_cli_version_flag_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    code = _run_cli(["--version"], monkeypatch)
    assert code == 0


def test_cli_invalid_cvd_type_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    input_path = tmp_path / "input.png"
    _make_png(input_path)

    code = _run_cli(["-i", str(input_path), "-t", "invalid_type"], monkeypatch)
    assert code != 0
