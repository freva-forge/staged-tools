"""showcase's tests: the pure parts on their own, then the tool as a Freva
server would run it, on freva-forge's sample data.

`pixi run -e test test` fetches the sample data and runs these.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import xarray as xr
from freva_tool.local import check, try_tool

# The workspace pixi runs in, else this tool's directory.
TOOL = Path(os.environ.get("PIXI_PROJECT_ROOT") or Path(__file__).resolve().parents[1])
SAMPLES = TOOL / "sample-data"
sys.path.insert(0, str(TOOL / "src"))

import showcase  # noqa: E402

# ─── the pure parts ──────────────────────────────────────────────────────


def test_settings_take_lists_and_gaps() -> None:
    s = showcase.settings(
        {
            "output_dir": "/out",
            "parameters": {"variable": ["tas"], "levels": [0, 10, 2]},
        }
    )
    assert s.variable == "tas" and s.files == () and s.levels == (0, 10, 2)
    assert s.mode == "ok" and s.plot is True and s.time is None


def test_made_up_data() -> None:
    data = showcase.made_up()
    assert data.dims == ("time", "lat", "lon") and data.sizes["time"] == 12
    stats = showcase.summary(data)
    assert 240 < stats["min"] < stats["mean"] < stats["max"] < 300


def test_one_step() -> None:
    data = showcase.made_up()
    assert "time" not in showcase.one_step(data, None).dims
    june = showcase.one_step(data, "2000-06-10T00:00:00")
    assert str(june["time"].values)[:7] == "2000-06"


# ─── the tool, run as a server would ─────────────────────────────────────


def run(tmp: Path, files: Any = (), **values: Any) -> Any:
    """Like a server: the files of the search only when there was one."""
    found = {"input_files": [str(SAMPLES / f) for f in files]} if files else {}
    return try_tool(TOOL, values, found, tmp)


def listed(outcome: Any) -> Dict[str, Dict[str, Any]]:
    return {Path(r["path"]).name: r for r in outcome.results}


def test_manifest() -> None:
    report = check(TOOL)
    assert report.ok, report.problems


def test_made_up(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    outcome = run(tmp_path, levels="250:310:5", tags=["ci", "demo"])
    assert outcome.exit_code == 0 and outcome.problem is None
    out, err = capfd.readouterr()
    assert '"cpus"' in out and "made-up data" in err
    results = listed(outcome)
    assert set(results) == {"tas.png", "tas.nc", "configuration.json"}
    assert results["tas.png"]["type"] == "image"
    assert results["tas.nc"]["facets"] == {
        "project": "user-showcase",
        "variable": "tas",
    }
    with xr.open_dataset(results["tas.nc"]["path"]) as ds:
        assert ds["tas"].attrs["tags"] == "ci, demo"


@pytest.mark.parametrize(
    "sample", ["lonlat/tas_mon_2000.nc", "healpix/tas_mon_2000_nside8.nc"]
)
def test_sample_data(sample: str, tmp_path: Path) -> None:
    outcome = run(tmp_path, [sample], variable="tas", scale=2.0, time="2000-07-01")
    assert outcome.exit_code == 0, outcome
    with xr.open_dataset(listed(outcome)["tas.nc"]["path"]) as ds:
        assert ds["tas"].attrs["scale"] == 2.0
        assert np.nanmin(ds["tas"]) > 400  # twice Kelvin


def test_notes(tmp_path: Path) -> None:
    notes = tmp_path / "mine.txt"
    notes.write_text("hello")
    outcome = run(tmp_path / "out", plot=False, notes=str(notes))
    assert set(listed(outcome)) == {"tas.nc", "configuration.json", "notes.txt"}


def test_fail(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    outcome = run(tmp_path, mode="fail")
    assert outcome.exit_code == showcase.FAILED
    assert "failing, as asked" in capfd.readouterr().err


def test_sleep(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    assert run(tmp_path, mode="sleep", seconds=2).exit_code == 0
    assert "slept 2 of 2 s" in capfd.readouterr().out


def test_memory_within_limits(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert run(tmp_path, mode="memory", megabytes=128).exit_code == 0
    assert "holding 128 MiB" in capfd.readouterr().out


def test_flood(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    assert run(tmp_path, mode="flood", lines=5000).exit_code == 0
    assert capfd.readouterr().out.count("the lazy dog") == 5000


def test_configuration_is_kept(tmp_path: Path) -> None:
    outcome = run(tmp_path, mode="ok", seconds=7)
    config = json.loads(Path(listed(outcome)["configuration.json"]["path"]).read_text())
    assert config["settings"]["seconds"] == "7"
