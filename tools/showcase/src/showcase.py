"""showcase: everything a Freva tool can do, in one small script.

Read it top to bottom; it's meant as a tutorial.

How a Freva server runs a tool
==============================

1. A user fills in the tool's form (or runs ``freva-client tool run``).
2. The server checks the values against ``freva-tool.toml``, runs the
   databrowser searches, and writes everything into one JSON file::

       {"tool": {"name": "showcase", "version": "1.0.0"},
        "run": "<run id>",
        "output_dir": "/work/.../<run id>",
        "parameters": {"variable": ["tas"], "mode": "ok", "seconds": 30,
                       "input_files": ["/work/.../tas_....nc"], ...}}

3. It starts the job: ``python src/showcase.py /path/to/that.json``, in the
   tool's pixi environment, on the HPC system.
4. While the job runs, users see what it prints, stdout and stderr, live.
5. When it ends, the exit code says whether it worked (0) or not, and
   ``freva-results.json`` in the output directory lists what it made.

That's the whole contract: a JSON file in, printing while you work, files
and a list of them out, an exit code. Any language can do it; this is
Python with numpy, xarray and matplotlib.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

RESULTS_FILE = "freva-results.json"
"""The list of results; Freva reads it after the job ends."""

FAILED = 3
"""The exit code of mode = fail. Anything but 0 means "it didn't work"."""
BAD_INPUT = 2
"""The exit code for input this tool can't work with."""


# ─── 1. Reading the job ────────────────────────────────────────────────────
# Everything the tool gets is in the JSON file. Turn it into one typed
# object first, so the rest of the code never digs through dictionaries.


@dataclass(frozen=True)
class Settings:
    """What the user asked for, as the manifest's parameters."""

    output_dir: Path
    variable: Optional[str]
    files: Tuple[str, ...]
    mode: str
    seconds: int
    megabytes: int
    lines: int
    scale: float
    levels: Optional[Tuple[float, float, float]]
    time: Optional[str]
    plot: bool
    tags: Tuple[str, ...]
    notes: Optional[str]


def first(value: Any) -> Optional[str]:
    """A databrowser parameter's value: the server may send a list."""
    if isinstance(value, list):
        return str(value[0]) if value else None
    return None if value in (None, "") else str(value)


def settings(job: Dict[str, Any]) -> Settings:
    """The job's input as :class:`Settings`. Parameters the user left empty
    and that have no default are missing (or None): handle both."""
    p = job["parameters"]
    levels = p.get("levels")
    return Settings(
        output_dir=Path(job["output_dir"]),
        variable=first(p.get("variable")),
        files=tuple(p.get("input_files") or ()),
        mode=p.get("mode", "ok"),
        seconds=int(p.get("seconds", 30)),
        megabytes=int(p.get("megabytes", 4096)),
        lines=int(p.get("lines", 100000)),
        scale=float(p.get("scale", 1.0)),
        levels=tuple(levels) if levels else None,
        time=p.get("time") or None,
        plot=bool(p.get("plot", True)),
        tags=tuple(p.get("tags") or ()),
        notes=p.get("notes") or None,
    )


# ─── 2. Talking to the user ────────────────────────────────────────────────
# stdout is the log users read; stderr is for warnings and errors (Freva
# shows both, live). flush=True makes lines appear while the job runs, not
# when Python's buffer happens to be full.


def say(*text: object) -> None:
    print(*text, flush=True)


def warn(text: str) -> None:
    print(f"warning: {text}", file=sys.stderr, flush=True)


def where_am_i() -> Dict[str, Any]:
    """What the job got: useful when something behaves differently on the
    HPC system than on your laptop."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        cpus = os.cpu_count() or 1
    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "cpus": cpus,
        # Set by Freva for every run:
        "run": os.environ.get("FREVA_RUN_ID"),
        "output_dir": os.environ.get("FREVA_OUTPUT_DIR"),
        # Set by the workload manager, if it's Slurm:
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_memory_mb": os.environ.get("SLURM_MEM_PER_NODE"),
    }


# ─── 3. The data ───────────────────────────────────────────────────────────
# Pure functions: data in, data out, no files or printing. These are the
# parts worth unit tests.


def made_up(steps: int = 12) -> xr.DataArray:
    """A near-surface-temperature-like field: warm tropics, a seasonal cycle."""
    lat = np.arange(-88.75, 90, 2.5)
    lon = np.arange(1.25, 360, 2.5)
    month = np.arange(steps)[:, None, None]
    lat3 = lat[None, :, None]
    lon3 = lon[None, None, :]
    field = (
        288
        - 30 * np.sin(np.deg2rad(lat3)) ** 2
        - 8 * np.sin(np.deg2rad(lat3)) * np.cos(2 * np.pi * month / 12)
        + 2 * np.sin(np.deg2rad(3 * lon3))
    )
    return xr.DataArray(
        field,
        dims=("time", "lat", "lon"),
        coords={
            "time": np.arange("2000-01", "2001-01", dtype="datetime64[M]")[:steps],
            "lat": (
                "lat",
                lat,
                {"units": "degrees_north", "standard_name": "latitude"},
            ),
            "lon": (
                "lon",
                lon,
                {"units": "degrees_east", "standard_name": "longitude"},
            ),
        },
        name="tas",
        attrs={"units": "K", "long_name": "made-up near-surface air temperature"},
    )


def one_step(data: xr.DataArray, when: Optional[str]) -> xr.DataArray:
    """The time step nearest ``when``, or the first."""
    if "time" not in data.dims:
        return data
    if when is None:
        return data.isel(time=0)
    return data.sel(time=np.datetime64(when[:19]), method="nearest")


def summary(data: xr.DataArray) -> Dict[str, float]:
    values = data.values[np.isfinite(data.values)]
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "max": float(values.max()),
    }


# ─── 4. Results ────────────────────────────────────────────────────────────
# Files in the output directory, listed in freva-results.json with a
# caption each. A result with "databrowser" facets is added to the
# databrowser as the user's own data, so they can find it again.


def draw(
    data: xr.DataArray, target: Path, levels: Optional[Tuple[float, float, float]]
) -> None:
    """A map for lat/lon data, a histogram for anything else."""
    import matplotlib

    matplotlib.use("Agg")  # no screen on an HPC node
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(8, 4.5), dpi=100)
    label = f"{data.attrs.get('long_name', data.name)} [{data.attrs.get('units', '?')}]"
    if set(data.dims) == {"lat", "lon"}:
        bounds = None
        if levels:
            start, end, step = levels
            bounds = np.arange(start, end + step / 2, step)
        mesh = ax.pcolormesh(
            data["lon"],
            data["lat"],
            data.transpose("lat", "lon"),
            cmap="RdYlBu_r",
            shading="auto",
            norm=matplotlib.colors.BoundaryNorm(bounds, 256)
            if bounds is not None
            else None,
        )
        figure.colorbar(mesh, ax=ax, label=label)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
    else:
        ax.hist(data.values.ravel(), bins=40, color="#4477aa")
        ax.set_xlabel(label)
        ax.set_ylabel("cells")
    ax.set_title(str(data.attrs.get("long_name", data.name)))
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def write_results(output_dir: Path, results: Sequence[Dict[str, Any]]) -> None:
    """``freva-results.json``: paths relative to the output directory."""
    (output_dir / RESULTS_FILE).write_text(json.dumps(list(results), indent=2) + "\n")


# ─── 5. Misbehaving on purpose ─────────────────────────────────────────────
# For CI and for admins: each mode makes the run end in another state, so
# the whole chain (server, job gateway, workload manager) can be tested.


def sleep(seconds: int) -> None:
    """Long runs: try cancelling it, or a time limit shorter than this."""
    for second in range(1, seconds + 1):
        time.sleep(1)
        say(f"slept {second} of {seconds} s")


def use_memory(megabytes: int) -> None:
    """More memory than the job has: the workload manager kills it, and
    Freva should report "out of memory"."""
    held: List[np.ndarray] = []
    for step in range(1, megabytes // 64 + 1):
        held.append(np.ones(64 * 2**20 // 8))  # 64 MiB, written so it's real
        say(f"holding {64 * step} MiB")
    say(f"still alive with {megabytes} MiB: the job's limit is higher than that")


def flood(lines: int) -> None:
    """Lots of output: does the log stream, and does the server cut it off?"""
    for line in range(1, lines + 1):
        print(f"line {line} of {lines}: the quick brown fox jumps over the lazy dog")
    sys.stdout.flush()


# ─── 6. Putting it together ────────────────────────────────────────────────


def run(s: Settings) -> int:
    """Do what was asked; the exit code."""
    say(f"showcase, mode = {s.mode}")
    say("where I run:", json.dumps(where_am_i(), indent=2))

    if s.mode == "fail":
        print("error: failing, as asked (mode = fail)", file=sys.stderr, flush=True)
        return FAILED
    if s.mode == "sleep":
        sleep(s.seconds)
    elif s.mode == "memory":
        use_memory(s.megabytes)
    elif s.mode == "flood":
        flood(s.lines)

    # The real work: some data, a picture, a data file.
    if s.files:
        if s.variable is None:
            print("error: input files but no variable", file=sys.stderr, flush=True)
            return BAD_INPUT
        say(f"reading {s.variable} from {len(s.files)} file(s)")
        datasets = [xr.open_dataset(path) for path in sorted(s.files)]
        if any(s.variable not in ds for ds in datasets):
            print(f"error: no {s.variable} in the files", file=sys.stderr, flush=True)
            return BAD_INPUT
        series = xr.concat([ds[s.variable] for ds in datasets], dim="time")
        data = one_step(series, s.time).load()
        for ds in datasets:
            ds.close()
    else:
        warn("no input files (no search given): using made-up data")
        data = one_step(made_up(), s.time)
    data = (data * s.scale).assign_attrs(data.attrs)
    if s.scale != 1.0:
        data.attrs["scale"] = s.scale
    stats = summary(data)
    say(f"{data.name}: " + ", ".join(f"{k} {v:.4g}" for k, v in stats.items()))

    results: List[Dict[str, Any]] = []
    stem = str(data.name or "data")

    if s.plot:
        draw(data, s.output_dir / f"{stem}.png", s.levels)
        results.append({"path": f"{stem}.png", "caption": f"{stem}, one time step"})

    data.attrs["tags"] = ", ".join(s.tags)
    data.to_dataset().to_netcdf(s.output_dir / f"{stem}.nc")
    results.append(
        {
            "path": f"{stem}.nc",
            "caption": f"{stem}, one time step, as netCDF",
            "databrowser": {"project": "user-showcase", "variable": stem},
        }
    )

    configuration = {
        "settings": {k: str(v) for k, v in vars(s).items()},
        "summary": stats,
    }
    (s.output_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2)
    )
    results.append({"path": "configuration.json", "caption": "What this run was given"})

    if s.notes:
        notes = Path(s.notes)
        if notes.is_file():
            shutil.copy(notes, s.output_dir / "notes.txt")
            results.append({"path": "notes.txt", "caption": "Your notes"})
        else:
            warn(f"notes: no such file {notes}")

    write_results(s.output_dir, results)
    say(f"done: {len(results)} result(s) in {s.output_dir}")
    return 0


def main(argv: Sequence[str]) -> int:
    job = json.loads(Path(argv[-1]).read_text())
    return run(settings(job))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
