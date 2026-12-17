# Showcase: everything a Freva tool can do

A [Freva](https://github.com/freva-org/freva-nextgen) tool from
[freva-forge](https://github.com/freva-forge) to **learn from** and to
**test with**. 🔨

- 🧑‍🎓 **Learning:** read the files below in order. Every one is commented
  to explain what it's for and why it looks the way it does.
- 🤖 **Testing:** set `mode` and a Freva server has to deal with a tool that
  fails, runs long, runs out of memory or prints a lot. Admins use it to
  check a new installation, freva-nextgen's CI to test every way a run can
  end.

## What it does

With `mode = ok` (the default) it:

1. prints its configuration and where it runs (host, CPUs, Slurm job) to
   **stdout**, and a warning or two to **stderr**;
2. reads the files of a databrowser search, or makes up a temperature
   field when there was no search;
3. writes three results, listed in `freva-results.json`:
   - `tas.png`: a map (or a histogram for grids that aren't lon/lat);
   - `tas.nc`: the data, added to the databrowser as the user's own
     (`project = user-showcase`);
   - `configuration.json`: what the run was given.

| `mode` | What happens | The run ends as |
|---|---|---|
| `ok` | the work above | completed |
| `fail` | prints an error, exits with 3 | failed |
| `sleep` | waits `seconds`, printing every second, then works | completed, or cancelled / timeout if you stop it |
| `memory` | allocates `megabytes` (default 4096; the job has 1G) | out of memory |
| `flood` | prints `lines` lines, then works | completed (and shows how the log copes) |

## Reading it, in order

| File | What you learn |
|---|---|
| [`freva-tool.toml`](freva-tool.toml) | the manifest: one parameter of every type, resources, how it runs |
| [`src/showcase.py`](src/showcase.py) | the contract with Freva (JSON in, output, results, exit code), in six short sections |
| [`pixi.toml`](pixi.toml) | the environment the tool runs in, and the one its tests run in |
| [`tests/test_showcase.py`](tests/test_showcase.py) | testing the pure parts, then the whole tool as a server runs it |
| [`.freva-forge.toml`](.freva-forge.toml) | maintainers, licence, and what freva-forge's bot may do by itself |

## Running it

On a Freva server that has it installed:

```console
freva-client tool show showcase
freva-client tool run showcase --follow                          # made-up data
freva-client tool run showcase variable=tas project=cmip6 --follow
freva-client tool run showcase mode=memory --follow              # watch it run out of memory
```

## Developing it

You need [pixi](https://pixi.sh):

```console
pixi run -e test check        # is the manifest valid?
pixi run -e test test         # the tests, on freva-forge's sample data
pixi run -e test freva-tool try levels=250:310:5        # run it here, like a server would
pixi run -e test freva-tool try variable=tas \
    --files input_files=sample-data/lonlat/tas_mon_2000.nc
```

Your own tool starts from freva-forge's
[template](https://github.com/freva-forge/tool-template), through a pull
request to [staged-tools](https://github.com/freva-forge/staged-tools).

## Releasing

Bump `version` in `freva-tool.toml`, then tag it:
`git tag v1.0.1 && git push --tags`. Freva servers install a release with
`freva-client tool install freva-forge/showcase@v1.0.1 --into ...`.

Maintainers: @antarcticrainforest
