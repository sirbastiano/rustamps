<div align="center">
  <img src="docs/assets/rustamps-logo.png" alt="Rustamps radar and terrain logo" width="220" />

# Rustamps

  <p><strong>Standalone Rust implementation of StaMPS persistent-scatterer processing.</strong></p>
  <p>SNAP preparation · Stages 1–8 · MAT I/O · resumable processing · scientific verification</p>

  <p>
    <a href="https://github.com/sirbastiano/rustamps/actions/workflows/portable-rust.yml"><img src="https://github.com/sirbastiano/rustamps/actions/workflows/portable-rust.yml/badge.svg" alt="Portable Rust CI" /></a>
    <a href="https://github.com/sirbastiano/rustamps/actions/workflows/conda-package.yml"><img src="https://github.com/sirbastiano/rustamps/actions/workflows/conda-package.yml/badge.svg" alt="Conda package CI" /></a>
    <a href="https://anaconda.org/sirbastiano/rustamps"><img src="https://anaconda.org/sirbastiano/rustamps/badges/version.svg" alt="Anaconda version" /></a>
    <a href="https://anaconda.org/sirbastiano/rustamps"><img src="https://anaconda.org/sirbastiano/rustamps/badges/downloads.svg" alt="Anaconda downloads" /></a>
    <a href="https://anaconda.org/sirbastiano/rustamps"><img src="https://anaconda.org/sirbastiano/rustamps/badges/platforms.svg" alt="Supported Conda platforms" /></a>
    <img src="https://img.shields.io/badge/Rust-1.89%2B-f26b38?logo=rust&logoColor=white" alt="Rust 1.89 or newer" />
  </p>

  <p>
    <a href="https://sirbastiano.github.io/rustamps/"><strong>Documentation</strong></a>
    ·
    <a href="https://anaconda.org/sirbastiano/rustamps"><strong>Download</strong></a>
    ·
    <a href="https://github.com/sirbastiano/rustamps/issues"><strong>Issues</strong></a>
  </p>
</div>

Rustamps takes a single-master radar stack exported from SNAP, selects persistent
scatterers, and estimates their phase through StaMPS Stages 1–8. The installed
command reads and writes MATLAB files and runs the numerical stages in Rust.
Python is used for the optional notebooks and for comparison with the historical
implementation.

| Start here | Scientific workflow | Operations |
|---|---|---|
| [Installation and updates](https://sirbastiano.github.io/rustamps/installation.html) | [Stage map and phase wrapping](https://sirbastiano.github.io/rustamps/pipeline-science-guide.html) | [CLI flags and exit codes](https://sirbastiano.github.io/rustamps/function-reference.html) |
| [First run](https://sirbastiano.github.io/rustamps/quickstart.html) | [Verification and tolerances](https://sirbastiano.github.io/rustamps/verification.html) | [Troubleshooting](https://sirbastiano.github.io/rustamps/faq.html) |

```mermaid
flowchart LR
  A[SNAP export] --> B[Prepare candidates]
  B --> C[1–4 · Select PS per patch]
  C --> D[5 · Merge]
  D --> E[6 · Unwrap]
  E --> F[7 · Estimate SCLA]
  F --> G[8 · Estimate SCN]
  F -. Feedback on rerun .-> E
```

## Install

The Conda development channel provides `rustamps` 0.3.0 for x86_64 and ARM64 on
Linux, macOS, and Windows. Windows ARM64 is experimental. The Linux packages
target glibc 2.17 or newer. The macOS packages target macOS 11 or newer.

```bash
conda create -n rustamps -c sirbastiano/label/dev -c conda-forge rustamps=0.3.0
conda activate rustamps
rustamps --version
```

Without activation, check the installed version with
`conda run -n rustamps rustamps --version`.

For the current source, including the unreleased acquisition-date and resume
fixes, install from a checkout with Rust 1.89 or newer. Linux musl users can
also build from source.

```bash
git clone https://github.com/sirbastiano/rustamps.git
cd rustamps
cargo install --path . --locked
rustamps --help
```

Cargo installs the command in `$CARGO_HOME/bin`, usually `~/.cargo/bin` on
Unix or `%USERPROFILE%\.cargo\bin` on Windows. On Unix, add
`${CARGO_HOME:-$HOME/.cargo}/bin` to `PATH` if the shell cannot find the command.
No Python environment or system HDF5 library is required.
The native Stage 6 solver is self-contained and never executes SNAPHU. [Installation guide](docs/installation.html)

## Prepare and inspect a stack

Use a writable copy of the SNAP export for `/data/run`. Keep the reference
dataset in a separate directory. A single-master export contains the radar
images and parameter files in `rslc/`, the interferograms and matching
baselines in `diff0/`, and the longitude, latitude, and elevation rasters in
`geo/`. [SNAP export layout](docs/inputs.html)

```bash
rustamps prep snap --dataset /data/run
rustamps status --dataset /data/run
rustamps run --dataset /data/run --start-step 1 --end-step 8 --dry-run
```

Preparation reads the rasters and writes candidate files into patch directories.
Supply `--master-date YYYYMMDD` if the reference date is ambiguous. For a dataset
that already has prepared patches, start with `status`. The dry run lists planned
stages and their completion files.

## Change processing parameters

Processing parameters keep their StaMPS names in `parms.mat`. Edit them with
`rustamps params`, the equivalent of `getparm`/`setparm`:

```bash
rustamps params set --dataset /data/run scla_deramp y
rustamps params list --dataset /data/run
```

To edit them all in one file, write `params.ini` with
`rustamps params init --dataset /data/run` and change it. `rustamps run`
applies it to `parms.mat` before the first stage. Each entry lists its
default and the stages that read it.
[`configs/params.ini`](configs/params.ini) holds the defaults.

## Process and resume

```bash
rustamps run --dataset /data/run --start-step 1 --end-step 8
```

A positive start step recomputes the requested range and invalidates dependent
outputs. To continue an interrupted run, use the same dataset and configuration:

```bash
rustamps run --dataset /data/run --start-step 0 --end-step 8
```

Stages 1–5 process individual patches. Stage 5 also merges them into the dataset
root. Stage 6 writes unwrapped phase to `phuw2.mat` and reuses matching
per-interferogram checkpoints. Stage 7 writes the correction to `scla2.mat`
and exports its arrays to `scla2.npz`. Stage 8 writes the spatially correlated
noise estimate to `scn2.mat`.

In the current source, a pending marker records a stage that needs to run again.
Keep these hidden files when copying an interrupted run. After an explicit
Stage 6 rerun, resume refreshes the Stage 7 correction before Stage 8 uses it.
Newly prepared patches also record the acquisition order in
`pscands.1.acquisitions`. Keep this file with `pscands.1.ph`.
[Stage descriptions and processing limits](docs/pipeline_science_guide.md)

## Verify a result

```bash
rustamps verify --run /data/run --golden /data/golden
```

The verifier compares recognized MAT artifacts present in the reference tree.
A missing run artifact or a difference outside the configured limits fails the
command. The JSON report gives the comparison count and the failing artifacts.
To check a partial run, add `--through-stage N`. To exclude selected merged
intermediate files, add `--final-products-only`. The Stage 7 NPZ export is
outside the MAT comparison.

The default strict profile applies numerical tolerances to floating-point data
and requires exact agreement for designated keys. The scientific profile also
supports explicit per-key outlier limits. For an exploratory coarser-grid run,
compare its outputs with a default-grid run of the same stack. Use the same
profile file for the run and its comparison. [Verification guide](docs/verification.html)

```bash
rustamps --config configs/stage6-balanced.yaml run --dataset /data/coarse --start-step 6 --end-step 8
rustamps --config configs/stage6-balanced.yaml verify --run /data/coarse --golden /data/default-grid --final-products-only
```

## Reference and development

| Task | Reference |
|---|---|
| Look up CLI commands, arguments, or exit behavior | [Command reference](docs/function_reference.md) |
| Configure workers, solver settings, or tolerances | [Configuration](docs/configuration.html) |
| Check dataset-specific validation results and limits | [Scientific audit](docs/scientific_audit.md) |
| Find the implementation of a stage or file format | [Architecture](docs/architecture.md) |
| Run a notebook walkthrough | [Beginner notebook](notebooks/00_rustamps_beginner_walkthrough.ipynb) |
| Review changes in the source tree | [Changelog](docs/changelog.md) |

The Rust workspace uses `Cargo.lock`. The separate Python comparison environment
uses `oracle/uv.lock` and Python 3.12 or newer. The setting
`tool.uv.package = false` in `oracle/pyproject.toml` keeps that environment
separate from the installable CLI. From the repository root:

```bash
cargo fmt --all -- --check
cargo test --workspace --locked
uv lock --project oracle --check
```

See the [contribution guide](CONTRIBUTING.md) for the oracle tests and the
[documentation site](https://sirbastiano.github.io/rustamps/) for the full manual.

## Authors

- Roberto Del Prete
- José Manuel Delgado Blasco

## License

[Apache License 2.0](LICENSE).
