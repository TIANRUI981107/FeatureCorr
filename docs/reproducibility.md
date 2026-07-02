# Reproduction Workflow

## Before Running

Start from Python 3.11 and a recorded Git state. Confirm that the private data
satisfy [the data contract](../data/README.md), and review
`configs/main_experiment.yaml` before launching any real-data run.

The recommended public reproduction workflow uses Conda for the environment
shell:

```bash
conda env create -f environment.yml
conda activate featurecorr
featurecorr --help
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

`environment.yml` defines the Conda shell and Python version. Exact runtime and
development Python package pins remain in `pyproject.toml`, installed through
pip in editable mode with the development extras.

If Conda is unavailable, use a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
featurecorr --help
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

For Conda environment maintenance:

```bash
conda env update -f environment.yml --prune
conda env remove -n featurecorr
```

Tests use synthetic data and must not read private research data. Passing tests
verify the public software boundary; real-data numerical reproduction still
requires authorized access to the matching private inputs.

## Complete Run

```bash
featurecorr run --config configs/main_experiment.yaml
```

This creates a new immutable run and executes the configured stages. Preserve the
printed run ID. Do not reuse a directory from an earlier run.

## Staged Run

The stable stage order is:

1. `build-data`: validate and aggregate private feature files.
2. `make-splits`: save grouped outer and inner assignments.
3. `correlate`: compute raw descriptive association matrices.
4. `process-correlation`: derive interpretable association summaries.
5. `decorrelate`: create training-fold-only label-free selections and audits.
6. `classify`: tune and evaluate configured models and controls.
7. `summarize`: derive processed classification summaries and tables.
8. `plot`: generate figures and figure source data.
9. `verify`: check completeness, schemas, grouping, and traceability.

Run or resume a stage with:

```bash
featurecorr stage <stage-name> --run-id <run-id>
```

Use `featurecorr --help`, `featurecorr run --help`, and
`featurecorr stage --help` to inspect current arguments.

## Verification

After a complete run:

```bash
featurecorr verify --run-id <run-id>
```

A run is not complete until verification passes. Review warnings and exclusions
even when the overall report passes.

## Provenance Review

Before interpreting or archiving a run, confirm that its manifest records:

- Normalized configuration and SHA-256 hash.
- Input fingerprint.
- Git commit and dirty status.
- Python, platform, and dependency versions.
- Random seeds and grouped split assignments.
- Per-stage inputs, outputs, status, timing, warnings, and failures.

See [Run Storage](../runs/README.md) for resume and archiving rules and
[Artifact Schemas](artifact-schemas.md) for output interpretation.

## CI Boundary

GitHub Actions uses Python 3.11 on Linux and has no access to research data. It
checks formatting, static lint rules, and the complete test suite, including the
synthetic-data integration workflow. Passing CI verifies the public software
boundary; it does not reproduce or validate private real-data numerical results.
