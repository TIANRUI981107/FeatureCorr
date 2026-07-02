# FeatureCorr

FeatureCorr is the standalone experiment implementation for studying correlation,
redundancy, complementarity, and label-free decorrelation among interpretable
froth-image features used for coal-flotation output-ash determination.

The repository contains experiment code, configuration, tests, and documentation.
It intentionally excludes the private research data, real-data outputs, and
manuscript files.

## Experiment Scope

The configured study expects:

- 96 ash-labeled froth sequences from 24 operating instances and four flotation
  cells per instance.
- 120 non-overlapping froth images aggregated into each sequence-level sample.
- 156 interpretable features: 50 color, 60 texture, 35 morphological, 5 velocity,
  and 6 stability features.
- Output ash parsed from each source filename and converted to ash-interval
  classes.
- Grouped outer and inner validation, with all four cells from an operating
  instance kept in the same partition.
- Training-fold-only preprocessing, label-free decorrelation, feature selection,
  model selection, and hyperparameter tuning.

See [Experiment Design](docs/experiment-design.md) for the full protocol and
[Data Contract](data/README.md) for the required private-data layout.

## Installation

Python 3.11 on Linux is the primary supported environment. macOS is also
supported. The recommended public reproduction workflow uses Conda for the
environment shell and `pyproject.toml` for exact Python package pins.

```bash
conda env create -f environment.yml
conda activate featurecorr
featurecorr --help
```

If Conda is unavailable, use a Python 3.11 virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
featurecorr --help
```

Verify the public software boundary with:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Prepare Private Data

Place the five aligned feature folders under `data/` as described in
[data/README.md](data/README.md). Do not commit the feature CSVs or the generated
`data/data.csv`.

The build stage validates filename alignment, labels, sample counts, feature
counts, operating-instance grouping, duplicate identifiers, and finite numeric
values before modeling.

## Run The Experiment

Run the complete configured workflow:

```bash
featurecorr run --config configs/main_experiment.yaml
```

The command creates a new immutable directory under `runs/`. Record the run ID
printed by the command. To execute or resume individual stages:

```bash
featurecorr init --config configs/main_experiment.yaml --run-id <run-id>
featurecorr stage build-data --run-id <run-id>
featurecorr stage make-splits --run-id <run-id>
featurecorr stage correlate --run-id <run-id>
featurecorr stage process-correlation --run-id <run-id>
featurecorr stage decorrelate --run-id <run-id>
featurecorr stage classify --run-id <run-id>
featurecorr stage summarize --run-id <run-id>
featurecorr stage plot --run-id <run-id>
featurecorr verify --run-id <run-id>
```

Use `featurecorr --help` or `featurecorr <command> --help` for current
arguments.

Read [Reproduction](docs/reproducibility.md) before a real-data run and
[Run Storage](runs/README.md) before resuming, archiving, or sharing outputs.

## Configuration

`configs/main_experiment.yaml` is the authoritative experiment definition. It
records expected data dimensions, selected features, ash classes, grouped
validation, random seeds, association methods, decorrelation thresholds, models,
search spaces, and reported metrics.

Each run stores a normalized configuration and its SHA-256 hash. Resume is
rejected when the configuration, input fingerprint, code version, or dependency
metadata differs from the run manifest. See
[Configuration](docs/configuration.md).

## Outputs And Verification

Each run has the following high-level layout:

```text
runs/<timestamp>-<config-hash>/
  run_manifest.json
  logs/
  data/
  splits/
  raw/
  processed/
  tables/
  figures/
```

Raw fold-level artifacts remain separate from processed summaries. Important
schemas are documented in [Artifact Schemas](docs/artifact-schemas.md).

Verify a completed run with:

```bash
featurecorr verify --run-id <run-id>
```

## Development

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The test suite uses synthetic data and must not require access to the private
research data.

## Limitations

This repository does not distribute the research data or completed real-data
results, so reproducing reported numerical outcomes requires authorized access to
the matching private inputs. The experiment design supports conclusions about
the available 24 operating instances; it does not by itself establish
generalization to other plants, ores, cameras, or operating regimes. Cell
identity is treated as a sampling identifier, not as a primary experimental
factor.

## Citation And License

Citation metadata are provided in [CITATION.cff](CITATION.cff). This software is
released under the [MIT License](LICENSE).
