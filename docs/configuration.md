# Configuration

`configs/main_experiment.yaml` is the authoritative experiment definition. Every
run validates and normalizes the configuration, stores the normalized form, and
records its SHA-256 hash in `run_manifest.json`.

## Configuration Domains

The main configuration defines:

- Expected sample, operating-instance, image, and selected-feature counts.
- Private input-folder names and selected velocity and stability columns.
- Metadata fields, feature categories, properties, and descriptors.
- Output-ash parsing, valid ranges, and ash-class mapping.
- Grouped outer and inner cross-validation settings.
- Random seeds and random same-size subset repetitions.
- Pearson, Spearman, and NMI settings.
- Primary decorrelation thresholds and threshold-sensitivity grid.
- Classifier definitions, hyperparameter search spaces, selection metric, and
  reported metrics.

`classification.tuning_jobs` controls joblib hyperparameter-search parallelism;
`-1` uses all available CPUs. Random forest remains single-threaded within each
search task to avoid nested parallelism. This execution setting does not change
the model grid or selection protocol.

## Change Control

Treat any setting that can change samples, labels, splits, features, model
selection, predictions, or metrics as experiment-defining. Make such changes in a
new configuration and start a new run. Do not edit the normalized configuration
inside an existing run.

Resume is allowed only when the normalized configuration hash, input
fingerprint, code version, and dependency metadata match the manifest. This
prevents artifacts generated under incompatible conditions from being mixed.

## Review Checklist

Before starting a real-data run:

1. Confirm that the configured input folders and selected columns match the
   private-data export.
2. Confirm expected counts and output-ash class boundaries.
3. Review grouped outer and inner split counts.
4. Review decorrelation thresholds and verify that decorrelation is label-free.
5. Review model grids, selection metric, reported metrics, and random seeds.
6. Commit or record the intended code state.
7. Run configuration validation and the synthetic test suite.

The configuration hash identifies settings, not data or code. The complete run
identity also depends on the input fingerprint, code provenance, and dependency
metadata stored in the manifest.
