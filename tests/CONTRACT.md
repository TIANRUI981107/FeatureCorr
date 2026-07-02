# `featurecorr` Public Test Contract

These tests are the executable public contract for the standalone experiment
package. They use only synthetic data created in pytest temporary directories
and must not read private research inputs under `data/`.

The focused package interfaces assumed by the tests are:

```python
featurecorr.config.validate_config(config) -> None

featurecorr.data.ash_to_class(value) -> int
featurecorr.data.parse_filename(path) -> metadata mapping
featurecorr.data.validate_feature_file_alignment(files_by_group) -> ordered filenames
featurecorr.data.validate_dataset(frame, config) -> None

featurecorr.splits.make_grouped_splits(frame, outer_splits, inner_splits)
    -> (outer_split_frame, inner_split_frame)

featurecorr.correlation.nmi_matrix(frame, max_bins=8) -> square DataFrame

featurecorr.decorrelation.decorrelate_frame(...)
    -> artifact mapping
featurecorr.decorrelation.decorrelate_condition(...)
    -> artifact mapping
featurecorr.decorrelation.select_random_same_size(pool, size, seed)
    -> artifact mapping

featurecorr.run.create_run(config, repo_root, data_dir, runs_dir, run_id=None)
    -> RunContext
featurecorr.run.resume_run(config, repo_root, data_dir, runs_dir, run_id)
    -> RunContext
```

The reproduction environment test asserts that `environment.yml` defines a
Conda environment named `featurecorr`, uses `conda-forge`, pins `python=3.11`,
includes `pip`, and installs the project with development extras via
`-e .[dev]`. Exact Python package pins remain in `pyproject.toml`.

`validate_config`, `validate_feature_file_alignment`, and `validate_dataset`
should raise `ValueError` subclasses with actionable messages. Immutable run
conflicts and resume provenance mismatches should raise `RunError`.

Synthetic integration tests cover both complete CLI execution and staged CLI
execution. Run and resume tests cover immutable run creation, expected run
layout, manifest writing, and rejection of provenance mismatches.

The synthetic fixture deliberately uses reduced counts for fast tests while
preserving the five feature groups, four cells per operating instance, aligned
filenames, grouped-validation structure, required velocity/stability feature
names, and finite aggregated sample vectors.
