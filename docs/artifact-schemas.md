# Artifact Schemas

This document describes the stable meaning of important run artifacts. Exact
optional columns may evolve; `run_manifest.json`, the normalized configuration,
and the producing code remain authoritative for a specific run.

## Conventions

- `sample_id` identifies one ash-labeled froth sequence.
- `operating_instance` is the grouping unit used to prevent validation leakage.
- `outer_fold` and `inner_fold` are one-based fold identifiers unless a run
  explicitly records otherwise.
- `role` is `train`, `validation`, or `test` as appropriate.
- `feature` is the category-prefixed selected feature name.
- `condition` identifies the evaluated feature-set condition.
- `feature_set_type` distinguishes original, decorrelated, random same-size, PCA,
  and other configured inputs.
- Metric values are stored at full available precision; formatting belongs in
  downstream tables and figures.

## Manifest And Logs

### `run_manifest.json`

The provenance root. It records run ID, creation time, normalized configuration
and hash, input fingerprint, Git state, Python/platform/dependency metadata,
seeds, and stage records. Each stage record identifies status, times, declared
inputs and outputs, warnings, and failures.

### Verification report

The verification report records overall pass/fail status and individual checks
for required artifacts, schema consistency, grouping integrity, counts,
provenance, and cross-artifact traceability.

## Validated Data And Splits

### Sequence-level data matrix

One row per `sample_id`. Metadata columns include `sample_id`,
`operating_instance`, `cell`, `output_ash`, and `ash_class`, followed by the 156
category-prefixed feature columns.

### Selected feature manifest

| Column | Meaning |
| --- | --- |
| `feature` | Category-prefixed feature name |
| `feature_category` | Color, texture, morph, velocity, or stability |
| `feature_property` | Physical or algorithmic property |
| `statistical_descriptor` | Descriptor or count designation |
| `raw_feature` | Source column before category prefixing |

### Grouped split files

Outer splits contain `outer_fold`, `sample_id`, and `role`. Inner splits add
`inner_fold`. Each operating instance must occur in only one role within a fold.

## Raw Association And Decorrelation Artifacts

### Correlation matrices

Square, labeled matrices for Pearson, Spearman, and NMI. Rows and columns contain
the same ordered variables. The descriptive matrices include selected features
and continuous output ash.

### Decorrelation manifest

The manifest indexes every decorrelation artifact directory and records section,
condition, split kind, fold identifiers, Pearson/Spearman/NMI thresholds, NMI
percentile, and selected/removed feature counts.

Each indexed artifact directory contains:

| Artifact | Meaning |
| --- | --- |
| `selected_features.csv` | Retained deterministic representatives |
| `removed_features.csv` | Removed redundant features and their representatives |
| `components.csv` | Redundancy-graph component membership |
| `redundancy_edges.csv` | Triggering feature pairs and association values |
| `representative_scores.csv` | Scores and tie-break fields used for selection |
| `group_thresholds.csv` | Thresholds applied by feature category or scope |
| `retained_feature_counts.csv` | Retained counts by feature category |
| `thresholds.json` | Machine-readable threshold metadata |

## Raw Classification Artifacts

### Fold metrics

One record per section, condition, feature-set type, repetition, outer fold, and
model. Records include input/retained feature counts, preprocessing details,
selection source, seed, accuracy, macro precision, macro recall, macro-F1, and
adjacent-class accuracy.

### Predictions

One record per evaluated sample and model condition. It extends fold-metric
identity fields with `sample_id`, `true_class`, and `predicted_class`.

### Hyperparameters

One record per evaluated fold/model condition, including selected
hyperparameters and the inner grouped-validation macro-F1 used for selection.

### Random same-size selections

One record per selected feature, condition, outer fold, and repetition. It
records the matching condition, seed, retained feature count, and feature name.

### Confusion matrices

Long-form counts keyed by condition, repetition, outer fold, model, true class,
and predicted class.

## Processed Summaries, Tables, And Figures

Processed association tables summarize feature-, property-, category-, and
category-pair associations while preserving raw matrices separately. Processed
classification tables aggregate fold-level outputs and retain condition, model,
metric, feature-count, and uncertainty fields.

Final tables are derived from processed artifacts. Every quantitative figure has
a figure-specific source-data CSV and is exported in configured publication
formats, including an editable SVG. A processed summary or figure source file
must never replace its raw upstream evidence.
