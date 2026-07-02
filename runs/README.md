# Immutable Experiment Runs

This directory stores new experiment executions. Run contents are ignored by Git;
only this documentation file belongs in the public repository.

## Run Identity

New runs use:

```text
runs/<timestamp>-<config-hash>/
```

The run ID combines a creation timestamp with the normalized configuration hash.
A run directory is immutable: a new execution must never overwrite an existing
run or silently reuse artifacts produced from different inputs, code,
configuration, or dependencies.

## Layout

```text
runs/<run-id>/
  run_manifest.json
  logs/
  data/
  splits/
  raw/
  processed/
  tables/
  figures/
```

- `run_manifest.json` is the provenance root for the run.
- `logs/` records stage status, warnings, failures, and verification reports.
- `data/` stores the validated sequence-level experiment matrix and data audits.
- `splits/` stores reusable grouped outer and inner assignments.
- `raw/` stores fold-level matrices, selections, predictions, metrics, and other
  traceable experimental records.
- `processed/` stores summaries derived from raw artifacts.
- `tables/` and `figures/` store final experiment-facing exports and figure
  source data.

## Manifest And Resume Rules

The manifest records at least the normalized configuration and hash, input
fingerprint, Git commit and dirty state, Python and platform details, dependency
versions, random seeds, and per-stage inputs, outputs, times, completion status,
warnings, and failures.

Starting an existing run without resume mode must fail. Resume must also fail if
any of the following differs from the manifest:

- Normalized configuration hash.
- Input-data fingerprint.
- Code version or Git state required by the implementation.
- Recorded dependency metadata.

Stages consume only declared artifacts from the same run. Do not copy a partial
artifact from one run into another to bypass a failed resume check.

## Running And Verifying

Create a new complete run:

```bash
featurecorr run --config configs/main_experiment.yaml
```

Resume or execute a stage using the run ID:

```bash
featurecorr stage classify --run-id <run-id>
featurecorr verify --run-id <run-id>
```

Verification is required before treating a run as complete.

## Archiving And Sharing

Run directories may be large and may contain private sample identifiers, derived
research data, predictions, and results. Keep them outside Git. Archive complete
runs in approved external storage using a method that preserves paths,
timestamps, and checksums. Retain the manifest and verification report with every
archive, and verify the archive after transfer.

Before sharing a run, confirm that the recipient is authorized to access all
contained data and that the run does not expose private source filenames or
restricted derived values.
