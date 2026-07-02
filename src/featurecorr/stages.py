"""Run-scoped adapters for the validated scientific experiment stages."""

from __future__ import annotations

import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from shutil import rmtree
from typing import Callable

from .config import ExperimentConfig
from .run import RunContext, record_stage

STAGE_FUNCTIONS = {
    "build-data": "build_data",
    "make-splits": "make_splits",
    "correlate": "compute_correlation_matrices",
    "process-correlation": "process_correlation_results",
    "decorrelate": "run_decorrelation",
    "classify": "run_classification",
    "summarize": "process_classification_results",
    "plot": "make_figures",
}

FULL_RUN_STAGES = (
    "build-data",
    "make-splits",
    "correlate",
    "process-correlation",
    "decorrelate",
    "classify",
    "summarize",
    "plot",
)

STAGE_DEPENDENCIES = {
    "build-data": (),
    "make-splits": ("build-data",),
    "correlate": ("build-data",),
    "process-correlation": ("correlate",),
    "decorrelate": ("make-splits",),
    "classify": ("decorrelate",),
    "summarize": ("classify",),
    "plot": ("process-correlation", "summarize"),
}

STAGE_OUTPUT_DIRS = {
    "build-data": ("data", "raw/data"),
    "make-splits": ("splits",),
    "correlate": ("raw/correlation_matrices", "supplemental"),
    "process-correlation": ("processed/correlation",),
    "decorrelate": ("raw/decorrelation",),
    "classify": ("raw/classification",),
    "summarize": ("processed/classification", "tables"),
    "plot": ("figures",),
}


def _run_files(context: RunContext) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(context.root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in context.root.rglob("*")
        if path.is_file() and path != context.manifest_path
    }


def _reset_incomplete_stage(context: RunContext, stage: str) -> None:
    previous = context.manifest.get("stages", {}).get(stage, {}).get("status")
    if previous not in {"failed", "running"}:
        return
    for relative in STAGE_OUTPUT_DIRS[stage]:
        path = context.root / relative
        if path.exists():
            rmtree(path)
        path.mkdir(parents=True)


def load_pipeline(repo_root: Path, context: RunContext, config: ExperimentConfig):
    """Load the scientific implementation and route its artifacts into the run."""

    from . import pipeline

    data_dir = repo_root / config.values["data"]["directory"]
    pipeline.configure_run(data_dir, context.root, config.values)
    return pipeline


def run_stage(repo_root: Path, context: RunContext, config: ExperimentConfig, stage: str) -> None:
    """Execute one stage with logging and manifest status."""

    if stage not in STAGE_FUNCTIONS:
        raise ValueError(f"unknown experiment stage: {stage}")
    if context.manifest.get("stages", {}).get(stage, {}).get("status") == "complete":
        raise ValueError(f"completed stage is immutable and cannot be rerun: {stage}")
    incomplete_dependencies = [
        dependency
        for dependency in STAGE_DEPENDENCIES[stage]
        if context.manifest.get("stages", {}).get(dependency, {}).get("status") != "complete"
    ]
    if incomplete_dependencies:
        raise ValueError(f"stage {stage} requires completed stages: {', '.join(incomplete_dependencies)}")
    _reset_incomplete_stage(context, stage)
    implementation = load_pipeline(repo_root, context, config)
    function: Callable[[], None] = getattr(implementation, STAGE_FUNCTIONS[stage])
    log_path = context.path("logs") / f"{stage}.log"
    warning_path = context.path("logs") / f"{stage}_warnings.log"
    started_at = datetime.now(timezone.utc).isoformat()
    before = _run_files(context)
    record_stage(
        context,
        stage,
        "running",
        started_at=started_at,
        declared_inputs=list(STAGE_DEPENDENCIES[stage]),
    )
    try:
        with log_path.open("a", encoding="utf-8") as log, warning_path.open("a", encoding="utf-8") as warning_log:
            with redirect_stdout(log), redirect_stderr(log), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                function()
            for item in caught:
                warning_log.write(warnings.formatwarning(item.message, item.category, item.filename, item.lineno))
    except BaseException as exc:
        record_stage(context, stage, "failed", started_at=started_at, error=f"{type(exc).__name__}: {exc}")
        raise
    after = _run_files(context)
    outputs = sorted(path for path, signature in after.items() if before.get(path) != signature)
    warning_count = 0
    if warning_path.exists():
        warning_count = sum(1 for line in warning_path.read_text(encoding="utf-8").splitlines() if line.strip())
    record_stage(
        context,
        stage,
        "complete",
        started_at=started_at,
        declared_inputs=list(STAGE_DEPENDENCIES[stage]),
        outputs=outputs,
        warning_log=str(warning_path.relative_to(context.root)),
        warning_line_count=warning_count,
    )
