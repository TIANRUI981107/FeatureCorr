"""Immutable run-directory and provenance management."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ExperimentConfig

RUN_SUBDIRS = ("logs", "data", "splits", "raw", "processed", "tables", "figures")
PROVENANCE_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "PyYAML",
)


class RunError(RuntimeError):
    """Raised when immutable-run safeguards fail."""


@dataclass(frozen=True)
class RunContext:
    """Paths and metadata for one immutable experiment run."""

    root: Path
    manifest_path: Path
    manifest: dict[str, Any]

    def path(self, name: str) -> Path:
        if name not in RUN_SUBDIRS:
            raise RunError(f"unknown run directory {name!r}")
        return self.root / name


def _git_value(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in PROVENANCE_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def fingerprint_inputs(data_dir: Path) -> dict[str, Any]:
    """Fingerprint private inputs without exposing sample filenames."""

    if not data_dir.exists():
        return {"status": "missing", "file_count": 0, "total_bytes": 0, "sha256": None}
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    ignored_names = {".DS_Store"}
    ignored_suffixes = {".pyc", ".pyo"}
    for path in sorted(
        item
        for item in data_dir.rglob("*")
        if item.is_file() and item.name not in ignored_names and item.suffix not in ignored_suffixes
    ):
        relative = path.relative_to(data_dir).as_posix()
        stat = path.stat()
        file_count += 1
        total_bytes += stat.st_size
        digest.update(relative.encode())
        digest.update(str(stat.st_size).encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return {"status": "present", "file_count": file_count, "total_bytes": total_bytes, "sha256": digest.hexdigest()}


def fingerprint_source(repo_root: Path) -> dict[str, Any]:
    """Fingerprint public experiment sources so dirty-worktree resumes remain safe."""

    digest = hashlib.sha256()
    file_count = 0
    ignored_dirs = {"__pycache__", ".matplotlib", ".pytest_cache", ".ruff_cache", "featurecorr.egg-info"}
    ignored_suffixes = {".pyc", ".pyo"}
    ignored_names = {".DS_Store"}
    roots = [
        repo_root / "src",
        repo_root / "code",
        repo_root / "configs",
        repo_root / "tests",
        repo_root / "pyproject.toml",
    ]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.exists():
            files.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and not ignored_dirs.intersection(path.parts)
                and path.suffix not in ignored_suffixes
                and path.name not in ignored_names
            )
    for path in sorted(files):
        relative = path.relative_to(repo_root).as_posix()
        digest.update(relative.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        file_count += 1
    return {"file_count": file_count, "sha256": digest.hexdigest()}


def _manifest_payload(config: ExperimentConfig, repo_root: Path, data_dir: Path) -> dict[str, Any]:
    commit = _git_value(repo_root, "rev-parse", "HEAD")
    dirty = bool(_git_value(repo_root, "status", "--porcelain"))
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "created",
        "configuration": {
            "source": str(config.source),
            "sha256": config.sha256,
            "values": config.values,
        },
        "input_fingerprint": fingerprint_inputs(data_dir),
        "code": {
            "git_commit": commit,
            "git_dirty": dirty,
            "source_fingerprint": fingerprint_source(repo_root),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": dependency_versions(),
        },
        "stages": {},
    }


def write_manifest(context: RunContext) -> None:
    context.manifest_path.write_text(json.dumps(context.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_run(
    config: ExperimentConfig,
    repo_root: Path,
    data_dir: Path,
    runs_dir: Path,
    run_id: str | None = None,
) -> RunContext:
    """Create a new immutable run directory."""

    if run_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}-{config.sha256[:12]}"
    root = runs_dir / run_id
    if root.exists():
        raise RunError(f"run already exists and is immutable: {root}")
    root.mkdir(parents=True)
    for name in RUN_SUBDIRS:
        (root / name).mkdir()
    manifest = _manifest_payload(config, repo_root, data_dir)
    context = RunContext(root=root, manifest_path=root / "run_manifest.json", manifest=manifest)
    write_manifest(context)
    return context


def resume_run(config: ExperimentConfig, repo_root: Path, data_dir: Path, runs_dir: Path, run_id: str) -> RunContext:
    """Resume a run only when all provenance-defining values match."""

    root = runs_dir / run_id
    manifest_path = root / "run_manifest.json"
    if not manifest_path.exists():
        raise RunError(f"cannot resume missing run: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RunError(f"invalid run manifest JSON: {manifest_path}") from exc
    current = _manifest_payload(config, repo_root, data_dir)
    checks = {
        "configuration hash": (manifest["configuration"]["sha256"], current["configuration"]["sha256"]),
        "input fingerprint": (manifest["input_fingerprint"], current["input_fingerprint"]),
        "Git commit": (manifest["code"]["git_commit"], current["code"]["git_commit"]),
        "Git dirty status": (manifest["code"]["git_dirty"], current["code"]["git_dirty"]),
        "source fingerprint": (manifest["code"].get("source_fingerprint"), current["code"]["source_fingerprint"]),
        "dependencies": (manifest["environment"]["dependencies"], current["environment"]["dependencies"]),
    }
    mismatches = [label for label, (expected, observed) in checks.items() if expected != observed]
    if mismatches:
        raise RunError(f"cannot resume run because provenance changed: {', '.join(mismatches)}")
    return RunContext(root=root, manifest_path=manifest_path, manifest=manifest)


def record_stage(context: RunContext, stage: str, status: str, **details: Any) -> None:
    """Record stage status and details in the run manifest."""

    context.manifest["stages"][stage] = {
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    write_manifest(context)
