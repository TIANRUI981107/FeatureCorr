from __future__ import annotations

import copy

import pytest

import featurecorr.run as run_module
from featurecorr.config import ExperimentConfig
from featurecorr.run import RUN_SUBDIRS, RunError, create_run, fingerprint_source, resume_run


def test_create_run_writes_manifest_and_expected_immutable_layout(
    run_setup: dict,
) -> None:
    context = create_run(**run_setup)

    assert context.root == run_setup["runs_dir"] / run_setup["run_id"]
    assert context.manifest_path == context.root / "run_manifest.json"
    assert set(RUN_SUBDIRS) <= {path.name for path in context.root.iterdir() if path.is_dir()}
    assert context.manifest["configuration"]["sha256"] == run_setup["config"].sha256
    assert context.manifest["input_fingerprint"]["status"] == "present"
    assert context.manifest["input_fingerprint"]["file_count"] == 1
    assert context.manifest_path.is_file()


def test_create_run_refuses_to_overwrite_existing_run(
    existing_run,
    run_setup: dict,
) -> None:
    before = existing_run.manifest_path.read_bytes()

    with pytest.raises(RunError, match="exists|immutable"):
        create_run(**run_setup)

    assert existing_run.manifest_path.read_bytes() == before


def test_resume_run_accepts_exact_provenance_match(
    existing_run,
    run_setup: dict,
) -> None:
    resumed = resume_run(**run_setup)

    assert resumed.root == existing_run.root
    assert resumed.manifest == existing_run.manifest


def test_resume_run_rejects_configuration_hash_mismatch_without_mutation(
    existing_run,
    run_setup: dict,
) -> None:
    changed = copy.copy(run_setup["config"])
    changed = ExperimentConfig(
        source=changed.source,
        values=changed.values,
        normalized_json=changed.normalized_json,
        sha256="changed-config-hash",
    )
    before = existing_run.manifest_path.read_bytes()

    with pytest.raises(RunError, match="configuration hash"):
        resume_run(**{**run_setup, "config": changed})

    assert existing_run.manifest_path.read_bytes() == before


def test_resume_run_rejects_input_fingerprint_mismatch_without_mutation(
    existing_run,
    run_setup: dict,
) -> None:
    before = existing_run.manifest_path.read_bytes()
    (run_setup["data_dir"] / "new-input.csv").write_text("a\n3\n", encoding="utf-8")

    with pytest.raises(RunError, match="input fingerprint"):
        resume_run(**run_setup)

    assert existing_run.manifest_path.read_bytes() == before


def test_resume_run_rejects_dependency_mismatch_without_mutation(
    existing_run,
    run_setup: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = existing_run.manifest_path.read_bytes()
    monkeypatch.setattr(run_module, "dependency_versions", lambda: {"changed": "1"})

    with pytest.raises(RunError, match="dependencies"):
        resume_run(**run_setup)

    assert existing_run.manifest_path.read_bytes() == before


def test_resume_run_rejects_source_fingerprint_mismatch_without_mutation(
    existing_run,
    run_setup: dict,
) -> None:
    before = existing_run.manifest_path.read_bytes()
    source = run_setup["repo_root"] / "src"
    source.mkdir()
    (source / "changed.py").write_text("changed = True\n", encoding="utf-8")

    with pytest.raises(RunError, match="source fingerprint"):
        resume_run(**run_setup)

    assert existing_run.manifest_path.read_bytes() == before


def test_source_fingerprint_ignores_generated_metadata_and_caches(tmp_path) -> None:
    repo = tmp_path / "repo"
    source = repo / "src" / "featurecorr"
    source.mkdir(parents=True)
    (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    before = fingerprint_source(repo)

    (source / "__pycache__").mkdir()
    (source / "__pycache__" / "module.pyc").write_bytes(b"generated")
    (repo / "src" / "featurecorr.egg-info").mkdir()
    (repo / "src" / "featurecorr.egg-info" / "PKG-INFO").write_text("generated\n", encoding="utf-8")
    (repo / "code").mkdir()
    (repo / "code" / ".matplotlib").mkdir()
    (repo / "code" / ".matplotlib" / "fontlist.json").write_text("generated\n", encoding="utf-8")
    (repo / "code" / ".DS_Store").write_bytes(b"generated")

    assert fingerprint_source(repo) == before


def test_resume_run_rejects_missing_or_invalid_manifest(
    run_setup: dict,
) -> None:
    missing_id = "missing-manifest"
    invalid_id = "invalid-manifest"
    invalid_dir = run_setup["runs_dir"] / invalid_id
    invalid_dir.mkdir(parents=True)
    (invalid_dir / "run_manifest.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(RunError, match="missing|run"):
        resume_run(**{**run_setup, "run_id": missing_id})
    with pytest.raises(RunError, match="manifest|JSON|invalid"):
        resume_run(**{**run_setup, "run_id": invalid_id})
