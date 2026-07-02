from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_conda_environment_declares_reproducible_dev_install() -> None:
    environment = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))

    assert environment["name"] == "featurecorr"
    assert "conda-forge" in environment["channels"]

    dependencies = environment["dependencies"]
    assert "python=3.11" in dependencies
    assert "pip" in dependencies

    pip_sections = [item["pip"] for item in dependencies if isinstance(item, dict) and "pip" in item]
    assert pip_sections == [["-e .[dev]"]]
