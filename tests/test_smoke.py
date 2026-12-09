"""Smoke tests: the package imports and config loads. Expanded per milestone."""

from pathlib import Path

import yaml


def test_package_imports():
    import drift_monitor

    assert drift_monitor.__version__


def test_default_config_loads():
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    assert cfg["data"]["dataset"] == "pneumoniamnist"
    assert cfg["stream"]["drift_start_day"] == 20
    assert len(cfg["experiment"]["seeds"]) == 20
