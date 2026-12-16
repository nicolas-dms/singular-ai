"""Rejoue le benchmark complet sur un petit corpus (≈ quelques secondes)."""

import json
import shutil

import yaml

from tests.conftest import ROOT


def test_run_produces_measurements_selection_and_report(tmp_path):
    for d in ("configs", "data/taxonomies"):
        shutil.copytree(ROOT / d, tmp_path / d)
    cfg = yaml.safe_load((tmp_path / "configs" / "itsm_pi5.yaml").read_text(encoding="utf-8"))
    cfg["training_seeds"] = [0]
    cfg["measurement"] = {"warmup_requests": 2, "timed_requests": 20}
    (tmp_path / "configs" / "itsm_pi5.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    from singularai.benchmarks.runner import run

    out = run(tmp_path / "configs" / "itsm_pi5.yaml", tmp_path / "runs", root=tmp_path)
    for name in cfg["candidates"]:
        m = json.loads((out / "measurements" / f"{name}.json").read_text(encoding="utf-8"))
        for key in ("macro_f1[fr]", "macro_f1[en]", "latency_p95_ms", "peak_process_memory_mb", "deployed_bytes"):
            assert m["metrics"][key] is not None
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    assert set(sel["verdicts"]) == set(cfg["candidates"])
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## 1." in report and "## 2." in report and "## 3." in report
    assert ("ne valident pas" in report) != sel["validates_contract"]
