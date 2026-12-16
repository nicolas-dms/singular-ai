"""Orchestration du premier benchmark : données, entraînement, mesures, sélection, rapport."""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from singularai.benchmarks import environment
from singularai.benchmarks.quality import quality_report
from singularai.contract import load_contract
from singularai.data import synthetic
from singularai.models import baselines
from singularai.reporting import write_report
from singularai.search.pareto import pareto_front
from singularai.search.selection import select

PARETO_SENSES = {
    "macro_f1_min_language": "max",
    "deployed_bytes": "min",
    "latency_p95_ms": "min",
    "peak_process_memory_mb": "min",
}


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _probe(model_path: Path, inputs: Path, warmup: int, timed: int) -> dict:
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "1")
    proc = subprocess.run(
        [sys.executable, "-m", "singularai.benchmarks.probe", str(model_path), str(inputs), str(warmup), str(timed)],
        capture_output=True, text=True, env=env, check=True,
    )
    return json.loads(proc.stdout)


def run(config_path: str | Path, runs_dir: str | Path = "runs", root: str | Path = ".") -> Path:
    root = Path(root)
    config_path = Path(config_path)
    contract = load_contract(config_path)
    cfg = contract.raw
    ds_cfg = cfg.get("dataset", {})
    meas_cfg = cfg.get("measurement", {})
    seeds = list(cfg.get("training_seeds", [0, 1, 2]))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{contract.task}"
    out = Path(runs_dir) / run_id
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(config_path, out / "config.yaml")

    # 1. Données
    taxonomy_path = root / ds_cfg["taxonomy"]
    taxonomy = synthetic.load_taxonomy(taxonomy_path)
    params = {
        "incidents_per_family": ds_cfg.get("incidents_per_family", 6),
        "variants_per_language": ds_cfg.get("variants_per_language", 2),
        "ratios": ds_cfg.get("split", {"train": 0.6, "validation": 0.2, "test": 0.2}),
    }
    seed = int(ds_cfg.get("seed", 0))
    tickets = synthetic.generate(taxonomy, seed, **params)
    data_dir = root / "data" / "generated" / f"{taxonomy['version']}_seed{seed}"
    hashes = synthetic.write_dataset(tickets, data_dir)
    manifest = synthetic.manifest(tickets, ds_cfg["taxonomy"], seed, params, hashes)
    _dump(manifest, root / "data" / "manifests" / f"{taxonomy['version']}_seed{seed}.json")
    _dump(manifest, out / "data_manifest.json")

    split = {s: [t for t in tickets if t.split == s] for s in synthetic.SPLITS}
    labels = sorted(taxonomy["groups"])
    probe_inputs = out / "probe_inputs.jsonl"
    with open(probe_inputs, "w", encoding="utf-8") as fh:
        for t in split["test"]:
            fh.write(json.dumps({"text": t.text}, ensure_ascii=False) + "\n")

    # Profil matériel de la cible
    hw_path = root / "configs" / "hardware" / f"{contract.target}.yaml"
    hw = yaml.safe_load(hw_path.read_text(encoding="utf-8")) if hw_path.exists() else None
    env_info = environment.describe(hw)

    # 2. Candidats
    measurements: dict[str, dict] = {}
    for name in cfg.get("candidates", list(baselines.CANDIDATES)):
        per_seed = []
        deployed = None
        for i, s in enumerate(seeds):
            model = baselines.build(name, s)
            t0 = time.perf_counter()
            model.fit([t.text for t in split["train"]], [t.label for t in split["train"]])
            train_s = time.perf_counter() - t0
            q = {}
            for part in ("validation", "test"):
                rows = split[part]
                pred = list(model.predict([t.text for t in rows]))
                q[part] = quality_report([t.label for t in rows], pred, [t.language for t in rows], labels)
                if i == 0 and part == "test":
                    (out / "predictions").mkdir(exist_ok=True)
                    with open(out / "predictions" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                        for t, p in zip(rows, pred):
                            fh.write(json.dumps({"id": t.id, "language": t.language, "label": t.label, "prediction": p}, ensure_ascii=False) + "\n")
            per_seed.append({"seed": s, "train_seconds": train_s, "quality": q})
            if i == 0:
                deployed = model  # l'artefact déployé et mesuré est celui de la première graine

        export_dir = out / "models" / name
        model_path = baselines.export(deployed, export_dir)
        probe = _probe(model_path, probe_inputs, int(meas_cfg.get("warmup_requests", 20)), int(meas_cfg.get("timed_requests", 300)))

        deployed_q = per_seed[0]["quality"]["test"]
        metrics = {f"macro_f1[{lang}]": deployed_q["per_language"][lang]["macro_f1"] for lang in contract.languages if lang in deployed_q["per_language"]}
        metrics.update({
            "macro_f1_min_language": min(metrics.values()) if metrics else None,
            "deployed_bytes": baselines.deployed_bytes(export_dir),
            "latency_p95_ms": probe["latency_ms"]["p95"],
            "peak_process_memory_mb": probe["memory_mb"]["peak_rss"],
            "energy_j_per_decision": None,  # pas d'instrument de mesure configuré
        })
        dispersion = {}
        for lang in contract.languages:
            vals = [r["quality"]["test"]["per_language"].get(lang, {}).get("macro_f1") for r in per_seed]
            vals = [v for v in vals if v is not None]
            if vals:
                dispersion[f"macro_f1[{lang}]"] = {
                    "mean": statistics.fmean(vals),
                    "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    "min": min(vals), "max": max(vals), "n_seeds": len(vals),
                }
        measurements[name] = {
            "candidate": name,
            "metrics": metrics,
            "seed_dispersion_test": dispersion,
            "per_seed": per_seed,
            "probe": probe,
            "artifact": {"path": str(model_path.relative_to(out)), "sha256": synthetic._sha256(model_path)},
            "environment": env_info,
            "evaluated_on": "test (aucun réglage n'a été fait sur ces données)",
        }
        _dump(measurements[name], out / "measurements" / f"{name}.json")

    # 3. Sélection et frontière de Pareto
    flat = {n: m["metrics"] for n, m in measurements.items()}
    selection = select(flat, contract)
    front = pareto_front(flat, PARETO_SENSES)
    meta = {
        "run_id": run_id,
        "config": str(config_path),
        "git": environment.git_revision(root),
        "environment": env_info,
        "training_seeds": seeds,
    }
    _dump(meta, out / "run.json")
    _dump({
        "selected": selection.selected,
        "verdicts": {
            v.name: {
                "status": v.status.value,
                "objective_value": v.objective_value,
                "checks": [
                    {"constraint": c.constraint.describe(), "value": c.value, "status": c.status.value, "margin": c.margin}
                    for c in v.checks
                ],
            }
            for v in selection.verdicts
        },
        "pareto_front": front,
        "validates_contract": env_info["is_target"],
    }, out / "selection.json")
    write_report(out / "report.md", contract, selection, measurements, front, PARETO_SENSES, manifest, meta)
    return out
