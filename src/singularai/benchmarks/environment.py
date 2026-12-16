"""Description de la machine et de l'environnement d'exécution."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ("singularai", "scikit-learn", "numpy", "scipy", "joblib", "pyyaml")


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(errors="ignore").strip("\x00\n ")
    except OSError:
        return None


def cpu_model() -> str | None:
    info = _read("/proc/cpuinfo")
    if info:
        for line in info.splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def device_model() -> str | None:
    return _read("/proc/device-tree/model")


def detect_target(profile: dict | None) -> bool:
    """Vrai seulement si la machine courante correspond au profil matériel cible."""
    if not profile:
        return False
    needle = (profile.get("detect") or {}).get("device_tree_model_contains")
    model = device_model()
    return bool(needle and model and needle in model)


def git_revision(cwd: str | Path = ".") -> dict:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def describe(target_profile: dict | None) -> dict:
    return {
        "hostname_sha256": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "cpu_count": os.cpu_count(),
        "device_model": device_model(),
        "is_target": detect_target(target_profile),
        "engine": "scikit-learn (CPython), float32 TF-IDF",
        "versions": versions(),
    }
