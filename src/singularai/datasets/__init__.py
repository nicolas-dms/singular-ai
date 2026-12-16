"""Jeux de données des trois benchmarks, au format commun (voir ``base``).

    from singularai.datasets import load
    train = load("speech_commands_kws12", "search_train")   # x, y, labels, meta

Chaque jeu est décrit par ``configs/datasets/<id>.yaml`` et préparé par
``singularai prepare-data <id>``.
"""

from __future__ import annotations

from pathlib import Path

from singularai.datasets.base import SPLITS, SUBSETS, Split, load_spec, read_split

DATASETS = {
    "itsm_v2": ("text", "singularai.datasets.text_itsm"),
    "speech_commands_kws12": ("audio", "singularai.datasets.audio_kws"),
    "docimg_v1": ("vision", "singularai.datasets.vision_docs"),
}


def _root(root: str | Path | None) -> Path:
    return Path(root) if root is not None else Path.cwd()


def prepared_dir(name: str, root: str | Path | None = None) -> Path:
    return _root(root) / "data" / "prepared" / name


def prepare(name: str, root: str | Path | None = None, write_manifest: bool = True) -> dict:
    """Prépare un jeu (téléchargement ou génération, partitions, entrées, manifeste)."""
    import importlib

    if name not in DATASETS:
        raise ValueError(f"Jeu inconnu « {name} » ; connus : {', '.join(DATASETS)}")
    root = _root(root)
    spec = load_spec(root / "configs" / "datasets" / f"{name}.yaml")
    spec["_abs"] = spec["_path"]
    spec["_path"] = f"configs/datasets/{name}.yaml"
    module = importlib.import_module(DATASETS[name][1])
    return module.prepare(spec, root, prepared_dir(name, root), root / "data" / "manifests" if write_manifest else None)


def load(name: str, split: str, root: str | Path | None = None, mmap: bool = True) -> Split:
    """Charge ``train``, ``validation``, ``test``, ``search_train`` ou ``search_validation``."""
    return read_split(prepared_dir(name, root), name, split, mmap=mmap)


__all__ = ["DATASETS", "SPLITS", "SUBSETS", "Split", "load", "prepare", "prepared_dir"]
