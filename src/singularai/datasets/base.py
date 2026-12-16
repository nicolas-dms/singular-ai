"""Format commun des jeux de données préparés, pour les trois modalités.

Un jeu préparé vit dans ``data/prepared/<id>/`` (non versionné, reproductible) :

- ``<partition>.x.npy`` et ``<partition>.y.npy`` pour les entrées numériques (audio, image),
  ou ``<partition>.jsonl`` pour le texte, plus ``<partition>.meta.jsonl`` (identifiant de
  l'exemple, groupe de partition : locuteur, famille de mise en page...) ;
- ``subsets.json`` : indices des sous-ensembles de recherche, tirés des partitions ;
- ``manifest.json`` : source, licence, paramètres, effectifs et empreintes.

Le manifeste est aussi copié dans ``data/manifests/<id>.json``, lui versionné : il suffit à
vérifier qu'une préparation refaite ailleurs a produit les mêmes partitions.

Partitions : ``train``, ``validation`` et ``test``. Le test est réservé à l'évaluation finale.
Sous-ensembles : ``search_train`` (tiré de ``train``) et ``search_validation`` (tiré de
``validation``), petits et équilibrés, pour évaluer vite beaucoup d'architectures candidates.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

SPLITS = ("train", "validation", "test")
SUBSETS = {"search_train": "train", "search_validation": "validation"}


def stable_rank(key: str, seed: int) -> str:
    """Clé de tri pseudo-aléatoire, stable d'une plateforme et d'une version à l'autre."""
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_lines(lines: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def load_spec(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    spec["_path"] = str(path)
    return spec


def balanced_subset(ids: Sequence[str], y: np.ndarray, per_class: int | None, seed: int) -> list[int]:
    """Indices d'un sous-ensemble équilibré : les ``per_class`` premiers de chaque classe
    selon un ordre pseudo-aléatoire stable. ``None`` garde tout."""
    if per_class is None:
        return list(range(len(ids)))
    chosen: list[int] = []
    for c in np.unique(y):
        idx = [i for i in range(len(ids)) if y[i] == c]
        idx.sort(key=lambda i: stable_rank(ids[i], seed))
        chosen.extend(idx[:per_class])
    return sorted(chosen)


@dataclass
class Split:
    """Une partition ou un sous-ensemble chargé en mémoire (ou en ``mmap`` pour les tableaux)."""

    dataset: str
    name: str
    x: np.ndarray | list[str]
    y: np.ndarray
    labels: list[str]
    meta: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.y)


class Writer:
    """Écrit les partitions d'un jeu au format commun et construit son manifeste."""

    def __init__(self, out_dir: Path, dataset_id: str, labels: list[str]):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.id = dataset_id
        self.labels = labels
        self.files: dict[str, str] = {}
        self.counts: dict[str, dict] = {}
        self.ids: dict[str, list[str]] = {}
        self.y: dict[str, np.ndarray] = {}

    def _count(self, split: str, y: np.ndarray, meta: list[dict]) -> None:
        by_label = {self.labels[c]: int((y == c).sum()) for c in range(len(self.labels))}
        groups = {m.get("group") for m in meta if m.get("group") is not None}
        self.counts[split] = {"total": int(len(y)), "by_label": by_label, "groups": len(groups)}
        self.ids[split] = [m["id"] for m in meta]
        self.y[split] = y

    def _write_meta(self, split: str, meta: list[dict]) -> None:
        path = self.out / f"{split}.meta.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for m in meta:
                fh.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")
        self.files[path.name] = sha256_file(path)

    def write_arrays(self, split: str, x: np.ndarray, y: np.ndarray, meta: list[dict]) -> None:
        assert len(x) == len(y) == len(meta), split
        for suffix, arr in (("x", x), ("y", y)):
            path = self.out / f"{split}.{suffix}.npy"
            np.save(path, np.ascontiguousarray(arr))
            self.files[path.name] = sha256_file(path)
        self._write_meta(split, meta)
        self._count(split, y, meta)

    def write_text(self, split: str, texts: list[str], y: np.ndarray, meta: list[dict]) -> None:
        assert len(texts) == len(y) == len(meta), split
        path = self.out / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for t, c in zip(texts, y):
                fh.write(json.dumps({"text": t, "label": self.labels[int(c)]}, ensure_ascii=False, sort_keys=True) + "\n")
        self.files[path.name] = sha256_file(path)
        np.save(self.out / f"{split}.y.npy", y)
        self.files[f"{split}.y.npy"] = sha256_file(self.out / f"{split}.y.npy")
        self._write_meta(split, meta)
        self._count(split, y, meta)

    def finish(self, spec: dict, extra: dict, manifests_dir: Path | None) -> dict:
        subsets_cfg = spec.get("search_subsets", {})
        seed = int(spec.get("seed", 0))
        subsets = {}
        for name, parent in SUBSETS.items():
            per_class = subsets_cfg.get(name, {}).get("per_class")
            subsets[name] = {"from": parent, "per_class": per_class,
                             "indices": balanced_subset(self.ids[parent], self.y[parent], per_class, seed)}
        path = self.out / "subsets.json"
        path.write_text(json.dumps(subsets, sort_keys=True) + "\n", encoding="utf-8")
        self.files[path.name] = sha256_file(path)

        overlap = {
            f"{a}/{b}": len(set(self.ids[a]) & set(self.ids[b]))
            for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]
        }
        manifest = {
            "id": self.id,
            "modality": spec["modality"],
            "task": spec.get("task"),
            "spec": spec["_path"].replace("\\", "/"),
            "spec_sha256": sha256_file(spec.get("_abs", spec["_path"])),
            "seed": seed,
            "labels": self.labels,
            "source": spec.get("source", {}),
            "partition": spec.get("partition", {}),
            "splits": self.counts,
            "subsets": {k: {"from": v["from"], "per_class": v["per_class"], "total": len(v["indices"])} for k, v in subsets.items()},
            "split_ids_sha256": {s: sha256_lines(self.ids[s]) for s in SPLITS},
            "id_overlap_between_splits": overlap,
            "files_sha256": dict(sorted(self.files.items())),
            **extra,
        }
        text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        (self.out / "manifest.json").write_text(text, encoding="utf-8")
        if manifests_dir is not None:
            manifests_dir.mkdir(parents=True, exist_ok=True)
            (manifests_dir / f"{self.id}.json").write_text(text, encoding="utf-8")
        return manifest


def read_split(prepared_dir: Path, dataset_id: str, name: str, mmap: bool = True) -> Split:
    """Charge une partition (``train``, ``validation``, ``test``) ou un sous-ensemble de recherche."""
    prepared_dir = Path(prepared_dir)
    manifest_path = prepared_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Jeu « {dataset_id} » non préparé dans {prepared_dir}. Lancer : singularai prepare-data {dataset_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = manifest["labels"]
    if name in SUBSETS:
        subsets = json.loads((prepared_dir / "subsets.json").read_text(encoding="utf-8"))
        parent = read_split(prepared_dir, dataset_id, SUBSETS[name], mmap=mmap)
        idx = np.asarray(subsets[name]["indices"], dtype=np.int64)
        x = [parent.x[i] for i in idx] if isinstance(parent.x, list) else np.asarray(parent.x[idx])
        return Split(dataset_id, name, x, parent.y[idx], labels, [parent.meta[i] for i in idx])
    if name not in SPLITS:
        raise ValueError(f"Partition inconnue « {name} » ; connues : {', '.join(SPLITS + tuple(SUBSETS))}")
    with open(prepared_dir / f"{name}.meta.jsonl", encoding="utf-8") as fh:
        meta = [json.loads(line) for line in fh if line.strip()]
    y = np.load(prepared_dir / f"{name}.y.npy")
    if (prepared_dir / f"{name}.x.npy").exists():
        x: Any = np.load(prepared_dir / f"{name}.x.npy", mmap_mode="r" if mmap else None)
    else:
        with open(prepared_dir / f"{name}.jsonl", encoding="utf-8") as fh:
            x = [json.loads(line)["text"] for line in fh if line.strip()]
    return Split(dataset_id, name, x, y, labels, meta)
