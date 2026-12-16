"""Génération d'un corpus synthétique bilingue de tickets ITSM.

Un *incident* est une famille de scénarios instanciée avec des valeurs d'emplacements
(site, application...). Ses traductions et paraphrases forment un groupe indivisible :
la partition se fait au niveau de l'incident, stratifiée par groupe de support, pour
qu'aucune variante d'un même incident n'apparaisse dans deux partitions.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

SPLITS = ("train", "validation", "test")
_SLOT = re.compile(r"\{(\w+)\}")

CONTEXT = {
    "fr": ["", " Depuis ce matin.", " Plusieurs collègues sont concernés.", " Déjà redémarré, sans effet.", " Ça arrive depuis hier."],
    "en": ["", " Since this morning.", " Several colleagues are affected.", " Already restarted, no change.", " It has been happening since yesterday."],
}


@dataclass(frozen=True)
class Ticket:
    id: str
    incident_id: str
    family_id: str
    language: str
    title: str
    description: str
    label: str
    split: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.description}"


def load_taxonomy(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _fill(template: str, slots: dict, lang: str, binding: dict[str, int]) -> str:
    return _SLOT.sub(lambda m: slots[m.group(1)][lang][binding[m.group(1)]], template)


def _split_incidents(ids: list[str], ratios: dict[str, float], rng: random.Random) -> dict[str, str]:
    """Répartit une liste d'incidents d'un même groupe ; au moins un par partition si possible."""
    ids = ids[:]
    rng.shuffle(ids)
    n = len(ids)
    n_val = max(1, round(n * ratios["validation"])) if n >= 3 else 0
    n_test = max(1, round(n * ratios["test"])) if n >= 3 else 0
    assignment = {}
    for i, inc in enumerate(ids):
        if i < n_test:
            assignment[inc] = "test"
        elif i < n_test + n_val:
            assignment[inc] = "validation"
        else:
            assignment[inc] = "train"
    return assignment


def generate(
    taxonomy: dict[str, Any],
    seed: int,
    incidents_per_family: int = 6,
    variants_per_language: int = 2,
    ratios: dict[str, float] | None = None,
) -> list[Ticket]:
    ratios = ratios or {"train": 0.6, "validation": 0.2, "test": 0.2}
    rng = random.Random(seed)
    slots = taxonomy.get("slots", {})
    noise = taxonomy.get("noise", {})
    tickets: list[Ticket] = []
    for group, spec in taxonomy["groups"].items():
        incidents: dict[str, list[dict]] = {}
        for f_idx, family in enumerate(spec["families"]):
            family_id = f"{group}/{f_idx}"
            languages = [k for k in family if k in ("fr", "en")]
            used = sorted({s for lang in languages for t in family[lang] for s in _SLOT.findall(t)})
            for k in range(incidents_per_family):
                incident_id = f"{family_id}/{k}"
                binding = {s: rng.randrange(len(slots[s][languages[0]])) for s in used}
                rows = []
                for lang in languages:
                    templates = family[lang]
                    for v in range(variants_per_language):
                        title = _fill(rng.choice(templates), slots, lang, binding)
                        body = _fill(rng.choice(templates), slots, lang, binding)
                        nz = noise.get(lang, {"prefix": [""], "suffix": [""]})
                        description = (
                            rng.choice(nz["prefix"]) + body + rng.choice(CONTEXT[lang]) + rng.choice(nz["suffix"])
                        ).strip()
                        rows.append(dict(family_id=family_id, language=lang, title=title, description=description, v=v))
                incidents[incident_id] = rows
        assignment = _split_incidents(sorted(incidents), ratios, rng)
        for incident_id, rows in incidents.items():
            for r in rows:
                tickets.append(
                    Ticket(
                        id=f"{incident_id}/{r['language']}/{r['v']}",
                        incident_id=incident_id,
                        family_id=r["family_id"],
                        language=r["language"],
                        title=r["title"],
                        description=r["description"],
                        label=group,
                        split=assignment[incident_id],
                    )
                )
    return sorted(tickets, key=lambda t: t.id)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(tickets: list[Ticket], out_dir: str | Path) -> dict[str, str]:
    """Écrit un fichier JSONL par partition et renvoie leurs empreintes SHA-256."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split in SPLITS:
        path = out / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for t in tickets:
                if t.split == split:
                    fh.write(json.dumps(asdict(t), ensure_ascii=False, sort_keys=True) + "\n")
        hashes[split] = _sha256(path)
    return hashes


def read_split(path: str | Path) -> list[Ticket]:
    with open(path, encoding="utf-8") as fh:
        return [Ticket(**json.loads(line)) for line in fh if line.strip()]


def manifest(tickets: list[Ticket], taxonomy_path: str | Path, seed: int, params: dict, hashes: dict) -> dict:
    counts: dict[str, dict] = {}
    for t in tickets:
        c = counts.setdefault(t.split, {"total": 0, "by_language": {}, "by_label": {}, "incidents": set()})
        c["total"] += 1
        c["by_language"][t.language] = c["by_language"].get(t.language, 0) + 1
        c["by_label"][t.label] = c["by_label"].get(t.label, 0) + 1
        c["incidents"].add(t.incident_id)
    for c in counts.values():
        c["incidents"] = len(c["incidents"])
        c["by_language"] = dict(sorted(c["by_language"].items()))
        c["by_label"] = dict(sorted(c["by_label"].items()))
    return {
        "taxonomy": str(taxonomy_path),
        "taxonomy_sha256": _sha256(Path(taxonomy_path)),
        "seed": seed,
        "params": params,
        "partition_unit": "incident (traductions et paraphrases regroupées)",
        "splits": {s: counts.get(s, {}) for s in SPLITS},
        "files_sha256": hashes,
    }
