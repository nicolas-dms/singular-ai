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
import unicodedata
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


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(len(word) - 1)
    op = rng.randrange(3)
    if op == 0:  # inversion de deux lettres
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == 1:  # lettre omise
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]  # lettre doublée


def _harden_text(text: str, lang: str, h: dict, rng: random.Random, lower: bool, strip: bool) -> str:
    """Bruit de surface d'un ticket durci : anglicismes, fautes de frappe, casse, accents."""
    if lang == "fr":
        for fr_word, en_word in h.get("franglais", {}).items():
            if fr_word in text and rng.random() < 0.3:
                text = text.replace(fr_word, en_word)
    drop = float(h.get("word_dropout", 0.0))
    if drop:  # style télégraphique : des mots disparaissent, au moins trois restent
        words = text.split(" ")
        kept = [w for w in words if rng.random() >= drop]
        text = " ".join(kept if len(kept) >= 3 else words[:3])
    rate = float(h.get("typo_rate", 0.0))
    if rate:
        text = " ".join(_typo(w, rng) if len(w) > 3 and w.isalpha() and rng.random() < rate else w for w in text.split(" "))
    if lower:
        text = text.lower()
    if strip:
        text = _strip_accents(text)
    return text


def _hardened_rows(family: dict, languages: list[str], slots: dict, noise: dict, h: dict,
                   binding: dict[str, int], variants: int, family_id: str, rng: random.Random) -> list[dict]:
    """Variantes d'un incident pour une taxonomie durcie (itsm_v2 et suivantes)."""
    site_binding = {**binding, "site": binding.get("site", rng.randrange(len(slots["site"][languages[0]])))} if "site" in slots else binding
    rows = []
    for lang in languages:
        templates = family[lang]
        for v in range(variants):
            title_t = rng.choice(templates)
            title = _fill(title_t, slots, lang, binding)
            parts = []
            if rng.random() >= h.get("title_only_probability", 0.0):
                others = [t for t in templates if t != title_t] or templates
                parts.append(_fill(rng.choice(others), slots, lang, binding) + ".")
                if rng.random() < h.get("detail_probability", 0.0):
                    parts.append(_fill(rng.choice(templates), slots, lang, binding) + ".")
            context = h.get("context", {}).get(lang, [])
            if context:
                parts.append(_fill(rng.choice(context), slots, lang, site_binding))
            distractors = h.get("distractors", {}).get(lang, [])
            if distractors and rng.random() < h.get("distractor_probability", 0.0):
                parts.insert(rng.randrange(len(parts) + 1), rng.choice(distractors))
            nz = noise.get(lang, {"prefix": [""], "suffix": [""]})
            description = (rng.choice(nz["prefix"]) + " ".join(parts) + rng.choice(nz["suffix"])).strip()
            lower = rng.random() < h.get("lowercase_probability", 0.0)
            strip = lang == "fr" and rng.random() < h.get("strip_accents_probability", 0.0)
            rows.append(dict(
                family_id=family_id, language=lang, v=v,
                title=_harden_text(title, lang, h, rng, lower, strip),
                description=_harden_text(description, lang, h, rng, lower, strip),
            ))
    return rows


def generate(
    taxonomy: dict[str, Any],
    seed: int,
    incidents_per_family: int = 6,
    variants_per_language: int = 2,
    ratios: dict[str, float] | None = None,
) -> list[Ticket]:
    """Génère le corpus et sa partition.

    ``partition_unit`` (clé de la taxonomie) vaut ``incident`` (v1 : les incidents d'une même
    famille se répartissent entre partitions) ou ``family`` (v2 : une famille de scénarios
    entière, toutes formulations comprises, appartient à une seule partition).
    """
    ratios = ratios or {"train": 0.6, "validation": 0.2, "test": 0.2}
    rng = random.Random(seed)
    slots = taxonomy.get("slots", {})
    noise = taxonomy.get("noise", {})
    hardening = taxonomy.get("hardening")
    unit = taxonomy.get("partition_unit", "incident")
    if unit not in ("incident", "family"):
        raise ValueError(f"partition_unit inconnu : {unit}")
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
                if hardening:
                    incidents[incident_id] = _hardened_rows(
                        family, languages, slots, noise, hardening, binding, variants_per_language, family_id, rng)
                    continue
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
        if unit == "family":
            # Quelques familles entières sont réservées à la validation et au test (scénarios
            # jamais vus) ; les incidents des autres familles se répartissent comme en v1.
            novel = taxonomy.get("novel_families_per_split", {"validation": 1, "test": 1})
            families = sorted({r["family_id"] for rows in incidents.values() for r in rows})
            rng.shuffle(families)
            reserved: dict[str, str] = {}
            for part in ("test", "validation"):
                for _ in range(int(novel.get(part, 0))):
                    if len(families) - len(reserved) > 2:
                        reserved[families[len(reserved)]] = part
            shared = sorted(inc for inc, rows in incidents.items() if rows[0]["family_id"] not in reserved)
            assignment = _split_incidents(shared, ratios, rng)
            assignment.update({inc: reserved[rows[0]["family_id"]] for inc, rows in incidents.items()
                               if rows[0]["family_id"] in reserved})
        else:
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


_UNIT_DOC = {
    "incident": "incident (traductions et paraphrases regroupées)",
    "family": ("incident (traductions et paraphrases regroupées) ; en plus, des familles de scénarios "
               "entières sont réservées à la validation et au test (voir novel_families)"),
}


def novel_families(tickets: list[Ticket]) -> dict[str, list[str]]:
    """Familles de scénarios présentes dans une seule partition hors entraînement."""
    splits_of: dict[str, set[str]] = {}
    for t in tickets:
        splits_of.setdefault(t.family_id, set()).add(t.split)
    out: dict[str, list[str]] = {"validation": [], "test": []}
    for fam, parts in sorted(splits_of.items()):
        if "train" not in parts and len(parts) == 1:
            out[next(iter(parts))].append(fam)
    return out


def manifest(tickets: list[Ticket], taxonomy_path: str | Path, seed: int, params: dict, hashes: dict) -> dict:
    taxonomy_unit = load_taxonomy(taxonomy_path).get("partition_unit", "incident")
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
        "partition_unit": _UNIT_DOC[taxonomy_unit],
        "splits": {s: counts.get(s, {}) for s in SPLITS},
        **({"novel_families": novel_families(tickets)} if taxonomy_unit == "family" else {}),
        "files_sha256": hashes,
    }
