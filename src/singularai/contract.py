"""Schéma et chargement des contrats métier (configs/*.yaml).

Une contrainte s'écrit ``<métrique>_<op>: seuil`` avec ``op`` parmi ``lt``, ``le``,
``gt``, ``ge``. Si la métrique contient ``_per_language``, elle est déclinée pour chaque
langue du contrat : ``macro_f1_per_language_gt`` devient ``macro_f1[fr] > seuil`` et
``macro_f1[en] > seuil``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

OPERATORS = {
    "lt": ("<", lambda v, t: v < t),
    "le": ("<=", lambda v, t: v <= t),
    "gt": (">", lambda v, t: v > t),
    "ge": (">=", lambda v, t: v >= t),
}

OBJECTIVES = {"minimize_deployed_bytes": ("deployed_bytes", "min")}


class ContractError(ValueError):
    """Contrat mal formé."""


@dataclass(frozen=True)
class Constraint:
    """Contrainte élémentaire sur une métrique mesurée (par exemple ``macro_f1[fr]``)."""

    metric: str
    op: str
    threshold: float
    source_key: str

    @property
    def symbol(self) -> str:
        return OPERATORS[self.op][0]

    def is_satisfied(self, value: float) -> bool:
        return OPERATORS[self.op][1](value, self.threshold)

    def margin(self, value: float) -> float:
        """Écart signé à la frontière : positif si la contrainte est respectée.

        Une valeur exactement au seuil d'une contrainte stricte a une marge nulle
        et n'est *pas* conforme.
        """
        if self.op in ("lt", "le"):
            return self.threshold - value
        return value - self.threshold

    def describe(self) -> str:
        return f"{self.metric} {self.symbol} {self.threshold:g}"


@dataclass(frozen=True)
class Contract:
    task: str
    languages: tuple[str, ...]
    target: str
    offline: bool
    batch_size: int
    constraints: tuple[Constraint, ...]
    objective: str
    raw: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def objective_metric(self) -> str:
        return OBJECTIVES[self.objective][0]


def _parse_constraint_key(key: str) -> tuple[str, str]:
    base, sep, op = key.rpartition("_")
    if not sep or op not in OPERATORS or not base:
        raise ContractError(
            f"Contrainte « {key} » : suffixe attendu parmi {', '.join('_' + o for o in OPERATORS)}"
        )
    return base, op


def expand_constraints(raw: dict[str, Any], languages: tuple[str, ...]) -> tuple[Constraint, ...]:
    out: list[Constraint] = []
    for key, threshold in raw.items():
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ContractError(f"Contrainte « {key} » : seuil numérique attendu, reçu {threshold!r}")
        base, op = _parse_constraint_key(key)
        if "_per_language" in base:
            metric = base.replace("_per_language", "")
            out.extend(Constraint(f"{metric}[{lang}]", op, float(threshold), key) for lang in languages)
        else:
            out.append(Constraint(base, op, float(threshold), key))
    return tuple(out)


def parse_contract(data: dict[str, Any]) -> Contract:
    required = ["task", "languages", "target", "constraints", "objective"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ContractError(f"Champs manquants dans le contrat : {', '.join(missing)}")
    languages = tuple(data["languages"])
    if not languages:
        raise ContractError("Le contrat doit lister au moins une langue.")
    if data["objective"] not in OBJECTIVES:
        raise ContractError(
            f"Objectif inconnu « {data['objective']} » ; connus : {', '.join(OBJECTIVES)}"
        )
    constraints = expand_constraints(data["constraints"] or {}, languages)
    if not constraints:
        raise ContractError("Le contrat doit définir au moins une contrainte.")
    return Contract(
        task=str(data["task"]),
        languages=languages,
        target=str(data["target"]),
        offline=bool(data.get("offline", False)),
        batch_size=int(data.get("batch_size", 1)),
        constraints=constraints,
        objective=str(data["objective"]),
        raw=data,
    )


def load_contract(path: str | Path) -> Contract:
    with open(path, encoding="utf-8") as fh:
        return parse_contract(yaml.safe_load(fh))
