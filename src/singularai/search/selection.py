"""Vérification des contraintes et choix du candidat le plus compact.

Règles (README, « Le rapport doit répondre à trois questions ») :
- un candidat est *conforme* si toutes les contraintes sont mesurées et respectées ;
- une mesure absente rend le candidat *à vérifier* : elle ne vaut jamais validation ;
- une valeur exactement au seuil d'une contrainte stricte n'est pas conforme ;
- parmi les conformes, on retient celui qui optimise l'objectif du contrat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from singularai.contract import Constraint, Contract


class Status(str, Enum):
    PASS = "conforme"
    FAIL = "non conforme"
    UNVERIFIED = "à vérifier"


@dataclass(frozen=True)
class ConstraintCheck:
    constraint: Constraint
    value: float | None
    status: Status
    margin: float | None


@dataclass(frozen=True)
class CandidateVerdict:
    name: str
    status: Status
    checks: tuple[ConstraintCheck, ...]
    objective_value: float | None

    @property
    def failures(self) -> list[ConstraintCheck]:
        return [c for c in self.checks if c.status is Status.FAIL]

    @property
    def missing(self) -> list[ConstraintCheck]:
        return [c for c in self.checks if c.status is Status.UNVERIFIED]


@dataclass(frozen=True)
class Selection:
    verdicts: tuple[CandidateVerdict, ...]
    selected: str | None

    @property
    def admissible(self) -> list[CandidateVerdict]:
        return [v for v in self.verdicts if v.status is Status.PASS]


def _value(metrics: Mapping[str, Any], name: str) -> float | None:
    value = metrics.get(name)
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def check_candidate(name: str, metrics: Mapping[str, Any], contract: Contract) -> CandidateVerdict:
    checks = []
    for c in contract.constraints:
        value = _value(metrics, c.metric)
        if value is None:
            checks.append(ConstraintCheck(c, None, Status.UNVERIFIED, None))
        else:
            status = Status.PASS if c.is_satisfied(value) else Status.FAIL
            checks.append(ConstraintCheck(c, value, status, c.margin(value)))
    if any(ch.status is Status.FAIL for ch in checks):
        status = Status.FAIL
    elif any(ch.status is Status.UNVERIFIED for ch in checks):
        status = Status.UNVERIFIED
    else:
        status = Status.PASS
    objective_value = _value(metrics, contract.objective_metric)
    # Sans valeur d'objectif, on ne peut pas classer le candidat : il reste à vérifier.
    if status is Status.PASS and objective_value is None:
        status = Status.UNVERIFIED
    return CandidateVerdict(name, status, tuple(checks), objective_value)


def select(candidates: Mapping[str, Mapping[str, Any]], contract: Contract) -> Selection:
    """Évalue chaque candidat et retient le meilleur conforme (ou aucun)."""
    verdicts = tuple(check_candidate(n, m, contract) for n, m in sorted(candidates.items()))
    admissible = [v for v in verdicts if v.status is Status.PASS]
    selected = None
    if admissible:
        # Objectif « minimize_* » : plus petite valeur ; égalité départagée par le nom.
        selected = min(admissible, key=lambda v: (v.objective_value, v.name)).name
    return Selection(verdicts, selected)
