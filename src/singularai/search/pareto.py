"""Frontière de Pareto : configurations non dominées.

Une configuration est non dominée si aucune autre ne fait au moins aussi bien sur
tous les critères et strictement mieux sur au moins un.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def dominates(a: Mapping[str, float], b: Mapping[str, float], senses: Mapping[str, str]) -> bool:
    """Vrai si ``a`` domine ``b`` pour les critères ``senses`` ({métrique: "min"|"max"})."""
    better_somewhere = False
    for metric, sense in senses.items():
        va, vb = a[metric], b[metric]
        if sense == "min":
            va, vb = -va, -vb
        elif sense != "max":
            raise ValueError(f"Sens inconnu pour {metric} : {sense}")
        if va < vb:
            return False
        if va > vb:
            better_somewhere = True
    return better_somewhere


def pareto_front(
    candidates: Mapping[str, Mapping[str, Any]], senses: Mapping[str, str]
) -> list[str]:
    """Noms des candidats non dominés. Ceux à qui il manque un critère sont ignorés."""
    complete = {
        n: m for n, m in candidates.items() if all(m.get(k) is not None for k in senses)
    }
    return sorted(
        n
        for n, m in complete.items()
        if not any(dominates(o, m, senses) for on, o in complete.items() if on != n)
    )


def front_metrics(names: Sequence[str], candidates: Mapping[str, Mapping[str, Any]]) -> list[dict]:
    return [{"name": n, **candidates[n]} for n in names]
