"""Métriques de qualité : Macro-F1 par langue, F1 par groupe, effectifs, confusion."""

from __future__ import annotations

from typing import Sequence

from sklearn.metrics import confusion_matrix, f1_score


def quality_report(
    y_true: Sequence[str], y_pred: Sequence[str], languages: Sequence[str], labels: Sequence[str]
) -> dict:
    labels = list(labels)
    out: dict = {"labels": labels, "per_language": {}}
    for lang in sorted(set(languages)):
        idx = [i for i, l in enumerate(languages) if l == lang]
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        present = [l for l in labels if l in set(yt)]
        out["per_language"][lang] = {
            "n": len(idx),
            # Macro-F1 sur les groupes présents dans la référence de cette langue.
            "macro_f1": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
            "f1_per_label": {
                l: float(s)
                for l, s in zip(present, f1_score(yt, yp, labels=present, average=None, zero_division=0))
            },
            "support": {l: yt.count(l) for l in present},
            "confusion": confusion_matrix(yt, yp, labels=labels).tolist(),
        }
    out["macro_f1_all"] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    return out
