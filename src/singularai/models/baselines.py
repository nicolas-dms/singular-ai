"""Références de l'étape A : TF-IDF + régression logistique, TF-IDF + petit réseau.

Chaque candidat est un ``Pipeline`` scikit-learn qui va du texte brut à la décision :
le prétraitement fait donc partie de l'artefact déployé et de la latence mesurée.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1, dtype=np.float32)


def tfidf_logreg(seed: int) -> Pipeline:
    return Pipeline([
        ("tfidf", _vectorizer()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ])


def tfidf_mlp(seed: int) -> Pipeline:
    return Pipeline([
        ("tfidf", _vectorizer()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed)),
    ])


CANDIDATES: dict[str, Callable[[int], Pipeline]] = {
    "tfidf_logreg": tfidf_logreg,
    "tfidf_mlp": tfidf_mlp,
}


def build(name: str, seed: int) -> Pipeline:
    try:
        return CANDIDATES[name](seed)
    except KeyError:
        raise ValueError(f"Candidat inconnu « {name} » ; connus : {', '.join(CANDIDATES)}") from None


def export(model: Pipeline, out_dir: str | Path) -> Path:
    """Sérialise tout ce qu'il faut pour l'inférence (poids, vocabulaire, prétraitement)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.joblib"
    joblib.dump(model, path, compress=3)
    return path


def deployed_bytes(export_dir: str | Path) -> int:
    """Taille déployée : somme des fichiers exportés pour le modèle."""
    return sum(p.stat().st_size for p in Path(export_dir).rglob("*") if p.is_file())
