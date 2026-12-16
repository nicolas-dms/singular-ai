"""Contrôle de difficulté : une référence linéaire, entraînée en quelques secondes.

Elle ne fait pas partie des candidats du benchmark. Elle sert à vérifier qu'un jeu n'est ni
trivial (score proche de 1, comme itsm_v1) ni impossible, et laisse de la marge aux
architectures recherchées. Le test n'est jamais utilisé ici.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from singularai.datasets import DATASETS, load


def _features(modality: str, x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if modality == "audio":  # moyenne et écart-type par bande + profil temporel grossier
        n, t, m = x.shape
        coarse = x[:, : t - t % 7].reshape(n, 7, -1, m).mean(axis=2).reshape(n, -1)
        return np.concatenate([x.mean(1), x.std(1), coarse], axis=1)
    if modality == "vision":  # vignette 32 × 32
        n, h, w = x.shape
        return x.reshape(n, 32, h // 32, 32, w // 32).mean(axis=(2, 4)).reshape(n, -1) / 255.0
    raise ValueError(modality)


def linear_baseline(name: str, full: bool = False, seed: int = 0) -> dict:
    modality = DATASETS[name][0]
    tr = load(name, "train" if full else "search_train")
    va = load(name, "validation" if full else "search_validation")
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", module="sklearn")
    if modality == "text":
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                              LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
        model.fit(tr.x, tr.y)
        pred = model.predict(va.x)
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=seed))
        model.fit(_features(modality, tr.x), tr.y)
        pred = model.predict(_features(modality, va.x))
    out = {
        "dataset": name, "train": tr.name, "evaluated_on": va.name,
        "n_train": len(tr), "n_eval": len(va),
        "accuracy": round(float(accuracy_score(va.y, pred)), 4),
        "macro_f1": round(float(f1_score(va.y, pred, average="macro")), 4),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if modality == "text":
        for key in ("language", "novel"):
            for value in sorted({m[key] for m in va.meta}, key=str):
                idx = [i for i, m in enumerate(va.meta) if m[key] == value]
                out[f"macro_f1[{key}={value}]"] = round(float(f1_score(va.y[idx], pred[idx], average="macro")), 4)
    return out
