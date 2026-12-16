"""Sonde d'inférence lancée dans un processus séparé.

Le processus ne fait que charger le modèle et répondre requête par requête
(``batch_size = 1``) : son pic de mémoire résidente inclut donc l'interpréteur,
le moteur d'inférence et le modèle, comme l'exige le contrat.

Usage : ``python -m singularai.benchmarks.probe MODEL INPUTS.jsonl WARMUP TIMED``
Écrit un objet JSON sur la sortie standard.
"""

from __future__ import annotations

import time

_T0 = time.perf_counter()

import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

MEMORY_METRIC = "peak_working_set" if sys.platform == "win32" else "ru_maxrss"


def _peak_rss_mb() -> float:
    """Pic de mémoire résidente du processus, en Mio."""
    if sys.platform == "win32":
        import psutil  # dépendance installée uniquement sous Windows

        return psutil.Process().memory_info().peak_wset / (1024 * 1024)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux : kilo-octets ; macOS : octets.
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main(argv: list[str]) -> dict:
    model_path, inputs_path, warmup, timed = argv[0], argv[1], int(argv[2]), int(argv[3])
    with open(inputs_path, encoding="utf-8") as fh:
        texts = [json.loads(line)["text"] for line in fh if line.strip()]
    if not texts:
        raise SystemExit("Aucune entrée à rejouer.")
    rss_before_load = _peak_rss_mb()

    import joblib

    t_load = time.perf_counter()
    model = joblib.load(model_path)
    t_first = time.perf_counter()
    model.predict([texts[0]])
    t_done = time.perf_counter()

    for i in range(warmup):
        model.predict([texts[i % len(texts)]])
    latencies = []
    for i in range(timed):
        text = texts[i % len(texts)]
        start = time.perf_counter_ns()
        model.predict([text])  # du texte brut à la décision, prétraitement inclus
        latencies.append((time.perf_counter_ns() - start) / 1e6)

    return {
        "cold_start_ms": {
            "process_to_first_decision": (t_done - _T0) * 1000,
            "load_model": (t_first - t_load) * 1000,
            "first_request": (t_done - t_first) * 1000,
        },
        "latency_ms": {
            "requests": len(latencies),
            "warmup_requests": warmup,
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "p99": _percentile(latencies, 0.99),
            "max": max(latencies),
        },
        "memory_mb": {
            "peak_rss_before_model": rss_before_load,
            "peak_rss": _peak_rss_mb(),
            "instrument": MEMORY_METRIC,
        },
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:])))
