from pathlib import Path

import pytest

from singularai.contract import load_contract

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def contract():
    return load_contract(ROOT / "configs" / "itsm_pi5.yaml")


@pytest.fixture
def good_metrics():
    return {
        "macro_f1[fr]": 0.97,
        "macro_f1[en]": 0.96,
        "peak_process_memory_mb": 80.0,
        "latency_p95_ms": 12.0,
        "deployed_bytes": 40_000,
    }
