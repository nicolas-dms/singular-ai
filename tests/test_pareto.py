from singularai.search.pareto import dominates, pareto_front

SENSES = {"f1": "max", "bytes": "min"}


def test_dominance_requires_strict_improvement():
    assert dominates({"f1": 0.9, "bytes": 10}, {"f1": 0.9, "bytes": 20}, SENSES)
    assert not dominates({"f1": 0.9, "bytes": 10}, {"f1": 0.9, "bytes": 10}, SENSES)
    assert not dominates({"f1": 0.8, "bytes": 5}, {"f1": 0.9, "bytes": 10}, SENSES)


def test_front_keeps_tradeoffs_and_drops_dominated():
    c = {
        "petit": {"f1": 0.80, "bytes": 10},
        "moyen": {"f1": 0.90, "bytes": 50},
        "domine": {"f1": 0.85, "bytes": 60},
        "grand": {"f1": 0.95, "bytes": 500},
        "doublon": {"f1": 0.90, "bytes": 50},
        "incomplet": {"f1": 0.99},
    }
    assert pareto_front(c, SENSES) == ["doublon", "grand", "moyen", "petit"]
