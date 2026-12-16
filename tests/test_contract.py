import pytest

from singularai.contract import ContractError, parse_contract


def test_example_contract_expands_per_language(contract):
    assert contract.languages == ("fr", "en")
    assert [c.describe() for c in contract.constraints] == [
        "macro_f1[fr] > 0.95",
        "macro_f1[en] > 0.95",
        "peak_process_memory_mb < 100",
        "latency_p95_ms < 50",
    ]
    assert contract.objective_metric == "deployed_bytes"


def _base(**over):
    data = {"task": "t", "languages": ["fr"], "target": "x", "constraints": {"a_lt": 1}, "objective": "minimize_deployed_bytes"}
    data.update(over)
    return data


@pytest.mark.parametrize("bad", [{"a_between": 1}, {"lt": 1}, {"a_lt": "beaucoup"}, {"a_lt": True}])
def test_malformed_constraints_are_rejected(bad):
    with pytest.raises(ContractError):
        parse_contract(_base(constraints=bad))


def test_missing_fields_and_unknown_objective():
    with pytest.raises(ContractError, match="objective"):
        parse_contract({k: v for k, v in _base().items() if k != "objective"})
    with pytest.raises(ContractError, match="Objectif inconnu"):
        parse_contract(_base(objective="maximize_vibes"))


def test_non_strict_operators():
    c = parse_contract(_base(constraints={"a_le": 1, "b_ge": 2})).constraints
    assert c[0].is_satisfied(1) and not c[0].is_satisfied(1.01)
    assert c[1].is_satisfied(2) and not c[1].is_satisfied(1.99)
