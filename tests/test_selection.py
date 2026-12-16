"""Les quatre cas exigés par le premier jalon du README."""

from singularai.search.selection import Status, check_candidate, select


def test_compliant_candidate_is_selected(contract, good_metrics):
    sel = select({"ok": good_metrics}, contract)
    assert sel.selected == "ok"
    assert sel.verdicts[0].status is Status.PASS


def test_value_exactly_at_strict_threshold_fails(contract, good_metrics):
    at_threshold = dict(good_metrics, latency_p95_ms=50.0)
    v = check_candidate("limite", at_threshold, contract)
    assert v.status is Status.FAIL
    (fail,) = v.failures
    assert fail.constraint.metric == "latency_p95_ms" and fail.margin == 0
    # Idem pour un seuil « strictement supérieur ».
    assert check_candidate("f1", dict(good_metrics, **{"macro_f1[en]": 0.95}), contract).status is Status.FAIL


def test_missing_measurement_is_never_a_pass(contract, good_metrics):
    missing = {k: v for k, v in good_metrics.items() if k != "peak_process_memory_mb"}
    nan = dict(good_metrics, peak_process_memory_mb=float("nan"))
    sel = select({"manque": missing, "nan": nan}, contract)
    assert sel.selected is None
    for v in sel.verdicts:
        assert v.status is Status.UNVERIFIED
        assert [c.constraint.metric for c in v.missing] == ["peak_process_memory_mb"]


def test_missing_measurement_with_other_failure_is_a_fail(contract, good_metrics):
    m = {k: v for k, v in good_metrics.items() if k != "peak_process_memory_mb"}
    m["latency_p95_ms"] = 80
    assert check_candidate("x", m, contract).status is Status.FAIL


def test_no_admissible_candidate(contract, good_metrics):
    sel = select({
        "lourd": dict(good_metrics, peak_process_memory_mb=140.0),
        "imprecis_en": dict(good_metrics, **{"macro_f1[en]": 0.90}),
    }, contract)
    assert sel.selected is None and sel.admissible == []
    lourd = next(v for v in sel.verdicts if v.name == "lourd")
    assert lourd.failures[0].margin == -40.0


def test_per_language_threshold_is_not_masked_by_average(contract, good_metrics):
    # Moyenne 0.96 mais l'anglais échoue : le candidat doit être refusé.
    v = check_candidate("x", dict(good_metrics, **{"macro_f1[fr]": 0.99, "macro_f1[en]": 0.93}), contract)
    assert v.status is Status.FAIL


def test_smallest_compliant_wins_and_missing_objective_is_unverified(contract, good_metrics):
    sel = select({
        "grand": dict(good_metrics, deployed_bytes=900_000),
        "petit": dict(good_metrics, deployed_bytes=20_000),
        "sans_taille": {k: v for k, v in good_metrics.items() if k != "deployed_bytes"},
    }, contract)
    assert sel.selected == "petit"
    assert next(v for v in sel.verdicts if v.name == "sans_taille").status is Status.UNVERIFIED
