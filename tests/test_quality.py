from singularai.benchmarks.quality import quality_report


def test_macro_f1_is_computed_per_language():
    y_true = ["a", "b", "a", "b"]
    y_pred = ["a", "b", "b", "a"]
    langs = ["fr", "fr", "en", "en"]
    r = quality_report(y_true, y_pred, langs, ["a", "b"])
    assert r["per_language"]["fr"]["macro_f1"] == 1.0
    assert r["per_language"]["en"]["macro_f1"] == 0.0
    assert r["per_language"]["en"]["confusion"] == [[0, 1], [1, 0]]
    assert r["per_language"]["fr"]["support"] == {"a": 1, "b": 1}
