from singularai.data import synthetic
from tests.conftest import ROOT

TAXO = ROOT / "data" / "taxonomies" / "itsm_v1.yaml"


def _tickets(seed=7):
    return synthetic.generate(synthetic.load_taxonomy(TAXO), seed, incidents_per_family=6, variants_per_language=2)


def test_generation_is_deterministic():
    assert _tickets(7) == _tickets(7)
    assert _tickets(7) != _tickets(8)


def test_incident_variants_never_cross_partitions():
    split_of = {}
    for t in _tickets():
        assert split_of.setdefault(t.incident_id, t.split) == t.split


def test_every_group_and_language_in_every_partition():
    tickets = _tickets()
    groups = set(synthetic.load_taxonomy(TAXO)["groups"])
    for split in synthetic.SPLITS:
        rows = [t for t in tickets if t.split == split]
        assert {t.label for t in rows} == groups, split
        assert {t.language for t in rows} == {"fr", "en"}, split


def test_translations_share_slot_values():
    by_incident = {}
    for t in _tickets():
        if t.family_id == "access/1":
            by_incident.setdefault(t.incident_id, {})[t.language] = t.title
    pairs = {"Finance": "Finance", "RH": "HR", "Projets": "Projects"}
    for titles in by_incident.values():
        fr_share = next(k for k in pairs if k in titles["fr"])
        assert pairs[fr_share] in titles["en"]


def test_write_dataset_and_manifest(tmp_path):
    tickets = _tickets()
    hashes = synthetic.write_dataset(tickets, tmp_path)
    assert set(hashes) == set(synthetic.SPLITS)
    reread = [t for s in synthetic.SPLITS for t in synthetic.read_split(tmp_path / f"{s}.jsonl")]
    assert sorted(reread, key=lambda t: t.id) == tickets
    m = synthetic.manifest(tickets, TAXO, 7, {}, hashes)
    assert sum(m["splits"][s]["total"] for s in synthetic.SPLITS) == len(tickets)
