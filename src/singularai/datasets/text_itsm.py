"""Classification de tickets ITSM bilingues : corpus synthétique durci (taxonomie itsm_v2).

Le générateur est celui du premier benchmark (``singularai.data.synthetic``). Chaque
exemple garde dans ``meta`` sa langue, sa famille de scénarios et l'indicateur ``novel``
(famille jamais vue à l'entraînement), pour publier le Macro-F1 par langue et par tranche.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from singularai.data import synthetic
from singularai.datasets.base import SPLITS, Writer, sha256_file


def prepare(spec: dict, root: Path, out_dir: Path, manifests_dir: Path | None) -> dict:
    taxonomy_path = root / spec["source"]["taxonomy"]
    taxonomy = synthetic.load_taxonomy(taxonomy_path)
    tickets = synthetic.generate(taxonomy, int(spec["seed"]), ratios=spec["split"], **spec["generation"])
    novel = synthetic.novel_families(tickets)
    labels = sorted(taxonomy["groups"])
    writer = Writer(out_dir, spec["id"], labels)
    for split in SPLITS:
        rows = [t for t in tickets if t.split == split]
        meta = [{"id": t.id, "group": t.incident_id, "family": t.family_id, "language": t.language,
                 "novel": t.family_id in novel.get(split, [])} for t in rows]
        writer.write_text(split, [t.text for t in rows], np.asarray([labels.index(t.label) for t in rows], dtype=np.int16), meta)
    by_lang = {s: {lang: sum(1 for t in tickets if t.split == s and t.language == lang) for lang in ("fr", "en")} for s in SPLITS}
    return writer.finish(spec, {
        "taxonomy_sha256": sha256_file(taxonomy_path),
        "novel_families": novel,
        "by_language": by_lang,
        "family_overlap": {
            "validation_novel_in_train": sum(1 for t in tickets if t.split == "train" and t.family_id in novel["validation"]),
            "test_novel_in_train": sum(1 for t in tickets if t.split == "train" and t.family_id in novel["test"]),
        },
    }, manifests_dir)
