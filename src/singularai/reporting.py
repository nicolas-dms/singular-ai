"""Rapport Markdown comparatif répondant aux trois questions du README."""

from __future__ import annotations

from pathlib import Path

from singularai.contract import Contract
from singularai.search.selection import Selection, Status

ICON = {Status.PASS: "✅", Status.FAIL: "❌", Status.UNVERIFIED: "❔"}


def _fmt(value, metric: str = "") -> str:
    if value is None:
        return "non mesuré"
    if "bytes" in metric:
        return f"{value / 1024:,.1f} Kio".replace(",", " ")
    if "f1" in metric:
        return f"{value:.4f}"
    return f"{value:,.2f}".replace(",", " ")


def _margin_text(check) -> str:
    c = check.constraint
    gap = abs(check.margin)
    if check.margin == 0:
        return f"{c.metric} = {_fmt(check.value, c.metric)}, exactement au seuil strict {c.symbol} {c.threshold:g}"
    return f"{c.metric} = {_fmt(check.value, c.metric)} pour un seuil {c.symbol} {c.threshold:g} (écart {_fmt(gap, c.metric)})"


def build_report(contract: Contract, selection: Selection, measurements: dict, front: list[str],
                 senses: dict, manifest: dict, meta: dict) -> str:
    env = meta["environment"]
    L: list[str] = []
    L.append(f"# Rapport — {contract.task} sur {contract.target}")
    L.append("")
    L.append(f"Exécution `{meta['run_id']}` · révision Git `{(meta['git'].get('commit') or 'inconnue')[:12]}`"
             + (" (copie de travail modifiée)" if meta["git"].get("dirty") else ""))
    L.append("")
    if env["is_target"]:
        L.append(f"> Mesures prises sur la cible ({env.get('device_model')}). Elles peuvent valider le contrat "
                 "pour les configurations testées uniquement.")
    else:
        L.append(f"> **Essai de protocole sur machine de développement** ({env['machine']}, {env.get('cpu') or 'CPU inconnu'}). "
                 f"Ces mesures vérifient la chaîne de bout en bout ; elles **ne valident pas** le contrat `{contract.target}`. "
                 "Seule une mesure sur la cible le peut.")
    L.append("> Les données sont synthétiques et générées par gabarits : la qualité obtenue ici ne prédit pas celle sur de vrais tickets.")
    L.append("")
    L.append("## Contrat")
    L.append("")
    for c in contract.constraints:
        L.append(f"- `{c.describe()}`")
    L.append(f"- Objectif : `{contract.objective}` · hors connexion : {'oui' if contract.offline else 'non'} · lot : {contract.batch_size}")
    L.append("")

    # Q1
    L.append("## 1. Quels candidats satisfont toutes les contraintes ?")
    L.append("")
    head = ["Candidat", "Statut"] + [c.constraint.describe() for c in selection.verdicts[0].checks] + ["Taille déployée"]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for v in selection.verdicts:
        cells = [f"`{v.name}`", f"{ICON[v.status]} {v.status.value}"]
        cells += [f"{ICON[c.status]} {_fmt(c.value, c.constraint.metric)}" for c in v.checks]
        cells.append(_fmt(v.objective_value, "deployed_bytes"))
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    passing = selection.admissible
    L.append(f"Conformes sur cette machine : {', '.join(f'`{v.name}`' for v in passing) if passing else 'aucun'}.")
    L.append("")

    # Q2
    L.append("## 2. Le plus compact parmi les conformes, et ce qu'apporterait un modèle plus gros")
    L.append("")
    if selection.selected:
        best = measurements[selection.selected]["metrics"]
        L.append(f"Candidat retenu : **`{selection.selected}`** ({_fmt(best['deployed_bytes'], 'deployed_bytes')}).")
        L.append("")
        bigger = [v for v in passing if v.name != selection.selected]
        if bigger:
            L.append("| Candidat conforme plus volumineux | Δ taille | Δ Macro-F1 min. langue | Δ latence P95 (ms) | Δ mémoire (Mo) | Δ énergie |")
            L.append("|---|---|---|---|---|---|")
            for v in sorted(bigger, key=lambda v: v.objective_value):
                m = measurements[v.name]["metrics"]
                L.append(f"| `{v.name}` | +{_fmt(m['deployed_bytes'] - best['deployed_bytes'], 'deployed_bytes')} "
                         f"| {m['macro_f1_min_language'] - best['macro_f1_min_language']:+.4f} "
                         f"| {m['latency_p95_ms'] - best['latency_p95_ms']:+.2f} "
                         f"| {m['peak_process_memory_mb'] - best['peak_process_memory_mb']:+.1f} | non mesurée |")
        else:
            L.append("Aucun autre candidat conforme : pas de comparaison avec un modèle plus volumineux.")
    else:
        L.append("Sans objet : aucun candidat n'est conforme (voir question 3).")
    L.append("")

    # Q3
    L.append("## 3. Contraintes bloquantes et mesures manquantes")
    L.append("")
    blocked = [v for v in selection.verdicts if v.status is not Status.PASS]
    if not blocked:
        L.append("Tous les candidats respectent toutes les contraintes mesurées.")
    for v in blocked:
        L.append(f"- **`{v.name}`** — {v.status.value}")
        for c in v.failures:
            L.append(f"  - bloque : {_margin_text(c)}")
        for c in v.missing:
            L.append(f"  - à vérifier : `{c.constraint.metric}` n'a pas été mesuré ; une mesure manquante ne vaut jamais validation")
        if v.status is Status.UNVERIFIED and not v.missing:
            L.append("  - à vérifier : valeur de l'objectif absente")
    L.append("")

    # Pareto
    L.append("## Frontière de Pareto")
    L.append("")
    crit = ", ".join(f"`{k}` ({'max' if s == 'max' else 'min'})" for k, s in senses.items())
    L.append(f"Critères : {crit}. Non dominés : {', '.join(f'`{n}`' for n in front) or 'aucun'}.")
    L.append("")

    # Détails qualité
    L.append("## Qualité (partition de test)")
    L.append("")
    for name, m in measurements.items():
        q = m["per_seed"][0]["quality"]["test"]
        L.append(f"### `{name}`")
        L.append("")
        L.append("| Langue | n | Macro-F1 (artefact mesuré) | Moyenne ± écart-type sur graines | Min–max |")
        L.append("|---|---|---|---|---|")
        for lang, d in q["per_language"].items():
            disp = m["seed_dispersion_test"].get(f"macro_f1[{lang}]", {})
            L.append(f"| {lang} | {d['n']} | {d['macro_f1']:.4f} | {disp.get('mean', 0):.4f} ± {disp.get('stdev', 0):.4f} (n={disp.get('n_seeds', 0)}) "
                     f"| {disp.get('min', 0):.4f}–{disp.get('max', 0):.4f} |")
        L.append("")
        labels = q["labels"]
        L.append("| Groupe | " + " | ".join(f"F1 {lang} (effectif)" for lang in q["per_language"]) + " |")
        L.append("|---|" + "---|" * len(q["per_language"]))
        for lab in labels:
            cells = []
            for d in q["per_language"].values():
                f1 = d["f1_per_label"].get(lab)
                cells.append("—" if f1 is None else f"{f1:.3f} ({d['support'][lab]})")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
        for lang, d in q["per_language"].items():
            L.append(f"<details><summary>Matrice de confusion {lang} (lignes : référence, colonnes : prédiction)</summary>")
            L.append("")
            L.append("| | " + " | ".join(labels) + " |")
            L.append("|---|" + "---|" * len(labels))
            for lab, row in zip(labels, d["confusion"]):
                L.append(f"| **{lab}** | " + " | ".join(str(x) for x in row) + " |")
            L.append("")
            L.append("</details>")
            L.append("")

    # Latence / mémoire
    L.append("## Latence et mémoire")
    L.append("")
    L.append("Mesures dans un processus séparé, une requête à la fois, du texte brut à la décision. "
             "Le seuil P95 porte sur le régime établi, après échauffement. Le pic de mémoire inclut l'interpréteur Python et scikit-learn.")
    L.append("")
    L.append("| Candidat | Démarrage à froid (ms) | dont chargement | P50 | P95 | P99 | Pic RSS avant modèle (Mo) | Pic RSS (Mo) | Taille déployée |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, m in measurements.items():
        p = m["probe"]
        L.append(f"| `{name}` | {p['cold_start_ms']['process_to_first_decision']:.0f} | {p['cold_start_ms']['load_model']:.0f} "
                 f"| {p['latency_ms']['p50']:.2f} | {p['latency_ms']['p95']:.2f} | {p['latency_ms']['p99']:.2f} "
                 f"| {p['memory_mb']['peak_rss_before_model']:.1f} | {p['memory_mb']['peak_rss']:.1f} | {_fmt(m['metrics']['deployed_bytes'], 'deployed_bytes')} |")
    L.append("")
    L.append("Énergie : non mesurée (aucun instrument configuré dans le profil matériel).")
    L.append("")

    # Données et reproductibilité
    L.append("## Données")
    L.append("")
    L.append(f"Taxonomie `{manifest['taxonomy']}` · graine {manifest['seed']} · unité de partition : {manifest['partition_unit']}.")
    L.append("")
    L.append("| Partition | Tickets | Incidents | Par langue |")
    L.append("|---|---|---|---|")
    for s, c in manifest["splits"].items():
        L.append(f"| {s} | {c.get('total', 0)} | {c.get('incidents', 0)} | {', '.join(f'{k}: {v}' for k, v in c.get('by_language', {}).items())} |")
    L.append("")
    L.append("## Reproductibilité")
    L.append("")
    L.append(f"- Machine : {env['system']}, {env['machine']}, {env.get('cpu')}, {env['cpu_count']} cœurs ; moteur : {env['engine']}")
    L.append(f"- Versions : {', '.join(f'{k} {v}' for k, v in env['versions'].items())}")
    L.append(f"- Graines d'entraînement : {meta['training_seeds']} (l'artefact mesuré est celui de la première)")
    L.append(f"- Empreintes des partitions : {', '.join(f'{k} `{v[:12]}`' for k, v in manifest['files_sha256'].items())}")
    for name, m in measurements.items():
        L.append(f"- Artefact `{name}` : `{m['artifact']['sha256'][:12]}`")
    L.append("- Fichiers bruts : `measurements/`, `predictions/`, `selection.json`, `run.json`, `data_manifest.json`")
    L.append("")
    L.append("## Limites")
    L.append("")
    L.append("- Conclusions valables uniquement pour les configurations testées.")
    L.append("- Corpus synthétique par gabarits : les mêmes formulations peuvent apparaître dans plusieurs partitions avec des valeurs d'emplacement différentes. "
             "La partition sépare les incidents, pas les gabarits ; le test est donc probablement plus facile que de vrais tickets.")
    L.append("- Aucun échantillon n'a encore été vérifié manuellement.")
    L.append("- Coût d'inférence et coût complet : pas encore couverts.")
    L.append("")
    return "\n".join(L)


def write_report(path: str | Path, *args) -> None:
    Path(path).write_text(build_report(*args), encoding="utf-8")
