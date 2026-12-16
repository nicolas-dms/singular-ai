"""Interface en ligne de commande.

``singularai run configs/itsm_pi5.yaml`` rejoue le premier benchmark ;
``singularai prepare-data all`` prépare les jeux des trois benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys

from singularai.contract import load_contract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="singularai", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Rejouer le benchmark complet d'un contrat")
    p_run.add_argument("config")
    p_run.add_argument("--runs-dir", default="runs")
    p_check = sub.add_parser("check-contract", help="Valider un contrat et afficher ses contraintes")
    p_check.add_argument("config")
    p_prep = sub.add_parser("prepare-data", help="Préparer un ou plusieurs jeux de données (configs/datasets/<id>.yaml)")
    p_prep.add_argument("datasets", nargs="+", help="identifiants, ou « all »")
    p_info = sub.add_parser("data-info", help="Effectifs et sous-ensembles d'un jeu préparé")
    p_info.add_argument("dataset")
    p_base = sub.add_parser("data-baseline", help="Référence linéaire rapide pour contrôler la difficulté d'un jeu")
    p_base.add_argument("dataset")
    p_base.add_argument("--full", action="store_true", help="partitions entières au lieu des sous-ensembles de recherche")
    args = parser.parse_args(argv)

    if args.cmd == "prepare-data":
        from singularai.datasets import DATASETS, prepare

        names = list(DATASETS) if args.datasets == ["all"] else args.datasets
        for name in names:
            m = prepare(name)
            counts = {s: m["splits"][s]["total"] for s in m["splits"]}
            print(f"{name} : {counts} ; manifeste data/manifests/{name}.json")
        return 0

    if args.cmd == "data-info":
        from singularai.datasets import prepared_dir

        m = json.loads((prepared_dir(args.dataset) / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps({k: m[k] for k in ("id", "modality", "task", "labels", "splits", "subsets")}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "data-baseline":
        from singularai.datasets.sanity import linear_baseline

        print(json.dumps(linear_baseline(args.dataset, full=args.full), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "check-contract":
        c = load_contract(args.config)
        print(json.dumps({"task": c.task, "target": c.target, "objective": c.objective,
                          "constraints": [x.describe() for x in c.constraints]}, ensure_ascii=False, indent=2))
        return 0

    from singularai.benchmarks.runner import run

    out = run(args.config, args.runs_dir)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    print(f"Rapport : {out / 'report.md'}")
    print(f"Candidat retenu : {sel['selected'] or 'aucun candidat conforme'}")
    if not sel["validates_contract"]:
        print("Machine de développement : essai de protocole, ne valide pas le contrat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
