"""Interface en ligne de commande : ``singularai run configs/itsm_pi5.yaml``."""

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
    args = parser.parse_args(argv)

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
