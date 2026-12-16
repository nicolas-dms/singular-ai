# data/

- `taxonomies/` : taxonomies versionnées des groupes et gabarits de tickets synthétiques.
- `manifests/` : manifestes des partitions (graine, effectifs, empreintes SHA-256), versionnés.
- `generated/` : tickets générés (JSONL), non versionnés car reproductibles depuis la taxonomie et la graine.

Les partitions se font par incident : les traductions et paraphrases d'un même incident restent
dans une seule partition. Aucun échantillon n'a encore été vérifié manuellement.
