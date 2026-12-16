# data/

- `taxonomies/` : taxonomies versionnées des groupes et gabarits de tickets synthétiques.
- `manifests/` : manifestes des partitions (graine, effectifs, empreintes SHA-256), versionnés.
- `generated/` : tickets du premier benchmark (JSONL), non versionnés car reproductibles.
- `raw/` : archives téléchargées (Speech Commands), non versionnées.
- `prepared/` : jeux préparés au format commun, non versionnés car reproductibles.

## Les trois benchmarks

Ils servent à comparer des architectures, pas seulement des poids : chaque jeu est assez petit
pour entraîner et évaluer un candidat en quelques minutes sur un poste de développement, et
assez difficile pour départager les candidats. Tous partagent le même format et le même
chargement :

```bash
singularai prepare-data all                 # ou un identifiant : itsm_v2, speech_commands_kws12, docimg_v1
singularai data-info docimg_v1              # effectifs et sous-ensembles
singularai data-baseline docimg_v1          # référence linéaire rapide (contrôle de difficulté)
```

```python
from singularai.datasets import load
train = load("speech_commands_kws12", "search_train")   # .x, .y, .labels, .meta
```

| Identifiant | Modalité | Tâche | Source et licence | Entrée | Classes | train / validation / test | Sous-ensembles de recherche |
|---|---|---|---|---|---|---|---|
| `itsm_v2` | Texte | Affecter un ticket fr/en à un groupe de support | Synthétique, généré par le projet | texte brut | 6 | 808 / 556 / 556 | partitions entières |
| `speech_commands_kws12` | Audio | Reconnaître un mot-clé dans un clip d'une seconde | Speech Commands v0.02, CC BY 4.0 (téléchargé, non redistribué) | log-mel 98 × 40, float16 | 12 | 36 923 / 4 443 / 4 890 | 4 800 / 1 800 |
| `docimg_v1` | Vision | Reconnaître le type d'un document numérisé | Synthétique, généré par le projet | 128 × 128 niveaux de gris, uint8 | 8 | 5 760 / 1 920 / 1 920 | 2 400 / 960 |

Contrôle de difficulté (`singularai data-baseline`, régression logistique, sous-ensembles de
recherche, validation) : Macro-F1 de 0,70 (texte), 0,57 (audio) et 0,76 (vision). Aucun jeu
n'est trivial, et chacun laisse une marge nette à des architectures adaptées (les réseaux
convolutifs dépassent couramment 90 % de justesse sur Speech Commands à 12 classes).
Préparation sur un poste à 4 cœurs : quelques secondes (texte), environ 5 minutes (audio,
hors téléchargement) et 4 minutes (vision). Sur disque : 0,6 Mo, 350 Mo et 150 Mo.

Les effectifs exacts, les empreintes et les paramètres sont dans `manifests/<id>.json`.

### Règles communes

- **Partitions sans fuite.** L'unité de partition est l'incident (texte), le locuteur (audio)
  ou la famille de mise en page (vision). Le manifeste vérifie qu'aucun identifiant et aucune
  unité ne passe d'une partition à l'autre.
- **Test réservé.** `test` ne sert qu'à l'évaluation finale. La recherche d'architecture
  travaille sur `search_train` et `search_validation`, sous-ensembles équilibrés et fixes de
  `train` et `validation` ; on entraîne ensuite les candidats retenus sur `train` entier.
- **Reproductible.** Les tirages utilisent une graine et un hachage SHA-256 des identifiants,
  stables d'une plateforme à l'autre. `split_ids_sha256` dans le manifeste permet de vérifier
  qu'une préparation refaite ailleurs donne exactement les mêmes partitions. Les empreintes
  des fichiers (`files_sha256`) peuvent varier légèrement avec la version de numpy (calcul
  des log-mel) ou de Pillow (rendu des polices).

### Texte : `itsm_v2`

`itsm_v1` (premier essai) donnait un Macro-F1 de 1,00 aux deux références : les mêmes
gabarits de phrases se retrouvaient en entraînement et en test. `itsm_v2` le durcit :

- 40 familles de scénarios au lieu de 17, dont des cas ambigus qui empruntent le vocabulaire
  d'un autre groupe (VPN pour un problème d'identifiants, Teams pour un micro défaillant...) ;
- dans chaque groupe, une famille entière est réservée à la validation et une autre au test :
  ces scénarios n'ont jamais été vus à l'entraînement (`meta.novel = true`) ;
- phrases parasites communes à tous les groupes, style télégraphique (mots omis), fautes de
  frappe, minuscules, accents omis, anglicismes.

Le Macro-F1 se publie par langue sur toute la partition, puis séparément sur les familles
nouvelles et connues. Avec TF-IDF + régression logistique (validation) : 0,70 au total, 1,00
sur les familles connues, 0,37 sur les nouvelles. **Limite connue :** les familles connues
restent faciles, car un gabarit n'a que deux ou trois formulations ; la difficulté vient des
scénarios nouveaux, qui demandent de généraliser au-delà du vocabulaire vu. Un corpus réel
de tickets reste nécessaire pour une mesure métier.

Le premier benchmark (`configs/itsm_pi5.yaml`) utilise désormais `itsm_v2`.
`itsm_v1` reste disponible pour rejouer l'essai initial.

### Audio : `speech_commands_kws12`

Tâche de référence de la recherche d'architecture sur microcontrôleurs : 10 mots-clés
(yes, no, up, down, left, right, on, off, stop, go), plus « inconnu » (les 25 autres mots) et
« silence » (fenêtres des bruits de fond fournis).

- `train` et `validation` suivent les listes officielles, réparties par locuteur ; les clips de
  `testing_list.txt` sont écartés. « Inconnu » et « silence » sont ramenés à l'effectif moyen
  d'un mot-clé. Chaque fichier de bruit est coupé dans le temps : début pour l'entraînement,
  fin pour la validation.
- `test` est l'archive de test officielle à 12 classes, la référence de la littérature.
- Le frontal (log-mel 40 bandes, fenêtres de 25 ms tous les 10 ms) est fixe dans cette
  version, pour que la recherche porte sur le réseau.

Source : Warden (2018), *Speech Commands: A Dataset for Limited-Vocabulary Speech
Recognition*, arXiv:1804.03209. Licence CC BY 4.0 (fichier `LICENSE` des archives, vérifié le
2026-12-16) : citer la source dans toute publication. Téléchargement unique d'environ 2,5 Go,
vérifié par SHA-256.

### Vision : `docimg_v1`

Pages fictives de huit types, proches deux à deux : facture et bon de commande, courrier et
note interne, relevé bancaire et ticket de caisse, formulaire et CV. Chaque type a dix
familles de mise en page (marges, alignements, logo, style de tableau, colonnes) ; deux sont
réservées à la validation et deux au test. Chaque page subit des dégradations de
numérisation : rotation, recadrage, flou, bruit, contraste, tampons, binarisation façon fax.
Le titre du document manque sur 15 % des pages.

Pourquoi pas un corpus public : RVL-CDIP et Tobacco-3482, les références habituelles, viennent
des archives des procès du tabac, sans licence explicite et avec des données personnelles
réelles. Leurs droits de diffusion ne sont pas établis ; ils pourront servir de comparaison
externe après vérification.

## Vérification manuelle

Aucun échantillon n'a encore été vérifié manuellement (règle du README pour le texte).
