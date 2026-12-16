# SingularAI

**Quel est le plus petit modèle capable de réaliser une tâche métier sur un matériel donné, avec la qualité attendue et dans les limites de mémoire, de latence, d’énergie et de coût imposées ?**

SingularAI est un projet de laboratoire expérimental consacré à l’efficacité des modèles d’IA. L’objectif est de partir d’un contrat de performance, d’entraîner et de comparer plusieurs candidats, puis de recommander le plus compact qui respecte ce contrat sur la machine cible.

**Statut — cadrage initial.** Les expériences et les composants décrits ici restent à développer. Les seuils ci-dessous illustrent une demande métier. Aucun résultat n’est encore établi.

## Première expérience — classer des tickets de support hors connexion

Une entreprise veut orienter ses tickets français et anglais vers le bon groupe de support. Chaque entrée contient un titre et une description. La sortie attendue est l’identifiant d’un seul groupe parmi une liste versionnée.

Voici un exemple de contrat à traduire dans `configs/itsm_pi5.yaml`.

```yaml
task: itsm_assignment
languages: [fr, en]
target: raspberry_pi_5
offline: true
batch_size: 1
constraints:
  macro_f1_per_language_gt: 0.95
  peak_process_memory_mb_lt: 100
  latency_p95_ms_lt: 50
objective: minimize_deployed_bytes
```

Le seuil de qualité s’applique ici à chaque langue pour éviter qu’un bon résultat en français masque des erreurs en anglais. La taille à minimiser comprend les poids, le vocabulaire et les fichiers de prétraitement nécessaires au modèle. La mémoire de pointe inclut aussi le moteur d’inférence chargé en mémoire. Un modèle de 40 Mo sur disque peut donc échouer au contrôle mémoire.

Le rapport doit répondre à trois questions.

1. Quels candidats ont satisfait **toutes** les contraintes sur la cible ?
2. Parmi eux, lequel occupe le moins d’espace déployé ? Quels gains de latence, d’énergie ou de qualité offrirait un modèle plus volumineux ?
3. Si aucun ne passe, quelle contrainte bloque chaque candidat et de combien ? Une mesure manquante laisse le candidat à vérifier. Elle ne vaut jamais validation.

La conclusion porte uniquement sur les configurations testées. Un essai sur ordinateur de développement sert à vérifier le protocole. Seule une mesure sur le Raspberry Pi 5 peut valider ce contrat.

## Programme de recherche

Étudier comment la capacité nécessaire varie avec la tâche, les données et le matériel. Tracer les courbes de qualité en fonction du nombre de paramètres, de la taille déployée et du coût réel d’inférence. Chercher à quel moment augmenter la taille du modèle apporte un gain négligeable pour le métier.

| Axe | Expérience proposée | Mesure principale |
|---|---|---|
| Compression | Comparer quantification, distillation, élagage structuré et factorisation des poids | Perte de Macro-F1 pour chaque réduction de taille |
| Recherche d’architecture | Faire varier profondeur, largeur et vocabulaire sous un budget fixe. Comparer recherche aléatoire, bayésienne et évolution multiobjectif avec NSGA-II | Nombre et diversité des solutions non dominées à budget égal |
| Calcul adaptatif | Confier les cas simples à un petit modèle et transférer les cas incertains à un modèle plus puissant lorsque le contrat le permet | Qualité globale, taux de transfert et coût par tâche réussie |
| Efficacité matérielle | Rejouer les mêmes entrées sur CPU, GPU ou NPU et documenter le moteur utilisé | Latence P95, mémoire de pointe et prédictions correctes par joule |

Une configuration est **non dominée** si aucune autre ne fait au moins aussi bien sur tous les critères et strictement mieux sur au moins un. L’ensemble de ces configurations forme la frontière de Pareto. Elle rend visibles les compromis lorsqu’un client hésite entre plusieurs budgets.

## Protocole du premier benchmark

### 1. Construire un jeu de données contrôlé

- Générer des tickets fictifs bilingues avec une taxonomie commune, des classes rares et des formulations ambiguës. Documenter les règles d’annotation et vérifier manuellement un échantillon par langue.
- Répartir les familles de scénarios entre entraînement, validation et test. Conserver les traductions, paraphrases et variantes d’un même incident dans une seule partition.
- Versionner les données, les partitions et les graines aléatoires. Réserver le test à l’évaluation finale après sélection sur la validation.

### 2. Comparer les candidats par étapes

| Étape | Candidats | Question |
|---|---|---|
| A | TF-IDF avec régression logistique, puis petit réseau neuronal | Quelle qualité obtient-on avec des modèles simples ? |
| B | Encodeur Transformer spécialisé, puis versions compressées | Quel gain justifie la mémoire supplémentaire ? |
| C | SmolLM2-360M et Qwen3.5-0.8B comme candidats à évaluer, avant et après ajustement supervisé | À partir de combien d’exemples annotés la spécialisation devient-elle utile ? |
| D | Modèle de plusieurs milliards de paramètres et grand modèle via Microsoft Foundry | Quel écart de qualité reste-t-il avec une référence plus puissante ? |
| E | Routage adaptatif et architectures issues de la recherche évolutionniste | Peut-on améliorer les compromis observés à budget identique ? |

Les références distantes figurent dans une comparaison séparée pour tout contrat hors connexion. Un modèle professeur peut contribuer à l’entraînement en amont si les données le permettent. L’inférence finale doit alors fonctionner réseau coupé.

### 3. Mesurer et décider

- **Qualité** — publier le Macro-F1 par langue, le F1 par groupe, les effectifs et les matrices de confusion. Répéter les entraînements avec plusieurs graines et indiquer la dispersion.
- **Latence** — mesurer du texte brut à la décision, prétraitement inclus. Séparer démarrage à froid et régime établi. Appliquer le seuil P95 au régime établi, requête par requête.
- **Matériel** — enregistrer la machine, le système, le moteur, la précision numérique, le nombre de threads et le pic de mémoire résidente. Documenter le périmètre et l’instrument de mesure de l’énergie.
- **Économie** — publier le coût d’inférence pour un million de tickets et le coût complet selon le volume. Inclure annotation, entraînement, hébergement, maintenance et erreurs métier. Préciser les hypothèses tarifaires.
- **Reproductibilité** — conserver pour chaque exécution la révision Git, la configuration, les versions des dépendances, les empreintes des données et du modèle, les prédictions et les mesures brutes.

Pour évaluer la rentabilité d’un modèle spécialisé, diviser son surcoût fixe par l’économie variable par ticket, à qualité acceptable et sur une même période. Si l’économie unitaire est nulle ou négative, augmenter le volume ne permettra pas d’amortir ce surcoût.

## Démarrage rapide

Une seule commande reproduit le premier benchmark depuis un environnement vierge (Python ≥ 3.10) :

```bash
./scripts/reproduce.sh          # Linux, macOS, Raspberry Pi OS
```

```powershell
.\scripts\reproduce.ps1         # Windows PowerShell
```

Le script crée `.venv`, installe le paquet, lance les tests puis `singularai run configs/itsm_pi5.yaml`.
Il génère le corpus synthétique (`data/generated/`, manifeste dans `data/manifests/`), entraîne
`tfidf_logreg` et `tfidf_mlp`, mesure chaque candidat dans un processus séparé et écrit dans
`runs/<horodatage>_itsm_assignment/` :

| Fichier | Contenu |
|---|---|
| `measurements/<candidat>.json` | Qualité par langue et par graine, latence, mémoire, taille, environnement |
| `predictions/<candidat>.jsonl` | Prédictions sur la partition de test |
| `selection.json` | Statut de chaque contrainte, candidat retenu, frontière de Pareto |
| `report.md` | Rapport comparatif répondant aux trois questions ci-dessus |

`singularai check-contract configs/itsm_pi5.yaml` affiche les contraintes déduites d'un contrat.

Les jeux de données des trois benchmarks de recherche d'architecture (texte, audio, vision) se
préparent avec `singularai prepare-data all` ; voir [`data/README.md`](data/README.md).
Hors Raspberry Pi 5, le rapport se déclare « essai de protocole » et ne valide pas le contrat.

## Architecture envisagée

Le cœur Python doit permettre de rejouer le premier benchmark localement sans abonnement cloud. Les expériences plus lourdes pourront réutiliser les mêmes contrats et le même format de résultats sur Azure.

| Répertoire proposé | Responsabilité |
|---|---|
| `configs/` | Contrats métier, profils matériels et budgets de recherche |
| `data/` | Générateurs synthétiques, taxonomies et manifestes de partitions |
| `src/singularai/models/` | Entraînement, adaptation, compression et export |
| `src/singularai/benchmarks/` | Exécution sur la cible, mesures et vérification des contraintes |
| `src/singularai/search/` | Génération des candidats, sélection et frontière de Pareto |
| `experiments/` | Configurations reproductibles et orchestration Azure Machine Learning |
| `tests/` | Tests du découpage, des métriques et de la sélection |
| `reports/` | Comparaisons, analyses d’erreurs et fiches des modèles retenus |

**Azure Machine Learning** servira à orchestrer les entraînements PyTorch et les recherches d’architecture, avec MLflow pour suivre les expériences. **Microsoft Foundry** fournira les références distantes envisagées, les modèles professeurs et les scénarios agentiques. Les mesures de déploiement seront collectées directement sur le matériel cible.

## Feuille de route indicative sur douze mois

| Période | Travail expérimental | Livrable |
|---|---|---|
| Mois 1–2 | Classification ITSM bilingue et premiers modèles | Benchmark local reproductible |
| Mois 3–4 | Quantification et élagage | Étude de la qualité conservée après compression |
| Mois 5–6 | Distillation et ajustement supervisé | Accélérateur de dimensionnement des modèles en entreprise |
| Mois 7–8 | Recherche évolutionniste sous budget | Comparaison des méthodes de recherche et catalogue de candidats |
| Mois 9–10 | Inférence et mesures sur matériel physique | Démonstrateur local de classification et d’extraction sur documents privés |
| Mois 11–12 | Routage par difficulté et par étape | Agent hybride avec mesures de qualité et de coût de bout en bout |

Les extensions ITSM couvriront ensuite la détection d’intention, l’extraction d’entités, la détection de données personnelles et le résumé. Chaque tâche aura son propre contrat et ses propres métriques.

## Premier jalon de développement

- [x] Définir le schéma du contrat et créer un petit corpus synthétique bilingue avec ses partitions.
- [x] Entraîner la référence TF-IDF et un petit réseau sur les mêmes données.
- [x] Produire un fichier de mesures par candidat et un rapport Markdown comparatif.
- [x] Tester le sélecteur avec un candidat conforme, une valeur exactement au seuil strict, une mesure absente et un ensemble sans solution admissible.
- [x] Documenter une commande unique permettant de reproduire le benchmark depuis un environnement vierge.

**Critère de réussite du jalon** — un contributeur peut relancer les deux modèles, retrouver les partitions utilisées et expliquer la décision du sélecteur à partir des mesures. Le jalon reste valide si aucun modèle ne satisfait le contrat.

À terme, chaque étude devra associer un protocole rejouable, une démonstration métier et une analyse des résultats, y compris négatifs. Séparer les données, les environnements et les financements personnels et professionnels. Vérifier les droits de diffusion avant toute publication de données, de poids ou de code.
