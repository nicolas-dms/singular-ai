# infra/

Ressources Azure de SingularAI. Le cœur Python reste rejouable en local sans abonnement :
rien ici n'est nécessaire pour `singularai run` ou `singularai prepare-data`.

Choix retenus (16 décembre 2026) : région Sweden Central, groupe de ressources `rg-singularai`,
budget de 150 par mois (devise de facturation) avec alertes à 50, 80 et 100 %.

## 1. Amorçage, une seule fois (personne Owner de l'abonnement)

Prérequis : [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli-windows)
(`winget install -e --id Microsoft.AzureCLI`), puis `az login --tenant <id-du-tenant>`.

```powershell
# 1) Contrôle en lecture seule : compte, fournisseurs, stratégies Azure Policy, quotas Azure ML
./infra/bootstrap.ps1 -SubscriptionId <id-abonnement>

# 2) Création : groupe de ressources, identité GitHub sans secret, rôle, budget
./infra/bootstrap.ps1 -SubscriptionId <id-abonnement> -AlertEmail <adresse> -Apply
```

Ce que `-Apply` crée, et rien d'autre :

| Élément | Détail |
| --- | --- |
| Groupe de ressources | `rg-singularai`, tags `project=singularai` |
| Identité managée | `id-singularai-github` |
| Identifiants fédérés OIDC | `repo:nicolas-dms/singular-ai:environment:azure-infra` et `...:azure-jobs` ; aucun secret |
| Rôle | Contributor de l'identité, limité au groupe de ressources (ne peut pas attribuer de rôles) |
| Budget | `budget-singularai` sur le groupe de ressources ; il alerte, il n'arrête pas les dépenses |

Le script affiche ensuite les variables à reporter dans GitHub (Settings > Secrets and
variables > Actions > **Variables**, ce sont des identifiants et non des secrets) :
`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`,
`AZURE_LOCATION`. Créer aussi les environnements GitHub `azure-infra` (avec « Required
reviewers ») et `azure-jobs`.

## 2. Vérifier la connexion

Actions > « Azure : test de connexion » > Run workflow. Le workflow se connecte par OIDC et
affiche le compte et le groupe de ressources, sans rien créer.

## 3. Quotas

Un abonnement neuf a souvent 0 vCPU GPU pour Azure ML. À demander dans le portail
(Azure Machine Learning > Quotas, Sweden Central) : famille NCASv3_T4, 16 vCPU dédiés et
16 vCPU Spot ; famille DASv5, 32 vCPU. En attendant, les expériences démarrent sur CPU.

## Ensuite

`main.bicep` (espace de travail Azure ML, clusters CPU et GPU Spot à 0 nœud, Foundry et
modèle de référence) et le workflow de déploiement `azure-infra` arriveront dans une PR suivante.
