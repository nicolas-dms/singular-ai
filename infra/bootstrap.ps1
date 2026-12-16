<#
.SYNOPSIS
    Amorçage Azure de SingularAI : contrôle préalable, puis (avec -Apply) groupe de ressources,
    identité GitHub sans secret, rôle et budget.

.DESCRIPTION
    À lancer une seule fois par une personne Owner de l'abonnement, avec son propre `az login`.

    Sans -Apply, le script ne modifie rien : il affiche le compte utilisé, l'état des
    fournisseurs de ressources, les stratégies Azure Policy qui s'appliquent à l'abonnement
    et les quotas Azure Machine Learning de la région.

    Avec -Apply, il crée uniquement :
      - le groupe de ressources (tags project=singularai) ;
      - l'identité managée `id-singularai-github` et deux identifiants fédérés OIDC limités au
        dépôt GitHub et à ses environnements `azure-infra` et `azure-jobs` (aucun secret) ;
      - le rôle Contributor de cette identité, limité au groupe de ressources ;
      - un budget mensuel sur le groupe de ressources, avec alertes à 50, 80 et 100 %.
    Le script peut être relancé : chaque étape vérifie d'abord si l'élément existe.

    L'espace de travail Azure ML, les clusters et Foundry ne sont PAS créés ici : ils viendront
    de `infra/main.bicep`, déployé par GitHub Actions après approbation.

.EXAMPLE
    az login --tenant <id-du-tenant>
    ./infra/bootstrap.ps1 -SubscriptionId <id-abonnement>                       # contrôle seul
    ./infra/bootstrap.ps1 -SubscriptionId <id-abonnement> -AlertEmail moi@exemple.com -Apply
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string] $SubscriptionId,
    [string] $Location = "swedencentral",
    [string] $ResourceGroup = "rg-singularai",
    [string] $IdentityName = "id-singularai-github",
    [string] $GitHubRepo = "nicolas-dms/singular-ai",
    [string[]] $GitHubEnvironments = @("azure-infra", "azure-jobs"),
    [int] $BudgetAmount = 150,
    [string] $AlertEmail = "",
    [switch] $Apply
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Invoke-Az {
    # Lance `az` et s'arrête si la commande échoue (az ne lève pas d'exception PowerShell).
    # Fonction simple (sans param) : $args reçoit tels quels -o, --query, etc.
    $out = & az @args
    if ($LASTEXITCODE -ne 0) { throw "Échec : az $($args -join ' ')" }
    return $out
}

function Test-Az {
    # Lance `az` sans s'arrêter ; renvoie $true si la commande réussit (sert à tester l'existence).
    & az @args 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Write-Step([string] $Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }

if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
    throw "Azure CLI introuvable. Installer : winget install -e --id Microsoft.AzureCLI"
}

# ---------------------------------------------------------------------------------------------
Write-Step "Compte et abonnement"
Invoke-Az account set --subscription $SubscriptionId | Out-Null
$account = Invoke-Az account show -o json | ConvertFrom-Json
$tenantId = $account.tenantId
Write-Host "Abonnement : $($account.name) ($($account.id))"
Write-Host "Tenant     : $tenantId"
Write-Host "Connecté   : $($account.user.name) ($($account.user.type))"
$offer = Invoke-Az rest --method get --url "https://management.azure.com/subscriptions/$SubscriptionId`?api-version=2022-12-01" -o json | ConvertFrom-Json
Write-Host "Quota ID   : $($offer.subscriptionPolicies.quotaId)  (type d'offre de l'abonnement)"
Write-Host "Limite de dépense : $($offer.subscriptionPolicies.spendingLimit)"

# ---------------------------------------------------------------------------------------------
Write-Step "Fournisseurs de ressources"
$providers = @(
    "Microsoft.MachineLearningServices", "Microsoft.CognitiveServices", "Microsoft.ManagedIdentity",
    "Microsoft.Storage", "Microsoft.KeyVault", "Microsoft.ContainerRegistry",
    "Microsoft.Insights", "Microsoft.OperationalInsights", "Microsoft.Consumption"
)
$toRegister = @()
foreach ($p in $providers) {
    $state = (Invoke-Az provider show --namespace $p --query registrationState -o tsv)
    Write-Host ("{0,-36} {1}" -f $p, $state)
    if ($state -ne "Registered") { $toRegister += $p }
}

# ---------------------------------------------------------------------------------------------
Write-Step "Stratégies Azure Policy qui s'appliquent à l'abonnement (héritées comprises)"
$policies = Invoke-Az policy assignment list --scope "/subscriptions/$SubscriptionId" --disable-scope-strict-match -o json | ConvertFrom-Json
if (-not $policies) {
    Write-Host "Aucune."
} else {
    $policies | Sort-Object displayName | ForEach-Object {
        $mode = if ($_.enforcementMode) { $_.enforcementMode } else { "Default" }
        Write-Host ("- {0}  [{1}]  portée : {2}" -f $_.displayName, $mode, $_.scope)
    }
    Write-Host "À surveiller : régions autorisées, tags obligatoires, accès public refusé, clés locales interdites, identités fédérées."
}

# ---------------------------------------------------------------------------------------------
Write-Step "Quotas Azure Machine Learning en $Location (vCPU utilisés / limite)"
$usages = Invoke-Az rest --method get --url "https://management.azure.com/subscriptions/$SubscriptionId/providers/Microsoft.MachineLearningServices/locations/$Location/usages?api-version=2024-04-01" -o json | ConvertFrom-Json
$usages.value |
    Where-Object { $_.name.value -match "NCASv3_T4|DASv5|LowPriority|Total" } |
    ForEach-Object { Write-Host ("{0,-60} {1} / {2}" -f $_.name.localizedValue, $_.currentValue, $_.limit) }
Write-Host "Visé : NCASv3_T4 16 vCPU dédiés, 16 vCPU Spot (« low priority ») ; DASv5 32 vCPU."
Write-Host "Demande de quota : portail Azure > Azure Machine Learning > Quotas, région $Location."

if (-not $Apply) {
    Write-Host "`nContrôle terminé, rien n'a été modifié. Relancer avec -Apply -AlertEmail <adresse> pour créer les ressources." -ForegroundColor Yellow
    return
}

# =============================================================================================
if (-not $AlertEmail) { throw "-AlertEmail est obligatoire avec -Apply (destinataire des alertes de budget)." }

Write-Step "Enregistrement des fournisseurs manquants"
foreach ($p in $toRegister) {
    Write-Host "Enregistrement de $p"
    Invoke-Az provider register --namespace $p --wait | Out-Null
}

Write-Step "Groupe de ressources $ResourceGroup"
Invoke-Az group create --name $ResourceGroup --location $Location --tags project=singularai managedBy=infra-bootstrap -o none
$rgId = Invoke-Az group show --name $ResourceGroup --query id -o tsv

Write-Step "Identité managée $IdentityName"
if (-not (Test-Az identity show --name $IdentityName --resource-group $ResourceGroup)) {
    Invoke-Az identity create --name $IdentityName --resource-group $ResourceGroup --location $Location --tags project=singularai -o none
}
$identity = Invoke-Az identity show --name $IdentityName --resource-group $ResourceGroup -o json | ConvertFrom-Json

Write-Step "Identifiants fédérés GitHub (OIDC, sans secret)"
foreach ($envName in $GitHubEnvironments) {
    $credName = "github-$envName"
    $subject = "repo:$($GitHubRepo):environment:$envName"
    if (Test-Az identity federated-credential show --name $credName --identity-name $IdentityName --resource-group $ResourceGroup) {
        Write-Host "Existe déjà : $credName"
        continue
    }
    Invoke-Az identity federated-credential create --name $credName --identity-name $IdentityName `
        --resource-group $ResourceGroup --issuer "https://token.actions.githubusercontent.com" `
        --subject $subject --audiences "api://AzureADTokenExchange" -o none
    Write-Host "Créé : $credName ($subject)"
}

Write-Step "Rôle Contributor de l'identité, limité à $ResourceGroup"
$existing = Invoke-Az role assignment list --assignee $identity.principalId --role Contributor --scope $rgId -o json | ConvertFrom-Json
if (-not $existing) {
    # L'identité vient d'être créée : sa réplication dans Entra ID peut prendre quelques secondes.
    $done = $false
    for ($i = 1; $i -le 6 -and -not $done; $i++) {
        if (Test-Az role assignment create --assignee-object-id $identity.principalId --assignee-principal-type ServicePrincipal --role Contributor --scope $rgId) {
            $done = $true
        } else {
            Start-Sleep -Seconds (10 * $i)
        }
    }
    if (-not $done) { throw "Attribution du rôle impossible ; relancer le script dans une minute." }
}
Write-Host "OK"

Write-Step "Budget mensuel de $BudgetAmount (devise de facturation) sur $ResourceGroup"
$start = (Get-Date -Day 1).ToString("yyyy-MM-01")
$notifications = @{}
foreach ($t in 50, 80, 100) {
    $notifications["actual$t"] = @{
        enabled = $true; operator = "GreaterThanOrEqualTo"; threshold = $t
        thresholdType = "Actual"; contactEmails = @($AlertEmail)
    }
}
$budget = @{
    properties = @{
        category = "Cost"; amount = $BudgetAmount; timeGrain = "Monthly"
        timePeriod = @{ startDate = $start }
        notifications = $notifications
    }
}
$bodyFile = New-TemporaryFile
try {
    # UTF-8 sans BOM, lisible par az quelle que soit la version de PowerShell.
    [System.IO.File]::WriteAllText($bodyFile.FullName, ($budget | ConvertTo-Json -Depth 6), (New-Object System.Text.UTF8Encoding $false))
    Invoke-Az rest --method put `
        --url "https://management.azure.com$rgId/providers/Microsoft.Consumption/budgets/budget-singularai?api-version=2023-05-01" `
        --body "@$($bodyFile.FullName)" -o none
} finally {
    Remove-Item $bodyFile -ErrorAction SilentlyContinue
}
Write-Host "OK (un budget alerte mais n'arrête pas les dépenses)"

# ---------------------------------------------------------------------------------------------
Write-Step "À reporter dans GitHub (identifiants, pas des secrets)"
Write-Host "Dépôt $GitHubRepo > Settings > Secrets and variables > Actions > Variables :"
Write-Host "  AZURE_CLIENT_ID       = $($identity.clientId)"
Write-Host "  AZURE_TENANT_ID       = $tenantId"
Write-Host "  AZURE_SUBSCRIPTION_ID = $SubscriptionId"
Write-Host "  AZURE_RESOURCE_GROUP  = $ResourceGroup"
Write-Host "  AZURE_LOCATION        = $Location"
Write-Host "Puis Settings > Environments : créer $($GitHubEnvironments -join ' et ') ; sur azure-infra, cocher « Required reviewers » avec ton compte."
Write-Host "Vérification : Actions > « Azure : test de connexion » > Run workflow."
