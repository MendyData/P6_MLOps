<#
.SYNOPSIS
    Démarre le serveur de suivi MLflow du projet, adossé à PostgreSQL.

.DESCRIPTION
    Délègue tout à « python -m src.mlflow_backend serve », qui :
    1. lit MLFLOW_BACKEND_STORE_URI dans le fichier .env (python-dotenv, même lecteur que
       src/config.py) sans jamais l'afficher en clair ;
    2. se connecte à PostgreSQL, crée le schéma MLflow sur une base vide ou vérifie sa révision ;
    3. démarre « mlflow server » sur http://127.0.0.1:5000, artefacts dans mlartifacts/.
       L'URI de la base est transmise au seul processus serveur, par son environnement :
       elle n'apparaît ni dans la ligne de commande ni dans les journaux.
    Interpréteur : celui de l'environnement du projet, choisi comme le fait uv (variable
    UV_PROJECT_ENVIRONMENT si elle est définie, sinon .venv).

.EXAMPLE
    Depuis la racine du projet :
    powershell -ExecutionPolicy Bypass -File scripts\start_mlflow_server.ps1
    Arrêt : Ctrl+C.
#>
[CmdletBinding()]
param()

# « Continue » : sous Windows PowerShell 5.1, « Stop » transformerait en erreur fatale le moindre
# message écrit sur stderr par Python ou MLflow. L'échec est détecté par $LASTEXITCODE.
$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
# Même environnement que uv : le dossier désigné par UV_PROJECT_ENVIRONMENT s'il est défini
# (un chemin relatif part de la racine du projet), sinon .venv, l'emplacement par défaut de uv.
$Environment = if ($env:UV_PROJECT_ENVIRONMENT) { $env:UV_PROJECT_ENVIRONMENT } else { ".venv" }
if (-not [System.IO.Path]::IsPathRooted($Environment)) {
    $Environment = Join-Path $ProjectRoot $Environment
}
$Python = Join-Path $Environment "Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw ("Environnement virtuel introuvable ($Python) : définir UV_PROJECT_ENVIRONMENT si l'environnement " +
        "n'est pas dans .venv, sinon lancer « uv sync --locked » depuis la racine du projet.")
}

Set-Location $ProjectRoot
# Sorties Python en UTF-8 : accents et liens affichés par MLflow, même redirigés vers un fichier.
$env:PYTHONUTF8 = "1"
& $Python -m src.mlflow_backend serve
if ($LASTEXITCODE -ne 0) {
    throw "Le serveur MLflow n'a pas pu démarrer (voir le message ci-dessus)."
}
