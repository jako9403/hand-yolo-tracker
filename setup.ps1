$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$venvDir = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$requirementsFile = Join-Path $projectRoot "requirements.txt"

function New-ProjectVenv {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        & $pyLauncher.Source -3 -m venv $venvDir
        return
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) {
        & $python.Source -m venv $venvDir
        return
    }

    throw "Python was not found in PATH. Install Python first."
}

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating .venv..." -ForegroundColor Cyan
    New-ProjectVenv
}

Write-Host "Upgrading pip..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip

if (Test-Path $requirementsFile) {
    Write-Host "Installing requirements.txt..." -ForegroundColor Cyan
    & $venvPython -m pip install -r $requirementsFile
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Add packages: .\add-packages.bat <packages>" -ForegroundColor Cyan
Write-Host "Run app:      .\run.bat" -ForegroundColor Cyan
