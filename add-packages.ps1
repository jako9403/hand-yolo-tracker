param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Packages
)

$ErrorActionPreference = "Stop"

if (-not $Packages -or $Packages.Count -eq 0) {
    throw "Usage: .\add-packages.ps1 package1 package2"
}

$projectRoot = $PSScriptRoot
$setupScript = Join-Path $projectRoot "setup.ps1"
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
$requirementsFile = Join-Path $projectRoot "requirements.txt"

& $setupScript

Write-Host "Installing extra packages..." -ForegroundColor Cyan
& $venvPython -m pip install @Packages

Write-Host "Updating requirements.txt..." -ForegroundColor Cyan
& $venvPython -m pip freeze | Set-Content $requirementsFile

Write-Host ""
Write-Host "Installed packages: $($Packages -join ', ')" -ForegroundColor Green
