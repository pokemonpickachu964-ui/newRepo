<#
.SYNOPSIS
    Produces a distributable folder and zip for the desktop application.
.DESCRIPTION
    Publishes the WPF application self-contained for win-x64, copies the Python
    vision engine, dataset tooling, documentation and scripts beside it, and zips
    the result. No network service is involved.
.PARAMETER Runtime
    win-x64 (default) or win-arm64.
#>
param(
    [string]$Runtime = "win-x64",
    [string]$Version = "0.1.0",
    [switch]$FrameworkDependent
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot
$OutRoot = Join-Path $AppRoot "dist"
$Stage = Join-Path $OutRoot "8BallPoolVisionAssistant-$Version"

Write-Host "8 Ball Pool Vision Assistant - packaging v$Version ($Runtime)" -ForegroundColor Cyan

if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    Write-Error "The .NET 8 SDK is required to publish the application. Install it and re-run."
    exit 1
}

if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Path $Stage -Force | Out-Null

$selfContained = if ($FrameworkDependent) { "false" } else { "true" }
Write-Host "Publishing desktop application (self-contained: $selfContained)..." -ForegroundColor Yellow
& dotnet publish (Join-Path $AppRoot "DesktopApp\DesktopApp.csproj") `
    -c Release -r $Runtime --self-contained $selfContained `
    -o (Join-Path $Stage "app") -p:Version=$Version
if ($LASTEXITCODE -ne 0) { Write-Error "Publish failed."; exit 1 }

Write-Host "Copying Python vision engine, dataset tooling, scripts and documentation..." -ForegroundColor Yellow
foreach ($dir in @("VisionEngine", "PhysicsEngine\Physics", "TrajectoryEngine\Prediction",
                   "TrajectoryEngine\shot_analysis.py", "Dataset", "scripts", "Documentation", "config")) {
    $src = Join-Path $AppRoot $dir
    if (Test-Path $src) {
        $dest = Join-Path $Stage $dir
        if ((Get-Item $src).PSIsContainer) { Copy-Item $src $dest -Recurse -Force }
        else { New-Item -ItemType Directory -Path (Split-Path $dest) -Force | Out-Null; Copy-Item $src $dest -Force }
    }
}
Copy-Item (Join-Path $AppRoot "requirements.txt") $Stage -Force
if (Test-Path (Join-Path $AppRoot "README.md")) { Copy-Item (Join-Path $AppRoot "README.md") $Stage -Force }

# weights are optional and can be large - copy only when present
$weights = Join-Path $AppRoot "VisionEngine\models\weights"
if (Test-Path $weights) { Copy-Item $weights (Join-Path $Stage "VisionEngine\models\weights") -Recurse -Force }

$zip = Join-Path $OutRoot "8BallPoolVisionAssistant-$Version-$Runtime.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Write-Host "Creating archive $zip ..." -ForegroundColor Yellow
Compress-Archive -Path (Join-Path $Stage "*") -DestinationPath $zip

Write-Host "`nPackage created:" -ForegroundColor Green
Write-Host "  folder: $Stage"
Write-Host "  archive: $zip"
Write-Host "`nThe target machine still needs Python 3.10+ and 'pip install -r requirements.txt'." -ForegroundColor DarkGray
