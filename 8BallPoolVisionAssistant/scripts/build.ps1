<#
.SYNOPSIS
    Restores and builds the 8 Ball Pool Vision Assistant solution.
.DESCRIPTION
    Requires the .NET 8 SDK on Windows. WPF is Windows-only, so the desktop
    application cannot be built on Linux or macOS.
.PARAMETER Configuration
    Debug (default) or Release.
#>
param(
    [ValidateSet("Debug", "Release")] [string]$Configuration = "Debug",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot

Write-Host "8 Ball Pool Vision Assistant - build ($Configuration)" -ForegroundColor Cyan

$dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
if (-not $dotnet) {
    Write-Error @"
The .NET SDK was not found on PATH.
Install the .NET 8 SDK from https://dotnet.microsoft.com/download/dotnet/8.0
then re-run this script. WPF requires Windows.
"@
    exit 1
}
Write-Host ("dotnet SDK: " + (& dotnet --version))

$solution = Join-Path $AppRoot "8BallPoolVisionAssistant.sln"
if (-not (Test-Path $solution)) { Write-Error "Solution not found: $solution"; exit 1 }

if ($Clean) {
    Write-Host "Cleaning previous build output..." -ForegroundColor Yellow
    & dotnet clean $solution -c $Configuration | Out-Null
}

Write-Host "Restoring packages..." -ForegroundColor Yellow
& dotnet restore $solution
if ($LASTEXITCODE -ne 0) { Write-Error "Package restore failed."; exit 1 }

Write-Host "Building..." -ForegroundColor Yellow
& dotnet build $solution -c $Configuration --no-restore -p:Platform=x64
if ($LASTEXITCODE -ne 0) {
    Write-Warning "x64 build failed; retrying with AnyCPU."
    & dotnet build $solution -c $Configuration --no-restore -p:Platform="Any CPU"
    if ($LASTEXITCODE -ne 0) { Write-Error "Build failed. See the errors above."; exit 1 }
}

$exe = Get-ChildItem -Path (Join-Path $AppRoot "DesktopApp\bin") -Filter "PoolVision.Desktop.exe" -Recurse |
       Select-Object -First 1
if ($exe) { Write-Host "`nBuilt: $($exe.FullName)" -ForegroundColor Green }
Write-Host "Next: .\scripts\run.ps1   or   .\scripts\run_tests.ps1" -ForegroundColor Green
