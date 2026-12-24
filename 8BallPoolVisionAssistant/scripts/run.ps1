<#
.SYNOPSIS
    Runs the 8 Ball Pool Vision Assistant desktop application.
.PARAMETER Configuration
    Debug (default) or Release.
.PARAMETER NoBuild
    Skip building before running.
.PARAMETER Python
    Python executable used by the vision service.
#>
param(
    [ValidateSet("Debug", "Release")] [string]$Configuration = "Debug",
    [switch]$NoBuild,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot

if (-not $NoBuild) { & (Join-Path $PSScriptRoot "build.ps1") -Configuration $Configuration }

$exe = Get-ChildItem -Path (Join-Path $AppRoot "DesktopApp\bin") -Filter "PoolVision.Desktop.exe" -Recurse |
       Where-Object { $_.FullName -like "*$Configuration*" } | Select-Object -First 1
if (-not $exe) { Write-Error "Executable not found. Run .\scripts\build.ps1 first."; exit 1 }

if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    Write-Warning "Python '$Python' was not found. The vision service will not start until it is available."
}

Write-Host "Starting $($exe.FullName)" -ForegroundColor Cyan
Write-Host "The vision service is started automatically by the application (screen capture only)."
& $exe.FullName
