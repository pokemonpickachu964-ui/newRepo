<#
.SYNOPSIS
    Runs every automated test suite (Python and C#/.NET).
.DESCRIPTION
    The Python suites run anywhere Python 3.10+ and pytest are installed.
    The C# suites run only where the .NET 8 SDK is present; if it is missing the
    script says so plainly instead of pretending the tests passed.
.PARAMETER SkipDotnet
    Run only the Python tests.
.PARAMETER SkipPython
    Run only the .NET tests.
#>
param(
    [switch]$SkipDotnet,
    [switch]$SkipPython,
    [string]$Python = "python"
)

$ErrorActionPreference = "Continue"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot
$failed = 0

Write-Host "8 Ball Pool Vision Assistant - automated tests" -ForegroundColor Cyan

if (-not $SkipPython) {
    Write-Host "`n--- Python tests (physics, trajectory, vision, integration) ---" -ForegroundColor Yellow
    & $Python -m pytest (Join-Path $AppRoot "Tests") -q -p no:cacheprovider
    if ($LASTEXITCODE -ne 0) { $failed++ ; Write-Host "Python tests FAILED" -ForegroundColor Red }
    else { Write-Host "Python tests passed" -ForegroundColor Green }
}

if (-not $SkipDotnet) {
    $dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
    if (-not $dotnet) {
        Write-Host "`n--- C#/.NET tests ---" -ForegroundColor Yellow
        Write-Warning "The .NET SDK is not installed on this machine, so the C# tests were NOT run. Install .NET 8 SDK and re-run."
    } else {
        Write-Host "`n--- C#/.NET tests (physics, trajectory, integration) ---" -ForegroundColor Yellow
        & dotnet test (Join-Path $AppRoot "Tests\PhysicsTests\PhysicsTests.csproj") --nologo
        if ($LASTEXITCODE -ne 0) { $failed++ }
        & dotnet test (Join-Path $AppRoot "Tests\IntegrationTests\IntegrationTests.csproj") --nologo
        if ($LASTEXITCODE -ne 0) { $failed++ }
        if ($failed -eq 0) { Write-Host "C# tests passed" -ForegroundColor Green }
    }
}

Write-Host ""
if ($failed -eq 0) { Write-Host "All executed test suites passed." -ForegroundColor Green; exit 0 }
else { Write-Host "$failed test suite(s) failed." -ForegroundColor Red; exit 1 }
