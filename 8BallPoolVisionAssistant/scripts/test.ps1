<#
.SYNOPSIS
    Alias for run_tests.ps1 - runs the automated test suites.
#>
param(
    [switch]$SkipDotnet,
    [switch]$SkipPython,
    [string]$Python = "python"
)
& (Join-Path $PSScriptRoot "run_tests.ps1") @PSBoundParameters
exit $LASTEXITCODE
