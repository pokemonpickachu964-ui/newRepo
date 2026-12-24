<#
.SYNOPSIS
    Inspects the supplied ball dataset and converts it into a leakage-safe YOLO dataset.
.DESCRIPTION
    The supplied Roboflow dataset contains ONLY 'ball' and 'collision' boxes. It has no
    pocket, table, boundary or ball-subclass annotations, and its train/valid/test split
    shares source videos between all three splits. This script therefore resplits by
    source video so evaluation is honest, and tells you which annotations are missing.
.PARAMETER DatasetRoot
    Folder that contains train/, valid/ and test/ (the repository root by default).
.PARAMETER Out
    Output folder for the converted YOLO dataset.
.PARAMETER Annotate
    Also launch the interactive pocket/table annotation tool.
#>
param(
    [string]$DatasetRoot = "",
    [string]$Out = "",
    [string]$Python = "python",
    [switch]$Annotate
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot
if ($DatasetRoot -eq "") { $DatasetRoot = Split-Path -Parent $AppRoot }
if ($Out -eq "") { $Out = Join-Path $AppRoot "Dataset\yolo" }

Write-Host "8 Ball Pool Vision Assistant - dataset preparation" -ForegroundColor Cyan
Write-Host "Source dataset: $DatasetRoot"
Write-Host "Output folder : $Out"

Write-Host "`n1) Inspecting the supplied dataset..." -ForegroundColor Yellow
& $Python (Join-Path $AppRoot "Dataset\prepare_dataset.py") "$DatasetRoot"

Write-Host "`n2) Dry run of the leakage-safe YOLO conversion..." -ForegroundColor Yellow
& $Python (Join-Path $AppRoot "scripts\train_model.py") --dataset-root "$DatasetRoot" --out "$Out" --dry-run

$answer = Read-Host "`nConvert the dataset to YOLO format now? (y/N)"
if ($answer -eq "y") {
    & $Python (Join-Path $AppRoot "scripts\train_model.py") --dataset-root "$DatasetRoot" --out "$Out" --convert-only
    Write-Host "Converted dataset written to $Out" -ForegroundColor Green
}

if ($Annotate) {
    Write-Host "`nLaunching the pocket/table annotation tool (the supplied dataset has none)..." -ForegroundColor Yellow
    & $Python (Join-Path $AppRoot "Dataset\annotate_pockets.py")
}

Write-Host "`nSee Documentation\DATASET_VALIDATION.md for what this dataset can and cannot prove." -ForegroundColor DarkGray
