<#
.SYNOPSIS
    Trains the local YOLO ball detector from the supplied dataset.
.DESCRIPTION
    Training is entirely local - no cloud service and no paid API. The script converts
    the supplied Roboflow dataset into YOLO format with a split grouped by source video
    (the supplied split leaks between train/valid/test and cannot be used for honest
    evaluation), then trains and copies the best weights into VisionEngine\models\weights.
.PARAMETER DatasetRoot
    Folder containing train/, valid/ and test/. Defaults to the repository root.
.PARAMETER Epochs
    Number of training epochs.
.PARAMETER ImgSize
    Training image size.
.PARAMETER DryRun
    Convert and inspect only - do not train.
#>
param(
    [string]$DatasetRoot = "",
    [int]$Epochs = 100,
    [int]$ImgSize = 960,
    [int]$Batch = 8,
    [string]$Out = "",
    [string]$Python = "python",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot
if ($DatasetRoot -eq "") { $DatasetRoot = Split-Path -Parent $AppRoot }
if ($Out -eq "") { $Out = Join-Path $AppRoot "Dataset\yolo" }

Write-Host "8 Ball Pool Vision Assistant - local detector training" -ForegroundColor Cyan

& $Python -c "import ultralytics" 2>$null
if ($LASTEXITCODE -ne 0 -and -not $DryRun) {
    Write-Warning "ultralytics/torch are not installed. Run .\scripts\install_dependencies.ps1 -WithTraining first."
    exit 1
}

$args = @((Join-Path $AppRoot "scripts\train_model.py"), "--dataset-root", $DatasetRoot,
          "--out", $Out, "--epochs", $Epochs, "--imgsz", $ImgSize, "--batch", $Batch)
if ($DryRun) { $args += "--dry-run" }

& $Python @args
if ($LASTEXITCODE -ne 0) { Write-Error "Training/preparation failed."; exit 1 }

if (-not $DryRun) {
    Write-Host "`nWeights copied to VisionEngine\models\weights\ball_detector_best.pt" -ForegroundColor Green
    Write-Host "Restart the application (or press 'Reload model' in Dataset and Model) to use them." -ForegroundColor Green
}
