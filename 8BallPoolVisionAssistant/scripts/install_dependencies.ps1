<#
.SYNOPSIS
    Installs the local Python dependencies used by the vision service.
.DESCRIPTION
    Everything runs locally - no cloud service, no paid API. Python 3.10 or newer
    is required. PyTorch/Ultralytics are OPTIONAL: without them the detector falls
    back to classical OpenCV and reports that in the diagnostics page.
.PARAMETER WithTraining
    Also install torch + ultralytics so a YOLO model can be trained locally.
#>
param(
    [switch]$WithTraining,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$AppRoot = Split-Path -Parent $PSScriptRoot
Set-Location $AppRoot

Write-Host "8 Ball Pool Vision Assistant - dependency installation" -ForegroundColor Cyan
Write-Host "Application folder: $AppRoot"

try {
    $version = & $Python --version 2>&1
    Write-Host "Using $version"
} catch {
    Write-Error "Python was not found. Install Python 3.10+ from python.org and re-run with -Python <path>."
    exit 1
}

Write-Host "`nInstalling core requirements (numpy, opencv-python, mss, pytest)..." -ForegroundColor Yellow
& $Python -m pip install --upgrade pip
& $Python -m pip install -r (Join-Path $AppRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Core installation reported errors. On Linux/WSL you may need --break-system-packages."
}

if ($WithTraining) {
    Write-Host "`nInstalling optional training dependencies (torch, ultralytics)..." -ForegroundColor Yellow
    Write-Host "This can take several minutes and downloads a large package."
    & $Python -m pip install torch torchvision
    & $Python -m pip install ultralytics
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Training dependencies could not be installed. The application still works with the classical detector."
    }
} else {
    Write-Host "`nSkipping torch/ultralytics. Re-run with -WithTraining if you want to train a YOLO model." -ForegroundColor DarkGray
}

Write-Host "`nVerifying the installation..." -ForegroundColor Yellow
& $Python -c "import numpy, cv2; print('numpy', numpy.__version__); print('opencv', cv2.__version__)"
& $Python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "torch not installed (optional)." -ForegroundColor DarkGray }

Write-Host "`nDone. Next: run .\scripts\build.ps1" -ForegroundColor Green
