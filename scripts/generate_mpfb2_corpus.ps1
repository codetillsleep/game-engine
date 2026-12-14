param(
    [int]$Count = 120,
    [int]$Seed = 42,
    [string]$OutputDir = "data/real_rig_corpus",
    [string]$RigType = "game_engine",
    [string]$BlenderExe = "",
    [switch]$InstallMpfb,
    [switch]$Overwrite,
    [switch]$Train
)

$ErrorActionPreference = "Stop"

function Resolve-BlenderExe {
    param([string]$ExplicitPath)

    if ($ExplicitPath -and (Test-Path $ExplicitPath)) {
        return (Resolve-Path $ExplicitPath).Path
    }

    $cmd = Get-Command blender -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }

    $candidates = @(
        "C:\Program Files\Blender Foundation\Blender*\blender.exe",
        "$env:LOCALAPPDATA\Programs\Blender Foundation\Blender*\blender.exe",
        "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
        "D:\SteamLibrary\steamapps\common\Blender\blender.exe"
    )
    $matches = @()
    foreach ($pattern in $candidates) {
        $matches += Get-Item $pattern -ErrorAction SilentlyContinue
    }
    if ($matches.Count -gt 0) {
        $latest = $matches | Sort-Object FullName -Descending | Select-Object -First 1
        return $latest.FullName
    }
    return $null
}

$blender = Resolve-BlenderExe -ExplicitPath $BlenderExe
if (-not $blender) {
    Write-Host "ERROR: Blender 4.2+ LTS was not found on this machine." -ForegroundColor Red
    Write-Host "Install it free with:" -ForegroundColor Yellow
    Write-Host "  winget install BlenderFoundation.Blender"
    Write-Host "or download from https://www.blender.org/download/"
    exit 1
}

Write-Host "Using Blender: $blender" -ForegroundColor Cyan

if ($InstallMpfb) {
    Write-Host "Installing/enabling MPFB extension from extensions.blender.org..." -ForegroundColor Cyan
    & $blender --online-mode --command extension install mpfb --enable
    if ($LASTEXITCODE -ne 0) {
        Write-Host "WARNING: Automatic CLI extension install failed." -ForegroundColor Yellow
        Write-Host "Open Blender UI -> Edit -> Preferences -> Get Extensions -> search 'MPFB' -> Install." -ForegroundColor Yellow
        exit $LASTEXITCODE
    }
}

Write-Host "Generating $Count CC0-1.0 MPFB2 characters into $OutputDir..." -ForegroundColor Cyan
$blenderArgs = @(
    "--background",
    "--python-exit-code", "1",
    "--python", "workers/blender/scripts/v1/generate_mpfb2_corpus.py",
    "--",
    "--output-dir", $OutputDir,
    "--count", "$Count",
    "--seed", "$Seed",
    "--rig-type", $RigType
)
if ($Overwrite) {
    $blenderArgs += "--overwrite"
}
& $blender @blenderArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$venvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "WARNING: .venv python not found at $venvPython; skipping canonical corpus audit." -ForegroundColor Yellow
    exit 0
}

Write-Host "Auditing corpus license gate and H-Core canonicalization..." -ForegroundColor Cyan
& $venvPython -c "import json; from pathlib import Path; from ml.dataset.rig_corpus import discover_rig_corpus_records, load_and_canonicalize_rig_corpus; d = Path(r'$OutputDir'); recs = discover_rig_corpus_records(d); rep = load_and_canonicalize_rig_corpus(recs); print(json.dumps({'discovered': len(recs), 'accepted': rep.accepted_count, 'rejected': rep.rejected_count, 'rejection_reasons': rep.rejection_reasons, 'split_counts': rep.split_counts}, indent=2))"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Train) {
    Write-Host "Launching RTX 3050 CUDA training pipeline..." -ForegroundColor Green
    & $venvPython -m ml.training.train_real_rig_suite `
        --corpus-dir $OutputDir `
        --output-dir "ml/runs/real_rig_v1" `
        --device cuda `
        --batch-size 16 `
        --model-points 2048 `
        --max-skin-verts 4096 `
        --joint-epochs 80 `
        --roll-epochs 60 `
        --skin-epochs 60 `
        --model-version "0.1.0-real"
    exit $LASTEXITCODE
}
