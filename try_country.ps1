<#
.SYNOPSIS
    Download one Sen4Map country, prepare it, run inference, delete the raw file.

.EXAMPLE
    .\try_country.ps1 Slovenia
    .\try_country.ps1 Estonia -Taxonomy lu -Template Generic_SATGeneric
    .\try_country.ps1 Ireland -KeepRaw
#>
param(
    [Parameter(Mandatory = $true)][string]$Country,
    [string]$Taxonomy = "lc",
    [string]$Template = "class_names",
    [int]$Workers = 6,
    [switch]$KeepRaw
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$raw      = "data\raw\$Country.h5"
$prepared = "data/prepared/${Country}_1x1.h5"
$url      = "https://datapub.fz-juelich.de/sen4map/country-wise/$Country.h5"

function Invoke-Tsc { docker run --rm -v "${PWD}:/work" -w /work tsclip-cpu @args }

# ── preflight ────────────────────────────────────────────────────────────────
docker info *> $null
if ($LASTEXITCODE -ne 0) { throw "Docker Desktop is not running. Start it and retry." }
if (-not (docker images -q tsclip-cpu)) { throw "Image 'tsclip-cpu' not found. See docs/TRY_IT.md step 0." }

New-Item -ItemType Directory -Force -Path data\raw, data\prepared | Out-Null

# ── size check ───────────────────────────────────────────────────────────────
$head  = Invoke-WebRequest -Uri $url -Method Head -UseBasicParsing
$bytes = [int64]$head.Headers['Content-Length']
$gb    = [math]::Round($bytes / 1GB, 2)
$free  = [math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB, 1)

Write-Host "`n$Country.h5 is $gb GB; $free GB free on $((Get-Location).Drive.Name):" -ForegroundColor Cyan
if ($free -lt ($gb * 1.3)) { throw "Not enough free space (want ~$([math]::Round($gb*1.3,1)) GB)." }

# ── 1. download ──────────────────────────────────────────────────────────────
if (Test-Path $raw) {
    Write-Host "[1/3] $raw already present, skipping download" -ForegroundColor Yellow
} else {
    Write-Host "[1/3] downloading $gb GB ..." -ForegroundColor Green
    curl.exe -L --progress-bar -o $raw $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed." }
}

# ── 2. prepare ───────────────────────────────────────────────────────────────
Write-Host "`n[2/3] preparing (cloud mask -> monthly median -> centre pixel) ..." -ForegroundColor Green
Invoke-Tsc python experiments/europe/prepare_sen4map.py `
    --input "data/raw/$Country.h5" --output $prepared --workers $Workers --overwrite
if ($LASTEXITCODE -ne 0) { throw "Preparation failed." }

$smallMB = [math]::Round((Get-Item ($prepared -replace '/', '\')).Length / 1MB, 2)
Write-Host ("     {0} GB raw  ->  {1} MB prepared" -f $gb, $smallMB) -ForegroundColor Cyan

if (-not $KeepRaw) {
    Remove-Item $raw
    Write-Host "     removed $raw (reclaimed $gb GB)" -ForegroundColor Cyan
}

# ── 3. infer ─────────────────────────────────────────────────────────────────
Write-Host "`n[3/3] zero-shot inference ..." -ForegroundColor Green
Invoke-Tsc python experiments/europe/infer.py `
    --input $prepared --taxonomy $Taxonomy --template $Template `
    --num-workers 0 --tag "${Country}_${Taxonomy}"

Write-Host "`nDone. See outputs\predictions_${Country}_${Taxonomy}.csv" -ForegroundColor Green
Write-Host "Try a prompt sweep:  docker run --rm -v `"`${PWD}:/work`" -w /work tsclip-cpu ``"
Write-Host "    python experiments/europe/sweep.py --input $prepared --taxonomy $Taxonomy"
