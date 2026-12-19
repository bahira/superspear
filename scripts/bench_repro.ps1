# Reproduce the three hardware benches with fixed seeds, one entry point.
# Usage: scripts/bench_repro.ps1 [-Tasks silu,sigmoid] [-Seeds 1,2,3,4,5]
param(
  [string]$Tasks = "",
  [string]$Seeds = "1,2,3,4,5"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force REPORTS | Out-Null
$subset = if ($Tasks) { $Tasks -split "," } else { @() }

Write-Host "== wall-clock =="
npx tsx scripts/bench-wallclock.ts @subset | Tee-Object REPORTS/bench-wallclock.md
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Write-Host "== fast slots =="
npx tsx scripts/bench-fast-slots.ts --md @subset | Tee-Object REPORTS/bench-fast-slots.md
if ($LASTEXITCODE) { exit $LASTEXITCODE }

Write-Host "== multi-seed =="
$msArgs = @("--seeds=$Seeds")
if ($Tasks) { $msArgs += "--tasks=$Tasks" }
npx tsx scripts/bench-multiseed.ts @msArgs | Tee-Object REPORTS/bench-multiseed.md
exit $LASTEXITCODE
