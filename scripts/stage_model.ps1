# Stage a second model variant from a deployed build, to prove the composition
# claim: one kernel artifact + several model plans.
#
# The FastRPC interface is part of the URI, so two skels with the same interface
# name cannot both be open at once. They can, however, both be *shipped* in one
# variant: `mskl_hub` opens them one at a time, and a session is per model.
#
# usage: pwsh -File stage_model.ps1 -Model lfm3_1_7b
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Out = "$PSScriptRoot/../build/sdk-v73",
    [string]$Hexmo = "C:\Users\yuduow\Work\hexmo-mskl-latest",
    [string]$ModelsRoot = "C:\Users\Public\hexmo\models"
)
$ErrorActionPreference = 'Stop'
$deployed = Join-Path $ModelsRoot "$Model\skel"
$weights = Join-Path $Hexmo "hexmo\weights\$Model"
$gen = Join-Path $Hexmo "hexmo\gen\$Model"
foreach ($p in @("$deployed\libhexmo_skel.so", "$deployed\libhexmo.cat", "$weights\layout.bin", "$gen\model_gen.json")) {
    if (-not (Test-Path $p)) { throw "missing $p" }
}

$dst = Join-Path $Out "models\$Model"
New-Item -ItemType Directory -Force $dst | Out-Null
Copy-Item "$deployed\libhexmo_skel.so" "$dst\libhexmo_skel.so" -Force
Copy-Item "$deployed\libhexmo.cat" "$dst\libhexmo.cat" -Force
New-Item -ItemType Directory -Force "$dst\mskl_gen" | Out-Null
Copy-Item "$gen\model_gen.h" "$dst\mskl_gen\model_gen.h" -Force
python "$PSScriptRoot\stage_plan.py" "$gen\model_gen.json" "$weights\layout.bin" "$dst\mskl_gen\model_gen.json" $Hexmo
if ($LASTEXITCODE -ne 0) { throw 'stage_plan failed' }
python "$PSScriptRoot\add_model.py" $Out $Model
if ($LASTEXITCODE -ne 0) { throw 'add_model failed' }
