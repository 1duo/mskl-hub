# Assemble a Hub-shaped variant from the artifacts that already run on this
# machine. This is the bridge that lets the Hub package be validated on the
# device *today*, before the Mojo cross-toolchain is available on Windows.
#
# The skel keeps the name it was *signed* as. A Windows catalog covers the exact
# image name, and `libhexmo.cat` covers `libhexmo_skel.so`; renaming the pair
# without re-signing is an AEE_EUNABLETOLOAD at open time. `mskl_hub` derives the
# FastRPC interface from the filename, so both names work.
#
# usage: pwsh -File stage_variant.ps1 [-Out build/sdk-v73]
param(
    [string]$Out = "$PSScriptRoot/../build/sdk-v73",
    [string]$Hexmo = "C:\Users\yuduow\Work\hexmo-mskl-latest",
    [string]$Deployed = "C:\Users\Public\hexmo\models\qwen3_5_0_8b\skel",
    [string]$Weights = "C:\Users\yuduow\Work\hexmo-mskl-latest\hexmo\weights\qwen3_5_0_8b",
    [string]$Gen = "C:\Users\yuduow\Work\hexmo-mskl-latest\hexmo\gen\qwen3_5_0_8b"
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null

Copy-Item "$Deployed\libhexmo_skel.so" "$Out\libhexmo_skel.so" -Force
Copy-Item "$Deployed\libhexmo.cat" "$Out\libhexmo.cat" -Force

New-Item -ItemType Directory -Force "$Out\mskl_gen" | Out-Null
Copy-Item "$Gen\model_gen.h" "$Out\mskl_gen\model_gen.h" -Force

python "$PSScriptRoot\stage_plan.py" "$Gen\model_gen.json" "$Weights\layout.bin" "$Out\mskl_gen\model_gen.json" $Hexmo
if ($LASTEXITCODE -ne 0) { throw 'stage_plan failed' }

Get-ChildItem $Out | Select-Object Name, Length
