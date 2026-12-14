# One-click: air-combat RL reward fix (v3). Windows Python, no simulator needed.
#
#   cd D:\Fixwing
#   powershell -ExecutionPolicy Bypass -File tools\train_v3_reward_fix.ps1
#
# Options:
#   -SkipSmoke   skip the ~2 min smoke test (tiny training run that only checks the code runs)
#   -Scale 2     train 2x longer than v2 (default 1 = same budget as v2, fair comparison)
#
# Stages: 00 smoke test -> 01 diagnose (no training) -> 02 pure RL v3 (PFSP) -> 03 residual RL v3.
# Expected time at the v2 budget: about 25 minutes. v2 models and results are NOT overwritten.
# Red "NativeCommandError" text in PowerShell 5.1 is just Python warnings; real failures stop
# the script with "FAILED at ...".

param([switch]$SkipSmoke, [double]$Scale = 1.0)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = "1"                                  # live progress in window and log
$env:PYTHONWARNINGS = "ignore::DeprecationWarning,ignore::UserWarning"
$L = ".fixwing-runs\v3-reward-" + (Get-Date -Format "yyyyMMdd-HHmm")
New-Item -ItemType Directory -Force $L | Out-Null
$T = "air_combat_1v1\train_v3_reward_fix.py"

function Run($name, [string[]]$pyArgs) {
    Write-Host "`n===== $name : python $T $($pyArgs -join ' ') =====" -ForegroundColor Cyan
    $t0 = Get-Date
    python $T @pyArgs 2>&1 | Tee-Object "$L\$name.log"
    $code = $LASTEXITCODE
    Write-Host ("[{0}] exit={1}  {2:N1} min" -f $name, $code, ((Get-Date) - $t0).TotalMinutes)
    if ($code -ne 0) { Write-Host "FAILED at $name - stopping. Send $L\$name.log back." -ForegroundColor Red; exit $code }
}

if (-not $SkipSmoke) {
    Run "00a_smoke_pure" @("pure", "--quick")
    Run "00b_smoke_residual" @("residual", "--quick")
}
Run "01_diagnose" @("diagnose")
Run "02_pure_v3" @("pure", "--scale", "$Scale")
Run "03_residual_v3" @("residual", "--scale", "$Scale")

Write-Host "`nAll done. Logs in $L. Outputs:" -ForegroundColor Green
"paper_experiments\rl_v3_diagnose.csv", "paper_experiments\rl_v3_pure_eval.csv",
"paper_experiments\opt1_residual_rl_v3_eval.csv", "air_combat_1v1\policy_1v1_v3_pure_rl.onnx",
"air_combat_1v1\policy_residual_rl_v3_seed10.onnx", "air_combat_1v1\policy_residual_rl_v3_seed20.onnx",
"air_combat_1v1\policy_residual_rl_v3_seed30.onnx" |
    ForEach-Object { "{0,-50} {1}" -f $_, $(if (Test-Path $_) { (Get-Item $_).LastWriteTime } else { "MISSING" }) }
