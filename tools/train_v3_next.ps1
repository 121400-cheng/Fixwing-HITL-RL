# One-click: follow-up experiments after the reward-v3 fix. Windows Python, no simulator needed.
#
#   cd D:\Fixwing
#   powershell -ExecutionPolicy Bypass -File tools\train_v3_next.ps1
#
# Stages (about 1.5-2 hours in total; v2/v3 models and results are NOT overwritten):
#   00 smoke test (~5 min)  toy-size run of every stage, *_smoke outputs, checks the code runs
#   01 eval_big    (~10 min) residual RL v3 vs LeadPursuit, 400 episodes each      (no training)
#   02 pure_seeds  (~25 min) pure RL v3 seeds 43/44 + 400-episode eval of 3 seeds
#   03 grid        (~15 min) Exp 2 with v3 models + harder-scenario screening      (no training)
#   04 hard_train  (~45 min) pure RL v3 x3 seeds + residual RL v3 x3 seeds on hard scenarios
#   05 hard_eval   (~15 min) normal- vs hard-trained vs heuristics on hard scenarios
#   06 render      (~3 min)  6.3 / 7.1 demo videos with the v3 models (new file names)
#
# Options:
#   -SkipSmoke     skip stage 00
#   -From 3        resume from stage 3 (finished models are reused automatically)
# Real failures stop the script with "FAILED at ..."; send that log back.

param([switch]$SkipSmoke, [int]$From = 0)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"                             # Chinese text through the pipe
$env:PYTHONWARNINGS = "ignore::DeprecationWarning,ignore::UserWarning"
$L = ".fixwing-runs\v3-next-" + (Get-Date -Format "yyyyMMdd-HHmm")
New-Item -ItemType Directory -Force $L | Out-Null
$T = "air_combat_1v1\train_v3_next.py"
$tAll = Get-Date

function Run($name, [string[]]$cmd) {
    Write-Host "`n===== $name : python $($cmd -join ' ') =====" -ForegroundColor Cyan
    $t0 = Get-Date
    python @cmd 2>&1 | Tee-Object "$L\$name.log"
    $code = $LASTEXITCODE
    Write-Host ("[{0}] exit={1}  {2:N1} min  (total {3:N0} min)" -f $name, $code,
        ((Get-Date) - $t0).TotalMinutes, ((Get-Date) - $tAll).TotalMinutes)
    if ($code -ne 0) { Write-Host "FAILED at $name - stopping. Send $L\$name.log back." -ForegroundColor Red; exit $code }
}

$stages = @("eval_big", "pure_seeds", "grid", "hard_train", "hard_eval")

if (-not $SkipSmoke -and $From -le 0) {
    foreach ($s in $stages) { Run "00_smoke_$s" @($T, $s, "--quick") }
    Remove-Item "air_combat_1v1\*_smoke.onnx", "paper_experiments\*_smoke.*" -ErrorAction SilentlyContinue
    Write-Host "Smoke test passed, smoke files removed." -ForegroundColor Green
}
for ($i = 0; $i -lt $stages.Count; $i++) {
    if ($i + 1 -ge $From) { Run ("0{0}_{1}" -f ($i + 1), $stages[$i]) @($T, $stages[$i]) }
}

if ($From -le 6) {
    Run "06a_render6_3_v3" @("-c", "import sys; sys.path.insert(0, 'paper_experiments'); import render_section6_videos as m; m.ONNX_V2 = 'air_combat_1v1/policy_1v1_v3_pure_rl.onnx'; m.PURE_RL_TAG = 'v3'; m.render_6_3_pure_rl_v2()")
    Run "06b_render7_1_v3" @("-c", "import sys; sys.path.insert(0, 'paper_experiments'); import render_section7_videos as m; m.ONNX_RES = 'air_combat_1v1/policy_residual_rl_v3_seed10.onnx'; m.RES_TAG = '_v3'; m.render_7_1_residual_rl()")
}

Write-Host "`nAll done in $([int]((Get-Date) - $tAll).TotalMinutes) min. Logs in $L. Outputs:" -ForegroundColor Green
"opt1_residual_rl_v3_400ep.csv", "rl_v3_pure_3seeds_400ep.csv", "exp2_v3_scenario_grid.csv",
"rl_v3_hard_eval.csv", "exp2_v3_scenario_grid.png", "rl_v3_hard_eval.png",
"rl_v3_pure_combat_demo.mp4", "opt1_residual_rl_v3_demo.mp4" |
    ForEach-Object { $p = "paper_experiments\$_"; "{0,-55} {1}" -f $p, $(if (Test-Path $p) { (Get-Item $p).LastWriteTime } else { "MISSING" }) }
