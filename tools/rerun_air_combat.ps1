# Rerun the air-combat experiments skipped on 2026-12-11 (RERUN_CHECKLIST step 5 items 4-6
# and the 6.3 / 7.1 videos). Windows Python only; no simulator needed.
#
#   cd D:\Fixwing
#   powershell -ExecutionPolicy Bypass -File tools\rerun_air_combat.ps1
#
# Order matters: residual RL (05f) and the 6.3 video need the PFSP model from 05e;
# the 7.1 video needs the residual models from 05f. Stops at the first failure.

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$L = ".fixwing-runs\rerun-20261211"
New-Item -ItemType Directory -Force $L | Out-Null

$steps = @(
    @("05d_exp2",     "paper_experiments\exp2_air_combat_benchmark.py"),
    @("05e_pfsp",     "air_combat_1v1\train_1v1_v2_pfsp.py"),
    @("05f_residual", "air_combat_1v1\train_residual_rl_3seeds.py")
)
foreach ($s in $steps) {
    $name, $script = $s
    Write-Host "`n===== $name : python $script =====" -ForegroundColor Cyan
    $t0 = Get-Date
    python $script 2>&1 | Tee-Object "$L\$name.log"
    $code = $LASTEXITCODE
    Write-Host ("[{0}] exit={1}  {2:N1} min" -f $name, $code, ((Get-Date) - $t0).TotalMinutes)
    if ($code -ne 0) { Write-Host "FAILED at $name - stopping. Send $L\$name.log back." -ForegroundColor Red; exit $code }
}

# Render only the two missing videos (6.1/6.2/7.2/7.3 were already rendered).
$renders = @(
    @("06c_render6_3", "render_section6_videos", "render_6_3_pure_rl_v2"),
    @("06d_render7_1", "render_section7_videos", "render_7_1_residual_rl")
)
foreach ($r in $renders) {
    $name, $mod, $fn = $r
    Write-Host "`n===== $name : $mod.$fn =====" -ForegroundColor Cyan
    python -c "import sys; sys.path.insert(0, 'paper_experiments'); import $mod as m; m.$fn()" 2>&1 | Tee-Object "$L\$name.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED at $name - stopping." -ForegroundColor Red; exit $LASTEXITCODE }
}

Write-Host "`nAll done. Outputs:" -ForegroundColor Green
"paper_experiments\exp2_combat_table.csv", "paper_experiments\exp2_combat_benchmark.png",
"air_combat_1v1\policy_1v1_v2_pure_rl.onnx", "air_combat_1v1\pfsp_weights.json",
"paper_experiments\rl_v2_100ep_eval.csv", "paper_experiments\opt1_residual_rl_100ep.csv",
"paper_experiments\rl_v2_pure_combat_demo.mp4", "paper_experiments\opt1_residual_rl_demo.mp4" |
    ForEach-Object { "{0,-50} {1}" -f $_, $(if (Test-Path $_) { (Get-Item $_).LastWriteTime } else { "MISSING" }) }
