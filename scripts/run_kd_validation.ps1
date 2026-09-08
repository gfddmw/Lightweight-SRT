param(
    [int]$BaselinePid = 31652
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$baselineWorkDir = 'work_dir/KD_validation_seed42_ctc'
$kdWorkDir = 'work_dir/KD_validation_seed42_kd03_fixed'
$orchestratorLog = Join-Path $kdWorkDir 'orchestrator.events.log'

New-Item -ItemType Directory -Force -Path $kdWorkDir | Out-Null

function Write-Event([string]$Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Add-Content -LiteralPath $orchestratorLog -Value $line -Encoding UTF8
    Write-Output $line
}

Write-Event "Waiting for baseline PID $BaselinePid."
$baselineProcess = Get-Process -Id $BaselinePid -ErrorAction SilentlyContinue
if ($null -ne $baselineProcess) {
    Wait-Process -Id $BaselinePid
}

$baselineBest = Join-Path $baselineWorkDir 'best_model.pt'
if (-not (Test-Path -LiteralPath $baselineBest)) {
    throw "Baseline process ended but $baselineBest does not exist."
}

Write-Event 'Baseline finished; starting KD training.'
& python -u src/student_model/train_cslt.py `
    --work_dir $kdWorkDir `
    --load_weights work_dir/recognition/wlasl2000/refine_v4_from_37/epoch50_model.pt `
    --kd_weight 0.3 `
    --kd_temperature 5 `
    --batch_size 4 `
    --accumulation_steps 8 `
    --epochs 10 `
    --lr 1e-4 `
    --num_workers 2 `
    --seed 42 `
    --fp16
if ($LASTEXITCODE -ne 0) {
    throw "KD training failed with exit code $LASTEXITCODE."
}

$kdBest = Join-Path $kdWorkDir 'best_model.pt'
if (-not (Test-Path -LiteralPath $kdBest)) {
    throw "KD training exited successfully but $kdBest does not exist."
}

Write-Event 'KD training finished; evaluating baseline on dev.'
& python -u src/student_model/evaluate_cslt.py `
    --work_dir $baselineWorkDir `
    --subset dev `
    --batch_size 8 `
    --num_workers 0 `
    --fp16
if ($LASTEXITCODE -ne 0) {
    throw "Baseline evaluation failed with exit code $LASTEXITCODE."
}

Write-Event 'Baseline evaluation finished; evaluating KD model on dev.'
& python -u src/student_model/evaluate_cslt.py `
    --work_dir $kdWorkDir `
    --subset dev `
    --batch_size 8 `
    --num_workers 0 `
    --fp16
if ($LASTEXITCODE -ne 0) {
    throw "KD evaluation failed with exit code $LASTEXITCODE."
}

Write-Event 'Controlled KD validation pipeline completed.'
