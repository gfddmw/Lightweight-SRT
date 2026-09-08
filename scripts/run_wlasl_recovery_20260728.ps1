param(
    [string]$Python = 'E:\python\python.exe',
    [int]$Seed = 42,
    [ValidateSet('verify', 'baseline', 'refine', 'all')]
    [string]$Stage = 'all',
    [string]$BaselineWorkDir = 'work_dir\recognition\wlasl2000\multistream_deterministic_seed42',
    [string]$RefineWorkDir = 'work_dir\recognition\wlasl2000\refine_deterministic_seed42'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}

$env:PYTHONHASHSEED = [string]$Seed
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-CheckedPython {
    param([string[]]$PythonArguments)
    & $Python @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with exit code $LASTEXITCODE"
    }
}

if ($Stage -in @('verify', 'all')) {
    Invoke-CheckedPython @(
        '-m', 'pytest',
        'tests\test_wlasl_reproducibility.py',
        'tests\test_wlasl_checkpoint_average.py',
        '-q'
    )
    Invoke-CheckedPython @(
        '-m', 'scripts.verify_wlasl_determinism',
        '--seed', [string]$Seed,
        '--workers', '2',
        '--batches', '3'
    )
}

if ($Stage -in @('baseline', 'all')) {
    Invoke-CheckedPython @(
        '-u', 'src\student_model\distillation\recognition_kd.py',
        '--config', 'configs\student\st_gcn\wlasl2000\multi_stream.yaml',
        '--work_dir', $BaselineWorkDir,
        '--seed', [string]$Seed,
        '--deterministic', 'true',
        '--deterministic_warn_only', 'false',
        '--input_hash_mode', 'full'
    )
}

if ($Stage -in @('refine', 'all')) {
    $BaselineBest = Join-Path $BaselineWorkDir 'best_model_by_top1.pt'
    if (-not (Test-Path -LiteralPath $BaselineBest -PathType Leaf)) {
        throw "Deterministic baseline best checkpoint not found: $BaselineBest"
    }
    Invoke-CheckedPython @(
        '-u', 'src\student_model\distillation\recognition_kd_multistream_hint.py',
        '--config', 'configs\student\st_gcn\wlasl2000\train_multistream_hint.yaml',
        '--weights', $BaselineBest,
        '--work_dir', $RefineWorkDir,
        '--seed', [string]$Seed,
        '--deterministic', 'true',
        '--deterministic_warn_only', 'false',
        '--input_hash_mode', 'full',
        '--save_interval', '1',
        '--eval_interval', '1'
    )
}
