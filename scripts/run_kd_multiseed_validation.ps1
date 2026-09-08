param(
    [Parameter(Mandatory = $true)]
    [string]$CacheRoot,
    [string]$OutputRoot = 'work_dir/KD_multiseed_corrnet_v2',
    [string]$StudentWeights = 'work_dir/recognition/wlasl2000/refine_v4_from_37/epoch50_model.pt',
    [int[]]$Seeds = @(42, 43, 44),
    [double[]]$KdWeights = @(0.0, 0.03, 0.05, 0.1),
    [int]$Epochs = 10,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$resolvedCache = (Resolve-Path -LiteralPath $CacheRoot).Path
$manifestPath = Join-Path $resolvedCache 'manifest.json'
$gatePath = Join-Path $resolvedCache 'quality_gate.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "Cache manifest is missing: $manifestPath"
}
if (-not (Test-Path -LiteralPath $gatePath -PathType Leaf)) {
    throw "Cache quality gate is missing: $gatePath"
}
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$gate = Get-Content -Raw -LiteralPath $gatePath | ConvertFrom-Json
$manifestHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifestPath).Hash.ToLowerInvariant()
if ($manifest.status -ne 'complete' -or $manifest.subset -ne 'all') {
    throw 'KD matrix requires a complete cache extracted with --subset all.'
}
if (-not $gate.passed -or $gate.gate_type -ne 'full-dev-quality') {
    throw 'KD matrix requires a passed full-dev-quality gate.'
}
if ($gate.manifest_sha256 -ne $manifestHash) {
    throw 'Quality gate does not match the current cache manifest.'
}
if (-not (Test-Path -LiteralPath $StudentWeights -PathType Leaf)) {
    throw "Student initialization weights are missing: $StudentWeights"
}
$matrixPath = Join-Path $OutputRoot 'experiment_matrix.json'
if (Test-Path -LiteralPath $OutputRoot) {
    if (-not $Resume) {
        throw "Output root already exists; pass -Resume to verify and continue: $OutputRoot"
    }
    if (-not (Test-Path -LiteralPath $matrixPath -PathType Leaf)) {
        throw "Cannot resume without experiment matrix: $matrixPath"
    }
    $existingMatrix = Get-Content -Raw -LiteralPath $matrixPath | ConvertFrom-Json
    if ($existingMatrix.cache_manifest_sha256 -ne $manifestHash) {
        throw 'Cannot resume: experiment matrix cache manifest hash differs.'
    }
    if ($existingMatrix.student_weights -ne (Resolve-Path -LiteralPath $StudentWeights).Path) {
        throw 'Cannot resume: student initialization weights differ.'
    }
} else {
    New-Item -ItemType Directory -Path $OutputRoot | Out-Null
    $matrix = [ordered]@{
        created_at = (Get-Date).ToString('o')
        cache_root = $resolvedCache
        cache_manifest_sha256 = $manifestHash
        checkpoint_sha256 = $manifest.checkpoint.sha256
        student_weights = (Resolve-Path -LiteralPath $StudentWeights).Path
        seeds = $Seeds
        kd_weights = $KdWeights
        kd_temperature = 5.0
        kd_exclude_blank = $true
        epochs = $Epochs
    }
    $matrix | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $matrixPath -Encoding UTF8
}

foreach ($seed in $Seeds) {
    foreach ($kdWeight in $KdWeights) {
        $label = if ($kdWeight -eq 0.0) { 'baseline' } else { 'kd_' + $kdWeight.ToString('0.00').Replace('.', '') }
        $runDir = Join-Path $OutputRoot ("seed_{0}_{1}" -f $seed, $label)
        if (Test-Path -LiteralPath $runDir) {
            if (-not $Resume) {
                throw "Run directory already exists; refusing reuse: $runDir"
            }
            $runMetadataPath = Join-Path $runDir 'run_metadata.json'
            $bestModelPath = Join-Path $runDir 'best_model.pt'
            $finalEpoch = Get-ChildItem -LiteralPath $runDir -File -Filter ("epoch_{0}_loss_*.pt" -f $Epochs)
            if (-not (Test-Path -LiteralPath $runMetadataPath -PathType Leaf) -or
                -not (Test-Path -LiteralPath $bestModelPath -PathType Leaf) -or
                $finalEpoch.Count -ne 1) {
                throw "Cannot resume incomplete or ambiguous training run: $runDir"
            }
            $runMetadata = Get-Content -Raw -LiteralPath $runMetadataPath | ConvertFrom-Json
            if ([int]$runMetadata.seed -ne $seed -or
                [double]$runMetadata.kd_weight -ne $kdWeight -or
                $runMetadata.teacher_cache_manifest_sha256 -ne $manifestHash) {
                throw "Cannot resume: run metadata mismatch in $runDir"
            }
            Write-Output "Verified completed training; skipping seed=$seed kd_weight=$kdWeight"
        } else {
            $trainArgs = @(
                '-u', 'src/student_model/train_cslt.py',
                '--work_dir', $runDir,
                '--load_weights', $StudentWeights,
                '--kd_weight', $kdWeight,
                '--kd_temperature', '5',
                '--batch_size', '4',
                '--accumulation_steps', '8',
                '--epochs', $Epochs,
                '--lr', '1e-4',
                '--num_workers', '2',
                '--seed', $seed,
                '--teacher_cache_root', $resolvedCache,
                '--fp16'
            )
            Write-Output "Starting seed=$seed kd_weight=$kdWeight (blank excluded)"
            & python @trainArgs
            if ($LASTEXITCODE -ne 0) {
                throw "Training failed: seed=$seed kd_weight=$kdWeight exit=$LASTEXITCODE"
            }
        }

        foreach ($subset in @('dev', 'test')) {
            & python -u src/student_model/evaluate_cslt.py `
                --work_dir $runDir `
                --subset $subset `
                --batch_size 8 `
                --num_workers 0 `
                --fp16
            if ($LASTEXITCODE -ne 0) {
                throw "Evaluation failed: seed=$seed kd_weight=$kdWeight subset=$subset exit=$LASTEXITCODE"
            }
        }
    }
}

Write-Output "KD multi-seed validation completed: $OutputRoot"
