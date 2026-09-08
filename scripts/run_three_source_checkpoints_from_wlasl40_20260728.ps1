param(
    [string]$Python = 'E:\python\python.exe'
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$WlaslWeights = Join-Path `
    $ProjectRoot `
    'work_dir/recognition/wlasl2000/refine_from_top1_37_37_seed42_20260728/best_model_by_top1.pt'
$TeacherCache = Join-Path `
    $ProjectRoot `
    'processed/csl_daily/corrnet_cache_v2_all_20260719'
$PipelineRoot = Join-Path `
    $ProjectRoot `
    'work_dir/KD_three_sources_from_wlasl_best_38_62_20260729'
$PipelineLog = Join-Path $PipelineRoot 'orchestrator.log'

$LogitsRun = Join-Path `
    $ProjectRoot `
    'work_dir/KD_logits003_epoch20_from_wlasl_best_38_62_20260729/seed42'
$HintRun = Join-Path `
    $ProjectRoot `
    'work_dir/KD_wlasl_hint_from_wlasl_best_38_62_20260729/seed42_logit003_hint004_sp5'
$AuxRun = Join-Path `
    $ProjectRoot `
    'work_dir/KD_auxctc_from_wlasl_best_38_62_20260729/seed42_aux010'

New-Item -ItemType Directory -Path $PipelineRoot -Force | Out-Null
Set-Content `
    -LiteralPath (Join-Path $PipelineRoot 'orchestrator.pid') `
    -Value $PID `
    -Encoding ASCII

function Write-PipelineLog {
    param([string]$Message)

    $line = '{0} {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    $line | Tee-Object -FilePath $PipelineLog -Append
}

function Find-ResumeCheckpoint {
    param([string]$RunDir)

    if (-not (Test-Path -LiteralPath $RunDir -PathType Container)) {
        return $null
    }

    $candidates = @()
    $batchCheckpoint = Join-Path $RunDir 'batch_latest.pt'
    if (Test-Path -LiteralPath $batchCheckpoint -PathType Leaf) {
        $candidates += Get-Item -LiteralPath $batchCheckpoint
    }
    $candidates += @(
        Get-ChildItem `
            -LiteralPath $RunDir `
            -Filter 'epoch_*_loss_*.pt' `
            -File `
            -ErrorAction SilentlyContinue
    )

    if ($candidates.Count -eq 0) {
        return $null
    }
    return (
        $candidates |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
    ).FullName
}

function Invoke-TrainingStage {
    param(
        [string]$Name,
        [string]$RunDir,
        [int]$FinalEpoch,
        [string]$ExpectedCheckpoint,
        [string[]]$TrainingArguments
    )

    $completeMarker = Join-Path $RunDir 'stage.complete'
    $expectedPath = Join-Path $RunDir $ExpectedCheckpoint
    $finalEpochPattern = "epoch_${FinalEpoch}_loss_*.pt"
    $finalEpochCheckpoint = @(
        Get-ChildItem `
            -LiteralPath $RunDir `
            -Filter $finalEpochPattern `
            -File `
            -ErrorAction SilentlyContinue
    ) | Select-Object -First 1

    if (
        (Test-Path -LiteralPath $expectedPath -PathType Leaf) -and
        (
            (Test-Path -LiteralPath $completeMarker -PathType Leaf) -or
            $null -ne $finalEpochCheckpoint
        )
    ) {
        if (-not (Test-Path -LiteralPath $completeMarker -PathType Leaf)) {
            Set-Content `
                -LiteralPath $completeMarker `
                -Value (Get-Date -Format 'o') `
                -Encoding ASCII
        }
        Write-PipelineLog "$Name already complete; skipping."
        return
    }

    $resumeCheckpoint = Find-ResumeCheckpoint -RunDir $RunDir
    $initializationArguments = @(
        '--load_weights', $WlaslWeights
    )
    if ($null -ne $resumeCheckpoint) {
        $initializationArguments = @(
            '--resume_checkpoint', $resumeCheckpoint
        )
        Write-PipelineLog "$Name resuming from $resumeCheckpoint"
    }
    else {
        Write-PipelineLog "$Name starting from WLASL best Top-1 38.62%."
    }

    $arguments = @(
        '-u'
        'src/student_model/train_cslt.py'
        '--distillation_recipe'
        'custom'
    ) + $initializationArguments + @(
        '--teacher_cache_root'
        $TeacherCache
        '--work_dir'
        $RunDir
        '--temporal_adapter'
        'legacy'
        '--kd_type'
        'frame'
        '--kd_warmup_epochs'
        '0'
        '--kd_decay_start_epoch'
        '0'
        '--spatial_augment_probability'
        '0'
        '--batch_checkpoint_interval'
        '512'
    ) + $TrainingArguments

    & $Python @arguments |
        Tee-Object -FilePath $PipelineLog -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "$Name failed with exit code $exitCode"
    }
    if (-not (Test-Path -LiteralPath $expectedPath -PathType Leaf)) {
        throw "$Name completed but expected checkpoint is missing: $expectedPath"
    }

    Set-Content `
        -LiteralPath $completeMarker `
        -Value (Get-Date -Format 'o') `
        -Encoding ASCII
    Write-PipelineLog "$Name completed: $expectedPath"
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable is missing: $Python"
}
if (-not (Test-Path -LiteralPath $WlaslWeights -PathType Leaf)) {
    throw "WLASL best checkpoint is missing: $WlaslWeights"
}
foreach ($requiredCacheFile in @('manifest.json', 'quality_gate.json')) {
    $requiredPath = Join-Path $TeacherCache $requiredCacheFile
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Teacher cache file is missing: $requiredPath"
    }
}

Write-PipelineLog "Three-source training pipeline started (PID=$PID)."

Invoke-TrainingStage `
    -Name 'Logits source' `
    -RunDir $LogitsRun `
    -FinalEpoch 20 `
    -ExpectedCheckpoint 'best_model_by_dev_wer.pt' `
    -TrainingArguments @(
        '--kd_weight', '0.03'
        '--kd_temperature', '5'
        '--feature_kd_weight', '0'
        '--aux_ctc_weight', '0'
        '--c2st_weight', '0'
        '--optimizer', 'adam'
        '--weight_decay', '0'
        '--encoder_lr_scale', '1'
        '--lr', '1e-4'
        '--batch_size', '4'
        '--accumulation_steps', '8'
        '--epochs', '20'
        '--eval_interval', '1'
        '--eval_batch_size', '8'
        '--early_stopping_patience', '0'
        '--num_workers', '2'
        '--seed', '42'
        '--fp16'
    )

Invoke-TrainingStage `
    -Name 'WLASL Hint source' `
    -RunDir $HintRun `
    -FinalEpoch 10 `
    -ExpectedCheckpoint 'best_model.pt' `
    -TrainingArguments @(
        '--kd_weight', '0.03'
        '--kd_temperature', '5'
        '--feature_kd_weight', '0.04'
        '--feature_kd_loss', 'wlasl_hint'
        '--feature_kd_adapter_hidden_dim', '1536'
        '--feature_kd_sp_weight', '5'
        '--feature_kd_warmup_epochs', '3'
        '--aux_ctc_weight', '0'
        '--c2st_weight', '0'
        '--optimizer', 'adam'
        '--weight_decay', '0'
        '--encoder_lr_scale', '1'
        '--lr', '1e-4'
        '--batch_size', '4'
        '--accumulation_steps', '8'
        '--epochs', '10'
        '--eval_interval', '1'
        '--early_stopping_patience', '0'
        '--num_workers', '2'
        '--seed', '42'
        '--fp16'
    )

Invoke-TrainingStage `
    -Name 'AuxCTC source' `
    -RunDir $AuxRun `
    -FinalEpoch 10 `
    -ExpectedCheckpoint 'best_model_by_dev_wer.pt' `
    -TrainingArguments @(
        '--kd_weight', '0.03'
        '--kd_temperature', '5'
        '--feature_kd_weight', '0'
        '--aux_ctc_weight', '0.1'
        '--c2st_weight', '0'
        '--optimizer', 'adam'
        '--weight_decay', '0'
        '--encoder_lr_scale', '1'
        '--lr', '1e-4'
        '--lr_scheduler', 'none'
        '--batch_size', '4'
        '--accumulation_steps', '8'
        '--epochs', '10'
        '--eval_interval', '1'
        '--eval_batch_size', '8'
        '--early_stopping_patience', '0'
        '--num_workers', '2'
        '--seed', '42'
        '--fp16'
    )

Set-Content `
    -LiteralPath (Join-Path $PipelineRoot 'pipeline.complete') `
    -Value (Get-Date -Format 'o') `
    -Encoding ASCII
Write-PipelineLog 'All three source checkpoints completed.'
