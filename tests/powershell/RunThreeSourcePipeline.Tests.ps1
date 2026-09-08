$scriptPath = Join-Path `
    $PSScriptRoot `
    '..\..\scripts\run_three_source_checkpoints_from_wlasl40_20260728.ps1'

Describe 'Three-source training pipeline native logging' {
    It 'does not merge native stderr into the terminating PowerShell error stream' {
        $source = [System.IO.File]::ReadAllText(
            (Resolve-Path -LiteralPath $scriptPath)
        )

        $source | Should Not Match '& \$Python @arguments 2>&1 \|'
        $source | Should Match '& \$Python @arguments \|'
    }

    It 'evaluates dev WER after every epoch for all three source stages' {
        $source = [System.IO.File]::ReadAllText(
            (Resolve-Path -LiteralPath $scriptPath)
        )
        $perEpochIntervals = [regex]::Matches(
            $source,
            "'--eval_interval', '1'"
        )

        $perEpochIntervals.Count | Should Be 3
        $source | Should Not Match "'--eval_interval', '(0|2|10)'"
    }
}

Describe 'Three-source training pipeline WLASL initialization' {
    It 'uses the recovered WLASL best checkpoint and fresh output directories' {
        $source = [System.IO.File]::ReadAllText(
            (Resolve-Path -LiteralPath $scriptPath)
        )

        $source | Should Match 'refine_from_top1_37_37_seed42_20260728/best_model_by_top1\.pt'
        $source | Should Match 'KD_three_sources_from_wlasl_best_38_62_20260729'
        $source | Should Match 'KD_logits003_epoch20_from_wlasl_best_38_62_20260729/seed42'
        $source | Should Match 'KD_wlasl_hint_from_wlasl_best_38_62_20260729/seed42_logit003_hint004_sp5'
        $source | Should Match 'KD_auxctc_from_wlasl_best_38_62_20260729/seed42_aux010'

        $source | Should Not Match 'refine_v4_from_37/epoch40_model\.pt'
        $source | Should Not Match 'KD_three_sources_from_wlasl40_20260728'
    }
}
