param(
    [Parameter(Mandatory=$true)][string]$TrainingDirectory,
    [Parameter(Mandatory=$true)][string]$SelectionDirectory,
    [string]$OutputPrefix = 'output/chinese-t5-full',
    [string]$DeployedDirectory = 'output/chinese-t5-deployed-20261031',
    [int]$GoldDevLimit = 256,
    [string]$RunTag = '20261031',
    [switch]$SkipAndroidCopy,
    [string]$TrainingPython = 'E:\python\python.exe'
)
$ErrorActionPreference = 'Stop'
$repositoryDirectory = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Push-Location -LiteralPath $repositoryDirectory
try {
    $exportPython = Join-Path $repositoryDirectory '.tools/python310/python.exe'
    function Invoke-CheckedPython([string]$Executable, [string[]]$Arguments) {
        & $Executable @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Python stage failed with exit code $LASTEXITCODE" }
    }
    foreach ($beamWidth in @(1,4)) {
        $floatDirectory = "$OutputPrefix-export-float-b$beamWidth-$RunTag"
        $int8Directory = "$OutputPrefix-export-int8-b$beamWidth-$RunTag"
        $common = @('--training-dir',$TrainingDirectory,'--selection-dir',$SelectionDirectory,'--beam-width',"$beamWidth")
        Invoke-CheckedPython $TrainingPython (@('-X','utf8','scripts/deploy/export_chinese_sentence_t5.py') + $common + @('--output-dir',$floatDirectory,'--prepare-fixtures'))
        # Pilot full-Dev experiments established width4 as the float comparison.
        # Keep int8 width1 as a fast alternative and revalidate both on fixed Dev.
        if ($beamWidth -eq 4) {
            Invoke-CheckedPython $exportPython (@('scripts/deploy/export_chinese_sentence_t5.py') + $common + @('--output-dir',$floatDirectory))
            Invoke-CheckedPython $exportPython @('scripts/evaluation/evaluate_chinese_t5_lite_dev.py','--assets-dir',$floatDirectory,'--selection-dir',$SelectionDirectory,'--output-dir',"$OutputPrefix-dev-float-b$beamWidth-$RunTag",'--gold-limit',"$GoldDevLimit")
        }
        Invoke-CheckedPython $exportPython (@('scripts/deploy/export_chinese_sentence_t5.py') + $common + @('--output-dir',$int8Directory,'--fixtures',"$floatDirectory/runtime-parity-fixtures.json",'--quantize'))
        Invoke-CheckedPython $exportPython @('scripts/evaluation/evaluate_chinese_t5_lite_dev.py','--assets-dir',$int8Directory,'--selection-dir',$SelectionDirectory,'--output-dir',"$OutputPrefix-dev-int8-b$beamWidth-$RunTag",'--gold-limit',"$GoldDevLimit")
    }
    Invoke-CheckedPython $TrainingPython @('-X','utf8','scripts/evaluation/rank_chinese_t5_lite_candidates.py','--candidate-reports',
        "$OutputPrefix-dev-int8-b1-$RunTag/evaluation-summary.json", "$OutputPrefix-dev-float-b4-$RunTag/evaluation-summary.json",
        "$OutputPrefix-dev-int8-b4-$RunTag/evaluation-summary.json",'--output-dir',$DeployedDirectory)
    if (-not $SkipAndroidCopy) {
        foreach ($assetName in @('gloss_sentence_small.ptl','gloss_sentence_vocab.json','gloss_sentence_manifest.json')) {
            Copy-Item -LiteralPath (Join-Path $DeployedDirectory $assetName) -Destination (Join-Path 'android/app/src/main/assets' $assetName)
        }
        Copy-Item -LiteralPath (Join-Path $DeployedDirectory 'runtime-parity-fixtures.json') -Destination 'android/app/src/androidTest/assets/runtime-parity-fixtures.json'
    }
    'FINAL_T5_ASSETS_READY'
} finally { Pop-Location }
