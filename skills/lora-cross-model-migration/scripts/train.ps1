param(
    [Parameter(Mandatory)][string]$Run,
    [ValidateRange(0, 40)][int]$Epochs = 0,
    [ValidateRange(0, 128)][int]$Dim = 0,
    [ValidateRange(0, 128)][int]$Alpha = 0,
    [ValidateRange(0, 28)][int]$Swap = 16,
    [ValidatePattern("^[A-Za-z0-9_-]+$")][string]$Name = "anima_prodigy",
    [string]$ConfigPath = "",
    [switch]$PlanOnly,
    [switch]$PauseForReview,
    [switch]$AllowAdditionalRun
)

$ErrorActionPreference = 'Stop'
$skillRoot = Split-Path -Parent $PSScriptRoot

$cfgFile = if ($ConfigPath) { $ConfigPath } elseif ($env:MIGRATION_CONFIG) { $env:MIGRATION_CONFIG } else { Join-Path $skillRoot 'config.json' }
if (!$ConfigPath -and !$env:MIGRATION_CONFIG -and !(Test-Path -LiteralPath $cfgFile)) {
    $marker = Join-Path $skillRoot '.shared-config'
    if (Test-Path -LiteralPath $marker) {
        $cfgFile = (Get-Content -LiteralPath $marker -Encoding utf8 -First 1).Trim()
    } else {
        $origin = Get-Item -LiteralPath $skillRoot
        $base = if ($origin.Target) { [string](@($origin.Target)[0]) } else { $skillRoot }
        $parent = Split-Path -Parent $base
        if ((Split-Path -Leaf $parent) -eq 'skills') {
            $cfgFile = Join-Path (Split-Path -Parent $parent) 'config.json'
        }
    }
}
$cfg = $null
if (Test-Path -LiteralPath $cfgFile) {
    $cfg = Get-Content -LiteralPath $cfgFile -Raw -Encoding utf8 | ConvertFrom-Json
} elseif ($ConfigPath) {
    throw "Config file not found: $ConfigPath"
}

function Get-PyCandidate([string]$Key, [string]$EnvName) {
    $envVal = [Environment]::GetEnvironmentVariable($EnvName)
    if ($envVal -and $envVal.Trim() -and !$envVal.Trim().StartsWith('/path/to/')) { return $envVal.Trim() }
    if ($cfg -and ($cfg.PSObject.Properties.Name -contains $Key)) {
        $v = [string]$cfg.$Key
        if ($v -and $v.Trim() -and !$v.Trim().StartsWith('/path/to/')) { return $v.Trim() }
    }
    return ""
}

$py = Get-PyCandidate 'python_train' 'MIGRATION_PYTHON_TRAIN'
if (!$py) { $py = Get-PyCandidate 'python_venv' 'MIGRATION_PYTHON_VENV' }
if (!$py) { $py = 'python' }

$pyArgs = @(
    '-B', (Join-Path $PSScriptRoot 'train.py'),
    $Run,
    '--name', $Name,
    '--epochs', [string]$Epochs,
    '--dim', [string]$Dim,
    '--alpha', [string]$Alpha,
    '--swap', [string]$Swap
)
if ($PauseForReview) { $pyArgs += '--pause-for-review' }
if ($PlanOnly) { $pyArgs += '--plan-only' }
if ($ConfigPath) { $pyArgs += @('--config', $ConfigPath) }
if ($AllowAdditionalRun) { $pyArgs += '--allow-additional-run' }

& $py @pyArgs
exit $LASTEXITCODE
