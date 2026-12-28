param(
    [Parameter(Mandatory)][string]$Run,
    [ValidateRange(0, 40)][int]$Epochs = 0,
    [ValidateRange(0, 128)][int]$Dim = 0,
    [ValidateRange(0, 128)][int]$Alpha = 0,
    [ValidateRange(0, 28)][int]$Swap = 16,
    [ValidatePattern("^[A-Za-z0-9_-]+$")][string]$Name = "anima_prodigy",
    [string]$ConfigPath = "",
    [switch]$AllowAdditionalRun
)

$ErrorActionPreference = 'Stop'
$skillRoot = Split-Path -Parent $PSScriptRoot

$cfgFile = if ($ConfigPath) { $ConfigPath } elseif ($env:MIGRATION_CONFIG) { $env:MIGRATION_CONFIG } else { Join-Path $skillRoot 'config.json' }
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
if ($ConfigPath) { $pyArgs += @('--config', $ConfigPath) }
if ($AllowAdditionalRun) { $pyArgs += '--allow-additional-run' }

& $py @pyArgs
exit $LASTEXITCODE
