<#
.SYNOPSIS
    Install anima-lora-skills into Antigravity, Codex, and/or Claude Code on Windows.
.DESCRIPTION
    Links (NTFS Junction, no Administrator rights required) or copies both skills:
      - style-lora-training
      - lora-cross-model-migration
    Also scaffolds a shared root config.json from config.example.json if not present.
.EXAMPLE
    .\install.ps1
    .\install.ps1 -Target all -Mode link
    .\install.ps1 -Target codex -Mode copy -Force
#>
[CmdletBinding()]
param(
    [ValidateSet("antigravity", "codex", "claude", "all")]
    [string]$Target = "all",

    [ValidateSet("link", "copy")]
    [string]$Mode = "link",

    [switch]$Force
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$SkillsRoot = Join-Path $RepoRoot "skills"
$SkillNames = @("style-lora-training", "lora-cross-model-migration")

# 1. Scaffold shared root config.json if missing
$RootCfg = Join-Path $RepoRoot "config.json"
$RootExample = Join-Path $RepoRoot "config.example.json"
if (-not (Test-Path -LiteralPath $RootCfg) -and (Test-Path -LiteralPath $RootExample)) {
    Copy-Item -LiteralPath $RootExample -Destination $RootCfg
    Write-Host "[config] Created shared config.json from config.example.json -> $RootCfg" -ForegroundColor Cyan
    Write-Host "         Edit config.json once to set your ComfyUI, sd-scripts, and Python paths." -ForegroundColor Yellow
}

# 2. Resolve destination skill roots
$CodexRoot = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME ".codex" }
$TargetMap = [ordered]@{
    antigravity = Join-Path $HOME ".gemini\config\skills"
    codex       = Join-Path $CodexRoot "skills"
    claude      = Join-Path $HOME ".claude\skills"
}

$SelectedTargets = if ($Target -eq "all") {
    $TargetMap.Keys | Where-Object {
        $parent = Split-Path -Parent $TargetMap[$_]
        (Test-Path -LiteralPath $parent) -or ($_ -eq "antigravity")
    }
} else {
    @($Target)
}

foreach ($t in $SelectedTargets) {
    $destBase = $TargetMap[$t]
    New-Item -ItemType Directory -Force -Path $destBase | Out-Null

    foreach ($skill in $SkillNames) {
        $src = Join-Path $SkillsRoot $skill
        $dst = Join-Path $destBase $skill

        if (Test-Path -LiteralPath $dst) {
            if (-not $Force) {
                Write-Host "[skip]   $t/$skill already exists ($dst). Re-run with -Force to replace." -ForegroundColor DarkYellow
                continue
            }
            $backup = "$dst.backup-$([guid]::NewGuid().ToString('N'))"
            Rename-Item -LiteralPath $dst -NewName (Split-Path -Leaf $backup) -ErrorAction Stop
            Write-Host "[backup] $backup"
        }

        if ($Mode -eq "link") {
            New-Item -ItemType Junction -Path $dst -Target $src | Out-Null
            Write-Host "[linked] $t/$skill -> $src" -ForegroundColor Green
        } else {
            Copy-Item -LiteralPath $src -Destination $dst -Recurse -Force
            if (Test-Path -LiteralPath $RootCfg) {
                [IO.File]::WriteAllText((Join-Path $dst ".shared-config"), $RootCfg, [Text.UTF8Encoding]::new($false))
            }
            Write-Host "[copied] $t/$skill -> $dst" -ForegroundColor Green
        }
    }
}

Write-Host ""
Write-Host "Done! Next steps:" -ForegroundColor Cyan
Write-Host "  1. Fill in your local paths in: $RootCfg"
Write-Host "  2. Verify environment:"
Write-Host "     python -B `"$SkillsRoot\style-lora-training\scripts\preflight.py`" --arch anima"
Write-Host "     python -B `"$SkillsRoot\lora-cross-model-migration\scripts\preflight.py`""
