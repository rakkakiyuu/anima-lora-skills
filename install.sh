#!/usr/bin/env bash
set -euo pipefail

TARGET="all"
MODE="link"
FORCE=0

usage() {
  cat <<'EOF'
Usage: ./install.sh [--target antigravity|codex|claude|all] [--mode link|copy] [--force]

Installs style-lora-training and lora-cross-model-migration into your local Agent Skills directory
and scaffolds a shared root config.json from config.example.json if missing.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="${2:?missing value}"; shift 2 ;;
    --mode)   MODE="${2:?missing value}"; shift 2 ;;
    --force)  FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

[[ "$MODE" == link || "$MODE" == copy ]] || { echo "Invalid mode" >&2; exit 2; }
CODEX_ROOT="${CODEX_HOME:-$HOME/.codex}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILLS_ROOT="$REPO_ROOT/skills"
SKILLS=("style-lora-training" "lora-cross-model-migration")

ROOT_CFG="$REPO_ROOT/config.json"
if [[ ! -f "$ROOT_CFG" && -f "$REPO_ROOT/config.example.json" ]]; then
  cp "$REPO_ROOT/config.example.json" "$ROOT_CFG"
  echo "[config] Created shared config.json from config.example.json -> $ROOT_CFG"
  echo "         Edit config.json once to set your ComfyUI, sd-scripts, and Python paths."
fi

install_into() {
  local label="$1"
  local dest_base="$2"
  mkdir -p "$dest_base"
  for skill in "${SKILLS[@]}"; do
    local src="$SKILLS_ROOT/$skill"
    local dst="$dest_base/$skill"
    if [[ -e "$dst" || -L "$dst" ]]; then
      if [[ "$FORCE" -ne 1 ]]; then
        echo "[skip]   $label/$skill already exists ($dst). Re-run with --force to replace."
        continue
      fi
      local backup="$dst.backup-$(date +%s)-$$"
      [[ ! -e "$backup" && ! -L "$backup" ]] || exit 1
      mv "$dst" "$backup"
      echo "[backup] $backup"
    fi
    if [[ "$MODE" == "link" ]]; then
      ln -s "$src" "$dst"
      echo "[linked] $label/$skill -> $src"
    else
      cp -R "$src" "$dst"
      if [[ -f "$ROOT_CFG" ]]; then
        local pointer="$ROOT_CFG"
        if command -v cygpath >/dev/null; then pointer="$(cygpath -m "$ROOT_CFG")"; fi
        printf '%s\n' "$pointer" > "$dst/.shared-config"
      fi
      echo "[copied] $label/$skill -> $dst"
    fi
  done
}

case "$TARGET" in
  antigravity) install_into "antigravity" "$HOME/.gemini/config/skills" ;;
  codex)       install_into "codex"       "$CODEX_ROOT/skills" ;;
  claude)      install_into "claude"      "$HOME/.claude/skills" ;;
  all)
    install_into "antigravity" "$HOME/.gemini/config/skills"
    [[ -d "$CODEX_ROOT" ]]  && install_into "codex"  "$CODEX_ROOT/skills"  || true
    [[ -d "$HOME/.claude" ]] && install_into "claude" "$HOME/.claude/skills" || true
    ;;
  *) echo "Invalid --target: $TARGET" >&2; exit 2 ;;
esac

echo ""
echo "Done! Next steps:"
echo "  1. Fill in your local paths in: $ROOT_CFG"
echo "  2. Verify environment:"
echo "     python3 -B \"$SKILLS_ROOT/style-lora-training/scripts/preflight.py\" --arch anima"
echo "     python3 -B \"$SKILLS_ROOT/lora-cross-model-migration/scripts/preflight.py\""
