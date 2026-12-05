#!/usr/bin/env bash
# SessionStart hook for Claude Code: prints the state of the GPU, of the llama.cpp clone and of
# this repository. Claude Code adds the text to the context of the session, so the check that
# CLAUDE.md asks for at the start of a session (nvidia-smi) is already done when Claude reads it.
#
# It never fails: a missing or failing tool is reported as such, and the exit status is always 0.
# Test: .claude/hooks/selftest.sh
set -u
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0
if top="$(git rev-parse --show-toplevel 2>/dev/null)"; then cd "$top" || exit 0; fi

echo "== lean-gpu-lab, session start (.claude/hooks/session-start.sh) =="

# GPU. WSL keeps nvidia-smi in /usr/lib/wsl/lib, which is not always on PATH.
smi="$(command -v nvidia-smi 2>/dev/null || true)"
if [ -z "$smi" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then smi=/usr/lib/wsl/lib/nvidia-smi; fi
if [ -n "$smi" ]; then
    out="$(timeout 20 "$smi" --query-gpu=name,driver_version,pstate,temperature.gpu,memory.used,memory.total,power.draw \
        --format=csv,noheader 2>&1)"
    st=$?
    if [ "$st" -eq 0 ] && [ -n "$out" ]; then
        printf '%s\n' "$out" | sed 's/^/gpu:        /'
    else
        echo "gpu:        nvidia-smi failed (exit $st): $(printf '%s' "$out" | head -n 2 | tr '\n' ' ')"
    fi
else
    echo "gpu:        nvidia-smi not found"
fi

if command -v nvcc >/dev/null 2>&1; then
    echo "nvcc:       $(nvcc --version 2>/dev/null | grep -m 1 -o 'release [^ ]*') ($(command -v nvcc))"
else
    echo "nvcc:       not on PATH"
fi

# llama.cpp: the pin and the commit of the clone.
pin="$(grep -v '^#' integration/LLAMA_CPP_COMMIT 2>/dev/null | grep -m 1 -oE '[0-9a-f]{40}' || true)"
if git -C external/llama.cpp rev-parse --git-dir >/dev/null 2>&1; then
    head="$(git -C external/llama.cpp rev-parse HEAD 2>/dev/null || true)"
    if [ -n "$pin" ] && [ "$head" = "$pin" ]; then rel="matches the pin"; else rel="DIFFERS from the pin"; fi
    echo "llama.cpp:  pin ${pin:0:12}, external/llama.cpp at ${head:0:12} ($rel)"
else
    echo "llama.cpp:  pin ${pin:0:12}, external/llama.cpp not cloned yet (docs/project1/01-environment.md, section 3)"
fi

# This repository.
branch="$(git symbolic-ref --short -q HEAD 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo '?')"
mapfile -t st_lines < <(git status --short 2>/dev/null)
echo "repo:       branch $branch, ${#st_lines[@]} changed or untracked paths"
for line in "${st_lines[@]:0:10}"; do echo "            $line"; done
if [ "${#st_lines[@]}" -gt 10 ]; then echo "            ... and $((${#st_lines[@]} - 10)) more"; fi

hp="$(git config --get core.hooksPath 2>/dev/null || true)"
if [ -n "$hp" ] && [ "$(cd "$hp" 2>/dev/null && pwd -P)" = "$(pwd -P)/githooks" ]; then
    echo "git hooks:  active (core.hooksPath=$hp: commit-msg, pre-commit)"
else
    echo "git hooks:  NOT active (core.hooksPath=${hp:-unset}). Ask the owner to run in his terminal:"
    echo "            git config core.hooksPath githooks"
fi
exit 0
