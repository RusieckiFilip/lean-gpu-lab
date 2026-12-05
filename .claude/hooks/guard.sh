#!/usr/bin/env bash
# PostToolUse hook for Claude Code: reports changes that this session must not make on its own.
#
# The deny and ask rules in .claude/settings.json stop Claude's file tools, and the redirections and
# `tee` targets of Bash commands that Claude Code can analyze. A script or a program that writes a
# file itself gets past them, so this hook reads `git status` after every command and every edit.
#
# Protected paths: harness/ (the judge, harness/README.md), docs/project-description.md (the owner's
# document), integration/LLAMA_CPP_COMMIT (the pin), and the rules and hooks that limit this
# session: .claude/settings.json, .claude/hooks/, githooks/.
# Results: a committed file under results/ must not change, move or disappear; a new run goes to a
# new file (results/README.md). New and not yet committed results are free.
#
# While such a change is not committed, the hook reports it after every tool call. That is on
# purpose: the owner either commits the change he asked for, or decides that it is reverted.
#
# Exit 2: the message goes to Claude; the tool has already run. Exit 0: nothing to report.
# Test: .claude/hooks/selftest.sh
set -uo pipefail
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0
top="$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
cd "$top" || exit 0

protected='^(harness/|docs/project-description\.md$|integration/LLAMA_CPP_COMMIT$|\.claude/settings\.json$|\.claude/hooks/|githooks/)'
changed=()
evidence=()
while IFS= read -r -d '' entry; do
    xy="${entry:0:2}"
    path="${entry:3}"
    orig=""
    if [[ "$xy" == R* || "$xy" == C* ]]; then
        IFS= read -r -d '' orig || true      # -z format: "XY new\0old\0"
    fi
    for p in "$path" "$orig"; do
        if [ -n "$p" ] && [[ "$p" =~ $protected ]]; then
            changed+=("$xy $p")
        fi
    done
    if [[ "$path" == results/* || "$orig" == results/* ]]; then
        case "${xy:0:1}" in
            '?'|A|C) ;;                      # untracked, newly added or a copy: no committed file changed
            *) [[ "$xy" =~ [MDRTU] ]] && evidence+=("$xy ${orig:+$orig -> }$path") ;;
        esac
    fi
done < <(git status --porcelain=v1 -z --untracked-files=all 2>/dev/null)

print_list() {  # at most 20 lines, then a count
    local n=0 line
    for line in "$@"; do
        n=$((n + 1))
        [ "$n" -le 20 ] && printf '    %s\n' "$line"
    done
    [ "$n" -gt 20 ] && printf '    ... and %d more\n' "$((n - 20))"
    return 0
}

status=0
if [ "${#changed[@]}" -gt 0 ]; then
    {
        echo "guard: changes in protected paths (CLAUDE.md; .claude/hooks/guard.sh):"
        print_list "${changed[@]}"
        echo "Do not revert them on your own and do not carry on as if nothing happened. Tell the owner."
        echo "If he asked for the change, show him 'git diff' and let him commit it; if he did not, ask"
        echo "him whether to revert it."
    } >&2
    status=2
fi
if [ "${#evidence[@]}" -gt 0 ]; then
    {
        echo "guard: committed results were changed, moved or deleted:"
        print_list "${evidence[@]}"
        echo "Results are only added (results/README.md): a new run goes to a new file. Ask the owner"
        echo "before you restore, overwrite or delete a committed result."
    } >&2
    status=2
fi
exit "$status"
