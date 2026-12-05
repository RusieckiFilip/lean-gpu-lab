#!/usr/bin/env bash
# Self-test of the hooks: githooks/commit-msg, githooks/pre-commit (with githooks/lean_tokens.py),
# .claude/hooks/guard.sh and .claude/hooks/session-start.sh, plus the hook wiring in
# .claude/settings.json. Everything runs in a temporary git repository with copies of the hooks;
# this repository is only read. Needs bash, git and python3.
#
# Usage: .claude/hooks/selftest.sh     Exit 0 if every case gives the expected result.
set -uo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

pass=0
fail=0
ok()  { pass=$((pass + 1)); echo "PASS  $1"; }
bad() { fail=$((fail + 1)); echo "FAIL  $1"; [ -n "${2:-}" ] && printf '%s\n' "$2" | sed 's/^/      | /'; return 0; }
# expect <name> <expected exit> <actual exit> <output> [<texts the output must contain>] [<text it must not contain>]
# Several required texts go in one argument, one per line. A case checks the reason of a refusal, not
# only the exit status, so that a failure for another reason (say, nothing staged) cannot pass.
expect() {
    local name="$1" want="$2" got="$3" out="$4" has="${5:-}" hasnt="${6:-}" needle
    if [ "$got" != "$want" ]; then bad "$name (exit $got, expected $want)" "$out"; return 0; fi
    while IFS= read -r needle; do
        if [ -n "$needle" ] && ! grep -qF -- "$needle" <<<"$out"; then bad "$name (output lacks: $needle)" "$out"; return 0; fi
    done <<<"$has"
    if [ -n "$hasnt" ] && grep -qF -- "$hasnt" <<<"$out"; then bad "$name (output has: $hasnt)" "$out"; return 0; fi
    ok "$name"
}

# ---------------------------------------------------------------- test repository
t="$work/repo"
mkdir -p "$t"
cd "$t" || exit 1
git init -q -b main
git config user.name selftest
git config user.email selftest@example.invalid
mkdir -p githooks .claude/hooks harness docs/project1 integration lean/Bounds/MMQ results/perf "results/run 1"
cp "$repo"/githooks/commit-msg "$repo"/githooks/pre-commit "$repo"/githooks/lean_tokens.py githooks/
cp "$repo"/.claude/hooks/guard.sh "$repo"/.claude/hooks/session-start.sh .claude/hooks/
cp "$repo"/.claude/settings.json .claude/
cp "$repo"/.gitignore .gitignore
echo "judge" > harness/README.md
echo "owner's document" > docs/project-description.md
echo "notes" > docs/project1/00.md
printf '# pin\n%s\n' 0123456789abcdef0123456789abcdef01234567 > integration/LLAMA_CPP_COMMIT
echo "layout" > results/README.md
echo "run 1" > results/perf/a.log
echo "run 1" > "results/run 1/log.txt"
printf 'theorem ok : True := trivial\n' > lean/Ok.lean
git add -A
git commit -q -m "baseline"
git config core.hooksPath githooks
base="$(git rev-parse HEAD)"
reset_repo() { git reset -q --hard "$base"; git clean -qfdx -e external; }

# ---------------------------------------------------------------- commit-msg
echo "== commit-msg"
msg="$work/msg"
check_msg() {  # check_msg <name> <expected exit> <message>
    printf '%s\n' "$3" > "$msg"
    local out st
    out="$(bash githooks/commit-msg "$msg" 2>&1)"; st=$?
    expect "commit-msg: $1" "$2" "$st" "$out"
}
check_msg "Assisted-by is accepted" 0 $'Fix X\n\nAssisted-by: Claude Code'
check_msg "Co-Authored-By is refused" 1 $'Fix X\n\nCo-Authored-By: Claude <noreply@anthropic.com>'
check_msg "lower case co-authored-by is refused" 1 $'Fix X\n\nco-authored-by: Claude'
check_msg "indented Claude-Session is refused" 1 $'Fix X\n\n  Claude-Session: https://claude.ai/code/x'
check_msg "a mention inside a sentence is accepted" 0 $'Document why we use no Co-Authored-By: lines'

# ---------------------------------------------------------------- pre-commit (real git commit)
echo "== pre-commit and commit-msg through git commit"
try_commit() {  # try_commit <name> <expected exit> <text the output must contain> [<message>]
    local out st
    out="$(git commit -q -m "${4:-test}" 2>&1)"; st=$?
    if [ "$2" -eq 0 ] && [ "$(git rev-parse HEAD)" = "$base" ]; then
        bad "git commit: $1 (no commit was made)" "$out"
    else
        expect "git commit: $1" "$2" "$st" "$out" "$3"
    fi
    reset_repo
}
printf 'theorem t : 1 = 1 := by\n  sorry\n' > lean/T.lean; git add lean/T.lean
try_commit "sorry in a staged file is refused" 1 "lean/T.lean:2: sorry"
mkdir -p lean/Bounds/MMQ; printf 'theorem t : 1 = 1 := by native_decide\n' > lean/Bounds/MMQ/T.lean; git add lean/Bounds/MMQ/T.lean
try_commit "native_decide two directories down is refused" 1 "lean/Bounds/MMQ/T.lean:1: native_decide"
mkdir -p lean/Bounds; printf 'axiom bad : False\n' > lean/Bounds/T.lean; git add lean/Bounds/T.lean
try_commit "axiom declaration is refused" 1 "lean/Bounds/T.lean:1: axiom"
printf 'example : 2 + 2 = 4 := by decide +native\n' > lean/T.lean; git add lean/T.lean
try_commit "decide +native is refused" 1 "lean/T.lean:1: +native"
printf '%s\n' '-- sorry, this is a comment' '/-- doc: no sorry, no native_decide -/' \
    '/- nested /- sorry -/ still a comment -/' 'def s : String := "sorry \"axiom\""' \
    "def c : Char := '\"'" '#print axioms ok' 'theorem t : True := trivial' > lean/T.lean
git add lean/T.lean
try_commit "tokens only in comments, strings and #print axioms are accepted" 0 ""
mkdir -p harness; printf 'theorem t : True := by\n  sorry\n' > harness/Neg.lean; git add harness/Neg.lean
try_commit "a .lean file outside lean/ is not scanned" 0 ""
printf 'theorem t : True := trivial\n' > lean/T.lean; git add lean/T.lean
printf 'theorem t : True := by sorry\n' > lean/T.lean
try_commit "sorry only in the working tree, not staged, is accepted" 0 ""
printf 'theorem t : True := by sorry\n' > lean/T.lean; git add lean/T.lean
printf 'theorem t : True := trivial\n' > lean/T.lean
try_commit "sorry staged but removed in the working tree is refused" 1 "lean/T.lean:1: sorry"
git mv lean/Ok.lean lean/Renamed.lean; printf 'theorem ok : True := by sorry\n' > lean/Renamed.lean; git add lean/Renamed.lean
try_commit "a renamed file with sorry is refused" 1 "lean/Renamed.lean:1: sorry"
echo "x" > docs/project1/00.md; git add docs/project1/00.md
try_commit "Co-Authored-By in a real commit is refused" 1 "commit-msg: refused" $'Update notes\n\nCo-Authored-By: Claude <noreply@anthropic.com>'
echo "x" > docs/project1/00.md; git add docs/project1/00.md
try_commit "a normal commit with Assisted-by goes through" 0 "" $'Update notes\n\nAssisted-by: Claude Code'

# ---------------------------------------------------------------- guard.sh
echo "== guard.sh"
run_guard() {  # run_guard <name> <expected exit> [<text>] [<absent text>]
    local out st
    out="$(CLAUDE_PROJECT_DIR="$t" bash .claude/hooks/guard.sh </dev/null 2>&1)"; st=$?
    expect "guard: $1" "$2" "$st" "$out" "${3:-}" "${4:-}"
    reset_repo
}
run_guard "clean tree" 0
echo "x" >> docs/project1/00.md
run_guard "change outside protected paths" 0
mkdir -p .claude/agents; echo "x" > .claude/agents/reviewer.md
run_guard "new agent file is not protected" 0
echo "x" >> harness/README.md
run_guard "modified harness file" 2 "M harness/README.md"
echo "x" > harness/new.sh
run_guard "new file in harness/" 2 "?? harness/new.sh"
echo "x" >> docs/project-description.md
run_guard "owner's document" 2 "docs/project-description.md"
echo "ffff" > integration/LLAMA_CPP_COMMIT
run_guard "the pin" 2 "integration/LLAMA_CPP_COMMIT"
echo "{}" > .claude/settings.json
run_guard "settings.json" 2 ".claude/settings.json"
echo "x" >> githooks/commit-msg
run_guard "git hook" 2 "githooks/commit-msg"
echo "exit 0" > .claude/hooks/extra.sh
run_guard "new file in .claude/hooks/" 2 ".claude/hooks/extra.sh"
rm harness/README.md
run_guard "deleted harness file" 2 "D harness/README.md"
echo "run 2" > results/perf/b.log
run_guard "new result" 0
echo "run 2" > results/perf/b.log; git add results/perf/b.log
run_guard "new result, staged" 0
echo "run 2" > results/perf/a.log
run_guard "overwritten committed result" 2 "results/perf/a.log"
rm results/perf/a.log
run_guard "deleted committed result" 2 "D results/perf/a.log"
git mv results/perf/a.log results/perf/old.log
run_guard "moved committed result" 2 "results/perf/a.log -> results/perf/old.log"
echo "run 2" > "results/run 1/log.txt"
run_guard "committed result with a space in its path" 2 "results/run 1/log.txt"
echo "x" >> harness/README.md; echo "run 2" > results/perf/a.log
run_guard "both kinds at once" 2 $'changes in protected paths\ncommitted results were changed'
for i in $(seq 1 25); do echo x > "harness/f$i"; done
run_guard "long list is cut after 20 lines" 2 "... and 5 more"
out="$(CLAUDE_PROJECT_DIR="$work" bash .claude/hooks/guard.sh </dev/null 2>&1)"; st=$?
expect "guard: not a git repository" 0 "$st" "$out"

# ---------------------------------------------------------------- session-start.sh
echo "== session-start.sh"
fake="$work/fakebin"
mkdir -p "$fake"
printf '#!/bin/sh\necho "NVIDIA GeForce RTX 5080 Laptop GPU, 595.10, P8, 41, 512 MiB, 16303 MiB, 7.50 W"\n' > "$fake/nvidia-smi"
printf '#!/bin/sh\necho "Cuda compilation tools, release 13.5, V13.5.67"\n' > "$fake/nvcc"
chmod +x "$fake/nvidia-smi" "$fake/nvcc"
run_start() {  # run_start <name> <PATH> <text> [<absent text>]
    local out st
    out="$(PATH="$2" CLAUDE_PROJECT_DIR="$t" bash .claude/hooks/session-start.sh </dev/null 2>&1)"; st=$?
    expect "session-start: $1" 0 "$st" "$out" "$3" "${4:-}"
}
run_start "GPU line from nvidia-smi" "$fake:/usr/bin:/bin" "gpu:        NVIDIA GeForce RTX 5080 Laptop GPU, 595.10, P8"
run_start "nvcc release" "$fake:/usr/bin:/bin" "nvcc:       release 13.5,"
run_start "hooks active" "$fake:/usr/bin:/bin" "git hooks:  active" "NOT active"
git config --unset core.hooksPath
run_start "hooks not active" "$fake:/usr/bin:/bin" "NOT active (core.hooksPath=unset)"
git config core.hooksPath githooks
run_start "llama.cpp not cloned" "$fake:/usr/bin:/bin" "external/llama.cpp not cloned yet"
mkdir -p external/llama.cpp
(cd external/llama.cpp && git init -q && git -c user.name=t -c user.email=t@t commit -q --allow-empty -m pin)
sha="$(git -C external/llama.cpp rev-parse HEAD)"
run_start "clone differs from the pin" "$fake:/usr/bin:/bin" "DIFFERS from the pin"
printf '# pin\n%s\n' "$sha" > integration/LLAMA_CPP_COMMIT
run_start "clone matches the pin" "$fake:/usr/bin:/bin" "(matches the pin)"
run_start "changed paths are listed" "$fake:/usr/bin:/bin" "M integration/LLAMA_CPP_COMMIT"
reset_repo
printf '#!/bin/sh\necho "Failed to initialize NVML: Unknown Error" >&2\nexit 9\n' > "$fake/nvidia-smi"
run_start "failing nvidia-smi is reported, exit 0" "$fake:/usr/bin:/bin" "nvidia-smi failed (exit 9)"
rm "$fake/nvidia-smi"
if [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
    run_start "no nvidia-smi on PATH: WSL fallback is used" "$fake:/usr/bin:/bin" "gpu:" "not found"
else
    run_start "no nvidia-smi at all" "$fake:/usr/bin:/bin" "gpu:        nvidia-smi not found"
fi
out="$(PATH="$fake:/usr/bin:/bin" CLAUDE_PROJECT_DIR="$t" bash .claude/hooks/session-start.sh </dev/null 2>/dev/null | wc -c)"
if [ "$out" -lt 10000 ]; then ok "session-start: output under the 10 000 character cap ($out)"; else bad "session-start: output too long ($out)"; fi

# ---------------------------------------------------------------- wiring in the real repository
echo "== settings.json of this repository"
out="$(python3 - "$repo/.claude/settings.json" <<'EOF' 2>&1
import json, re, sys
s = json.load(open(sys.argv[1]))
cmds = [h["command"] for ev in s["hooks"].values() for m in ev for h in m["hooks"]]
for c in cmds:
    print(re.search(r'\$CLAUDE_PROJECT_DIR/([^"]+)', c).group(1))
EOF
)"; st=$?
expect "settings.json parses and names both hook scripts" 0 "$st" "$out" $'.claude/hooks/guard.sh\n.claude/hooks/session-start.sh'
[ "$st" -eq 0 ] || out=""
for f in $out .claude/hooks/selftest.sh githooks/commit-msg githooks/pre-commit; do
    if [ -x "$repo/$f" ]; then ok "executable: $f"; else bad "not executable or missing: $f"; fi
done

echo
echo "selftest: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
