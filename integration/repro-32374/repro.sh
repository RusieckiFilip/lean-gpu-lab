#!/usr/bin/env bash
# Reproduces llama.cpp #32374 (32-bit overflow of the dst tile offset in the CUDA MMQ kernels)
# with the upstream test case test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, ...).
#
# What it does, for the commit before the fix ("pre") and the fix commit ("fix"):
#   1. creates a git worktree of external/llama.cpp at that commit (external/llama.cpp-wt/32374-<variant>),
#   2. uses tests/test-backend-ops.cpp of the fix commit, moves the one test case out of its "#if 0" block
#      and adds a start marker on stderr (enable-test-case.patch),
#   3. builds test-backend-ops with CUDA,
#   4. runs only that test case and writes a log to results/repro-32374/.
#
# Usage (from the repo root):
#   integration/repro-32374/repro.sh pre      # expected: illegal memory access, or FAIL
#   integration/repro-32374/repro.sh fix      # expected: OK
#   integration/repro-32374/repro.sh both
#
# Environment:
#   CUDA_ARCH   CMAKE_CUDA_ARCHITECTURES, default 120 (RTX 50). The dst alone is 8.9 GB, so 8 GB cards cannot run it.
#   BACKEND     backend name for test-backend-ops, default CUDA0
#   JOBS        parallel build jobs, default: all cores. In WSL2 with little memory, start with JOBS=8.
#   DRY=1       no GPU needed: CPU-only build, lists the selected test case instead of running it.
#               Checks that the patch applies, the test file compiles and the filter selects one case.
#
# Memory: a passing run compares the result with the CPU backend and needs about 36 GB of host
# memory at the peak (4 x 8.9 GB: CPU result, two float copies, one raw copy). See docs/projekt1/03-odtworzenie-32374.md.
#
# Exit status: 0 if every variant ended as expected, 1 if a verdict is UNEXPECTED or INCONCLUSIVE,
# 2 on a usage error, another nonzero value if a git or build step failed. The verdict is read from
# the log:
#   pre  as expected: "illegal memory access" while the test case ran, or FAIL of the test case
#                     with a value mismatch (ERR = ..., NaN, inf, sentinel)
#        unexpected:  the result line of the test case says OK
#   fix  as expected: the result line says OK, "1/1 tests passed", "Backend <BACKEND>: OK", exit status 0
#        unexpected:  "illegal memory access" while the test case ran, or FAIL with a value mismatch
#   Any other end is INCONCLUSIVE: FAIL without a mismatch message (for example the CPU copy of the
#   result could not be allocated), out of memory, no such device, no result line at all, OK with a
#   nonzero exit status, a backend that is not a CUDA device, results of another backend, and an
#   "illegal memory access" that the log does not tie to the test case.
#   A failure for another reason is not counted as a reproduction.
#
# How the log ties a result to the test case and to BACKEND.
#   1. Before the test run, "test-backend-ops support" with the same filter (no kernel runs in that
#      mode) must end with status 0 and list exactly one test case, this one, as SUPPORTED in the
#      block of BACKEND.
#   2. test-backend-ops prints the name of a test case only after the case has run, so a crash
#      leaves no name. The patch therefore also adds one line to the test file, printed on stderr
#      right before the computation: "repro-32374: computing MUL_MAT(...) on <backend>". The CUDA
#      error is printed on stderr too, so the order of these two lines in the log is the order in
#      which they happened. stdout is buffered (the log is a file) and may come later.
#   3. Result lines, "tests passed" and "Backend <name>: OK" count only inside the block of BACKEND
#      ("Backend <i>/<n>: <name>" up to the next such line); such lines of another backend make the
#      run INCONCLUSIVE.
#   An "illegal memory access" counts only after the start marker of this case on BACKEND, with the
#   header and the device description of BACKEND and without any result or "tests passed" line.
#
# Before building, the script checks that the worktree has no local change besides the test file
# and that all four offset_dst initializers in mmq.cuh have the 32-bit expression ("pre") or the
# 64-bit expression ("fix"). The test file is replaced only if it is the file of the commit or the
# file this script prepares; an edit by hand stops the script and is kept.
# "pre" and "fix" differ only by the fix commit, so "pre fails, fix passes" points at that commit.

set -euo pipefail

FIX_COMMIT=d4f5c26049774bb786276eb517f1e6b070d28ff4   # CUDA: use 64-bit dst offsets in mul_mat_q (#32374)
PRE_COMMIT=08c252e221759e0f69e80f0450b295c92d2344e1   # its parent
TEST_FILTER='m=248320,n=8960'                          # regex for -p, matches only the #32374 case

variant="${1:-}"
case "$variant" in
    pre|fix|both) ;;
    *) echo "usage: $0 pre|fix|both" >&2; exit 2 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
llama="$repo_root/external/llama.cpp"
patch="$repo_root/integration/repro-32374/enable-test-case.patch"
out_dir="$repo_root/results/repro-32374"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"

CUDA_ARCH="${CUDA_ARCH:-120}"
BACKEND="${BACKEND:-CUDA0}"
JOBS="${JOBS:-$(nproc)}"
DRY="${DRY:-0}"

if [ ! -d "$llama/.git" ]; then
    echo "error: $llama is not a git clone. Run: git clone https://github.com/ggml-org/llama.cpp external/llama.cpp" >&2
    exit 1
fi
for c in "$FIX_COMMIT" "$PRE_COMMIT"; do
    if ! git -C "$llama" cat-file -e "$c^{commit}" 2>/dev/null; then
        echo "error: commit $c not found in $llama. Run: git -C external/llama.cpp fetch origin" >&2
        exit 1
    fi
done
if [ "$(git -C "$llama" rev-parse "$FIX_COMMIT^")" != "$PRE_COMMIT" ]; then
    echo "error: $PRE_COMMIT is not the parent of $FIX_COMMIT" >&2
    exit 1
fi

mkdir -p "$out_dir"
overall=0

strip() { sed 's/\x1b\[[0-9;]*m//g; s/\r$//'; }   # ANSI colors and Windows line ends
count() { grep -Ec "$1" <<<"$2" || true; }          # count <regex> <text>
CASE_RE="MUL_MAT\\(.*$TEST_FILTER.*\\): "            # the test case, as test-backend-ops names it
ANY_CASE_RE='[A-Z][A-Z_0-9]*\(.*\): '                 # any test case
MARK="repro-32374: computing "                       # start marker of the patched test file (stderr)
MISMATCH_RE='\] ERR = |NaN at index|inf mismatch|inf sign mismatch|sentinel mismatch'

# test-backend-ops prints a block per device: "Backend <i>/<n>: <name>", then "Skipping" or the
# device description, the result lines, "<k>/<m> tests passed" and "Backend <name>: OK|FAIL".
# These lines are on stdout, so their order among themselves is kept even though stdout is buffered.
in_block() { # in_block <backend> <text>: the lines of the block of <backend>
    awk -v want="$1" '/^Backend [0-9]+\/[0-9]+: / {n = $0; sub(/^Backend [0-9]+\/[0-9]+: /, "", n); inside = (n == want); next} inside' <<<"$2"
}
off_block() { # off_block <backend> <text>: all other lines
    awk -v want="$1" '/^Backend [0-9]+\/[0-9]+: / {n = $0; sub(/^Backend [0-9]+\/[0-9]+: /, "", n); inside = (n == want); next} !inside' <<<"$2"
}

classify() { # classify <log> <exit status of test-backend-ops>
    # prints listed | support_bad | other_backend | illegal | illegal_unattributed | not_started |
    #        mismatch | fail_other | pass | pass_bad_exit | none
    local plain support blk off headers desc_in desc_out res_in res_out fin_in fin_out marks marks_ours started
    local line_mark line_err
    plain="$(sed -n '/^== test-backend-ops ==$/,$p' "$1" | strip)"
    if [ "$DRY" = 1 ]; then
        # support mode on the CPU: one line per selected test case, SUPPORTED or NOT SUPPORTED
        if [ "$(count "^  ${CASE_RE}SUPPORTED$" "$(in_block CPU "$plain")")" -eq 1 ] \
                && [ "$(count "^  ${ANY_CASE_RE}(SUPPORTED|NOT SUPPORTED)$" "$plain")" -eq 1 ] && [ "$2" -eq 0 ]; then
            echo listed
        else
            echo none
        fi
        return
    fi
    # 1. The support run: exit status 0, this one test case selected, and supported by BACKEND.
    support="$(sed -n '/^== support ==$/,/^== test-backend-ops ==$/p' "$1" | strip)"
    if [ "$(sed -n 's/^support_exit_status: //p' "$1" | head -n 1)" != 0 ] \
            || [ "$(count "^  ${CASE_RE}SUPPORTED$" "$(in_block "$BACKEND" "$support")")" -ne 1 ] \
            || [ "$(count "^  ${ANY_CASE_RE}(SUPPORTED|NOT SUPPORTED)$" "$support")" -ne 1 ]; then
        echo support_bad
        return
    fi
    # 2. The test run. Stdout lines count only in the block of BACKEND.
    blk="$(in_block "$BACKEND" "$plain")"
    off="$(off_block "$BACKEND" "$plain")"
    headers=$(awk -v want="$BACKEND" '/^Backend [0-9]+\/[0-9]+: / {n = $0; sub(/^Backend [0-9]+\/[0-9]+: /, "", n); c += (n == want)} END {print c + 0}' <<<"$plain")
    desc_in=$(count '^  Device description: ' "$blk");  desc_out=$(count '^  Device description: ' "$off")
    res_in=$(count "${ANY_CASE_RE}(OK|FAIL)$" "$blk");   res_out=$(count "${ANY_CASE_RE}(OK|FAIL)$" "$off")
    fin_in=$(count '^  [0-9]+/[0-9]+ tests passed$' "$blk"); fin_out=$(count '^  [0-9]+/[0-9]+ tests passed$' "$off")
    # The start marker is on stderr, like the CUDA error, so the order of these two is kept.
    marks=$(grep -c "^$MARK" <<<"$plain" || true)
    marks_ours=$(grep -E "^${MARK}${CASE_RE%: }" <<<"$plain" \
        | awk -v s=" on $BACKEND" 'length($0) >= length(s) && substr($0, length($0) - length(s) + 1) == s' | wc -l)
    started=0
    if [ "$headers" -eq 1 ] && [ "$desc_in" -eq 1 ] && [ "$marks" -eq 1 ] && [ "$marks_ours" -eq 1 ]; then started=1; fi
    if [ "$res_out" -gt 0 ] || [ "$fin_out" -gt 0 ] || [ "$desc_out" -gt 0 ]; then
        echo other_backend
    elif grep -q 'illegal memory access' <<<"$plain"; then
        line_mark=$(grep -n "^$MARK" <<<"$plain" | head -n 1 | cut -d: -f1)
        line_err=$(grep -n 'illegal memory access' <<<"$plain" | head -n 1 | cut -d: -f1)
        if [ "$started" -eq 1 ] && [ "$res_in" -eq 0 ] && [ "$fin_in" -eq 0 ] && [ "${line_err:-0}" -gt "${line_mark:-0}" ]; then
            echo illegal
        else
            echo illegal_unattributed
        fi
    elif [ "$started" -ne 1 ]; then
        echo not_started
    elif [ "$(count "${CASE_RE}FAIL$" "$blk")" -eq 1 ] && [ "$res_in" -eq 1 ]; then
        # test-backend-ops prints one of these when the values differ from the CPU backend, on the
        # line of the result.
        if grep -E "${CASE_RE}FAIL$" <<<"$blk" | grep -Eq "$MISMATCH_RE"; then
            echo mismatch
        else
            echo fail_other
        fi
    elif [ "$(count "${CASE_RE}OK$" "$blk")" -eq 1 ] && [ "$res_in" -eq 1 ]; then
        if [ "$2" -eq 0 ] && [ "$(count '^  1/1 tests passed$' "$blk")" -eq 1 ] \
                && [ "$(grep -cxF "  Backend $BACKEND: OK" <<<"$blk" || true)" -eq 1 ]; then
            echo pass
        else
            echo pass_bad_exit
        fi
    else
        echo none
    fi
}

verdict() { # verdict <dry 0|1> <variant> <outcome>
    if [ "$1" = 0 ]; then
        case "$BACKEND" in
            CUDA*) ;;
            *) echo "INCONCLUSIVE: backend $BACKEND is not a CUDA device, this says nothing about the CUDA kernel"; return ;;
        esac
    fi
    case "$1:$2:$3" in
        1:*:listed)    echo "ok: dry run, exactly one test case is selected" ;;
        1:*)           echo "UNEXPECTED: the dry run did not list exactly one test case" ;;
        0:pre:illegal)  echo "as expected: illegal memory access before the fix" ;;
        0:pre:mismatch) echo "as expected: wrong result before the fix" ;;
        0:pre:pass)     echo "UNEXPECTED: the test passes before the fix (signed overflow is undefined behavior: record the nvcc version)" ;;
        0:fix:pass)     echo "as expected: the test passes at the fix" ;;
        0:fix:illegal)  echo "UNEXPECTED: illegal memory access at the fix" ;;
        0:fix:mismatch) echo "UNEXPECTED: wrong result at the fix" ;;
        0:*:fail_other) echo "INCONCLUSIVE: FAIL without a value mismatch (allocation failure?), read the log" ;;
        0:*:pass_bad_exit) echo "INCONCLUSIVE: the result line says OK, but the exit status is not 0 or the summary lines of $BACKEND are missing, read the log" ;;
        0:*:support_bad) echo "INCONCLUSIVE: 'test-backend-ops support' did not list exactly this one test case as supported by $BACKEND, read the log" ;;
        0:*:illegal_unattributed) echo "INCONCLUSIVE: illegal memory access, but the log does not tie it to the test case (no start marker of the case on $BACKEND before the error, header or device description of $BACKEND missing, or a result line or 'tests passed' printed), read the log" ;;
        0:*:other_backend) echo "INCONCLUSIVE: results, a device description or 'tests passed' of a backend other than $BACKEND in the log, read the log" ;;
        0:*:not_started) echo "INCONCLUSIVE: no evidence that the test case started on $BACKEND (start marker, header or device description missing), read the log" ;;
        *)              echo "INCONCLUSIVE: no result for the test case, read the log" ;;
    esac
}

run_variant() {
    local v="$1" commit wt log
    if [ "$v" = pre ]; then commit="$PRE_COMMIT"; else commit="$FIX_COMMIT"; fi
    wt="$repo_root/external/llama.cpp-wt/32374-$v"
    log="$out_dir/$stamp-$v.log"

    if [ ! -d "$wt" ]; then
        git -C "$llama" worktree add --detach "$wt" "$commit"
    fi
    if [ "$(git -C "$wt" rev-parse HEAD)" != "$commit" ]; then
        echo "error: worktree $wt is not at $commit" >&2
        exit 1
    fi

    # The worktree may be left from an earlier run. Only the test file may differ from the commit.
    local dirty
    dirty="$(git -C "$wt" status --porcelain --untracked-files=no | grep -v ' tests/test-backend-ops.cpp$' || true)"
    if [ -n "$dirty" ]; then
        echo "error: worktree $wt has local changes, the build would not be commit $commit:" >&2
        echo "$dirty" >&2
        exit 1
    fi

    # The code under test: at both commits mmq.cuh has four initializers of offset_dst (three in
    # mul_mat_q and its variants, one in the stream-k fixup), all 32-bit before the fix and all
    # 64-bit at the fix. Some are aligned with extra spaces, so the patterns allow any spacing.
    local mmq="$wt/ggml/src/ggml-cuda/mmq.cuh" n32 n64 source_ok=0
    n32=$(grep -cE '^[[:space:]]*(const[[:space:]]+)?int[[:space:]]+offset_dst[[:space:]]*=[[:space:]]*wt\*stride_sample_dst' "$mmq" || true)
    n64=$(grep -cE '^[[:space:]]*(const[[:space:]]+)?int64_t[[:space:]]+offset_dst[[:space:]]*=[[:space:]]*\(int64_t\)[[:space:]]*wt\*stride_sample_dst' "$mmq" || true)
    if [ "$v" = pre ] && [ "$n32" -eq 4 ] && [ "$n64" -eq 0 ]; then source_ok=1; fi
    if [ "$v" = fix ] && [ "$n64" -eq 4 ] && [ "$n32" -eq 0 ]; then source_ok=1; fi
    if [ "$source_ok" -ne 1 ]; then
        echo "error: $mmq is not what variant '$v' expects (32-bit sites: $n32, 64-bit sites: $n64)" >&2
        exit 1
    fi

    # Same test file for both variants: the one of the fix commit, with the test case enabled.
    # It is prepared in a temporary directory (git apply works there like patch; the ceiling keeps
    # git from finding a repository above it). The file in the worktree is replaced only if it is
    # the file of the commit or already the prepared file from an earlier run. Anything else is an
    # edit by hand: stop and keep it.
    local prep tf="$wt/tests/test-backend-ops.cpp"
    prep="$(mktemp -d)"
    mkdir -p "$prep/tests"
    git -C "$wt" show "$FIX_COMMIT:tests/test-backend-ops.cpp" > "$prep/tests/test-backend-ops.cpp"
    (cd "$prep" && GIT_CEILING_DIRECTORIES="$(dirname "$prep")" git apply "$patch")
    if git -C "$wt" diff --quiet HEAD -- tests/test-backend-ops.cpp || cmp -s "$prep/tests/test-backend-ops.cpp" "$tf"; then
        cp "$prep/tests/test-backend-ops.cpp" "$tf"
        rm -rf "$prep"
    else
        rm -rf "$prep"
        echo "error: $tf has changes that this script did not make. Copy them elsewhere if you need them, then run: git -C '$wt' checkout -- tests/test-backend-ops.cpp" >&2
        exit 1
    fi

    local build="$wt/build"
    if [ "$DRY" = 1 ]; then
        build="$wt/build-dry"
        cmake -S "$wt" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF >/dev/null
    else
        cmake -S "$wt" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
    fi
    cmake --build "$build" --config Release --target test-backend-ops -j "$JOBS"

    local bin="$build/bin/test-backend-ops"
    [ -x "$bin" ] || bin="$build/bin/Release/test-backend-ops.exe"   # multi-config generators (Visual Studio)
    if [ ! -x "$bin" ]; then
        echo "error: test-backend-ops not found under $build/bin" >&2
        exit 1
    fi

    {
        echo "# repro of llama.cpp #32374, variant: $v"
        echo "# llama.cpp commit: $commit"
        echo "# test file: tests/test-backend-ops.cpp of $FIX_COMMIT + integration/repro-32374/enable-test-case.patch (test case enabled, start marker)"
        echo "# mmq.cuh: $n32 offset_dst sites with the 32-bit expression, $n64 with the 64-bit expression"
        echo "# backend: $BACKEND"
        echo "# date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        if [ "$DRY" = 1 ]; then
            echo "# DRY=1: CPU-only build, support mode (the test case is listed, not run)"
        else
            echo "# cmake: -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"
        fi
        echo
        BUILD_DIR="$build" "$repo_root/hw/collect_env.sh" || true
        echo
    } > "$log"

    local status=0 support_status=0
    set +e
    if [ "$DRY" = 1 ]; then
        echo "== test-backend-ops ==" >> "$log"
        "$bin" support -b CPU -o MUL_MAT -p "$TEST_FILTER" >> "$log" 2>&1
        status=$?
    else
        # Which test cases the filter selects in this build, and whether BACKEND supports them.
        # No kernel runs in support mode.
        echo "== support ==" >> "$log"
        "$bin" support -b "$BACKEND" -o MUL_MAT -p "$TEST_FILTER" >> "$log" 2>&1
        support_status=$?
        { echo "support_exit_status: $support_status"; echo; echo "== test-backend-ops =="; } >> "$log"
        "$bin" -b "$BACKEND" -o MUL_MAT -p "$TEST_FILTER" >> "$log" 2>&1
        status=$?
    fi
    set -e
    echo "exit_status: $status" >> "$log"

    local outcome result
    outcome="$(classify "$log" "$status")"
    result="$(verdict "$DRY" "$v" "$outcome")"
    echo "verdict: $result" >> "$log"
    case "$result" in
        "as expected"*|"ok"*) ;;
        *) overall=1 ;;
    esac

    echo
    echo "---- $v ($commit): exit status $status, log: ${log#"$repo_root"/}"
    # Strip ANSI colors for the terminal summary.
    sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'MUL_MAT\(|CUDA error|illegal memory|ERR =|tests passed|no test case|exit_status|verdict' || true
}

if [ "$DRY" != 1 ] && [ -r /proc/meminfo ]; then
    avail_gib=$(awk '/MemTotal|SwapTotal/ {s += $2} END {printf "%d", s/1048576}' /proc/meminfo)
    if [ "$avail_gib" -lt 40 ]; then
        echo "warning: RAM + swap is ${avail_gib} GiB. A passing run needs about 36 GB of host memory." >&2
    fi
fi

if [ "$variant" = both ]; then
    run_variant pre
    run_variant fix
else
    run_variant "$variant"
fi
exit "$overall"
