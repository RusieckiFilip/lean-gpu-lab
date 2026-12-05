#!/usr/bin/env bash
# Prints the hardware and software versions that every result in this repo must carry.
# Read-only: it installs and changes nothing.
#
# Usage (from the repo root, Linux or WSL2):
#   hw/collect_env.sh                 # print to the terminal
#   hw/collect_env.sh > hw/env-$(hostname)-$(date +%Y%m%d).txt
#
# Environment: BUILD_DIR  llama.cpp build directory whose CMake options are printed
#                         (default external/llama.cpp/build)

set -u

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# WSL keeps nvidia-smi outside the default PATH for root shells.
if ! command -v nvidia-smi >/dev/null 2>&1 && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
    PATH="$PATH:/usr/lib/wsl/lib"
fi

first_line() { # first_line <label> <command...>
    local label="$1"; shift
    if command -v "$1" >/dev/null 2>&1; then
        printf '%-18s %s\n' "$label:" "$("$@" 2>&1 | head -n 1)"
    else
        printf '%-18s %s\n' "$label:" "MISSING"
    fi
}

echo "== system =="
printf '%-18s %s\n' "date_utc:" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf '%-18s %s\n' "host:" "$(hostname)"
printf '%-18s %s\n' "kernel:" "$(uname -srm)"
if grep -qi microsoft /proc/version 2>/dev/null; then
    printf '%-18s %s\n' "platform:" "WSL2"
else
    printf '%-18s %s\n' "platform:" "Linux"
fi
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091  # a system file, read at run time
    printf '%-18s %s\n' "os:" "$(. /etc/os-release && echo "${PRETTY_NAME:-unknown}")"
fi
printf '%-18s %s\n' "cpu:" "$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //')"
printf '%-18s %s\n' "cpu_threads:" "$(nproc 2>/dev/null)"
printf '%-18s %s\n' "ram_total:" "$(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo 2>/dev/null)"
printf '%-18s %s\n' "swap_total:" "$(awk '/SwapTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo 2>/dev/null)"

echo
echo "== GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv 2>&1
    # Separate query: a driver that does not know a field rejects the whole query.
    printf '%-18s %s\n' "compute_cap:" "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>&1 | tr '\n' ' ')"
else
    echo "nvidia-smi: MISSING"
fi

echo
echo "== CUDA toolkit =="
if command -v nvcc >/dev/null 2>&1; then
    printf '%-18s %s\n' "nvcc:" "$(nvcc --version 2>&1 | grep -i 'release' | head -n 1)"
    printf '%-18s %s\n' "nvcc_path:" "$(command -v nvcc)"
else
    printf '%-18s %s\n' "nvcc:" "MISSING"
fi
# compute-sanitizer prints its name first and the version on a later line.
if command -v compute-sanitizer >/dev/null 2>&1; then
    cs_out="$(compute-sanitizer --version 2>&1)"
    cs_version="$(printf '%s\n' "$cs_out" | grep -i -m1 'version')"
    printf '%-18s %s\n' "compute-sanitizer:" "${cs_version:-$(printf '%s\n' "$cs_out" | head -n 1)}"
else
    printf '%-18s %s\n' "compute-sanitizer:" "MISSING"
fi

echo
echo "== build tools =="
first_line "cmake" cmake --version
first_line "gcc" gcc --version
first_line "g++" g++ --version
first_line "ninja" ninja --version
first_line "git" git --version
first_line "gh" gh --version

echo
echo "== Lean =="
first_line "elan" elan --version
if [ -f "$repo_root/lean/lean-toolchain" ]; then
    printf '%-18s %s\n' "lean-toolchain:" "$(cat "$repo_root/lean/lean-toolchain")"
    if command -v lake >/dev/null 2>&1; then
        printf '%-18s %s\n' "lean:" "$(cd "$repo_root/lean" && lean --version 2>&1 | head -n 1)"
    fi
fi

echo
echo "== environment variables that change llama.cpp or CUDA behavior =="
env | grep -E '^(GGML_|LLAMA_|CUDA_|NVIDIA_)' | sort
env | grep -qE '^(GGML_|LLAMA_|CUDA_|NVIDIA_)' || echo "(none set)"

echo
echo "== llama.cpp =="
pinned=""
if [ -f "$repo_root/integration/LLAMA_CPP_COMMIT" ]; then
    pinned="$(grep -v '^#' "$repo_root/integration/LLAMA_CPP_COMMIT" | grep -m1 . | tr -d '[:space:]')"
    printf '%-18s %s\n' "pinned_commit:" "$pinned"
fi
if git -C "$repo_root/external/llama.cpp" rev-parse --git-dir >/dev/null 2>&1; then
    checkout="$(git -C "$repo_root/external/llama.cpp" rev-parse HEAD 2>&1)"
    printf '%-18s %s\n' "checkout:" "$checkout"
    if [ -n "$pinned" ] && [ "$checkout" = "$pinned" ]; then
        printf '%-18s %s\n' "at_pinned_commit:" "yes"
    else
        printf '%-18s %s\n' "at_pinned_commit:" "NO (results from this checkout are not results for the pinned commit)"
    fi
    printf '%-18s %s\n' "describe:" "$(git -C "$repo_root/external/llama.cpp" describe --tags --always 2>&1)"
    if [ -n "$(git -C "$repo_root/external/llama.cpp" status --porcelain 2>/dev/null)" ]; then
        printf '%-18s %s\n' "worktree:" "MODIFIED (uncommitted changes)"
    else
        printf '%-18s %s\n' "worktree:" "clean"
    fi
else
    printf '%-18s %s\n' "checkout:" "external/llama.cpp not cloned yet"
fi

echo
echo "== llama.cpp build options =="
build_dir="${BUILD_DIR:-$repo_root/external/llama.cpp/build}"
if [ -f "$build_dir/CMakeCache.txt" ]; then
    printf '%-18s %s\n' "build_dir:" "$build_dir"
    grep -E '^(CMAKE_BUILD_TYPE|CMAKE_GENERATOR|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_COMPILER_VERSION|CMAKE_CUDA_FLAGS|BUILD_SHARED_LIBS|GGML_NATIVE|GGML_CUDA[A-Z0-9_]*):' \
        "$build_dir/CMakeCache.txt"
else
    printf '%-18s %s\n' "build_dir:" "no CMakeCache.txt in $build_dir"
fi
