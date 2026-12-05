# Project 1: first run on the GPU (checklist)

As of 2026-12-01. The order of the steps on the RTX 5080 Laptop and what to send back. Details are in `01`–`03`. Nothing on this list has been run on the GPU yet.

**Run every command from the repo root** (where `CLAUDE.md` is), in a shell with `set -o pipefail`. Without this option a command with `| tee` ends with exit code 0 even when the program before `tee` does not exist or has crashed.

```bash
cd ~/lean-gpu-lab        # or wherever the repo is
set -o pipefail
mkdir -p results/perf
```

1. **Environment and RAM** (`01`, section 5): `hw/collect_env.sh | tee hw/env-$(hostname)-$(date +%Y%m%d).txt`. Check in the output: Linux or WSL2, RAM and swap, driver, `nvcc`, `compute-sanitizer`, `compute_cap` 12.0. If RAM + swap is less than 40 GB, start step 4 with the "before" variant only (`03`, section 3).

2. **Two builds of the pinned llama.cpp** (`01`, section 3): `build` for the sanitizer and `build-perf` without `GGML_CUDA_DEBUG` for measurements. Give the number of jobs explicitly (`01`, section 3).

    ```bash
    cmake -S external/llama.cpp -B external/llama.cpp/build -DGGML_CUDA=ON -DGGML_CUDA_DEBUG=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
    cmake --build external/llama.cpp/build --target test-backend-ops -j 8
    cmake -S external/llama.cpp -B external/llama.cpp/build-perf -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
    cmake --build external/llama.cpp/build-perf --target test-backend-ops -j 8
    ```

    On the pinned commit CMake itself replaces `120` with `120a` (`ggml/src/ggml-cuda/CMakeLists.txt`, lines 88–105). Look for the line `Replacing 120 in CMAKE_CUDA_ARCHITECTURES with 120a` in the `cmake` output. `CMakeCache.txt`, and so `collect_env.sh`, will still show `120`: the replacement changes a variable in the script, not the cache entry.

3. **A sample under the sanitizer** (`02`, section 3.2): `sanitize.sh none`, then `sanitize.sh memcheck` on 81 NVFP4 cases. This is the first run of `sanitize.sh` on real output. If the verdict is `INCONCLUSIVE`, send the log and I will adapt the script to the real format.

    Optional, after `memcheck`: one `initcheck` run on the case from #33136 (`02`, section 5). `sanitize.sh` does not support this tool, so the command is direct:

    ```bash
    mkdir -p results/sanitizer
    GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool initcheck \
        external/llama.cpp/build/bin/test-backend-ops -b CUDA0 \
        -o 'MUL_MAT_ID_W4A4(type_a=nvfp4,type_b=f32,n_mats=4,n_used=4,b=0,m=32,n=17,k=1024,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)' \
        2>&1 | tee results/sanitizer/initcheck-mul_mat_id_w4a4.log
    ```

    With `GGML_CUDA_POOL_DEBUG=1` every allocation from the pool is a fresh `cudaMalloc`, so the `J_best − 1` padding in `src1_scale` and `ids_dst` and the padding of the quantized `src1` are not written by anything (`04`, section 3b). The kernel reads them unconditionally and discards them (`04`, section 3c). So I expect reports of reads of uninitialized memory in `mul_mat_q` and `mul_mat_q_stream_k_fixup`: that matches the code and is not a bug. A bug is a test `FAIL`, or a report on a write or in another kernel. I don't know whether `initcheck` works in WSL2. Send the test result, the first report and the last lines of the log.

4. **#32374** (`03`): `JOBS=8 integration/repro-32374/repro.sh pre`, then `fix`.

5. **Performance baseline** (new). The `perf` mode uses a separate set of cases. For NVFP4 it has only `MUL_MAT` 4096 × 14336 with `n` = 1, 2, 3, 4, 5, 8 and 512 (MMQ is about large `n`). This set has no `MUL_MAT_ID` with NVFP4. On a laptop the clocks change during a run (temperature, power limit), so telemetry runs in the background for the whole measurement, once per second. In WSL2 some `nvidia-smi` fields may be unavailable (`01`).

    ```bash
    tbo=external/llama.cpp/build-perf/bin/test-backend-ops
    test -x "$tbo" || echo "missing $tbo: do step 2 first"
    (
      set -o pipefail
      # telemetry ends together with this block, also after Ctrl+C or an error
      trap 'kill "$tele" 2>/dev/null' EXIT
      trap 'mark "interrupted"; exit 130' INT TERM
      nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu \
                 --format=csv -l 1 > results/perf/telemetry.csv &
      tele=$!
      mark() { echo "$(date '+%Y/%m/%d %H:%M:%S %z') $*" >> results/perf/phases.txt; }
      run() {  # run <name> <test-backend-ops arguments>
        local name="$1"; shift
        mark "start $name"
        "$tbo" perf -b CUDA0 "$@" | tee "results/perf/$name.txt"
        local status=$?
        mark "end   $name (exit $status)"
      }
      sleep 2; mark "first telemetry line: $(sed -n 2p results/perf/telemetry.csv)"
      run mul_mat-nvfp4   -o MUL_MAT    -p 'type_a=nvfp4'
      run mul_mat-q4_K    -o MUL_MAT    -p 'type_a=q4_K'
      run mul_mat_id-q4_K -o MUL_MAT_ID -p 'type_a=q4_K'
    )
    ```

    The block in parentheses is a subshell: the `trap` on `EXIT` kills the telemetry when the block ends, and `INT` stops the whole block, not just the current measurement. Without it `nvidia-smi` would keep running, because a background process of a subshell ignores Ctrl+C. `phases.txt` has start and end marks of every measurement in the same format as the `timestamp` column of `nvidia-smi` (`YYYY/MM/DD hh:mm:ss`), in local time with the time zone. The first mark contains the first telemetry line, so you can see whether both clocks agree.

    Also write down the power mode and whether the laptop was plugged in.

    How to read the result: in the cases with `m = 4096, k = 14336` the kernel reads 33,030,144 B of weights per run, the same for NVFP4 and Q4_K, because both formats have 4.5 bits per weight (`block_nvfp4`: 36 B per 64 weights, `block_q4_K`: 144 B per 256; `ggml-common.h`). At `n = 1` the measure is bandwidth: 33.03 MB divided by `us/run`, compared with the peak memory bandwidth of the GPU. At `n = 512` the measure is `TFLOPS` from the result, compared with the dense FP4 peak of the GPU. One output column is 2·m·k = 117.44 MFLOP. We will check the peaks of the GPU in NVIDIA's documentation during the analysis. Once there is a GGUF model file with NVFP4: `cmake --build external/llama.cpp/build-perf --target llama-bench -j 8`, then `external/llama.cpp/build-perf/bin/llama-bench -m <model.gguf>` with the same telemetry in the background.

6. **Machine code of the NVFP4 kernels** (new). In `ggml.h`, `GGML_TYPE_NVFP4` has the value 40.

    The whole library has hundreds of template instances, so the dump has two stages: first the list of names of the functions with machine code, then the code of one NVFP4 kernel.

    ```bash
    lib="$(find external/llama.cpp/build-perf -name 'libggml-cuda.so*' -type f | head -n 1)"
    test -n "$lib" || echo "no libggml-cuda.so in build-perf"
    cuobjdump --list-elf "$lib"                                      # expect sm_120a
    cuobjdump --list-text "$lib" > results/perf/text-functions.txt
    grep -oE '[A-Za-z0-9_$]*mul_mat_qIL9ggml_type40E[A-Za-z0-9_]*' results/perf/text-functions.txt | sort -u > results/perf/nvfp4-mmq-symbols.txt
    c++filt < results/perf/nvfp4-mmq-symbols.txt > results/perf/nvfp4-mmq-kernels.txt
    wc -l < results/perf/nvfp4-mmq-symbols.txt                       # 0: the pattern does not match
    sym="$(grep 'Li128ELb0EL9ggml_prec40ELb0ELb0EE' results/perf/nvfp4-mmq-symbols.txt | head -n 1)"
    test -n "$sym" || sym="$(head -n 1 results/perf/nvfp4-mmq-symbols.txt)"
    echo "$sym" | c++filt
    cuobjdump --dump-sass --function "$sym" "$lib" > results/perf/sass-nvfp4-mmq.txt
    cuobjdump --dump-ptx "$lib" | awk -v s="$sym" 'index($0, ".entry " s "(") {on=1} on {print} on && /^}/ {exit}' > results/perf/ptx-nvfp4-mmq.txt
    ls -l results/perf/sass-nvfp4-mmq.txt results/perf/ptx-nvfp4-mmq.txt
    ```

    Checked in the cloud with the CUDA 13.5 tools, without a GPU, on the same NVFP4 instance file from the pinned commit, compiled as in `build-perf` for `sm_120a`:
    - `--list-text` prints lines `SASS text section N : x-<name>.sm_120a.elf.bin`. The pattern finds 192 NVFP4 kernels, and the selection matches exactly one: `mul_mat_q<(ggml_type)40, 128, false, (ggml_prec)40, false, false>` (`J = 128`, no fallback path, 4-bit `src1`, no fusion).
    - `--function` needs the mangled name and narrows the SASS to this kernel (about 7,800 lines, 1.2 MB). For ELF files without this function it prints the warning `Function listed in --function ... not found`; that is normal.
    - For PTX `--function` does not narrow the output, so `awk` cuts one function out of the full output (about 4,500 lines).
    - For comparison: this one instance file alone gives 138 MB of SASS and 18 MB of PTX.

    `--dump-sass` needs `nvdisasm`, which is in the toolkit. `c++filt` is in binutils, together with `g++`. I don't know which `J` the measurement from step 5 uses; the names of all variants are in `nvfp4-mmq-kernels.txt`. If `nvfp4-mmq-symbols.txt` is empty, send `head -50 results/perf/text-functions.txt`. The PTX is in the library because `120a` without the `-real` suffix gives machine code and PTX.

**What to send back:** the file from step 1; the `Replacing 120 ...` line from `cmake`; the ends of the logs from steps 3 and 4 (from `== output ==` or `== test-backend-ops ==`) with the times; if there was an `initcheck` run: the test result, the first report and the end of the log; the `results/perf/` directory (`telemetry.csv`, `phases.txt`, the measurement results, `nvfp4-mmq-kernels.txt`, `sass-nvfp4-mmq.txt` and `ptx-nvfp4-mmq.txt`), without `text-functions.txt` if it is large.
