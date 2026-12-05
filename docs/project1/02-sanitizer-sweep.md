# Project 1, step 2: first compute-sanitizer sweep

As of 2026-12-01. Working note.

**What is checked and what is not.** The `test-backend-ops` options, the operation names and the case counts were counted on the pinned llama.cpp commit (`0f72a869`, tag `b12867`) with a build without CUDA. The compute-sanitizer options and report format come from NVIDIA's documentation. None of the commands below has been run under the sanitizer, because there was no GPU. I don't know the run times; below is a way to measure them on a small sample.

## 1. What we check and with what

- **`GGML_CUDA_POOL_DEBUG=1`** replaces the memory pool of the CUDA backend with a debug pool: every allocation has exactly the requested size and is freed when returned (`ggml_cuda_pool_debug` in `ggml-cuda.cu`). The value is read with `atoi`, so `1` works and `true` does not. The normal pools do not guarantee this: the VMM pool cuts buffers out of one reserved region, and the older pool reuses buffers larger than requested. A read just past the end of a buffer then falls inside an existing allocation and memcheck does not report it.
- **`compute-sanitizer --tool memcheck`** reports accesses outside an allocation and misaligned accesses, with the kernel name, thread, block and address.
- The build must have `-DGGML_CUDA_DEBUG=ON` (step 1). Thanks to `-lineinfo` the report gives the file and line.

What this method will not detect:

- a read that falls inside an allocation (e.g. in the padding at the end of a buffer); that was the case in #32067, where only instrumentation in the kernel helped,
- an access past the end of a tensor that lands in a neighbouring tensor of the same test case. The debug pool only covers temporary buffers from the pool. The tensors of the test case themselves (`src0`, `src1`, `dst`) are placed by `test-backend-ops` in one buffer (`ggml_backend_alloc_ctx_tensors`), and quantized tensors get deliberate padding at the end of the row (`[TAG_ALLOC_SIZE_EXPAND]` in `ggml-cuda.cu`). Memcheck only reports an access outside the whole buffer,
- an out-of-range access in reserved shared memory (a memcheck limitation from the documentation),
- shapes that are not in the tests. That is what the Lean model is for.

## 2. `test-backend-ops` filters

- `-b CUDA0`: only this backend.
- `-o <name>`: exact operation name. **`-o MUL_MAT_ID` does not cover the variants** `MUL_MAT_ID_W4A4`, `MUL_MAT_ID_W4A8` and `MUL_MAT_ID_PREC_*`, and the test added in #33136 is named exactly `MUL_MAT_ID_W4A4`.
- `-o '<regex>'`: an entry that does not consist only of capital letters, digits and `_` is a regular expression searched for in the operation name. `-o 'MUL_MAT_ID.*'` covers all variants.
- `-o 'NAME(parameters)'`: an entry with a parenthesis is a single case, matched exactly against the whole string from the test output.
- `-p '<regex>'`: a regular expression searched for in the parameters of the case.

Case counts on the pinned commit:

| Filter | Cases |
|---|---|
| `-o 'MUL_MAT_ID.*' -p 'type_a=nvfp4'` | 81 (76 `MUL_MAT_ID`, 3 `_W4A4`, 2 `_W4A8`) |
| `-o 'MUL_MAT_ID.*' -p 'type_a=..fp4'` (NVFP4 and MXFP4) | 192 |
| `-o MUL_MAT_ID` | 1298 |
| `-o 'MUL_MAT_ID.*'` | 1365 |
| `-o 'MUL_MAT,MUL_MAT_[^I].*'` (MUL_MAT without the ID variants) | 3411 |
| `-o FLASH_ATTN_EXT` | 6003 |

On Blackwell the NVFP4 and MXFP4 types take the native FP4 path by default (`ggml_cuda_mmq_get_prec_src1` in `mmq.cu`). The `_W4A4` variants force it explicitly, the `_W4A8` variants force 8-bit activations. The 8-bit path can also be forced for all tests with the variable `GGML_CUDA_MMQ_PREC=q8`.

## 3. Order

All commands from the `external/llama.cpp` directory. Logs go to `results/sanitizer/` in the repo.

```bash
mkdir -p ../../results/sanitizer
log() { echo "../../results/sanitizer/$(date -u +%Y%m%dT%H%M%SZ)-$1.log"; }
```

**3.1. Without the sanitizer.** First the whole set must pass, otherwise we cannot tell a memory error from an ordinary mismatch. It also gives a reference time.

```bash
time ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' 2>&1 | tee "$(log plain-mul_mat_id)"
time ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' -p 'type_a=nvfp4' 2>&1 | tee "$(log plain-mul_mat_id-nvfp4)"
```

**3.2. A sample under memcheck: 81 NVFP4 cases.**

```bash
time env GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck --destroy-on-device-error kernel \
    ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*' -p 'type_a=nvfp4' 2>&1 | tee "$(log memcheck-mul_mat_id-nvfp4)"
```

The ratio of the time of 3.2 to the time of the second command of 3.1 is the slowdown on this GPU. Multiplied by the time of the first command of 3.1 it gives an estimate for 3.3.

**3.3. The whole `MUL_MAT_ID.*` (1365 cases)**, the same command without `-p`, in the background.

**3.4. Then** `-o 'MUL_MAT,MUL_MAT_[^I].*'`, `-o FLASH_ATTN_EXT`, and at the end the same sets with `--tool racecheck` and `--tool synccheck`. These tools check races in shared memory and the use of barriers, so they do not need the debug pool.

Sanitizer options:

- `--destroy-on-device-error kernel`: after an access error only this kernel is terminated and the program carries on. With the value `context` the CUDA context is destroyed and `test-backend-ops` ends at the first error.
- `--print-limit N`: the sanitizer stops printing after N errors (default 100; 0 means no limit). If the limit is reached, narrow the set and run again, because further errors may concern other tests.
- `--error-exitcode N`: exit code N when the program ended correctly but the sanitizer reported errors. Without this option the exit code is 0 in that case. A read outside a buffer usually does not change the test result, so a script or agent that looks only at the exit code would take such a run for clean. Pick an N other than 1, because `test-backend-ops` itself returns 1 when a test fails. The commands above end with `tee`, so their exit code comes from `tee` anyway: when running by hand, look at the `ERROR SUMMARY` line.

The proposed `sanitize.sh` script sets `--error-exitcode 3` and reads the log itself. It gives the verdict "clean" only when the log contains both kinds of evidence. On the test side only the block of the requested backend counts (from the line `Backend <i>/<n>: CUDA0` to the next such line): it must have the device description, one line `N/N tests passed` with N > 0 and `Backend CUDA0: OK`, and no other backend may have results. On the sanitizer side the log must have the `COMPUTE-SANITIZER` banner and exactly one complete summary line of the requested tool with zero errors (`ERROR SUMMARY: 0 errors` for memcheck and synccheck, `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` for racecheck). A truncated line, a second line or the summary of another tool give `INCONCLUSIVE`. For memcheck the script also checks whether the build contains the switch of the debug pool. When any piece of evidence is missing, the verdict is `INCONCLUSIVE` (exit code 4), not "clean". These rules are checked only on synthetic logs built from the formats in the `test-backend-ops` code and in NVIDIA's documentation, not on real output.

## 4. How long it will take

I don't know. NVIDIA's documentation only says that programs run much slower under the sanitizer, and warns that some kernel launches may then fail with a timeout. Such an error is not a memory error. The authors of the fixes from section 0.7 of the project description give results of whole sets of one operation (359 NVFP4 tests in #33136, 3993 FLASH_ATTN_EXT tests in #30573). Their descriptions do not say clearly whether the whole sets ran under the sanitizer, and there are no times. Hence the sample in 3.2: 81 cases are 6% of the set from 3.3.

## 5. How to read the report

The sanitizer prefixes its lines with `=========`. An access error looks like this (a schema based on the example from NVIDIA's documentation, not a result from our GPU):

```
========= Invalid __global__ read of size 4 bytes
=========     at <kernel>(<arguments>)+0x<offset> in <file>:<line>
=========     by thread (x,y,z) in block (x,y,z)
=========     Address 0x<address> is out of bounds
=========     and is <N> bytes after the nearest allocation at 0x<address> of size <M> bytes
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: <host function> ...
...
========= ERROR SUMMARY: <count> errors
```

- **`__global__` / `__shared__`**: the kind of memory. The debug pool helps with `__global__`.
- **`read` / `write`, `size`**: a read outside a buffer usually does not change the test result (as in #33136), a write may.
- **`at ... in file:line`**: the name of the template instance tells which path it is, e.g. the type and tile width in `mul_mat_q<type, J, ...>`. The line points at the access.
- **`thread`, `block`**: which tile and which thread. Errors only in the last blocks point at the edge (an incomplete tile).
- **`<N> bytes after ... of size <M>`** (or `before`, when the address lies before the allocation; the numbers are printed with commas, e.g. `1,024`): the most important line. `M` identifies the buffer, because the debug pool allocates the exact size: e.g. `src1_scale` has `4 × ne12 × n_expert_used` bytes (since #33136 plus `4 × (J−1)`). `N` says how far past the end: a read up to `4 × (J−1)` bytes past the end belongs to the "missing J−1 padding" family from section 0.7.
- **`Hardware exception`**: an error reported by the hardware, without the exact thread and address.
- **`ERROR SUMMARY: 0 errors`** at the end means the sanitizer reported nothing. That is a clean run only when the tests really ran (`N/N tests passed`, N > 0) on a build with the debug pool. With one error the line reads `ERROR SUMMARY: 1 error`.
- racecheck ends with a different line: `RACECHECK SUMMARY: <n> hazard(s) displayed (<e> errors, <w> warnings)`. The synccheck examples in the documentation show no summary line, so I don't know what this tool prints on a clean run. `sanitize.sh` will then give `INCONCLUSIVE`; in that case send the end of the log and I will adapt the script to the real output.

**Assigning an error to a test.** `test-backend-ops` prints the line of a test only after it has run, and when writing through a pipe it buffers the end of the line (`OK`). The error block may therefore stand in the log before the line of its test or in the middle of the line of the previous one. A reliable way: run the suspicious case on its own, copying its whole string from the log:

```bash
GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck --destroy-on-device-error kernel \
    ./build/bin/test-backend-ops -b CUDA0 \
    -o 'MUL_MAT_ID_W4A4(type_a=nvfp4,type_b=f32,n_mats=4,n_used=4,b=0,m=32,n=17,k=1024,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0)'
```

This is the case added in #33136. On the pinned commit it should be clean.

## 6. What to send back after this step

1. The times from 3.1 and 3.2.
2. The end of the logs from 3.1 (number of tests, `OK` or `FAIL`).
3. From the 3.2 log: the `ERROR SUMMARY` line and all error blocks, if any. If the sanitizer itself crashes or reports something other than an access error, paste that too.
4. The output of `hw/collect_env.sh`.

If 3.2 is clean, next comes step 3.3 in the background and, in parallel, the reproduction of #32374 (`03-reproduce-32374.md`).

## Sources

- Compute Sanitizer, user manual (options, error types, examples): https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
- Compute Sanitizer, known limitations: https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html
- Debug pool: `external/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_pool_debug`), PR #31919
- Test filters: `external/llama.cpp/tests/test-backend-ops.cpp` (`usage`, `op_filter_entry_matches`)
