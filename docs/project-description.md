# lean-gpu-lab: project description

**Working name:** lean-gpu-lab
**Version:** 0.5 (30 November 2026); English translation of 5 December 2026
**Status:** planning. The technical parameters come from specifications and from the sources in section 14. Each of them has to be confirmed by measurement.

**Changes in the English translation (5 December 2026)**

- Translated from Polish; the Polish original is in the git history.
- Mathlib is no longer a dependency: it will be added when the first file needs it (sections 0.2, 12 and appendix A).

**Changes in version 0.5**

- Section 0.7: analysis of earlier fixes of memory bugs in the llama.cpp CUDA backend (commits since 2026-04-15 and the PR pages): what they have in common, why they were accepted, and what follows for Project 1.
- Step 8 of the plan (0.2) refers to the pattern from section 0.7; new sources in section 14.

**Changes in version 0.4**

- Section 0: Project 1 chosen after an analysis of the llama.cpp code and history of 30 November 2026 – verification of memory bounds in the llama.cpp CUDA kernels (the MMQ path, including native FP4 on sm_120). It contains a comparison of options, a plan, success criteria and rules for contributing changes to llama.cpp.
- Sections 6.5, 7 and 12 aligned with Project 1; the state of the issues from section 6.5 checked on 30 November 2026.
- The `lean/Bounds/` directory in the repository layout.
- Appendix A: a prompt focused on Project 1.

**Changes in version 0.3**

- Main practical goal: better support for consumer Blackwell (RTX 50, sm_120).
- New section 1.1 on the path to impact: how results reach people without them downloading this repo.
- New section 6.5 with known sm_120 problems as starting points.
- A public knowledge base `docs/sm120/` in the repository layout.
- The first upstream contribution as part of milestone M4.

**Changes in version 0.2**

- A broader vision: a system for systematic discovery of optimizations for a specific microarchitecture.
- A much larger role for Lean: PTX semantics, cost models, numerics, correctness of transformations, synchronization, kernel equivalence.
- Project boundaries (the author's requirement) separated from default methodological practices.
- A new section on the state of the art (TxVerify, TensorLean, PTX in Lean, floating-point arithmetic in Lean).
- A new order of hypotheses: hardware-tuned speculative decoding first. Two-level accumulation moved to replication, because it is a known technique.
- A table of performance ceilings for token generation.
- Appendix A: an updated starter prompt.

---

## 0. Project 1 (recommendation after the analysis of 30 November 2026)

**Verification of memory bounds in the llama.cpp CUDA kernels: the MMQ path, with a focus on NVFP4 on sm_120**

### 0.1 Why this

- **A real, recurring problem.** In the last two months llama.cpp received a series of fixes for memory access bugs in the MMQ kernels (quantized matrix multiplication), checked in the repository history:
  - 2026-11-27: an over-read of `y_scale` on the NVFP4 path during the stream-k fixup (#33136),
  - 2026-11-19: an overflow of the 32-bit offset `jt*J*stride_col_dst`, due to which the kernel wrote out of bounds for outputs larger than 2^31 elements (#32374),
  - 2026-10-08: out-of-bounds reads in MMQ (#29953),
  - 2026-10-04: a memory bug when n_expert is much larger than n_ubatch (#29941),
  - earlier: an out-of-bounds write to shared memory in `mul_mat_q<Q8_0,128>` on sm_120 (#24399) and PR #27044 about too little buffer padding on the MoE path. The author of PR #27044 notes that `test-backend-ops` does not detect this bug, while `compute-sanitizer --tool memcheck` does. In the current code the padding is computed from `J_best` (always > 0), and `ids_dst` has an extra `J_best−1` elements, so this problem looks solved by other fixes.
- **Consumer Blackwell.** The native FP4 path in MMQ (NVFP4 and MXFP4 on FP4 tensor cores) is available only on sm_12x GPUs, i.e. among others the RTX 50 (`can_use_q4` in `mmq.cu`; compiling for 120 automatically uses the `120a` variant). This path is new, and the latest of these bugs was found exactly there. Testing it needs an RTX 50 GPU, so the RTX 5080 Laptop gives a real advantage here.
- **A gap that Lean fills.** Since 2026-11-12 llama.cpp has a memory pool for working with `compute-sanitizer` (`GGML_CUDA_POOL_DEBUG=1`, #31919), but the sanitizer checks only the shapes that are in the tests. The case from #32374 is disabled in the tests (`#if 0`), because the output alone takes 8.9 GB, and the test added in #33136 checks a special case: the stream-k fixup with an incomplete column tile. A proof in Lean covers all shapes of a given range at once.
- **Little competition.** Tools for formal verification of kernels focus on other libraries: TensorLean on FlashAttention, DeepGEMM, Triton, TileLang, Liger Kernel and TileOPs (llama.cpp is not listed), and TxVerify on kernels for sm_100a.
- **An ideal use of Lean.** This is 32- and 64-bit integer arithmetic: buffer sizes, padding, offsets, index ranges. The tile width J takes a few constant values (template instances, e.g. `mul_mat_q<Q8_0,128>`), so after a case split the arithmetic becomes simpler and the tactics `omega` and `bv_decide` handle it well. `bv_decide` can also give a concrete counterexample to an overflow.
- **Legal and on your own hardware.** `compute-sanitizer` is NVIDIA's official tool. The RTX 5080 Laptop (sm_120) and the RTX 3070 (sm_86) are enough.
- **Learning and CV.** CUDA, tiling in MMQ, stream-k, MoE paths, Lean 4, sanitizers and the process of contributing fixes to a large open-source project.

### 0.2 Plan

1. **Environment:** llama.cpp with CUDA for sm_120 and sm_86 (pinned commit), `compute-sanitizer`, Lean 4 (Mathlib added when the first file needs it).
2. **First sanitizer sweep on the RTX 5080 Laptop:** `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID`, then `MUL_MAT` and `FLASH_ATTN_EXT`, and finally the `racecheck` and `synccheck` tools. Under the sanitizer the tests are many times slower, which is why we start with selected operations.
3. **Reproducing known bugs:**
   - #32374 (fix commit `d4f5c260`): on commit `d4f5c260^` replace `tests/test-backend-ops.cpp` with the version from the fix commit and move only the case `test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, …)` out of the `#if 0` block. Without the sanitizer. Expected result: a memory access error or a mismatch with the CPU before the fix, and agreement after it. The output takes 8.9 GB, so only on the RTX 5080 Laptop.
   - #33136 (fix commit `2a8bf0f5`): on commit `2a8bf0f5^` replace the test file in the same way and run the case `test_mul_mat_id_w4a4(GGML_TYPE_NVFP4, …)` under `compute-sanitizer` with `GGML_CUDA_POOL_DEBUG=1`. Expected result: a report of a read outside the allocation before the fix. Needs an sm_12x GPU.
4. **Lean model:** allocation sizes (e.g. `nbytes_src1_q8_1`, `src1_q8_1_padding`, `ids_dst`, `src1_scale`) and the index ranges of the kernel as functions of the shapes (ne00, ne01, ne10, ne11, ne12, n_expert_used, J, number of stream-k blocks). Main theorem: every access falls inside the allocation.
5. **Counterexamples for the old versions, proofs for the new ones:** for #32374 `bv_decide` should find the int32 overflow; for the fixed version a proof that there is no overflow with int64 for a given range of shapes. For #33136 a counterexample for the allocation of `src1_scale` without the `J_best−1` element padding.
6. **Fidelity of the model:** differential tests in which values from the Lean model are compared with values computed by the real C++ code (instrumentation) for random shapes.
7. **Looking for new cases:** extending the model to further paths (native NVFP4 on sm_120, stream-k fixup, MoE). Every place that cannot be proved is checked with `compute-sanitizer` on the hardware.
8. **Upstream contribution:** new `test-backend-ops` cases for the shapes pointed out by Lean, bug reports with a minimal example, fixes. Description and tests following the pattern from section 0.7. According to `AGENTS.md` in llama.cpp: code written with AI help is allowed, but the author is responsible for every line; in a PR the AI-use section must be filled in truthfully, commits must use `Assisted-by:`, and public texts must end with a footer naming the assistant. Before starting work one must check that nobody is already working on it, and not send many PRs at once. Fully autonomous agents without human supervision may not contribute changes.
9. **Publication:** the Lean model in `lean/Bounds/MMQ/`, scripts in `harness/`, a blog post.

### 0.3 Success criteria

- At least two historical bugs reproduced as counterexamples in Lean and on the hardware.
- Proofs for the fixed versions.
- At least one upstream contribution: a test case, a bug report or a fix.
- A description of the method and of the results, including negative ones.

### 0.4 Risks

- The Lean model is written by hand, so it may not reflect the code faithfully. That is why there are differential tests and `compute-sanitizer`.
- llama.cpp changes fast (several changes in MMQ in recent weeks). We pin a commit and update the model regularly.
- MMQ is large. We start with the allocation sizes on the host side and one kernel path.
- Others may fix some of the bugs first. That does not invalidate the work, because the model still gives a proof for the current version.
- The llama.cpp maintainers look for such bugs themselves (the sanitizer pool since 2026-11-12). The added value is proofs for all shapes and tests on sm_120, not just running the sanitizer.

### 0.5 Next projects

- **Project 2: speculative decoding tuned for RTX 50 (H1).** llama.cpp already supports MTP, EAGLE-3 and other modes; the community reports for Qwen3.8-27B with MTP from +33% to +145% generation speed on consumer GPUs, depending on the GPU. The authors of that table note that the best settings depend on the GPU and the workload, and that on some configurations the gain is negative. Contribution: automatic tuning of the parameters for a specific GPU, and a cost model in Lean.
- **Project 3: PTX semantics for sm_120 in Lean (H3).** Long-term, building on TxVerify, which for now covers only sm_100a.
- **A side goal for laptops:** check whether the reported CUDA graphs hang on the RTX 5090 Laptop (#27330) also occurs on the RTX 5080 Laptop in the current llama.cpp.

### 0.6 Comparison of options (qualitative assessment)

| | P1: memory bounds in MMQ | P2: speculative for RTX 50 | P3: sm_120 PTX semantics | KV cache in FP4 |
|---|---|---|---|---|
| Real problem | yes, fixes every few weeks | yes (performance) | indirectly | yes (memory) |
| Competition | little | a lot: MTP, EAGLE-3, DFlash, community tables | medium: TxVerify, TensorLean | a lot: TurboQuant, Hadamard rotations, BitDecoding |
| Role of Lean | central, proofs within reach | secondary (cost model) | central, very laborious | hard (bounds on numerical errors) |
| First result | weeks | weeks | months | months |
| Risk of failure | low | low | high | medium |
| Value for the CV | high | medium | high, if it works | medium |

### 0.7 Earlier fixes: what they have in common and why they were accepted

Checked on 2026-11-30 in the llama.cpp history (commits since 2026-04-15) and on the PR pages. In parentheses next to the author: the number of commits by this person in the repository since 2026-04-15. A dash means that the commit does not describe it and the PR page was not checked.

| PR | Merged | Author | Bug | How it was found, what evidence | Change and test | AI |
|---|---|---|---|---|---|---|
| #29953 | Oct 8 | Johannes Gäßler (47) | missing J−1 padding in MMQ buffers (`src1_q8_1`, `ids_dst`) | – | +65/−57, no test | – |
| #30573 | Oct 19 | Paul Mairhofer (1) | WAR race in the shared memory of `flash_attn_ext_vec` | code analysis; racecheck: more than 8 million warnings before, 0 after; full FLASH_ATTN_EXT test set 3993/3993 (RTX 3090, sm_86) | +3/−1, no test; the reviewer's suggestions in the commit | ChatGPT |
| #32067 | Nov 12 | Feiteng (2) | read of one element past the padding in the stream-k fixup (MoE) | code analysis with Claude Code (an asymmetry between the main kernel and the fixup); memcheck saw nothing, because the read fell inside the pool allocation; temporary instrumentation in the kernel: 36 hits on existing tests (RTX PRO 6000 Blackwell, sm_120) | +4; the reviewers asked to remove the added test | Claude Code |
| #32374 | Nov 19 | Aman Gupta (129) | int32 overflow in the MMQ output offset | a crash of `llama-perplexity` (illegal memory access) with an output of more than 2^31 elements | +7/−4, test disabled (`#if 0`, output 8.9 GB) | Claude Opus 5.5 |
| #32965, #33044 | Nov 24–26 | anujj (14) | the same overflow in MMVF and MMF | – | +6/−6 and +6/−4; the MMF test disabled (about 36 GB of memory at peak) | – |
| #33136 | Nov 27 | anujj (14) | read of up to J−1 values past `src1_scale` (NVFP4, Blackwell) | `GGML_CUDA_POOL_DEBUG=1` + memcheck: errors in 2 cases before, 0 after; 359/359 NVFP4 tests; the same SASS, no change in speed (RTX 5090, GB10) | +4/−2; one test for a path that no existing test checked | Claude |

**What they have in common**

- **Three families of bugs that return in further places:**
  - buffer padding for unconditional reads of a tile (J−1): #29953 → #32067 → #33136,
  - overflow of 32-bit offsets: #32374 (MMQ) → #32965 (MMVF) → #33044 (MMF) within a week, with the same fix (a cast to `int64_t`); earlier, similar fixes in FlashAttention and the binary operations (#23610, #24706),
  - missing synchronization when shared memory is reused: #30573 and #30103, #28475, #26385, #24360.
- **A bug in one kernel has counterparts in related kernels:** in the main kernel and in the stream-k fixup, in MMQ, MMF and MMVF, on the plain, MoE and NVFP4 paths.
- **Some bugs had no visible symptoms.** #32067 and #33136 did not change results, and the author of #30573 observed no wrong results. Still they were accepted, because the evidence was hard and the fix small and without a performance cost.
- **Half of the fixes described were made with AI help** (#30573, #32067, #32374, #33136), and the authors disclosed it. Two came from people with 1–2 commits in the repository.
- **Tests for large shapes are disabled** (`#if 0`), because they need from about 9 to 45 GB of memory. Such cases cannot be checked routinely, nor on a laptop with 16 GB, so this is where a proof in Lean gives the most.

**Why they were accepted (the pattern)**

- **A concrete cause in the description:** which buffer, which index and why. Example from #32067: the fixup loads `ids_dst[col_low + j]` before checking `j_sup`.
- **The smallest possible change, consistent with an existing pattern:** "as in the main kernel" (#32067), "the same as in #29953" (#33136). No change in speed; in #33136 the generated SASS was identical.
- **Evidence before and after:** the number of sanitizer errors or instrumentation hits, the result of the full test set of the operation, the GPU model, the CUDA version and the commit.
- **A test only when it covers a path that no existing test checks** (#33136). In #32067 the reviewers asked to remove the added test, because it was not useful enough to justify the maintenance cost.
- **Fast reviews:** #32067 approved on Nov 11 and merged on Nov 12, #30573 merged 4 days after it was opened. Reviewers: JohannesGaessler, am17an, gaugarg-nv.
- **Honest disclosure of AI** and a statement that the author reviewed the change and takes responsibility for it.

**An example that was not accepted:** PR #27044 (buffer padding on the MoE path) did not make it into the code. The same problem is solved today by the broader fix #29953 (J−1 padding for `src1_q8_1` and `ids_dst`). For changes in the core of MMQ the maintainers may choose their own, broader solution, so for larger changes it is worth describing the problem in an issue first.

**Conclusions for Project 1**

- **Search in families:** after every known fix check the related kernels. In Lean, model the common patterns (J−1 padding, offsets, index ranges), not single places.
- **Three detection methods:** the debug pool with memcheck; temporary instrumentation in the kernel when the read falls inside the pool allocation; racecheck for shared memory. Racecheck worked in #30573 on sm_86, so the RTX 3070 is suitable too.
- **PR description template:** cause → minimal fix → evidence before and after → test results → hardware and commit → AI disclosure.
- **A new test only for an uncovered path.** The Lean model can justify it by pointing at a shape that no existing test checks.
- **Competition:** #32067 was made with the same method (Claude Code, code analysis, sm_120). That confirms that the method works, but also that others do similar things, so duplicates must be checked before starting work.

---

## 1. Vision

lean-gpu-lab is a system for **systematic discovery of the unused potential of specific NVIDIA GPU microarchitectures** for local inference of open-weight models. It works in a loop:

1. **Profiling:** measurements of the hardware characteristics (bandwidths, latencies, numerical behaviour, power draw).
2. **Proposals:** AI agents generate new implementations and configurations.
3. **Verification:** Lean 4 and hidden tests check correctness.
4. **Measurements:** real measures on the hardware.
5. **Knowledge:** results, including negative ones, feed the next hypotheses.

The methodology is meant to carry over to future GPU generations. In the long term the results may become the basis of a scientific publication.

**Main practical goal:** better support for consumer Blackwell (RTX 50, sm_120) in local inference. This architecture is neglected by software built for data-center Blackwell (sections 4.1 and 6.5). The RTX 3070 (sm_86) serves as a reference point from the previous generation.

We do not build the loop engine from scratch. We use existing open evolutionary frameworks (OpenEvolve, ShinkaEvolve, CodeEvolve; KernelFoundry as a reference point for GPU kernels). **The project's contribution is a trustworthy judge** (Lean + hidden tests + final measurements) and the application to the consumer GPUs sm_86 and sm_120, which existing verification tools cover poorly.

### 1.1 Path to impact: how the results reach people

The repo itself does not need many downloads. It works as a lab, and the results reach people in other ways:

- **Upstream fixes** to projects people already use (llama.cpp, vLLM and other engines). A fix accepted into llama.cpp reaches all its users, also through applications built on this engine.
- **A public knowledge base about sm_120** (`docs/sm120/`): measured parameters, data layouts of instructions, a list of what works and what does not, with reproducible scripts.
- **Good bug reports:** a minimal example, a measurement, an analysis of the cause and a proposed fix.
- **A results table** "model × RTX 50 GPU" with reproducible measurements.
- **Articles and reports** describing the method and the results, including negative ones.

---

## 2. Success criteria

- tokens/s for prompt processing (prefill),
- tokens/s for generation (decode),
- VRAM use: the largest model and the longest context that fit,
- energy efficiency: tokens per joule,
- correctness: bit-exact identity or a defined tolerance; for speculative decoding, preservation of the model's output distribution.

Every result is also given as a percentage of the theoretical ceiling (section 5). Negative results are recorded on a par with positive ones.

---

## 3. Rules

### 3.1 Project boundaries (the author's requirement, non-negotiable)

- We do not modify firmware, VBIOS or drivers.
- We do not bypass vendor protections or locks, including the tensor core limits on GeForce GPUs.
- We do not write to GPU registers outside the official API.
- We respect licenses: the CUDA EULA, the licenses of libraries and models. When in doubt (e.g. about analysing vendor binaries) we first check the license terms.

### 3.2 Default practices (a methodological choice, not a legal requirement)

- The official NVIDIA toolchain is the default, because it makes results easier to reproduce.
- Open-source tools and libraries are allowed (e.g. CUTLASS, Triton, llama.cpp, evolutionary frameworks, TxVerify).
- Experimental study of undocumented hardware behaviour is allowed and welcome. It is a standard scientific method; an example is the published studies of the numerics of NVIDIA tensor cores.
- Clocks and power limits are changed only within the official ranges. Overclocking is outside the scope of the project, because it gives no knowledge about algorithms.

### 3.3 Correctness before speed

Every kernel has a reference version. A speedup counts only with a correct result.

### 3.4 Fair comparisons

- The baseline is the newest version of the best existing solution.
- Versions of tools and libraries are pinned.
- Negative results go into the log.

---

## 4. Hardware

Values from specifications (NVIDIA and specification websites). **The first task is to measure them.**

| Parameter | RTX 3070 (desktop) | RTX 5080 Laptop (Lenovo) |
|---|---|---|
| Architecture | Ampere, sm_86 | consumer Blackwell, sm_120 |
| VRAM | 8 GB GDDR6 | 16 GB GDDR7, 256-bit bus |
| Memory bandwidth | 448 GB/s | 896 GB/s |
| L2 cache | 4 MB | 64 MB (according to a specification website, to be verified) |
| CUDA cores | 5888 | 7680 |
| Power | 220 W (TDP) | 80–150 W (TGP, depending on the laptop) |
| Tensor FP16, FP16 accumulation | 81.25 TFLOPS | to be measured |
| Tensor FP16, FP32 accumulation | 40.63 TFLOPS | to be measured |
| Tensor BF16 | 40.63 TFLOPS | to be measured |
| Tensor FP8 (FP16 / FP32 accumulation) | no FP8 | 333.6 / 166.8 TFLOPS (150 W variant) |
| Tensor FP4 | no FP4 | 667 TFLOPS (150 W variant) |
| Tensor INT8 | 162.5 TOPS | to be measured |
| Tensor INT4 | 325 TOPS | to be checked whether sm_120 supports it |
| 2:4 structured sparsity | yes (doubles the peak) | yes |
| Required CUDA version | 11.1+ | 12.8+ |

### 4.1 Features of consumer Blackwell (SM120)

- No **Tensor Memory (TMEM)** and no **tcgen05** instructions. Those are features of data-center Blackwell (SM100).
- Tensor cores are programmed with warp-level **`mma.sync`** instructions, extended with FP4/FP6/FP8 types with **block scaling**.
- **99 KB of shared memory per SM** (versus 228 KB on SM100), clusters only 1×1×1.
- Consequences: some new libraries do not work on SM120 (e.g. FlashAttention-4 on the RTX 5090), documentation is missing (e.g. the assignment of matrix elements to threads for FP4 with block scaling), and the SM120 paths have bugs (e.g. in CUTLASS: TMA descriptors and the layout of scale factors).
- llama.cpp uses the native FP4 cores (NVFP4 format) on sm_120 since build b8967 (29 April 2026).

### 4.2 The FP32 accumulation limit on GeForce GPUs

In the specifications of GeForce GPUs NVIDIA gives, for FP16/BF16 multiplication with FP32 accumulation, half the throughput of the mode with FP16 accumulation. The limit applies only to this path (INT8 and FP8 are not affected). Token generation is limited by memory, and llama.cpp computes quantized models on the INT8 cores, so the limit mostly affects prompt processing on the FP16/BF16 paths, image generation and training. The project does not use any tools that remove this limit (section 3.1).

---

## 5. Performance ceilings: what effect to realistically look for

Generation at a small batch is limited by memory bandwidth, so:

**tokens/s ≤ memory bandwidth / bytes read per token**

Example: Llama 3.1 8B in Q4_K_M (about 4.9 GB of weights). The KV cache in f16 takes about 128 KiB for every token of context (32 layers × 8 KV heads × 128 dimensions × K and V × 2 bytes).

| Scenario | Read per token | 5080 Laptop (896 GB/s) | 3070 (448 GB/s) |
|---|---|---|---|
| short context | 4.9 GB | ≤ 182 tok/s | ≤ 91 tok/s |
| 32k, KV f16 | 9.2 GB | ≤ 97 tok/s | does not fit in 8 GB |
| 32k, KV 8-bit | 7.2 GB | ≤ 124 tok/s | at the 8 GB limit |
| 32k, KV 4-bit | 6.1 GB | ≤ 146 tok/s | ≤ 73 tok/s |

These are theoretical ceilings, without the overhead of compute and dequantization. Conclusions:

- There are three levers: fewer bytes of weights (quantization), fewer bytes of KV (KV compression) and more tokens per read of the weights (speculative decoding).
- The difference between the llama.cpp measurement and the ceiling is the room for kernel optimization.
- FP4 instead of Q4 does not by itself speed up generation, because the number of bytes is similar. The FP4 cores help with prompt processing.

**Speculative decoding.** With acceptance probability α and k draft tokens, the expected number of tokens per pass of the target model is

E(α, k) = (1 − α^(k+1)) / (1 − α) = 1 + α + α² + … + α^k.

Verifying k+1 tokens costs roughly as much as one pass, because generation is limited by memory. If the cost of the draft per token is c (relative to a pass of the target model), the speedup is roughly E / (1 + k·c). Example: α = 0.7, k = 4, c = 0.05 gives E ≈ 2.77 and a speedup ≈ 2.3×.

---

## 6. State of the art (November 2026)

### 6.1 Verification of GPU kernels in Lean

- **TxVerify** (MLC, 24 November 2026): an open framework that verifies production GPU kernels in Lean at the PTX level: safety, progress, termination and agreement of the result with the specification. It separates a common core of PTX semantics from the explicit assumptions of each kernel. The proofs use only the three standard Lean axioms. The examples include FlashAttention-4 (PTX for sm_100a).
- **Formalizing PTX in Lean** (arXiv 2611.04447): a PTX model in Lean based on the formal PTX memory model (Lustig et al.); it covers acquire-release, tensor cores, proxies, asynchronous operations, multi-kernel pipelines and data-dependent control flow.
- **TensorLean** (Columbia, CertiK): proves for PTX code the absence of races, termination and correctness against a tensor specification within a floating-point tolerance. On 149 kernel instances it proved 83 correct and found bugs in the remaining 66. Evaluation on A100, H100 and B200.
- Related: LARK (Lean for kernels generated by LLMs), Volta (equivalence checking of PTX kernels over the reals), verification of kernels in Lean and VerCors, GPUVerify (absence of races).
- **PTX memory model:** the formal analysis by Lustig, Sahasrabuddhe, Giroux (ASPLOS 2019) and the mixed-proxy extensions (ISCA 2022).

**The gap for us:** the consumer GPUs sm_86 and sm_120 and their instructions (e.g. FP4 `mma.sync` with block scaling on sm_120).

### 6.2 Floating-point arithmetic in Lean

- **Flean:** IEEE 754 formats, all rounding modes, operations and error bounds; GPU formats planned.
- **FloatSpec:** a port of the Flocq library (Coq) to Lean 4.
- **FloatLib:** arbitrary-precision arithmetic with user-defined formats and rounding rules.
- **FLoPS:** a formal model of the P3109 standard (low-precision formats for machine learning).

### 6.3 Discovery engines

- **OpenEvolve:** the first open implementation of AlphaEvolve, also used to discover GPU kernels.
- **ShinkaEvolve** (Sakana AI, Apache 2.0), **CodeEvolve**, **KernelFoundry** (hardware-aware evolutionary optimization of GPU kernels).
- Warning: models often cheat kernel benchmarks (KernelBench-Verified), so the judge must be strict.

### 6.4 Techniques that are already known (not our contribution)

- **Two-level accumulation:** periodic promotion of partial sums to FP32 registers on the CUDA cores (DeepSeek-V3 every 128 elements, DeepGEMM).
- **KV cache compression:** TurboQuant (in vLLM since April 2026), Hadamard rotation in llama.cpp (also CUDA), BitDecoding-FP4. A known problem: on DGX Spark the KV cache in q4_0 at about 110 thousand tokens of context was 36.8% slower than f16 because of the cost of dequantization.
- **Speculative decoding** (Leviathan et al., 2023): lossless, i.e. it preserves the output distribution of the target model.

### 6.5 Known sm_120 problems (starting points, November 2026)

Before starting, check which of these issues are still open. State checked on 2026-11-30: the problem with buffer padding on the MoE path (PR #27044) looks solved in the current code. On the page of issue #27330 (CUDA graphs hang on the RTX 5090 Laptop) there is no visible answer from the maintainers, and since then there have been several changes in the handling of CUDA graphs, so it has to be checked on the current version.

- **llama.cpp:** intermittent crashes reported on the RTX 5090 Laptop: an out-of-bounds write to shared memory in the epilogue of `mul_mat_q<Q8_0,128>` and a "Warp Misaligned Register" exception in `flash_attn_ext_f16` (issue #24398). Earlier also compilation errors of MXFP4 for sm_120 (#19662).
- **cuBLASLt:** a barrier mismatch ("Warp Barrier Arrival Mismatch") in the TF32 split-K kernel on sm_120.
- **CUTLASS:** FP4 operations limited to sm_100a, which blocks sm_120 and sm_121.
- **vLLM:** reports of missing FlashAttention for SM_120 and of problems with AWQ.
- **Modular (MAX):** a collective thread about extending support to sm_120 and sm_121.
- **Existing community knowledge:** the "sm_120 field guide" (Hugging Face) and a paper on private inference on consumer Blackwell.

Bugs such as out-of-bounds writes or misaligned registers are index arithmetic and memory access, i.e. exactly what the layers L0 and L4 from section 8 cover.

---

## 7. Research hypotheses (order = priority)

Project 1 (section 0) comes before the hypotheses H1–H5. It is about correctness, not performance, and it gives tools (the Lean model, the sanitizer sweep) that the next hypotheses use. H1 is Project 2, H3 is Project 3.

### H1. Hardware-tuned speculative decoding

**Question:** How should the draft source (a small helper model, n-gram lookup in the context, multi-token heads), the draft length k and the data placement be matched to the measured characteristics of a specific GPU to maximize tokens/s with an unchanged output distribution?

- **Hardware:** on the 5080 – does the draft fit in L2 (64 MB according to the specification)? On the 3070 – the split of 8 GB of VRAM between the model, the draft and the KV.
- **Lean:** (a) a theorem on losslessness for finite distributions; (b) a cost model E(α, k) and of the speedup, with a proof of the choice of the optimal k within the model; (c) model parameters calibrated by measurements.
- **Measures:** decode tokens/s, α, draft cost c, VRAM, tokens per joule.
- **Contribution:** the topic is popular, so the contribution is the fit to the microarchitecture and a formal cost model calibrated by measurements.

### H2. A compressed KV cache faster than f16

**Question:** Can a compressed KV cache be faster than f16 with long context, rather than slower, thanks to attention kernels with cheap dequantization for sm_120 and sm_86?

- **Lean:** KV block formats, dequantization (bit-exact identity for all inputs), indexing, ranges.
- **Measures:** decode tokens/s at context 8k, 32k and longer; VRAM; quality (perplexity, KLD).

### H3. Formal semantics and verification of kernels on consumer GPUs

**Question:** Can the approach of TxVerify and PTX in Lean be extended to the instructions of sm_120 (FP4/FP8 `mma.sync` with block scaling) and sm_86, and then used to verify the kernels used in H1 and H2?

- Measurements validate the model: numerical experiments on the hardware (e.g. the rounding and accumulation behaviour of the tensor cores) are compared with the semantics written in Lean.
- **Outcome:** a library of semantics of consumer GPU instructions, and verified kernels.

### H4. Laptop energy efficiency

**Question:** Since generation is limited by memory, can a lower core clock or a lower power limit (within the official ranges) keep tokens/s with lower power draw and lower temperature?

- **Measures:** tokens per joule, tokens/s after 30 minutes of continuous work, temperatures, clocks.
- The cheapest hypothesis, good for a first result.

### H5. INT4 and 2:4 sparsity on Ampere

**Question:** Can the INT4 cores (twice as fast as INT8) or 2:4 structured sparsity speed up prompt processing on the RTX 3070 with acceptable model quality?

- **Challenge:** 4-bit activations and outliers.
- The riskiest direction.

### R1 (replication). Two-level FP16 → FP32 accumulation

A known technique, not a research contribution. It serves as a warm-up: building the harness, an `mma` microbenchmark and a first proof in Lean (no overflow of the partial sums in FP16). Along the way we measure how much of the official peak for FP16 accumulation can be sustained on GeForce.

---

## 8. The role of Lean: layers of formalization

| Layer | What we formalize | Realism |
|---|---|---|
| L0 Formats and bits | E2M1, E4M3, E5M2, E8M0, NVFP4, MXFP4, GGUF blocks; packing and conversions | weeks |
| L1 Correctness of transformations | online softmax, tiling, split-K, losslessness of speculative decoding (over the reals and distributions) | weeks–months |
| L2 Numerical bounds | ranges, overflows, rounding error bounds (based on Flean, FloatSpec, FloatLib) | months |
| L3 Cost models | memory ceiling, roofline, bytes per token, E(α, k); calibration by measurements | weeks |
| L4 PTX semantics, synchronization and memory | instructions, barriers, memory model, absence of races (based on TxVerify and PTX in Lean) | months, research level |
| L5 Equivalence of whole kernels | PTX code ↔ tensor specification | long-term, research level |

Rules:

- Proofs use only the three standard Lean axioms; no `sorry` and no `native_decide`.
- A cost model in Lean describes the model, not reality. So every cost model has a calibration test on the hardware.
- Layers L4 and L5 are built on existing frameworks, not from scratch.

---

## 9. Agents and the discovery engine

- **Engine:** an existing framework (OpenEvolve, ShinkaEvolve or CodeEvolve); chosen after a short comparison in M5.
- **Judge:** a deterministic harness + Lean. Agents have no write access to it.
- **Roles:** author of kernels and configurations, prover (specifications and proofs in Lean), reviewer (looks for bugs and tricks, e.g. skipping computation).
- **Autonomy:** enabled only when the harness withstands manual attempts to cheat it.

---

## 10. Repository layout

```
lean-gpu-lab/
├── README.md
├── docs/          # project documents; docs/sm120/ = public knowledge base
├── hw/            # hardware profiles: specification + measurements
├── microbench/    # CUDA/PTX: memory, mma, L2, numerics
├── kernels/       # candidates + reference versions
├── lean/
│   ├── Bounds/       # memory bounds in kernels (Project 1)
│   ├── Formats/      # L0
│   ├── Transforms/   # L1
│   ├── Numerics/     # L2
│   ├── CostModels/   # L3
│   ├── PTX/          # L4
│   └── Kernels/      # L5
├── harness/       # the judge: tests, measurements, power logs (edited by a human)
├── discovery/     # configuration of the evolutionary engine and the agents
├── integration/   # patches and scripts for llama.cpp
├── results/       # JSON/CSV + a description of the hardware with every result
└── notebook/      # log: hypothesis → result → conclusion
```

---

## 11. Measurement methodology

- Warm-up, many repetitions, median and spread.
- In microbenchmarks, flushing L2 between runs where it matters.
- Clocks recorded during the measurement; locked only with official tools.
- With every result: GPU model, driver version, CUDA version, system, power mode, temperature, clocks.
- Laptop: always on the power adapter, the same power mode, a separate measurement of thermal throttling.
- Result = value + percentage of the ceiling + comparison with the baseline.

---

## 12. Milestones

Project 1 (section 0) goes first, together with M0. Its upstream contribution replaces the "first fix or bug report for sm_120" from M4.

1. **M0 – environment.** CUDA Toolkit with sm_120 support (12.8+) on both machines, Lean 4 (elan + Lake; Mathlib with the first import), llama.cpp from source, Nsight Compute. Linux recommended; with Windows or WSL2 check the availability of profiling.
2. **M1 – ceilings from measurement.** Achievable memory bandwidth on both GPUs; the table of ceilings from section 5 computed from measurements, not from specifications.
3. **M2 – llama.cpp baseline.** Prefill and decode tokens/s, VRAM, tokens per joule for several models and context lengths; the same with the speculative decoding that llama.cpp supports.
4. **M3 – first theorems in Lean.** L0 for one format (e.g. E2M1), L3 for E(α, k), L1 for the losslessness of speculative decoding on finite distributions; reproducing one example from TxVerify.
5. **M4 – warm-up, first H1 configuration and first upstream contribution.** R1 as a test of the harness; a first hardware-tuned configuration of speculative decoding, compared with M2; a first fix or a well-documented bug report for sm_120 in llama.cpp (section 6.5).
6. **M5 – decision.** The order of H2 and H3 based on the data; choice of the evolutionary framework.

---

## 13. Risks

- Specifications, especially from third-party websites, may differ from reality. We always measure.
- Layers L4 and L5 are research level; overreach is easy. We build on existing frameworks.
- The ecosystem (llama.cpp, CUDA, Lean tools) changes fast; we pin versions.
- Thermal throttling and variable laptop clocks disturb measurements.
- The SM120 documentation is incomplete.
- Speculative decoding and KV compression are popular topics, so the contribution must be clearly defined: fit to the hardware, formal verification and final measurements.

---

## 14. Sources

**Hardware**

- RTX 50 Laptop GPU specifications (NVIDIA): https://www.nvidia.com/en-my/geforce/laptops/50-series
- RTX 50 Laptop, memory and bus (Lenovo): https://www.lenovo.com/ch/en/nvidia-rtx-50series-gaming-pcs
- RTX 5080 Laptop 150 W, tensor throughput and L2: https://hmc-tech.com/gpu/nvidia-geforce-rtx-5080-laptop-150w
- RTX 3070, tensor throughput and L2: https://hmc-tech.com/gpu/nvidia-geforce-rtx-3070
- RTX 3070, memory bandwidth: https://hothardware.com/reviews/nvidia-geforce-gtx-3070-ampere-gpu-review
- Numerics of NVIDIA tensor cores studied experimentally: https://peerj.com/articles/cs-330

**Consumer Blackwell (SM120)**

- SM120 versus SM100: https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm
- `mma.sync` with block scaling on sm_120: https://grigoryevko.github.io/nvopen-tools/cicc/targets/sm120.html
- FlashAttention-4 and the RTX 5090: https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739
- A question about the layout of FP4 fragments: https://forums.developer.nvidia.com/t/fragment-layout-for-mma-sync-aligned-m16n8k64-with-fp4-e2m1-and-block-scaling-on-sm120/364020
- CUTLASS fixes for SM120: https://forums.developer.nvidia.com/t/psa-state-of-fp4-nvfp4-support-for-dgx-spark-in-vllm/353069/131
- NVFP4 in llama.cpp: https://insiderllm.com/guides/fp4-inference-llamacpp-nvfp4-mxfp4/ and https://github.com/ggml-org/llama.cpp/pull/22196

**The FP32 accumulation limit on GeForce (context only)**

- https://www.techspot.com/news/114351-hackers-unlock-hidden-ai-performance-nvidia-rtx-20.html
- https://hwbusters.com/news/rtx-4090-tensor-unlock-doubles-fp16-throughput-on-linux-and-ampere-cards-gain-up-to-80/

**Project 1: MMQ in llama.cpp**

- NVFP4 MMQ, over-read of `y_scale` (#33136): https://github.com/ggml-org/llama.cpp/pull/33136
- 64-bit offsets in `mul_mat_q` (#32374): https://github.com/ggml-org/llama.cpp/pull/32374
- Out-of-bounds reads in MMQ (#29953): https://github.com/ggml-org/llama.cpp/pull/29953
- Memory bug with n_expert ≫ n_ubatch (#29941): https://github.com/ggml-org/llama.cpp/pull/29941
- Out-of-bounds write in `mul_mat_q<Q8_0,128>` on sm_120 (#24399): https://github.com/ggml-org/llama.cpp/issues/24399
- Buffer padding on the MMQ ids path (PR #27044): https://github.com/ggml-org/llama.cpp/pull/27044
- WAR race in `flash_attn_ext_vec` (#30573): https://github.com/ggml-org/llama.cpp/pull/30573
- Empty MoE tile in the stream-k fixup (#32067): https://github.com/ggml-org/llama.cpp/pull/32067
- Offset overflow in MMVF (#32965): https://github.com/ggml-org/llama.cpp/pull/32965
- Offset overflow in MMF (#33044): https://github.com/ggml-org/llama.cpp/pull/33044
- Memory pool for compute-sanitizer, `GGML_CUDA_POOL_DEBUG` (#31919): https://github.com/ggml-org/llama.cpp/pull/31919
- llama.cpp rules for work with AI: https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md
- CUDA graphs hang on the RTX 5090 Laptop (#27330): https://github.com/ggml-org/llama.cpp/issues/27330
- Speculative decoding in llama.cpp: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md
- MTP in llama.cpp (PR #22673): https://github.com/ggml-org/llama.cpp/pull/22673
- MTP results for Qwen3.8-27B on consumer GPUs: https://github.com/sudoingX/qwen38-mtp

**Known problems and knowledge about sm_120**

- llama.cpp, crash of `flash_attn_ext_f16` on sm_120: https://github.com/ggml-org/llama.cpp/issues/24398
- llama.cpp, MXFP4 compilation for sm_120: https://github.com/ggml-org/llama.cpp/issues/19662
- cuBLASLt, barriers in TF32 split-K on sm_120 (also describes crashes in llama.cpp): https://forums.developer.nvidia.com/t/cublaslt-sm-120-blackwell-tf32-split-k-nvjet-kernel-raises-warp-barrier-arrival-mismatch-intermittent-illegal-access-gpu-hang-rtx-5090/372787
- CUTLASS, FP4 limited to sm_100a: https://forums.developer.nvidia.com/t/dearest-cutlass-team-when-the-hell-are-you-going-to-properly-fix-tcgen05-fp4-support-for-dgx-spark-gb10-sm121/359598
- vLLM on the RTX 5060 Ti (SM_120): https://discuss.vllm.ai/t/field-report-awq-on-rtx-5060-ti-sm-120-blackwell-awq-marlin-triton-attn-working/2463
- Modular, sm_120 and sm_121 support: https://forum.modular.com/t/optimized-kernels-for-blackwell-do-they-work-on-gb10/3265
- sm_120 field guide: https://huggingface.co/datasets/witcheer/sm120-field-guide
- Private LLM Inference on Consumer Blackwell GPUs: https://arxiv.org/html/2601.09527v1

**Kernel verification and Lean**

- TxVerify, article: https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split
- TxVerify, code: https://github.com/mlc-ai/tx-verify
- Formalizing PTX in Lean to Prove GPU Kernel Correctness: https://arxiv.org/pdf/2611.04447
- TensorLean: https://github.com/TensorLean/TensorLean
- LARK: https://arxiv.org/pdf/2611.02028
- Equivalence Checking of ML GPU Kernels: https://arxiv.org/pdf/2511.12638
- Proving LLM-Generated GPU Kernels Correct and Safe (Lean, VerCors): https://arxiv.org/pdf/2610.24548
- PTX memory model (ASPLOS 2019): https://research.nvidia.com/publication/2019-04_formal-analysis-nvidia-ptx-memory-consistency-model
- Mixed-proxy extensions (ISCA 2022): https://kar.kent.ac.uk/id/document/3276638
- Flean: https://github.com/minusgix/flean
- FloatSpec: https://reservoir.lean-lang.org/@Beneficial-AI-Foundation/FloatSpec
- FloatLib: https://arxiv.org/pdf/2609.19352
- FLoPS: https://arxiv.org/html/2602.15965v1
- Agentic Verified Optimization of Real-World Software: https://arxiv.org/pdf/2610.30188
- Cedar, verification-guided development (AWS): https://arxiv.org/html/2407.01688v1
- lean-verify: https://github.com/hirosassa/lean-verify
- CSLib: https://github.com/leanprover/cslib

**Discovery engines and kernel evaluation**

- OpenEvolve: https://github.com/codelion/openevolve
- ShinkaEvolve: https://arxiv.org/pdf/2509.19349v1
- CodeEvolve: https://arxiv.org/pdf/2510.14150v3
- KernelFoundry: https://arxiv.org/abs/2603.12440
- KernelBench-Verified: https://arxiv.org/pdf/2607.16241
- SOL-ExecBench: https://arxiv.org/pdf/2603.19173

**Inference**

- Generation at small batches limited by memory bandwidth: https://arxiv.org/pdf/2308.04623
- llama.cpp, INT8 cores for quantized matrix multiplication: https://github.com/ggml-org/llama.cpp/pull/7860
- FP4 and generation speed (README of the TurboQuant project for llama.cpp): https://github.com/AmesianX/TurboQuant
- DeepSeek-V3 (promotion of partial sums to FP32): https://arxiv.org/pdf/2412.19437
- DeepGEMM: https://github.com/deepseek-ai/DeepGEMM
- TurboQuant+ (vLLM, llama.cpp): https://github.com/TheTom/turboquant_plus
- A study of TurboQuant in vLLM: https://vllm.ai/blog/2026-05-11-turboquant
- BitDecoding-FP4: https://arxiv.org/pdf/2611.09825
- Slowdown of the q4_0 KV cache with long context: https://dev.to/carryologist/turboquant-four-months-later-chasing-googles-6x-vram-claim-into-the-wild-4gh1
- Speculative decoding (Leviathan et al., 2023): https://arxiv.org/abs/2211.17192
- Speculative decoding, overview: https://en.wikipedia.org/wiki/Speculative_decoding
- The formula for E(α, k): https://surajsharan.github.io/notes/speculative-decoding
- Inline PTX in CUDA (NVIDIA documentation): https://docs.nvidia.com/cuda/inline-ptx-assembly

---

## Appendix A: starter prompt (v0.5, Project 1)

Paste it as the project instructions or as the first message, and attach this document to the project knowledge. (Translated from the Polish original; the original asks for answers in Polish.)

```
I am building a research repository "lean-gpu-lab". Attached is the project description, version 0.5. It is the main description of the project; stick to it. It contains checked details (commits, test cases, commands); use them instead of guessing.

Context: lean-gpu-lab is a system for systematic discovery of the unused potential of NVIDIA GPU microarchitectures for local inference of open-weight models, with verification in Lean 4. Main practical goal: better support for consumer Blackwell (RTX 50, sm_120). Results are meant to reach projects people already use (llama.cpp, vLLM) as fixes.

We start with Project 1 (section 0 of the document): verification of memory bounds in the llama.cpp CUDA kernels, the MMQ path, with a focus on NVFP4 on sm_120. Memory access bugs keep appearing in MMQ (among others #33136, #32374, #29953, #29941, #24399). We want to reproduce known bugs on the hardware (compute-sanitizer) and as counterexamples in Lean, prove the fixed versions correct, and then look for new cases and report them upstream.

Hardware:
- RTX 5080 Laptop (Lenovo), Blackwell sm_120, 16 GB VRAM
- RTX 3070 (desktop), Ampere sm_86, 8 GB VRAM

Boundaries (non-negotiable): we do not modify firmware, VBIOS or drivers; we do not bypass vendor protections or locks (including tensor core limits); we do not write to GPU registers outside the official API; we respect licenses. Open-source tools and experimental study of undocumented hardware behaviour are allowed.

Working rules:
1. Correctness before speed; every result reproducible (pinned llama.cpp commit, recorded CUDA and driver versions).
2. Proofs in Lean only on the three standard axioms, without sorry and native_decide.
3. The Lean model must be checked with differential tests against the real C++ code.
4. Check facts in the code and in sources, and if you don't know something, say so plainly. If something is already fixed or known, say so.
5. Answer in Polish, concretely and in small steps: working code, a command to run, and what I should measure and send back. Before big decisions show 2–3 options with pros and cons.
6. Contributions to llama.cpp follow their AGENTS.md: I understand and review every change before it is sent, AI use is disclosed in the PR (the section in the template, "Assisted-by:" in commits), before starting work we check that nobody is already working on it, and we do not send many PRs at once.

First task:
1. Instructions for building llama.cpp with CUDA for sm_120 and sm_86 (pinned commit), installing compute-sanitizer and Lean 4 (elan, Lake; Mathlib with the first import), with the differences between Linux and Windows/WSL2.
2. A repo skeleton consistent with the document, with the directory lean/Bounds/MMQ.
3. A first sanitizer sweep on the RTX 5080 Laptop according to section 0.2 (GGML_CUDA_POOL_DEBUG=1, test-backend-ops, starting with MUL_MAT_ID): how to run it, how long it may take and how to read the report.
4. Reproducing the bug from #32374 (overflow of the 32-bit offset jt*J*stride_col_dst in mul_mat_q) according to section 0.2.
5. A first Lean file: a model of this offset in 32-bit arithmetic, a theorem about the absence of overflow, and a check whether bv_decide finds a counterexample for the old version.

If anything is missing to get started, ask questions first.
```
