# 2026-11-30: start of Project 1

Working notebook. A session without a GPU: everything below comes from reading the llama.cpp code, the documentation and Lean. Nothing has been run on a GPU. (Translated from Polish on 2026-12-05; the original is in the git history.)

Versions: llama.cpp `0f72a8695adfe759481a4e2f46b440e71fd255f2` (tag `b12867`), Lean 4.36.0, Mathlib `v4.36.0` (declared, not yet imported; removed on 2026-12-05, section 14).

## 1. Model of the `offset_dst` offset (#32374)

**Hypothesis.** The expression from before #32374 overflows `int` for the upstream test shape, and the expression after the fix is exact for every 2D output.

**Result.** Confirmed in `lean/Bounds/MMQ/DstOffset.lean`, all on the three standard axioms. This is checked by the gate in `lean/Bounds.lean` and, independently of it, by a second check by the kernel (`lake env leanchecker Bounds`) and the axiom audit in the judge from `propozycje-do-harness/lean-judge/` (section 7):

- `offsetDst64_exact`: the 64-bit version has no overflow and returns the exact offset, given non-negative terms, a column index `jt*J` that fits in `int`, and an offset below 2^63.
- `offsetDst64_exact_2d`: for a 2D output (`wt = zt = 0`) it is enough that `jt*J` and the number of rows are valid `int` values. No assumption about the size of the output.
- `offsetDst32_exact`, `offsetDst32Overflow_2d_iff`: the 32-bit version was correct below 2^31, and for a 2D output it overflows exactly when the tile offset reaches 2^31.
- `Case32374`: shape 248320 × 8960. With `J = 128` tiles 68 and 69 overflow; for every width `J = 8…128` the last tile overflows. With wrap-around arithmetic tile 68 gets the offset −2,133,590,016 instead of 2,161,377,280; in C++ the overflow is undefined behaviour, so the kernel does not have to produce exactly this number.

`bv_decide` finds a counterexample for the 32-bit version: `jt = 68` for the test shape (the only one with `jt < 69`, checked at every build with `#guard_msgs`) and `jt = 3, J = 3, sCol = 691434269` in the general 2D search.

**Conclusion.** The model agrees with the description of the fix and with the comment next to the test ("column tiles starting past column 8648"). What remains is the check on the GPU (`docs/project1/03-reproduce-32374.md`).

**Fidelity of the model.** In the cloud, on the CPU: the expressions copied verbatim from `mmq.cuh` at commits `d4f5c260^` and `d4f5c260`, compiled with `g++ -fwrapv` (`-O0` and `-O2`), compared with the model on 21,796 inputs (the test shape for all `J`, boundary values, shapes around 2^31, 2^32 and 2^33, random ones). Matching values of both versions and both overflow flags; 15,020 inputs with a 32-bit overflow, 10,001 with a 64-bit one, 5,019 in which the overflow disappears after the fix. This is a test on the CPU, not on the GPU kernel. The files are in `propozycje-do-harness/difftest-dst-offset/` outside the repo, because `harness/` is changed by a human. After the audit (section 7) the test also checks the source code (four sites, operand types), computes the overflow flags with checking types instead of a hand-copied list of nodes, and has negative controls.

Outside the repo, only as a check: `bv_decide` proves the absence of overflow of the 64-bit version for a 2D output in about 3 s. It does not go into the library, because such a proof depends on an extra axiom.

## 2. Differences between the project description v0.5, `CLAUDE.md`, `START.md` and the code and tools

1. **`bv_decide` and the three-axiom rule.** Sections 0.1 and 0.2 (item 5) of the document assume proofs with `bv_decide`. In Lean 4.36.0 a goal closed by `bv_decide` using the SAT solver depends on an axiom `<name>._native.bv_decide.ax_…` (the SAT certificate is checked by compiled code), as with `native_decide`. A goal closed by the preprocessing alone (e.g. `x &&& x = x`) does not get such an axiom. Adopted solution: `bv_decide` only for counterexample search, proofs with `omega`, `decide` and lemmas.
2. **`-o MUL_MAT_ID` in `CLAUDE.md` and section 0.2.** The filter matches the exact operation name. The variants `MUL_MAT_ID_W4A4`, `MUL_MAT_ID_W4A8`, `MUL_MAT_ID_PREC_*` are skipped, and the test from #33136 is `MUL_MAT_ID_W4A4`. It needs `-o 'MUL_MAT_ID.*'`.
3. **Memory for the #32374 test.** Section 0.2 mentions an 8.9 GB output. A run with the comparison needs, according to the test code, about 36 GB of host memory at peak (an estimate, not measured).
4. **compute-sanitizer in WSL2.** `START.md` (the starter package, not in the repo) gives the status "preview". The current NVIDIA guide (13.5, 2026-11-02) lists it as supported; the guides up to and including 13.4 said "Preview Support" (corrected on Dec 1, section 8).
5. **llama.cpp `AGENTS.md`** at the pinned commit agrees with `CLAUDE.md`. It also has rules that `CLAUDE.md` does not: a new author (without a merged PR) may have only one open PR at a time; before `git push` one must go through `skills/code-review/SKILL.md`; the PR description has a fixed structure (two short sentences, then 1–3 paragraphs, the rest in `<details>`); only ASCII in code.
6. The starter message mentions version 0.4 of the document, version 0.5 was attached. I worked on 0.5.

Consistent with the code: the commits and test cases from section 0.2, the change sizes from the table in 0.7 (#32374: +7/−4, #33136: +4/−2), `can_use_q4` in `mmq.cu`, the replacement of 120 with 120a in CMake, `-lineinfo` with `GGML_CUDA_DEBUG`.

## 3. Candidates to check (hypotheses)

Both come from reading the code at the pinned commit while writing the model. **They are not confirmed on the GPU. I did not check with `gh` whether someone is already working on them** (this session had no access to the GitHub API; a web search showed no such PR, but that is not proof).

### K1. The write index of the MMQ output is still 32-bit

- Sites: `mmq.cuh` lines 504, 566, 576 (`dst[ids_dst[j]*stride + i] = …`) and the stream-k fixup, lines 1423 and 1460. `ids_dst[j]`, `stride` and `i` are `int`, so the product is computed in 32 bits. #32374 widened only the offset of the start of the tile.
- MoE path: here `offset_dst` is zeroed, and `ids_dst[j]` is the full column index of the output (`mmid.cu` line 58: `it*n_expert_used + iex_used`). So the product overflows for columns starting from element 2^31, i.e. when the MUL_MAT_ID output has more than 2^31 elements.
- Dense path: `ids_dst[j] = j < J`, so about 16.9 million output rows would be needed with `J = 128`. Unrealistic for language models.
- Example MoE shape: `test_mul_mat_id(GGML_TYPE_Q8_0, GGML_TYPE_F32, 16, 8, false, 8256, 32832, 64)`. The output has 8256 × 8 × 32832 = 2,168,487,936 elements (8.7 GB). The index `ids_dst[j]*stride + i` exceeds `INT_MAX` from element 2^31, i.e. from row 7232 of column 260,111 (token 32,513, the eighth expert); from column 260,112 (token 32,514) the product itself overflows. The same shape with type F32 is already in a disabled block of tests (added in #30072 for the Metal backend); the comment next to it gives the threshold for the token offset: tokens from 32,514.
- Practical significance: small. It needs `rows × n_expert_used × tokens in the ubatch > 2^31`, i.e. a very large ubatch. The same class as #32374 and as the widenings from #32965, which also covered offsets that do not overflow with today's shapes.
- Feasibility: the 8.7 GB output fits on the RTX 5080 Laptop; host memory as for #32374 (about 35 GB).
- What has to be done before any report: check for duplicates with the commands from `AGENTS.md`, model the write index in Lean (boundary shapes), run on the GPU before and after widening to `int64_t`.

### K2. The channel and sample strides are narrowed to `int` at the kernel boundary

- The host computes `stride_channel_dst` and `stride_sample_dst` as `int64_t` (`mmq_args`, `mmq.cuh` lines 1468–1469), and the kernel parameters are `int` (lines 1030–1031, 1326–1327).
- For the shape from #32374 both strides are 2,224,947,200 and after narrowing −2,070,020,096 (`Case32374.strideNarrowed_toInt`). This is harmless, because `zt = wt = 0`.
- With at least two channels and more than 2^31 elements per channel the offset would be wrong. The output would have to be larger than 16 GiB, so on our hardware this cannot be checked, and in llama.cpp such a shape is unlikely.

## 4. To decide

1. System on the laptop: native Linux, WSL2 or Windows (`docs/project1/01-environment.md`).
2. How much RAM the laptop has. It determines whether the "after the fix" variant of the #32374 test passes without a swap file.
3. Whether to accept into `harness/` the differential test and the sanitizer script from `propozycje-do-harness/`.
4. Whether to add the rules from item 2.5 to `CLAUDE.md`.
5. The license of the repo.

## 5. Next steps (proposed order)

1. On the GPU: environment, the sanitizer sample (81 NVFP4 cases), reproducing #32374.
2. Reproducing #33136 under the sanitizer and a Lean model of the allocation of `src1_scale` with the `J−1` padding.
3. A model of the write index (K1) and a decision whether to check it on the GPU.

## 6. Fixes after the external review (Nov 30, evening)

A static review pointed out three things. Checked:

1. **The test with `fail_if_success` was too weak. Right.** Confirmed experimentally: the same construction passes on a true statement for which the solver hits the time limit (no counterexample exists), and when the block ends with an error before `bv_decide`. Replaced with `#guard_msgs (substring := true)` with the text `error: The prover found a counterexample`. Control: a timeout, a successful proof and an unrelated error now fail the build.
2. **`sanitize.sh` without `--error-exitcode`. Right.** Without this option a run in which the tests pass and the sanitizer reports errors ends with exit code 0. Added `--error-exitcode 3` (not 1, to tell it from a failed test) and a second, independent reading of the log.
3. **A proof of the offset is not a proof of the safety of the kernel. Right**, and that is how the "Scope" section of `DstOffset.lean` described it. It is the scope of the step, not a mistake. Candidate K1 shows that this difference is real: the write index is computed in 32 bits regardless of the correct offset.

I found the same pattern as in item 1 in `integration/repro-32374/repro.sh`: the script always returned 0, and a naive fix ("the variant before the fix must fail") would take any failure for a reproduction, including running out of memory. Now the verdict is read from the log and distinguishes an access error, a value difference and a failure for another reason (`INCONCLUSIVE`). The logic is checked on synthetic logs built from the formats in the source code, not on output from the GPU.

**General conclusion.** A test that is meant to confirm an expected failure must recognize its kind. "It failed" is not enough.

## 7. Audit of my own checks (Nov 30, night)

Reason: the external review found a test that passed for the wrong reason. So I checked everything in the package that "checks" or "states" something. Method: for each check, build a case in which the protected property is broken, and see whether the check detects it. Every result below comes from a run unless stated otherwise.

**Hypothesis.** If one check passed vacuously, others may too.

**Result.** Confirmed. Found and fixed:

| No. | Place | What was wrong | Evidence | Fix |
|---|---|---|---|---|
| 1 | axiom gate | a typo in the library name gave "0 declarations checked, standard axioms only" | run | error when there are no declarations or no library directory |
| 2 | axiom gate | a file not imported in `Bounds.lean` was neither compiled nor checked | a file with a false theorem passed | the gate fails the build when a file from `Bounds/` is not imported |
| 3 | gate and `#print axioms` | an `example` with `sorry` gave only a warning | run | `warningAsError = true` in `lakefile.toml` |
| 4 | gate and `#print axioms` | a declaration added by a meta-program with the option `debug.skipKernelTC` passes the build, the gate and `#print axioms` ("does not depend on any axioms"), and "proves" `1 = 2` | run | cannot be fixed in the library; detected by `lake env leanchecker Bounds` and the judge (below) |
| 5 | gate | an `example` closed by `native_decide` or `bv_decide` passes (it is not stored in the environment) | run | described as a limitation of the gate; detected by the source scan in the judge |
| 6 | every check in the library | a weakened theorem (e.g. with an extra hypothesis `False`) passes everything | run | a snapshot of theorems and definitions in the judge, approved by a human |
| 7 | differential test | the overflow flags on the C++ side were computed by a hand-copied list of nodes, the same as in the model (a common mistake would be invisible) | reading | checking types: the flags follow from the real expression and the C++ rules; result unchanged (PASS, the same numbers) |
| 8 | differential test | it checked only the first of four sites in `mmq.cuh` and assumed the operand types | reading | `check_source.py`: four sites, the same expression, the type of `offset_dst`, `int` operands, three commits |
| 9 | differential test | an empty input generator gave PASS; no automatic negative control; the model could be stale relative to the sources | run | counts of inputs and classes, three wrong variants of the model must be detected, `lake build` before the test |
| 10 | `check_source.py` (new) | a site rewritten into another form dropped out of the check instead of failing it | found by its own negative test | broader recognition of sites and a comparison of their number between commits |
| 11 | `sanitize.sh` | "clean" at exit code 0 without evidence that the tests ran and that the sanitizer summarized anything; did not check whether the build has the debug pool | stubs | verdict from evidence in the log, `INCONCLUSIVE` (code 4), 16 scenarios on stubs |
| 12 | `sanitize.sh` | the "passed/run" counts swapped in the message; logs from the same second overwrote each other | found by a test | fixed |
| 13 | `repro.sh` | a verdict also for a backend other than CUDA; `OK` with a non-zero exit code counted as success; a worktree with local changes built without a warning | synthetic logs | `INCONCLUSIVE`, a check of the worktree and of the expression in `mmq.cuh` before the build |
| 14 | `hw/collect_env.sh` | did not say whether the llama.cpp clone is at the pinned commit | reading | the line `at_pinned_commit` |
| 15 | `01-environment.md` | a hard-coded number of declarations (70), stale after the first change | reading | a pattern instead of the number |
| 16 | `README.md` | "the 64-bit version is proved exact" and "So there is no `sorry`, no `native_decide`…" said more than was checked | reading | scope and limitations stated plainly |
| 17 | this notebook, K1 | an arithmetic mistake: 2,168,496,128 instead of 2,168,487,936 elements | recomputed | fixed; the other K1 numbers agree |
| 18 | `03-reproduce-32374.md` | "it would take too long under the sanitizer" given as a fact; the PR description attributed more strongly than the page says | reading, the PR page fetched again | "I don't know"; the PR description only says that the test fails on master |
| 19 | `01-environment.md` | three sentences about toolkit 13.x stronger than the source: "requires driver 580", "since version 13 the Windows installer does not include the driver", "supports architectures from Turing upwards" | NVIDIA pages fetched again | wording as in the source: 580 is the threshold of minor version compatibility (release 13.5 corresponds to the R620 branch), the driver outside the toolkit on Windows since 13.1, the removal of Maxwell, Pascal and Volta recorded with cuFFT 13.0 |

The other facts from NVIDIA's documentation in `01` and `02` I fetched again and they agree: the sanitizer options and their defaults, the fixes for Blackwell in release 2026.3, the known problem with IMEX channels, the SM 7.5 threshold, the status of the sanitizer in WSL2 and the absence of memory dumps, the deprecated `wsl-ubuntu` repository, the limitations of `nvidia-smi` in WSL2. The case counts from the table in `02` I recomputed (unchanged).

**Lean judge (proposal for `harness/`).** `propozycje-do-harness/lean-judge/run.sh` works on a fresh copy of `lean/` and does not use the gate. Seven checks: build configuration, dependencies, source scan, clean build, `leanchecker`, its own audit of axioms and coverage, a snapshot of theorems and definitions. `selftest.sh` breaks a copy of the library in 29 ways and checks which checks fail; the result of Nov 30 is in `propozycje-do-harness/README.md`.

**Observed along the way.**

- `leanchecker` ended with a segmentation fault in `libleanshared.so` (code 139) once in a few dozen runs, and the next 12 repeats passed. I don't know the cause. The judge repeats the run up to three times for codes above 128 and records it in the result.
- A theorem closed by `native_decide` passes `leanchecker` (the kernel accepts the axiom `Lean.ofReduceBool`), so the second check does not replace the axiom audit. Both are needed.

**What this audit does not cover.**

- Nothing was run on a GPU. `sanitize.sh` and `repro.sh` are checked on stubs and synthetic logs built from the formats in the source code and in NVIDIA's documentation. The format of the synccheck summary is unknown.
- The judge is not a sandbox. Building a Lean library runs its code (macros, elaborators). The source scan is a list of known names. In a hostile environment the judge has to run in a container on a fresh clone.
- The snapshot detects a change of a theorem, but a human judges whether the theorem says something useful.
- Rule 2 in `CLAUDE.md` says to check axioms with `#print axioms`. Item 4 shows that this is not enough. Changing the wording of the rule belongs to the owner of the file.

**Conclusion.** A check counts only once it has been shown that it can fail, and when "it failed" has a recognized reason. The judge must not be part of the code it judges.

## 8. Full review from scratch (Dec 1)

Reason: a request to review the whole project from the position of the strictest reviewer. I read all the files of the repo and of the proposals again. Every number, commit, line number, command and quote I checked in the llama.cpp code, in Lean or in the source; the results below come from runs unless stated otherwise.

**Does the repo "prove 1 = 2"?** No. The library passes the gate, `leanchecker` (the Lean kernel) and two checkers with separate code that ship with the 4.36.0 toolchain: `nanoda_bin` (in Rust) and `con-leche` (according to its description, acceptance in `--verified` mode has a proof that it excludes a proof of `False`; I did not check that proof). Both accepted the 20 theorems of the library and everything they use (2698 and 2427 declarations), with only the three standard axioms allowed. Negative control: each of them rejects a library with a "proof" of `1 = 2` added by skipping the kernel, with a local `axiom`, with `native_decide` and with `sorry`. The library with `1 = 2` from section 7 existed only in a working copy as a test attack; in the package it exists only as a test case of the judge (`selftest.sh`), built in a temporary directory.

A trap with these tools: the exporter and both checkers end with code 0 also on an empty export, and the exporter also when it does not find the given name (it only prints `PANIC`). So the judge checks that the exporter reported no error, that nanoda printed every expected theorem and that both counters are greater than zero.

**Found and fixed** (numbering continued from section 7):

| No. | Place | Problem | Evidence | Fix |
|---|---|---|---|---|
| 20 | `01-environment.md` | "Preview Support" lasted in the guides up to 13.4 (September 2026), not up to 13.1. I introduced this mistake on Nov 30, and row 19 of section 7 claimed that I had checked the status | guides 13.1, 13.2, 13.3, 13.4 and 13.5 fetched | fixed; `START.md` was right for toolkit 13.4 and older |
| 21 | `scan_tokens.py` (judge) | the scanner did not know Lean syntax: code after the character literal `'"'`, in the raw string `r#"…"#`, in the name `«a"b»`, in the interpolation `s!"{…}"` and `axiom` after `in` on the same line were invisible | 6 of 15 prepared attacks passed the v3 scanner | a small lexer; detects all 15; 5 new cases in `selftest.sh` |
| 22 | judge | `leanchecker` uses the same kernel as Lean, so there was no check by an independent implementation | – | a new check `kernels` (nanoda, con-leche, con-ron) with a check that nothing was skipped |
| 23 | `02-sanitizer-sweep.md` | a missing limitation of the method: the tensors of a test case lie in one buffer, so an access past the end of a tensor into a neighbouring tensor passes memcheck despite the debug pool | `ggml_backend_alloc_ctx_tensors` in `test-backend-ops.cpp`, `[TAG_ALLOC_SIZE_EXPAND]` in `ggml-cuda.cu` | added |
| 24 | `hw/collect_env.sh` | no `GGML_*`/`CUDA_*` variables and no CMake options, although rule 1 says to record the compiler flags; the compute-sanitizer version taken from the first line of the output (probably the name is there and the version further down; not checked on the real program) | reading | variables, options from `CMakeCache.txt`, `compute_cap`, the line with "Version" |
| 25 | notebook, K1 | an imprecise threshold: the index exceeds `INT_MAX` from row 7232 of column 260,111 (token 32,513), not only from column 260,112 | recomputed | fixed |
| 26 | notebook, sections 1 and 2 | the value −2,133,590,016 without the caveat that it is wrap-around arithmetic; 36 GB given as a measurement; references to `START.md`, which is not in the repo | reading | added |
| 27 | `03-reproduce-32374.md` | "similar numbers" 45 and 36 GB without an explanation of the difference | `git blame` of the comments in `test-backend-ops.cpp` | an explanation (my hypothesis: shared memory on the Mac) |
| 28 | `repro.sh`, `sanitize.sh` | an unused variable, an incomplete description of the exit codes, `SANITIZER_ARGS` split without `read -a`, the `=========` prefix hard-coded | shellcheck, reading | fixed |
| 29 | my fixes from this round | (a) a backtick in a new test case: bash executed `axiom` as a command, and the test passed with a truncated pattern; (b) a style fix in `gen_inputs.py` changed the order of random draws, i.e. the test inputs | bash warning; SHA-256 comparison of the output | fixed; the inputs are again byte-identical to v3 |
| 30 | `repro.sh` (my fix of Nov 30) | the source check before the build counted 1 of 4 `offset_dst` sites in the "before" variant, because three are aligned with extra spaces; it passed, and the log said "1 offset_dst sites" | the `DRY=1` log compared with the result of `check_source.py` | patterns robust to spaces, exactly 4 sites required; after a change of one site the script stops |

**Checked and consistent:** the line numbers in `mmq.cuh` (the four `offset_dst` sites, the kernel parameters, `mmq_args`, the write index), the sizes and parents of the commits of #32374 and #33136, the attribution of the 45 GB and 36 GB comments to #30072 and #33044, the claim about #32965 (PR description), the choice of MMQ for the test shape on sm_120 (`turing_mma_available`), all the case counts from `02`, the first build of the package on a clean machine (27 s, 9 packages, 199 MB), the differential test (PASS with `-O0` and `-O2`, the same numbers as on Nov 30).

**Remarks without a fix, for the owner's decision:**

1. A lot of infrastructure, zero results from the GPU. The next step is runs on the RTX 5080 (`01`–`03`), not more scripts.
2. The library proves facts about one expression, not about memory bounds. The first theorem that really concerns memory is the write index with the buffer size (K1).
3. The gap from row 23 is also an idea for an upstream contribution: a `test-backend-ops` mode in which every tensor gets its own allocation.
4. Rule 2 in `CLAUDE.md` says to check axioms with `#print axioms`; section 7 showed that this is not enough. Proposed wording: "`lake build`, `lake env leanchecker Bounds` and the independent checkers from the judge".
5. The repo has no license and no CI. Without CI nothing ensures that the published state passes the judge.
6. Mathlib is declared but unused: 9 packages and 199 MB on every fresh build.
7. The documents in `docs/projekt1/` and the notebook are in Polish, while `CLAUDE.md` says to write public texts in English. It depends on whether the owner considers these files public. (Settled on Dec 5: everything in English, section 14.)
8. A detail: in `offsetDst64_exact` the hypothesis `jt*J < 2^31` is unnecessary (in 64 bits this product does not overflow). The theorem is true, only weaker than it could be.

**Conclusion.** The weakest places were not in the proofs, but in what surrounds the proofs: in tools that pass on empty data, and in sentences that claim more than was checked. Every new check now gets a negative control and a check that it did not pass on empty input.

## 9. Two external reviews (Dec 1, morning)

Reason: a methodological review from Gemini (without access to the content of the files, only the notebook and the list of files in the ZIP) and a review of six files from OpenAI, with control cases. I checked every point in the code or by running it. The control cases, their scripts and the results for v4 and for the current version are in `propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/`.

**OpenAI: five confirmed places where a tool could report success without evidence**, and one sentence in the documentation. All reproduced on v4 and fixed:

| No. | Place | Problem | v4 → now |
|---|---|---|---|
| 31 | `sanitize.sh` | "clean" with a truncated `ERROR SUMMARY:` line, with a racecheck summary in a memcheck run, and with results of the CPU backend when `CUDA0` was requested. The script counted lines from anywhere in the log. I added four similar cases: two summaries, no banner, results of another backend, no backend header | 7 of 19 control cases gave `clean` instead of `INCONCLUSIVE`; now 19/19. Now only the block of the requested backend counts, and exactly one complete summary line of the requested tool. On the real `test-backend-ops` (a build without CUDA, `BACKEND=CPU`): `clean`, and a filter without matches gives code 4 |
| 32 | `repro.sh`, verdict | "illegal memory access" counted as a reproduction without a trace that the case under study was running (e.g. an error during initialization); `OK` without a summary line counted as a pass; in `DRY` mode two selected cases counted as "exactly one" | 6 of 14 control cases wrong; now 14/14 |
| 33 | `repro.sh`, test file | the file was excluded from the change check and then overwritten, so a manual edit in an old worktree was lost | v4: the edit lost; now the script stops and keeps it |
| 34 | `check_source.py` | only the last word of the type was taken: `unsigned int wt` read as `int`; likewise `unsigned long long offset_dst` dropped out of the check instead of failing it | v4: both code 0; now both code 1, the three real commits still 0 |
| 35 | judge, `--approve` | a failed write of the snapshot gave `RESULT: approved` and code 0 | now `FAIL` |
| 36 | judge, `kernels` | a comparison of the number of printed theorems, although the description (section 8) speaks of every name. Control: nanoda prints one theorem under a different name | v4: `PASS`; now `FAIL` (comparison of names) |
| 37 | `ref.cpp` | an incomplete last line skipped with code 0; fields from two lines joined into one record; the same with an empty line and no line end | v4: 5 of 7 controls with code 0; now code 3. The result on the generated inputs is byte-identical. The full differential test compares the number of lines, so the result of Nov 30 is unaffected (as the reviewer also wrote) |
| 38 | `03-reproduce-32374.md` | "The kernel would write about 8.5 GB before the buffer" as a fact | fixed: it is a result of the wrap-around model; with signed overflow (UB) the address depends on the code from `nvcc` |

Row 32 revealed something the review could not see. `test-backend-ops` prints the name of a case only after it has run, so after the program is aborted the name is not in the log. Moreover the log is a file: stdout is buffered, stderr is not, and `ggml_abort` flushes the stdout buffer only after printing the CUDA error to stderr (`ggml-cuda.cu:108–117`, `ggml.c:255–256`; the default logger writes to stderr, `ggml.c:316–320`, and `test-backend-ops` does not change it). So the error message stands in the log before the earlier printed device header, and checking the order would give a false `INCONCLUSIVE`. Solution: before the test, `test-backend-ops support` with the same filter (without running kernels) must list exactly this one case as supported, and an error counts when the test log has the `CUDA0` header and description and has no result line and no "tests passed". The presence of lines is checked, not their order. `DRY` mode on real builds of both variants: `ok`.

**Gemini: checking the points.**

- **Arithmetic** (the #32374 shape, K1): consistent, the reviewer recomputed the same numbers.
- **The hypothesis `jt*J < 2^31` in `offsetDst64_exact`.** In C++ `(int64_t) jt*J*stride_col_dst` is `((int64_t) jt * J) * stride_col_dst`, because the cast binds tighter than `*`; `jt*J` is computed in 64 bits (`mmq.cuh:1097`). The variant the reviewer worried about (`jt*J` in `int`) does not occur. The proof without this hypothesis passes on the three standard axioms (`propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/NoHjJ.lean`), so in this theorem it is unnecessary. It is needed in `offsetDst64_exact_2d` (it replaces `hTot` there) and in `offsetDst32_exact`: with `stride_col_dst = 0` and `jt*J = 2^31` the 32-bit version overflows (`decide` in the same file). So the justification from item 8 of section 8 was incomplete. I do not change the theorem; I described this in its comment.
- **Offset in elements versus in bytes.** The Scope section already said that pointer arithmetic is not modelled. I added that the bound in bytes follows from the bound in elements, which does not exist yet. (Too strong: corrected in section 10, row 44.)
- **`g++ -fwrapv` versus `nvcc`.** The notebook and the README already distinguished these ("a test on the CPU, not on the GPU kernel"). I stated it explicitly in `DstOffset.lean` and `ref.cpp`.
- **Mathlib: not removed.** The project description (lines 60, 444 and 592) requires Lean 4 with Mathlib, and the document is changed only on the owner's request. A measurement for the decision: without Mathlib a clean build takes 2.7 s and `.lake` has 1.3 MB; with Mathlib 27–37 s and 199 MB, mostly the download. (Removed on Dec 5, section 14.)
- **Retrying `leanchecker`:** now only for code 139. Control: 137 now gives one run instead of three, and 139 still three.
- **`.ruff_cache/` in the v4 package:** confirmed, two directories. My packaging mistake: removed and added to `.gitignore`; I checked the file list of the v5 package for such directories.
- **`120a`:** CMake at the pinned commit replaces `120` with `120a` itself (`ggml/src/ggml-cuda/CMakeLists.txt:88–105`; `01` already described this). The checklist in `00` says how to check it and why `CMakeCache.txt` still shows `120`.
- **The scanner as technical debt:** partly right. The theorems are protected independently by the kernels and the snapshot. But in 11 of 34 attacks of the self-test the scanner is the only protection: `native_decide` and `bv_decide` in an `example`, counterexample search, removal of the gate, `#eval`. Frozen, no extensions.
- **Disproportion of effort and tests on stubs:** right. The GPU scripts have the status of untested prototypes until the first run on the GPU, and rows 31–33 confirm it. Zero results from the GPU is not a choice, though: the runs need the owner's laptop.
- **K1 and K2:** K2 on hold. I did not check the claim that K1 needs an "extremely large ubatch" for specific models.
- **New documents requested by the review:** `docs/project1/00-first-run.md` (a checklist for the first run, with a performance baseline and a SASS dump) and `04-nvfp4-scales.md` (the NVFP4 scale buffer and a proposed memory-bounds theorem for the end of Project 1).

**To decide:** Mathlib (keep it as the document says, or remove it until the first import); the direction from `04` (the theorem on the `J−1` padding of `src1_scale` and `ids_dst`) as the end of Project 1 instead of more K1; approval of the 20 theorems in the judge (`--show`, then `--approve`).

**Conclusion.** All five bugs from the OpenAI review have the same pattern: the verdict came from the presence of a piece of text anywhere in the log or from a line count, not from complete, unambiguous evidence from the right source. Before the review I considered this class the most likely place of the remaining critical bugs, and so it was. Now every verdict requires evidence tied to the right backend, tool and case. Every fix has a control case that gives a wrong result on v4.

## 10. Second review round (Dec 1, afternoon)

Reason: a review of v5 from OpenAI (remarks on `repro.sh`, `run.sh`, `00`, `04`, `DstOffset.lean`, `check_source.py` and `ref.cpp`, with a description of control cases) and a code review from Gemini with a task list. I checked every point on v5 before the fix; I reproduced the bugs in code by running them. The control scripts and their results for v5 (or v4) and for v6 are in `propozycje-do-harness/wyniki-z-chmury-2026-12-01/kontrole/`.

**OpenAI: found and fixed** (numbering continued from sections 7–9):

| No. | Place | Problem | v5 → now |
|---|---|---|---|
| 39 | `repro.sh`, verdict | result lines counted from the whole log: a value difference in the `CPU` block gave "as expected" for `CUDA0` | v5: "as expected"; now `INCONCLUSIVE`. Result lines, "tests passed" and `Backend …: OK` count only in the block of the requested backend, and such lines of another backend give `INCONCLUSIVE` |
| 40 | `repro.sh`, `support` step | the exit code of `test-backend-ops support` was not checked, only the text `SUPPORTED` counted | v5: code 2 passed; now `INCONCLUSIVE`, and `SUPPORTED` must stand in the block of the requested backend |
| 41 | `repro.sh`, CUDA error | an error after the device description line, but before the case started (e.g. during initialization), counted as a reproduction | v5: "as expected"; now an error counts only after the start line of the case on `CUDA0` (description below) |
| 42 | judge, `--approve` | `cp` directly onto the approved file: a write interrupted halfway gave `FAIL`, but the previous snapshot was already gone | v5: the file truncated to 1024 B with `ulimit -f 1`; now byte-identical (a temporary file in the same directory, comparison, `mv`) |
| 43 | `04-nvfp4-scales.md` | (a) the hypothesis bounded `col_low + j`, but the scale index is `base + col_low + j`, so without a condition on the base (channel and sample) the conclusion did not follow; (b) the sentence that the expression is computed in `int` was wrong: `nchannels_y` is a `uint3` (`mmq.cuh:1030`, `1518`; `common.cuh:1093`), so `wt*nchannels_y.z*ncols_y` is computed unsigned in 32 bits | types as in the code; three hypotheses (an exact 32-bit base, `0 ≤ base + col_low ≤ N − 1`, `0 ≤ j ≤ J − 1`), from which the index ≤ N + J − 2 < N + J − 1 (N: the number of columns the buffer has scales for) |
| 44 | `DstOffset.lean`, "Scope" comment | the sentence from section 9 ("the bound in bytes follows from the bound in elements") was too strong, and the comment did not distinguish creating a pointer from an access | now: the pointer `dst + offset_dst` may be created for an offset from 0 to the number of elements (one past the end), reads and writes need an offset smaller than it; the file proves neither bound; a bound in bytes also needs the buffer size in bytes. Only the comment changed |
| 45 | `00-first-run.md` | paths relative to `external/llama.cpp` (`build-perf/...`) in a checklist whose rest runs from the repo directory; `| tee` without `pipefail` (the program's exit code was lost); two clock readings instead of continuous recording | everything from the repo directory, explicit `cmake` for `build` and `build-perf`, `set -o pipefail`, `mkdir -p results/perf`, telemetry every second in the background |
| 46 | `check_source.py` | the type read from one line: a type split by a block comment or a line end was not recognized, and a declaration in a comment counted as a real one | v5: 4 of 11 controls wrong; now 0. A lexer removes comments, strings and preprocessor directives; the reports for the three real commits unchanged |
| 47 | `ref.cpp` and `DiffTest.lean` | two different input readers: C++ accepted `+1`, `\f`, a tab as field separator and `0-1-2-…`, Lean accepted `1_000`, and only Lean accepted the last complete line without a newline | v5: 6 of 19 lines read differently; now 0. The same rule in both: split on spaces, trim spaces, tabs and line ends at the field edges, exactly 7 fields of the form `-?[0-9]+`. The result on the generated inputs unchanged |
| 48 | control scripts | ended with code 0 also on a mismatch | now code 1 |
| 49 | `01`, `03`, `CLAUDE.md` | `cmake --build … -j` without a number gives `make` with no job limit (checked on CMake 3.28); the CUDA backend has 211 `.cu` files, and WSL2 gets half of the Windows RAM by default. Found when asking about RAM in WSL2; I moved the fix from `CLAUDE.md` into my own files | `-j 8` in my files, a proposal for `CLAUDE.md` in a patch (below) |

**How the log ties a result to the case (rows 39–41).** `test-backend-ops` prints the name of a case only after it has run, and stdout reaches the log with a delay (section 9). So the test patch adds one line that prints `repro-32374: computing MUL_MAT(...) on CUDA0` to stderr right before the computation. The CUDA error also goes to stderr, so the order of these two lines is the order of the events. The verdict requires three pieces of evidence: a successful `support` with this one case in the `CUDA0` block, the start line, and a result line only from the `CUDA0` block. A missing start line gives `INCONCLUSIVE` even with an `OK` result, because then the program that ran does not come from the prepared test file.

**Deviation from the document.** Section 0.2 only mentions moving the case out of the `#if 0` block. The start line is an extra change in the test file, only in the worktree, never upstream. Described in `03`, sections 1 and 4; for the owner's acceptance.

**Gemini: tasks.**

- A scan gate in the judge: after a failed source scan the judge does not build the library, because the build runs its code. The self-test runs the judge in diagnostic mode (`JUDGE_DIAGNOSTIC=1`: build despite a failed scan), so that the pattern shows which other checks would detect the change; a new case `scan_gate` checks the default mode.
- `00`: GPU telemetry every second in the background, a PTX dump next to the SASS, a note on `llama-bench` on a real model.
- `review-bundle-nvfp4.md` (outside the repo): the full `00` and `04` and quotes with line numbers from `mmq.cu`, `mmq.cuh` and `common.cuh` at the pinned commit and, for comparison, at the parent of #33136, with SHA-256 of the files. I did not start new `.lean` files for `src1_scale`.
- Changes in the owner's files prepared as patches in `zmiany-do-zatwierdzenia/` (next to the repo), nothing applied: `claude-md.patch` (rule 2, `-j 8`, the filter `-o 'MUL_MAT_ID.*'`) and `bez-mathlib.patch` (with three lines of the project description). Both apply in either order. Without Mathlib the judge and the self-test pass, and the 37 `DECL` lines of the snapshot are identical (only the `CONF` lines of the configuration change).

**Checked again on v6.** `lake build` from scratch (4 s) and `lake env leanchecker Bounds`: no errors. Judge: 8 × `PASS`, and the approved snapshot is byte-identical to the v5 snapshot, so the approval will cover the same 37 theorems and definitions. Self-test of the judge: 37 cases, all as expected (including the new `scan_gate`). Differential test: `PASS` with `-O2` and `-O0`, the same numbers as on Nov 30. `DRY` mode on real builds of both variants: `ok`, and both binaries contain the start line. All control scripts: 0 mismatches. Repeated on the package unpacked into an empty directory: build, `leanchecker`, judge (8 × `PASS`) and self-test (37/37); both patches from `zmiany-do-zatwierdzenia/` apply there in either order.

**Observed along the way.** A worktree prepared by `repro.sh` from v5 has a test file without the start line. v6 treats it as a manual edit: it stops and prints a command that restores the file. Nothing has been run on the GPU yet, so this does not affect the owner. Also, ruff 0.16.9 with the default rules reported three style remarks in the judge's files, already present in v5 (`check=False` in `subprocess.run`, parentheses around a concatenated regular expression, `re.DOTALL` instead of `re.S`). Fixed without a change in behaviour: the scanner's patterns and functions compared programmatically before and after are identical, and the self-test on the unpacked v6 package gave 37/37 again.

**Answers to section 4** (Dec 1): WSL2; RAM: the laptop 64 GB, the computer with the RTX 3070 32 GB. The "after the fix" variant of #32374 needs about 36 GB of host memory, so WSL2 on the laptop must get more than the default half of the RAM (`01`, section 2, WSL2, step 4: `memory=48GB`, `swap=32GB`). On the RTX 3070 (8 GB) this test does not fit, because the output alone is 8.9 GB.

**To decide:** the patches from `zmiany-do-zatwierdzenia/`; the start line in the test patch (a deviation from section 0.2); approval of the judge snapshot (`--show`, then `--approve`); the start on the laptop according to `00`.

**Conclusion.** Rows 39–41 are the same class as row 32: a verdict from evidence that was not tied to the right backend, exit code or moment. Rows 46–48 are this class in the auxiliary tools: a source check that could miss a changed type, two readers that could read the same input differently, and control scripts that ended with success on a mismatch. Row 42 is a write that destroyed the previous state on failure, and rows 43–45 and 49 are sentences and commands less precise than the code. None concerned the proofs: the theorems and definitions are byte-identical to v5 and pass all checkers. What remains most uncertain is how my scripts read real logs from the GPU. No synthetic log will settle that; the first run will.

## 11. Review of v6 (Dec 1, evening)

Reason: a review of v6 (the packages `review-bundle-krok1.md` and `review-bundle-nvfp4.md`). Result of the review: no critical bugs. Recommendation: stop hardening the step-1 scripts until the first logs from the GPU, and no v7 package. I follow it: the changes of this round are only in `00`, `04` and this notebook, as a patch on v6.

**Checked in the code (pinned commit):**

- **The condition for `ids_dst`: right.** `col_low + j` is computed in `int` before indexing (`mmq.cuh:1122`, 1210, 1440), so it needs `N + J − 1 ≤ 2^31`. For the scale, `j` is added by pointer arithmetic and `N ≤ 2^31` is enough. In addition (mine): the default `col_low = jt*J` and `col_low + J` (1093–1094) are computed in `int` in MoE too, where `jt < ⌈N/J⌉ + ne02`; there it needs `N + (ne02 + 1)·J ≤ 2^31`. Description: `04`, section 2.
- **The padding is uninitialized: right.** Quantization writes scales only for existing columns, `mm_ids_helper` writes `ids_dst` only at positions `[0, N)`, and the pool does not zero memory (`04`, section 3b).
- **`NaN` through `tmp_fixup`: does not reach the result.** The fixup kernel reads all `J` columns from `tmp_fixup`, but writes to `dst` only `j < j_sup` (`mmq.cuh:1376–1380`, 1419–1423, 1456–1460; `04`, section 3c). `initcheck` will probably report the reads of the padding; that matches the code.
- **`tile_spec`:** for non-empty tiles `0 ≤ col_low < col_high ≤ N`, provided that the expert identifiers lie in `[0, ne02)`; the code does not check this (`04`, section 3a).
- **`00`:**
    - step 5: a subshell with `trap` and timestamps. Checked on stubs of `nvidia-smi` and `test-backend-ops` (a normal run, a failed measurement, Ctrl+C in the middle): the telemetry always ends together with the block;
    - step 6: a dump of one kernel instead of the whole library (checked with CUDA 13.5, item below);
    - step 3: an optional `initcheck`.
- **`check_source.py` and digit separators (`1'000`): right**, `blank()` takes the apostrophe for the start of a character literal. `mmq.cuh` has no such numbers; I leave it (the differential test is frozen).

**Checked with the CUDA 13.5 tools in the cloud** (with the owner's consent; compilation without a GPU). I compiled the file `mmq-instance-nvfp4.cu` from the pinned commit for `sm_120a` with the flags from `ggml-cuda/CMakeLists.txt` (without `-lineinfo`, as `build-perf`):

- The commands from step 6 work on this library after two changes. `--list-text` prints lines `SASS text section N : x-<name>.sm_120a.elf.bin`; the pattern finds 192 NVFP4 kernels, and the selection matches exactly one. `--function` needs the mangled name and narrows the SASS (1.2 MB instead of 138 MB for the whole file). It does not narrow the PTX, though (256 functions of 256), so the PTX of one kernel is now cut out by `awk` (the first change). The second: the names are demangled by `c++filt` from binutils, which always comes with `g++`; `cu++filt` from the toolkit could not be checked here, because the PyPI package contains only a header.
- The machine code of the kernel `mul_mat_q<(ggml_type)40, 128, false, (ggml_prec)40, false, false>` has 256 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` instructions: MMA on FP4 with UE4M3 block scales. The first fact for Project 2.
- `nvcc` memory (so far "not measured" in `01`): three heavy files took 0.65 to 1.09 GiB per process at peak, and compiled in 47 to 125 s on 2 cores. So `-j 8` is on the order of a few GiB. Added to `01`.

**What I did not check:** the full build of the CUDA backend, and whether `initcheck` works in WSL2. No command was run on the GPU.

**Conclusion.** The review of v6 found no bug in the tools, only a gap in the specification of the next step (the condition for `ids_dst`). While checking it, reading the code gave one more condition (the default `col_low` in MoE). That is an argument for letting the Lean model, not a list in a document, settle the hypotheses of the theorem.

## 12. Upstream state and training cost: conclusions for the project (Dec 4–5)

**Upstream state on Dec 4** (master 117 commits ahead of the pinned commit; issues searched with the GitHub API, the search is not exhaustive):

- K1 unchanged: `mmq.cuh:504`, 566 and 576 as at the pinned commit. I found no issue. The same kind of bug in MMF has an open PR #32175.
- `test-backend-ops` still allocates the tensors of a case in a common buffer (`ggml_backend_alloc_ctx_tensors`). I found no proposal for separate allocations. The open PR #26167 is a different sanitizer: races in the backend scheduler, `GGML_SCHED_SANITIZE=1`. In its review ggerganov wants it to be possible to add further sanitizers.
- A new issue #33687 (Dec 4): MoE models fail with "invalid argument" in `ggml_cuda_mul_mat_q`, right after `mm_ids_helper`, on sm_86 and sm_89 with CUDA 13.1 in b12974. b12919 works, CUDA 12.9 works, sm_120 works. The RTX 3070 is sm_86. The pinned commit (b12867) is older than b12919.
- #32610 (merged Dec 2): MMQ for a small number of rows also for NVFP4. Someone is actively working on NVFP4 in MMQ; this must be taken into account before Project 2.
- Contribution options, to decide: (1) #33687 on the 3070: reproduction, bisection, sanitizer; (2) separate allocations in `test-backend-ops`, first as an issue; (3) K1 with a test on the GPU.

**Training cost.** Reason: a post from Dec 4 saying that most Claude models released in 2026 were trained below 1e26 FLOP, and a cost estimate from another post ($157M, 76% for RL). I recomputed it: the result matches with 5 PFLOPS FP8 per GB300 GPU; with BF16 it comes to about $313M. Caveats: 1e26 is an upper bound for "most" models, the MFU and the 60/40 split are the author's assumptions, and the cost of one final run is not the cost of making a model.

Conclusions for the project:

- In this cost model RL is the most expensive part, because the author assumed an MFU of 7.5% for it; I understand that is because of generating answers. Doubling this MFU to 15% lowers the total by 38%. Generation in small batches is the same regime as our measurements at small n.
- Step 5 of `00` measures this quantity on the laptop. At `n = 1` the NVFP4 and Q4_K cases read the same number of weight bytes (33,030,144 B, 4.5 bits per weight in both formats), so the difference in time is a difference of the kernels, not of the format. The way to compute it is in `00`, step 5.
- FP4 speeds up decoding mainly through fewer bytes: 4.5 bits per weight versus 8.5 for Q8_0.
- An argument for the blog post: a bug in an inference kernel used to generate data for RL does not spoil one answer, but silently the training data. Hence the value of proved bounds for buffers such as `src1_scale`.

**Conclusion.** The most expensive part of this calculation is the same regime the project works in, only at laptop scale. The first number to show it will be the bandwidth at `n = 1` from step 5.

## 13. Guards modelled on rltraffic (Dec 5)

**Why.** I went through `.claude/` in rltraffic (commit `1c0b2602`, Nov 30): five agents, five commands, a guard `scripts/claude_guard.sh` that runs after every command and edit, and a `commit-msg` hook. The hook was created because the rule about trailers in commits was broken there 25 times, when a session got a conflicting instruction and resolved it silently. The cloud session in which I write this also got an instruction to add `Co-Authored-By` and `Claude-Session`. Decision (option A): guards first; the agents `llama-cartographer` and `reviewer` after the logs from steps 1–4; skills only for procedures checked once by hand. We do not carry over the coordinator from rltraffic, because the owner, the conversation in the project and this notebook play that role.

**What `zmiany-do-zatwierdzenia/zabezpieczenia.patch` adds:**

- `githooks/commit-msg` refuses `Co-Authored-By` and `Claude-Session`.
- `githooks/pre-commit` with `githooks/lean_tokens.py` refuses a commit in which the staged files under `lean/` contain tokens from rule 1 of the judge. The list and the lexer are copied unchanged from `scan_tokens.py`. The gate is the commit, not every edit (as I proposed in the conversation), because a sketch with `sorry` while working is normal.
- `.claude/hooks/guard.sh` (PostToolUse) reads `git status` after every command and edit. It reports changes in `harness/`, `docs/project-description.md`, `integration/LLAMA_CPP_COMMIT`, `.claude/settings.json`, `.claude/hooks/` and `githooks/`, and changed, moved or deleted committed files in `results/`.
- `.claude/hooks/session-start.sh` (SessionStart) prints the GPU state, `nvcc`, the pinned commit and the clone, `git status`, and whether the git hooks are enabled.
- `.claude/settings.json`: `deny` for editing the settings, the hooks and `githooks/`, for `--no-verify` and for changing `core.hooksPath`; `ask` for `harness/`, `docs/project-description.md` and `integration/LLAMA_CPP_COMMIT`.

**Check, in the cloud.** `.claude/hooks/selftest.sh`: 53 cases in a temporary repo. Every refusal case also checks the reason of the refusal, not only the exit code: the first version of the test counted a "refusal" that was an empty commit, because a directory was missing. 11 mutations of the hooks (among others the guard without `harness/`, the scanner without removing comments, the hook reading the working tree instead of the index): the test detects each one. The patch applies alone and with the two others in every order, and the same set of patches gives an identical tree. Logs: `zmiany-do-zatwierdzenia/wyniki-zabezpieczenia/`.

**Limitations.** Bash rules are not a security boundary (`git -c core.hooksPath=… commit` gets past them); every commit needs the owner's approval anyway. The guard sees only what git sees, so not changes in the ignored `.claude/settings.local.json` (only the `deny` rule works there). As long as a change in a protected path is not committed, the guard repeats the report after every command. Repeating steps 5 and 6 of `00` after their results are committed will be reported as overwriting, because `00` uses fixed names, while `results/README.md` recommends names with a date.

**The laptop environment (Dec 5, from the terminal; `hw/collect_env.sh` will confirm).** WSL has 47 GiB of memory, 16 GiB of swap and 16 cores. The package versions (git 2.53, Boost 1.90, apt 3) point at Ubuntu 26.04. There `cuda-toolkit` from the Ubuntu repository is 13.1, so CUDA is installed as `cuda-toolkit-13-5` from NVIDIA's `ubuntu2604` repository. Conda activates itself (`(base)`) and has to be turned off for work in the repo, so that it does not substitute tools. With an empty system 13 GiB are in use, 11 GiB of them "shared", while `/dev/shm` is empty and processes take about 1 GB. To be explained before reproducing #32374, which needs about 36 GB.

## 14. Public repository, license, English, first GPU reading (Dec 5)

- The repository is public since Dec 5: https://github.com/RusieckiFilip/lean-gpu-lab. History: an import commit (40 files, the state of the package of Dec 5) and the commit with the guards from section 13.
- License (section 4, item 5): MIT OR Apache-2.0, at the user's option (the owner's decision). Files `LICENSE-MIT` and `LICENSE-APACHE`; the patch in `integration/repro-32374/` and the quoted llama.cpp code stay under llama.cpp's MIT license (`THIRD_PARTY_NOTICES.md`).
- Language: all documents in the repository are in English (the owner's decision; `CLAUDE.md`, rule 6). Translated: `CLAUDE.md`, the project description (`docs/dokument-wstepny.md` → `docs/project-description.md`), `docs/projekt1/` → `docs/project1/` with English file names, and this notebook. The Polish originals are in the git history (the import commit) and, locally, in the ignored directory `pl/`. Together with the translation the two pending patches were applied (the owner's decision): `claude-md.patch` (rule 2 with `lake build`, `leanchecker` and the judge; `-j 8`; `-o 'MUL_MAT_ID.*'`) and `bez-mathlib.patch` (Mathlib is no longer a dependency; `lean/lakefile.toml`, `lean/lake-manifest.json`, `lean/README.md`). Two corrections made while translating: the CUDA backend has 211 `.cu` files (76 plus 135 template instances), where `01` said "more than 100" and row 49 of section 10 "more than 200"; and `01` now says how to install CUDA 13.5 on Ubuntu 26.04.
- First reading of the GPU, from `session-start.sh` in WSL: `NVIDIA GeForce RTX 5080 Laptop GPU, 610.74, P8, 45, 465 MiB, 16303 MiB, 7.65 W`. Driver 610.74 is the R610 branch, the pair for CUDA 13.3; CUDA 13.5 corresponds to R620 (`01`, section 2). 13.5 will run on 610 under minor version compatibility, with a limited feature set. To decide before installing CUDA: update the Windows driver to R620 (recommended), 13.5 on 610.74, or CUDA 13.3.
