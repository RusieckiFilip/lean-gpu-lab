# lean-gpu-lab

Research repository for low-level optimization and verification of NVIDIA GPU kernels for local inference of open-weight models, with proofs in Lean 4. Main practical goal: better support for consumer Blackwell (RTX 50, sm_120). Results are meant to reach projects people already use (llama.cpp, vLLM) as fixes and bug reports.

Full project description: `docs/project-description.md` (version 0.5). Before working on Project 1 read its section 0, and for other decisions the relevant sections. Change the document only when I ask; report differences between it and the code.

## Current goal: Project 1

Verification of memory bounds in the llama.cpp CUDA kernels: the MMQ path, including native FP4 on sm_120.

1. Reproduce known bugs (#32374, #33136) on the GPU and as counterexamples in Lean.
2. Prove in Lean that the fixed versions are correct.
3. Look for new cases: the Lean model points at shapes, `compute-sanitizer` checks them on the GPU. Bugs come in families, so after every known fix check the related kernels (section 0.7 of the project description).
4. Contribute the results to llama.cpp: test cases, bug reports, fixes.

Commits, test cases and commands are in section 0.2 of the project description.

## Hardware

- RTX 5080 Laptop (Lenovo): Blackwell sm_120, 16 GB VRAM. Main machine.
- RTX 3070 (desktop): Ampere sm_86, 8 GB VRAM. Reference point; I can bring results from it by hand.

At the start of a session check `nvidia-smi` to know which machine we are working on.

## Boundaries (non-negotiable)

- We do not modify firmware, VBIOS or drivers.
- We do not bypass vendor protections or locks, including tensor core limits.
- We do not write to GPU registers outside the official API.
- We respect licenses.

Open-source tools and experimental study of undocumented hardware behaviour are allowed. If a task gets close to any of these boundaries, stop and ask.

## Working rules

1. Correctness before speed. Every result must be reproducible: record the llama.cpp commit, the CUDA and driver versions and the compiler flags.
2. Lean: proofs only on the three standard axioms (`propext`, `Classical.choice`, `Quot.sound`), without `sorry` and `native_decide`. Check this with `lake build` (the axiom gate), `lake env leanchecker Bounds` and the judge `propozycje-do-harness/lean-judge/run.sh` (two independent checkers); `#print axioms` alone is not enough (notebook, section 7). `lake build` must pass without errors.
3. The Lean model is checked with differential tests against the real C++ code.
4. Check facts in the code and in sources. If you don't know something, or something is already fixed or known, say so plainly.
5. Small steps: after each step show the result and propose the next one. Before big decisions show 2–3 options with pros and cons.
6. Talk to me in Polish. Write code, comments, commits, the documents in this repository and public texts in English.
7. Do not install system packages, drivers or CUDA without asking.
8. Run long tasks (compilation, sanitizer) in the background and save the logs in `results/`.
9. `harness/` is the judge (tests and measurements). Change it only when I explicitly ask.

## llama.cpp

- Clone in `external/llama.cpp` (ignored by git in this repo). Record the pinned commit in `integration/LLAMA_CPP_COMMIT`.
- Build for the sanitizer (in `external/llama.cpp`):
  - `cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_DEBUG=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release`
  - `cmake --build build --target test-backend-ops -j 8` (a bare `-j` runs `make` with no job limit; in WSL2 memory may run out)
  - `GGML_CUDA_DEBUG` adds `-lineinfo`, and CMake itself replaces 120 with 120a (FP4 instructions). For performance measurements use a separate build without `GGML_CUDA_DEBUG`.
- Sanitizer: `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0 -o 'MUL_MAT_ID.*'` (a bare `-o MUL_MAT_ID` matches only the exact name, so it skips the variants `_W4A4`, `_W4A8` and `_PREC_*`, among others). The debug pool allocates memory to the byte, so memcheck sees even small overruns. Under the sanitizer the tests are very slow; narrow them with the options `-o` (operation) and `-p` (pattern).

## Contributing to llama.cpp (rules from `external/llama.cpp/AGENTS.md`)

- Before you prepare a bug report or a PR, read section 0.7 of the project description: the pattern of accepted fixes (cause, minimal change, evidence before and after). Add a new test only when it covers a path that no existing test checks.
- Ask me before every `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create` and `gh issue comment`.
- In commits use `Assisted-by: Claude Code`, never `Co-Authored-By`.
- End public texts (PRs, issues, comments) with the footer `_Written with Claude Code_`. Fill in the AI-use section of the PR template truthfully.
- Before working on something, check that nobody is already working on it (open PRs and issues).
- Do not send many PRs in a short time and do not open PRs with minor fixes.
- I must understand every change sent upstream: before sending it, explain it to me and show the test results.

## Repository layout

As in section 10 of the project description. Project 1: model and proofs in `lean/Bounds/MMQ/`, test and sanitizer scripts in `harness/`, patches for llama.cpp in `integration/`, logs and results in `results/`.

## Commands

When we settle the build and test commands (Lean, llama.cpp, scripts), add them here briefly.

As of 2026-12-05. The Lean commands are checked (Lean 4.36.0). Commands that need a GPU have not been run on the hardware yet.

- Git guards (the owner enables them in his own terminal, once per clone: `git config core.hooksPath githooks`): `githooks/commit-msg` refuses `Co-Authored-By` and `Claude-Session` lines; `githooks/pre-commit` refuses a commit in which files under `lean/` contain `sorry`, `native_decide`, `axiom` or another shortcut from rule 1 of the judge (a sketch with `sorry` while working is fine; the gate is the commit). Test of all hooks: `.claude/hooks/selftest.sh`.
- Claude Code hooks (`.claude/settings.json`): at the start of a session `.claude/hooks/session-start.sh` prints the GPU state, `nvcc`, the pinned commit and `git status`; after every command and edit `.claude/hooks/guard.sh` reports changes in `harness/`, `docs/project-description.md`, `integration/LLAMA_CPP_COMMIT`, `.claude/settings.json`, `.claude/hooks/`, `githooks/` and in committed files under `results/` (results are only added). The session does not change `.claude/settings*.json`, `.claude/hooks/` or `githooks/` at all; changes come as patches in `zmiany-do-zatwierdzenia/`. `harness/`, `docs/project-description.md` and `integration/LLAMA_CPP_COMMIT` only when the owner asks, after asking for approval.
- Lean (in `lean/`): `lake build` (warnings are errors, the axiom gate at the end), then `lake env leanchecker Bounds` (the kernel checks everything again). Add a new module to the imports in `lean/Bounds.lean`.
- Independent check of the proofs (two checkers outside Lean's kernel, from the toolchain): `lean/README.md`; the judge in `propozycje-do-harness/lean-judge/` does it automatically (outside the repo, waiting for the owner's decision).
- `bv_decide` only for counterexample search: in `*Search.lean` files, under `#guard_msgs` with the text `error: The prover found a counterexample`, never through `fail_if_success`. Proofs with `omega`, `decide` and lemmas.
- Environment versions: `hw/collect_env.sh` (read only; also records the `GGML_*`/`CUDA_*` variables and the CMake options of the build).
- Reproducing #32374: `JOBS=8 integration/repro-32374/repro.sh pre|fix|both`; log in `results/repro-32374/`, exit code 0 only for the expected result, `DRY=1` without a GPU.
- `test-backend-ops -o MUL_MAT_ID` matches the exact name and skips, among others, `MUL_MAT_ID_W4A4`, `_W4A8`, `_PREC_*`; all variants: `-o 'MUL_MAT_ID.*'`.
- Performance measurement: `test-backend-ops perf -b CUDA0 -o MUL_MAT -p 'type_a=nvfp4'` on the build without `GGML_CUDA_DEBUG`; the `perf` mode has its own set of cases (NVFP4 only in `MUL_MAT`). Telemetry `nvidia-smi … -l 1` in the background for the whole measurement (`00`, step 5).
- Mathlib is not a dependency. When a file needs it: `[[require]]` in `lean/lakefile.toml` with the tag matching `lean-toolchain`, `lake update`, `lake exe cache get`. Lean and Mathlib change together.
- Steps: `docs/project1/`; the order of the first runs on the GPU: `docs/project1/00-first-run.md`.
