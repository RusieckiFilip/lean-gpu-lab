# lean-gpu-lab

Research repository for low-level optimization and verification of NVIDIA GPU kernels for local
inference of open-weight models, with proofs in Lean 4. The practical goal is better support for
consumer Blackwell (RTX 50, sm_120). Results are meant to reach users as fixes and bug reports in
projects they already use (llama.cpp, vLLM), not as a library to install.

Status: early setup. The project description is in Polish: [docs/dokument-wstepny.md](docs/dokument-wstepny.md).

## Current work: Project 1

Memory bounds of the llama.cpp CUDA kernels, MMQ path (quantized matrix multiplication), including
the native FP4 path on sm_120.

- [lean/Bounds/MMQ/DstOffset.lean](lean/Bounds/MMQ/DstOffset.lean): model of the dst tile offset
  expression fixed by llama.cpp #32374. Proved: the 32-bit expression overflows on the upstream
  test shape; the 64-bit expression has no overflow and gives the exact offset for every 2D dst
  whose column index and row count are valid `int` values. This is one expression, not the
  kernel: allocation sizes, the write-back index and the MoE path are not modeled yet.
- [integration/repro-32374/](integration/repro-32374/): script and patch to reproduce #32374 on a GPU.
- [docs/projekt1/](docs/projekt1/) (Polish): the order of the first runs on the GPU
  (`00-pierwsze-uruchomienie.md`), environment setup, first compute-sanitizer sweep, reproduction
  steps, and a note on the NVFP4 scale buffer with a proposed memory-bounds theorem
  (`04-skale-nvfp4.md`).

## Layout

| Directory | Contents |
|---|---|
| `docs/` | Project documents. `docs/sm120/` will hold the public sm_120 knowledge base. |
| `hw/` | Hardware profiles: specification and measurements. `collect_env.sh` records versions. |
| `microbench/` | CUDA/PTX microbenchmarks: memory, mma, L2, numerics. |
| `kernels/` | Candidate kernels and their reference versions. |
| `lean/` | Lean 4 project (Lake). `Bounds/` is Project 1. |
| `harness/` | The judge: tests and measurements. Edited by a human only. |
| `discovery/` | Configuration of the evolutionary engine and agents. |
| `integration/` | Patches and scripts for llama.cpp. `LLAMA_CPP_COMMIT` is the pinned commit. |
| `results/` | Logs and results, each with the hardware and software versions. |
| `notebook/` | Lab notebook: hypothesis, result, conclusion. |
| `external/` | Not tracked. The llama.cpp clone lives in `external/llama.cpp`. |

## Lean

```sh
cd lean
lake build
```

The toolchain is pinned in `lean/lean-toolchain`, the dependencies in `lean/lake-manifest.json`.

What `lake build` checks:

- Warnings are errors (`lean/lakefile.toml`), so a `sorry` fails the build, also in an `example`.
- The axiom gate at the end of `lean/Bounds.lean` fails if a file of `lean/Bounds/` is not
  imported, or if a declaration depends on an axiom other than `propext`, `Classical.choice`
  and `Quot.sound`.

What it does not check: an `example` closed by `native_decide` or `bv_decide` (an `example` is
not stored), a declaration that a meta-program added without the kernel, and whether a statement
says something useful. The gate is part of the library it checks, so it is a convenience, not the
judge.

Checks that do not depend on the library (see [lean/README.md](lean/README.md)):

- `lake env leanchecker Bounds` lets Lean's kernel check every declaration of the compiled files
  again.
- Two checkers that share no code with Lean's kernel ship with the Lean 4.36.0 toolchain:
  `nanoda_bin` (Rust) and `con-leche` (its help text states a proof that acceptance excludes a
  proof of `False`).
  On 2026-12-01 both accepted the 20 theorems of the library and everything they use, with
  `propext`, `Classical.choice` and `Quot.sound` as the only permitted axioms. Both rejected a
  test library that "proves" `1 = 2` by skipping the kernel.

Whether a statement says what the text around it claims is for a human to judge; nanoda can print
every statement without the notation of the library.

## Boundaries

- No modification of firmware, VBIOS or drivers.
- No bypassing of vendor protections or locks, including tensor core limits.
- No writes to GPU registers outside the official API.
- Licenses are respected.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
this repository by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

The patch in `integration/repro-32374/` and the short quotes of llama.cpp source code in `docs/`
and `notebook/` come from llama.cpp and stay under its MIT license (Copyright (c) 2023-2026 The
ggml authors); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
