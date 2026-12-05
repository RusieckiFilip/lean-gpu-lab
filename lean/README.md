# lean

Lean 4 project (Lake). Toolchain: see `lean-toolchain`. Mathlib is pinned to the matching release
tag in `lakefile.toml`; the exact revisions are in `lake-manifest.json`.

```sh
lake build                    # builds the Bounds library (warnings are errors) and runs the axiom gate
lake env leanchecker Bounds   # the kernel checks every declaration of the compiled files again
lake exe cache get            # prebuilt Mathlib, needed only once a file imports Mathlib
```

## Independent checks

The axiom gate and `leanchecker` use Lean's own kernel. The Lean 4.36.0 toolchain for Linux also
ships checkers with their own code. They read an export of the environment written by
`leanexport`:

- `nanoda_bin`: a type checker written in Rust. Its JSON configuration lists the permitted axioms
  and can print declarations without the notation of the library (`nanoda_bin --help`).
- `con-leche` and its port `con-ron`: according to their help text, acceptance in `--verified`
  mode is proved (in Lean, `ConLeche.no_proof_of_False`) to imply that the checked environment holds
  no proof of `False`. I have not checked that proof.

The judge proposed for `harness/` runs them on every theorem of the library. By hand, for one
theorem and everything it uses:

```sh
bin="$(lake env printenv LEAN_SYSROOT)/bin"
lake env leanexport Bounds -- Bounds.MMQ.offsetDst64_exact_2d > /tmp/export.ndjson
"$bin/con-leche" --verified /tmp/export.ndjson     # expect: con-leche: accepted N declarations (--verified)
```

Two pitfalls, both seen here: `leanexport` ends with status 0 when it cannot find a name (it only
prints `PANIC` on stderr), and the checkers accept an empty export. Check that the export is not
empty and that the count is positive.

## Libraries

| Directory | Layer | Status |
|---|---|---|
| `Bounds/` | Memory bounds of kernels (Project 1) | started |
| `Formats/` | L0: formats and bits | empty |
| `Transforms/` | L1: correctness of transformations | empty |
| `Numerics/` | L2: numeric bounds | empty |
| `CostModels/` | L3: cost models | empty |
| `PTX/` | L4: PTX semantics, synchronization, memory | empty |
| `Kernels/` | L5: equivalence of whole kernels | empty |

Only `Bounds` is declared in `lakefile.toml`. Add a `[[lean_lib]]` entry when another library gets
its first file.

## Bounds

- `Bounds/CInt.lean`: C `int` and `int64_t` as bit vectors, signed overflow, link to exact integers.
- `Bounds/MMQ/DstOffset.lean`: the dst tile offset of the llama.cpp MMQ kernels (#32374).
- `Bounds/MMQ/DstOffsetSearch.lean`: counterexample search with `bv_decide`.
- `Bounds/AxiomGate.lean`: the `#assert_standard_axioms` command.
- `Bounds.lean`: imports every module and runs the gate. The gate fails if a file of `Bounds/` is
  not imported there.

## Rules

- Proofs depend only on `propext`, `Classical.choice` and `Quot.sound`. The gate checks this for
  every declaration. It does not see an `example`, and it cannot stop deliberate tampering; the
  header of `Bounds/AxiomGate.lean` lists what it checks and what it does not.
- No `sorry`, no `native_decide`, no local `axiom`.
- `bv_decide` is a search tool here, in files named `*Search.lean` only. A goal it closes with
  the SAT solver depends on an extra axiom, so it must not close a goal of a theorem. Run each
  search under `#guard_msgs` so that the build checks that a counterexample was reported
  (`(substring := true)` when it is not unique). Do not use `fail_if_success`: it also accepts a
  timeout or an unrelated error.
- Meta-programming (`elab`, `macro`, `run_cmd`, `#eval`, ...) stays in `Bounds/AxiomGate.lean`.
  Proof files contain definitions, theorems and guarded searches.
- A model is hand-written from C++ code. State its source (commit, file, lines) and its scope in the
  module doc, and cover it with a differential test against the real code.
