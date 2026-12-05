import Lean

/-!
# Axiom gate

Project rule: proofs may depend only on the three standard axioms of Lean (`propext`,
`Classical.choice`, `Quot.sound`). No `sorry`, no `native_decide`, and no proof closed by
`bv_decide`: its SAT certificate is checked by compiled code, which adds an axiom of its own.

`#assert_standard_axioms Bounds` is called at the end of `Bounds.lean`, so `lake build` fails when
the rule is broken by mistake.

## What the gate checks

1. Every `.lean` file in the directory `Bounds/` is imported by the calling file. A file that is
   not imported would not be compiled or checked at all.
2. At least one declaration is checked. A mistyped library name fails instead of passing with
   nothing to check.
3. Every declaration of these modules depends only on the three standard axioms.

## What the gate does not check

* `example`s. They are not kept in the environment. An `example` closed by `native_decide` or
  `bv_decide` passes the gate. An `example` with `sorry` only gives a warning; the package option
  `warningAsError` in `lakefile.toml` turns that warning into a build error.
* Deliberate tampering. A meta-program can add a declaration without the kernel type checker
  (for example with the option `debug.skipKernelTC`). Such a "theorem" has no axioms and passes
  this gate and `#print axioms`. The independent check is a kernel replay of the compiled files:
  `lake env leanchecker Bounds`.
* What a theorem says. A statement can be weakened until it is true and useless. Statements need
  human review.

The gate lives in the library it checks, so it is a convenience for the author and not the judge.
-/

open Lean Elab Command

namespace Bounds

/-- The only axioms a declaration of this project may depend on. -/
def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Module name of a `.lean` file, relative to the directory `base`. -/
private def moduleNameOfFile (base file : System.FilePath) : Option Name := do
  let baseParts := base.components
  let fileParts := (file.withExtension "").components
  guard (baseParts.length < fileParts.length)
  guard (fileParts.take baseParts.length == baseParts)
  some <| (fileParts.drop baseParts.length).foldl (fun n s => Name.str n s) Name.anonymous

/--
`#assert_standard_axioms Root` must be called in the file `Root.lean`, next to the directory
`Root/`. It fails if

* a `.lean` file below `Root/` is not imported (directly or through other imports),
* no declaration is found to check,
* a declaration of the modules `Root` and `Root.*`, or of the calling file, depends on an axiom
  that is not in `standardAxioms`. The message names the declaration and the axiom.
-/
elab "#assert_standard_axioms " root:ident : command => do
  let env ← getEnv
  let rootName := root.getId
  let modNames := env.header.moduleNames
  -- 1. Coverage: every source file of the library is imported.
  let thisFile : System.FilePath := ⟨← getFileName⟩
  let base := thisFile.parent.getD "."
  let libDir := rootName.components.foldl (fun (p : System.FilePath) c => p / c.toString) base
  unless ← libDir.isDir do
    throwError "axiom gate: directory {libDir} not found. Call this command in {rootName}.lean, \
      next to the directory of the library."
  let mut notImported : Array Name := #[]
  let mut nFiles := 0
  for file in ← libDir.walkDir do
    if file.extension == some "lean" then
      nFiles := nFiles + 1
      match moduleNameOfFile base file with
      | some m => unless modNames.contains m do notImported := notImported.push m
      | none => throwError "axiom gate: cannot derive a module name for {file}"
  unless notImported.isEmpty do
    throwError "axiom gate: these modules are not imported by this file, so they are not \
      compiled or checked:\n{MessageData.joinSep (notImported.toList.map toMessageData) "\n"}"
  -- 2. The declarations to check.
  let inProject (c : Name) : Bool :=
    match env.getModuleIdxFor? c with
    | some idx => rootName.isPrefixOf modNames[idx.toNat]!
    | none => true
  let decls := env.constants.fold (init := #[]) fun acc c _ =>
    if inProject c then acc.push c else acc
  if decls.isEmpty then
    throwError "axiom gate: no declaration of {rootName} found, nothing was checked"
  -- 3. Axioms.
  let mut bad : Array MessageData := #[]
  for c in decls do
    let axs ← liftCoreM <| collectAxioms c
    let extra := axs.filter (· ∉ standardAxioms)
    unless extra.isEmpty do
      bad := bad.push m!"{c}: {extra}"
  if bad.isEmpty then
    logInfo m!"axiom gate: {nFiles} files of {rootName} imported, {decls.size} declarations \
      checked, standard axioms only"
  else
    throwError "axiom gate: non-standard axioms in\n{MessageData.joinSep bad.toList "\n"}"

end Bounds
