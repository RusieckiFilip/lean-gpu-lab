import Std.Tactic.BVDecide
import Bounds.MMQ.DstOffset

/-!
# Counterexample search for the pre-#32374 offset with `bv_decide`

`bv_decide` translates a goal about fixed-width bit vectors to SAT. If the goal is false it
prints a counterexample. Here it is used only for that: as a search tool on the 32-bit expression
`offsetDst32`.

A goal that `bv_decide` closes with the SAT solver depends on an extra axiom, because the SAT
certificate is checked by compiled code. (A goal that its preprocessing closes alone gets no such
axiom, so "it used `bv_decide`" and "it has the extra axiom" are not the same thing.) No proof of
this library uses `bv_decide` (see `Bounds/AxiomGate.lean`). A failed `bv_decide` adds nothing to
the environment. The counterexample for the test shape is certified with `decide` in
`DstOffset.lean` (`Case32374.overflow32_iff`).

## How the searches are checked

Each search runs under `#guard_msgs`. Its doc comment is the expected output, so the build fails
unless `bv_decide` reports a counterexample:

* exact text, when the counterexample is unique;
* `(substring := true)` with the text `error: The prover found a counterexample`, when it is not.

Do not use `fail_if_success` for this. It accepts every failure of the tactic block: a SAT timeout,
a goal `bv_decide` does not support, or an error in a tactic before `bv_decide`. Such a test can
pass without any counterexample.

A passing `#guard_msgs` hides the message. To see a counterexample in the editor, delete the
`#guard_msgs` line and its doc comment for a moment.
-/

namespace Bounds.MMQ.Case32374

/-
The upstream test shape with tile width 128 has 70 column tiles, 0 to 69; tiles 68 and 69 overflow
(`overflow32_iff`). The search below allows tiles 0 to 68 only and claims that none of them
overflows. Tile 68 is then the only counterexample, so the message is deterministic and the whole
text is checked.
-/

/--
error: The prover found a counterexample, consider the following assignment:
jt = 68#32
-/
#guard_msgs in
example (jt : BitVec 32) (h : jt.ult 69#32) :
    offsetDst32Overflow 0 0 jt 128 strideNarrowed strideNarrowed nrows = false := by
  simp only [offsetDst32Overflow, strideNarrowed, nrows]
  bv_decide

end Bounds.MMQ.Case32374

namespace Bounds.MMQ

/-
General 2D search: any tile width from 1 to 128, any tile index and any row count that are not
negative, with a valid first column `jt*J`. The claim "the 32-bit expression never overflows" is
false. The counterexample is not unique, so only the start of the message is checked. A timeout
or any other error does not contain this text and fails the build.
-/

/-- error: The prover found a counterexample -/
#guard_msgs (substring := true) in
example (jt J sCol : BitVec 32)
    (h1 : (0#32).sle jt) (h2 : (0#32).slt J) (h3 : J.sle 128#32) (h4 : (0#32).sle sCol)
    (h5 : jt.smulOverflow J = false) :
    offsetDst32Overflow 0 0 jt J 0 0 sCol = false := by
  simp only [offsetDst32Overflow]
  bv_decide

end Bounds.MMQ
