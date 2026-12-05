/-!
# C integer arithmetic for index and offset expressions

The offset and index expressions in the llama.cpp CUDA kernels use two integer types: `int`
(32-bit) and `int64_t`, both two's complement. This file fixes how we model them.

* Values are bit vectors: `I32 = BitVec 32`, `I64 = BitVec 64`.
* Machine semantics: `+` and `*` on `BitVec` wrap around, like PTX `add` and `mul.lo`.
* C++ semantics: signed overflow is undefined behavior. `BitVec.saddOverflow x y` and
  `BitVec.smulOverflow x y` say that the exact sum/product does not fit in the type, so
  "this operation has no UB" is "the overflow flag is `false`".
* `x.toInt` is the mathematical value of `x`.

The lemmas below connect the three: if the exact result fits, the flag is `false` and the machine
result equals the exact result.
-/

namespace Bounds

/-- C `int` on all CUDA host and device targets: 32-bit two's complement. -/
abbrev I32 := BitVec 32

/-- C `int64_t`. -/
abbrev I64 := BitVec 64

/-- A signed product has no overflow iff the exact product fits in `w` bits. -/
theorem smulOverflow_eq_false_iff {w : Nat} (x y : BitVec w) :
    x.smulOverflow y = false ↔
      -2 ^ (w - 1) ≤ x.toInt * y.toInt ∧ x.toInt * y.toInt < 2 ^ (w - 1) := by
  simp [BitVec.smulOverflow]
  omega

/-- A signed sum has no overflow iff the exact sum fits in `w` bits. -/
theorem saddOverflow_eq_false_iff {w : Nat} (x y : BitVec w) :
    x.saddOverflow y = false ↔
      -2 ^ (w - 1) ≤ x.toInt + y.toInt ∧ x.toInt + y.toInt < 2 ^ (w - 1) := by
  simp [BitVec.saddOverflow]
  omega

namespace I32

/-- The C conversion `(int64_t) x` of an `int`: sign extension. -/
def toI64 (x : I32) : I64 := x.signExtend 64

/-- `(int64_t) x` has the same value as `x`. -/
@[simp] theorem toInt_toI64 (x : I32) : x.toI64.toInt = x.toInt :=
  BitVec.toInt_signExtend_of_le (by decide)

/-- An `int` product whose exact value fits: no overflow, and the machine result is exact. -/
theorem mul_exact {x y : I32}
    (lo : -2 ^ 31 ≤ x.toInt * y.toInt) (hi : x.toInt * y.toInt < 2 ^ 31) :
    x.smulOverflow y = false ∧ (x * y).toInt = x.toInt * y.toInt := by
  have h : x.smulOverflow y = false := (smulOverflow_eq_false_iff x y).2 ⟨lo, hi⟩
  exact ⟨h, BitVec.toInt_mul_of_not_smulOverflow (by simp [h])⟩

/-- An `int` sum whose exact value fits: no overflow, and the machine result is exact. -/
theorem add_exact {x y : I32}
    (lo : -2 ^ 31 ≤ x.toInt + y.toInt) (hi : x.toInt + y.toInt < 2 ^ 31) :
    x.saddOverflow y = false ∧ (x + y).toInt = x.toInt + y.toInt := by
  have h : x.saddOverflow y = false := (saddOverflow_eq_false_iff x y).2 ⟨lo, hi⟩
  exact ⟨h, BitVec.toInt_add_of_not_saddOverflow (by simp [h])⟩

end I32

namespace I64

/-- An `int64_t` product whose exact value fits: no overflow, and the machine result is exact. -/
theorem mul_exact {x y : I64}
    (lo : -2 ^ 63 ≤ x.toInt * y.toInt) (hi : x.toInt * y.toInt < 2 ^ 63) :
    x.smulOverflow y = false ∧ (x * y).toInt = x.toInt * y.toInt := by
  have h : x.smulOverflow y = false := (smulOverflow_eq_false_iff x y).2 ⟨lo, hi⟩
  exact ⟨h, BitVec.toInt_mul_of_not_smulOverflow (by simp [h])⟩

/-- An `int64_t` sum whose exact value fits: no overflow, and the machine result is exact. -/
theorem add_exact {x y : I64}
    (lo : -2 ^ 63 ≤ x.toInt + y.toInt) (hi : x.toInt + y.toInt < 2 ^ 63) :
    x.saddOverflow y = false ∧ (x + y).toInt = x.toInt + y.toInt := by
  have h : x.saddOverflow y = false := (saddOverflow_eq_false_iff x y).2 ⟨lo, hi⟩
  exact ⟨h, BitVec.toInt_add_of_not_saddOverflow (by simp [h])⟩

end I64

end Bounds
