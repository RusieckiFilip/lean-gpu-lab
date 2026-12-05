import Bounds.CInt

/-!
# MMQ: base offset of a dst tile (`offset_dst`), llama.cpp #32374

Source: `ggml/src/ggml-cuda/mmq.cuh`, kernels `mul_mat_q` and `mul_mat_q_stream_k_fixup`.

Before llama.cpp commit `d4f5c260` (#32374):

    int offset_dst = wt*stride_sample_dst + zt*stride_channel_dst + jt*J*stride_col_dst;

Since that commit (at the pinned commit `0f72a869`, tag `b12867`: lines 1097, 1179 and 1260, and
line 1406 where the fixup kernel adds `+ it*I` to the same expression):

    int64_t offset_dst = (int64_t) wt*stride_sample_dst + (int64_t) zt*stride_channel_dst + (int64_t) jt*J*stride_col_dst;

All operands are `int`: `wt`, `zt` and `jt` are the sample, channel and column-tile indices of the
CUDA block, `J` is the tile width (a template constant, 8, 16, ..., 128) and the three strides are
kernel parameters. `stride_col_dst` is the distance between two dst columns in elements, that is
the number of dst rows, so `jt*J*stride_col_dst` is the index of the first dst element of column
tile `jt`.

In the new expression a cast binds tighter than `*`, so `(int64_t) jt*J*stride_col_dst` is
`((int64_t) jt * J) * stride_col_dst`: `jt*J` is computed in `int64_t`, not in `int`. The model
`offsetDst64` has the same order of operations.

## Contents

* `offsetDst32`, `offsetDst64`: the two expressions with machine (wrap-around) semantics.
* `offsetDst32Overflow`, `offsetDst64Overflow`: signed overflow (undefined behavior in C++) at
  some node of the expression.
* `offsetDst64_exact`, `offsetDst64_exact_2d`: the 64-bit expression has no overflow and computes
  the exact offset.
* `offsetDst32_exact`, `offsetDst32Overflow_2d_iff`: the 32-bit expression is fine below `2^31`
  and, for a 2D dst, overflows exactly when the offset reaches `2^31`.
* `Case32374`: the upstream test shape (248320 x 8960 dst) as a certified counterexample.

## Scope

Only this one expression is modeled. Not modeled yet: `offset_dst += it*I`, the pointer arithmetic
`dst + offset_dst`, the index `ids_dst[j]*stride + i` in the write-back functions, the MoE path
(`ids_dst != nullptr`, where `offset_dst` is reset to 0), and the conversion of the host strides
(`int64_t` in `mmq_args`) to the `int` kernel parameters.

The theorems are about the integer value of `offset_dst`, counted in elements. They say nothing
about the pointer `dst + offset_dst` or the accesses through it. In C++ forming that pointer is
defined for offsets from 0 up to the number of elements of the dst array (one past the end is
allowed); a read or a write needs an offset below the number of elements. Neither bound is proved
here. A bound in bytes (`offset_dst * sizeof(float)`) does not follow from the bound in elements
alone; it needs a bound on the size of the buffer in bytes as well.

## Status

The model is hand-written from the C++ source. A differential test against the two C++
expressions (copied from `mmq.cuh` at both commits, compiled for the CPU) passed on 2026-11-30;
see `notebook/2026-11-30-projekt1-start.md`. The same test checks that the four sites hold the
same expression and that the seven operands are declared `int`. It is not part of `harness/`
yet, and the behavior of the kernel on a GPU is not confirmed yet
(`docs/projekt1/03-odtworzenie-32374.md`).

The differential test runs on the CPU, compiled by g++ (`-fwrapv` in the build that gives the
machine value, an overflow-recording integer type in the build that gives the flags). It shows
that the model follows the C++ rules of the expression: operand types, conversions, order of the
operations. It does not show what code `nvcc` generates for the kernel. There, signed overflow is
undefined behavior, and the result after an overflow need not be the wrapped value.
-/

namespace Bounds.MMQ

/-- `offset_dst` before #32374: every operation is done in `int`. -/
def offsetDst32 (wt zt jt J sSample sChannel sCol : I32) : I32 :=
  wt * sSample + zt * sChannel + jt * J * sCol

/-- Signed overflow at some node of `offsetDst32` (4 products, 2 sums). -/
def offsetDst32Overflow (wt zt jt J sSample sChannel sCol : I32) : Bool :=
  wt.smulOverflow sSample || zt.smulOverflow sChannel ||
  jt.smulOverflow J || (jt * J).smulOverflow sCol ||
  (wt * sSample).saddOverflow (zt * sChannel) ||
  (wt * sSample + zt * sChannel).saddOverflow (jt * J * sCol)

/-- `offset_dst` since #32374: each product starts with an `(int64_t)` cast, so every operation
is done in `int64_t` on sign-extended operands. -/
def offsetDst64 (wt zt jt J sSample sChannel sCol : I32) : I64 :=
  wt.toI64 * sSample.toI64 + zt.toI64 * sChannel.toI64 + jt.toI64 * J.toI64 * sCol.toI64

/-- Signed overflow at some node of `offsetDst64`. -/
def offsetDst64Overflow (wt zt jt J sSample sChannel sCol : I32) : Bool :=
  wt.toI64.smulOverflow sSample.toI64 || zt.toI64.smulOverflow sChannel.toI64 ||
  jt.toI64.smulOverflow J.toI64 || (jt.toI64 * J.toI64).smulOverflow sCol.toI64 ||
  (wt.toI64 * sSample.toI64).saddOverflow (zt.toI64 * sChannel.toI64) ||
  (wt.toI64 * sSample.toI64 + zt.toI64 * sChannel.toI64).saddOverflow
    (jt.toI64 * J.toI64 * sCol.toI64)

/-- The offset both expressions are meant to compute, in exact integer arithmetic. -/
def offsetDstExact (wt zt jt J sSample sChannel sCol : Int) : Int :=
  wt * sSample + zt * sChannel + jt * J * sCol

/-! ## The 64-bit expression (since #32374) -/

/--
The 64-bit expression has no signed overflow and returns the exact offset.

Hypotheses, all about exact values:
* `hS`, `hC`: the sample and channel terms are not negative. This holds when the index is 0, whatever
  the stride is, and when index and stride are both not negative.
* `hjJ0`, `hjJ`: the first column of the tile, `jt*J`, is a valid `int` column index.
* `hCol`: `stride_col_dst` is not negative.
* `hTot`: the exact offset is below `2^63`. Every offset into a real buffer is.

`hjJ` is not needed for this conclusion: `jt*J` is computed in 64 bits, and with `hTot` and the
signs every node fits (checked by a proof without `hjJ`, notebook section 9). It stays so that the
64-bit and the 32-bit theorem have the same hypotheses about the tile. `offsetDst64_exact_2d` needs
it in place of `hTot`, and `offsetDst32_exact` needs it: there `jt*J` is computed in `int`.
-/
theorem offsetDst64_exact (wt zt jt J sSample sChannel sCol : I32)
    (hS : 0 ≤ wt.toInt * sSample.toInt)
    (hC : 0 ≤ zt.toInt * sChannel.toInt)
    (hjJ0 : 0 ≤ jt.toInt * J.toInt) (hjJ : jt.toInt * J.toInt < 2 ^ 31)
    (hCol : 0 ≤ sCol.toInt)
    (hTot : offsetDstExact wt.toInt zt.toInt jt.toInt J.toInt
              sSample.toInt sChannel.toInt sCol.toInt < 2 ^ 63) :
    offsetDst64Overflow wt zt jt J sSample sChannel sCol = false ∧
    (offsetDst64 wt zt jt J sSample sChannel sCol).toInt =
      offsetDstExact wt.toInt zt.toInt jt.toInt J.toInt
        sSample.toInt sChannel.toInt sCol.toInt := by
  unfold offsetDstExact at hTot ⊢
  have h3 : 0 ≤ jt.toInt * J.toInt * sCol.toInt := Int.mul_nonneg hjJ0 hCol
  -- One step per node of the expression: its exact value fits in 64 bits.
  have m1 := I64.mul_exact (x := wt.toI64) (y := sSample.toI64)
    (by simp only [I32.toInt_toI64]; omega) (by simp only [I32.toInt_toI64]; omega)
  have m2 := I64.mul_exact (x := zt.toI64) (y := sChannel.toI64)
    (by simp only [I32.toInt_toI64]; omega) (by simp only [I32.toInt_toI64]; omega)
  have m3 := I64.mul_exact (x := jt.toI64) (y := J.toI64)
    (by simp only [I32.toInt_toI64]; omega) (by simp only [I32.toInt_toI64]; omega)
  have m4 := I64.mul_exact (x := jt.toI64 * J.toI64) (y := sCol.toI64)
    (by rw [m3.2]; simp only [I32.toInt_toI64]; omega)
    (by rw [m3.2]; simp only [I32.toInt_toI64]; omega)
  have a5 := I64.add_exact (x := wt.toI64 * sSample.toI64) (y := zt.toI64 * sChannel.toI64)
    (by rw [m1.2, m2.2]; simp only [I32.toInt_toI64]; omega)
    (by rw [m1.2, m2.2]; simp only [I32.toInt_toI64]; omega)
  have a6 := I64.add_exact (x := wt.toI64 * sSample.toI64 + zt.toI64 * sChannel.toI64)
    (y := jt.toI64 * J.toI64 * sCol.toI64)
    (by rw [a5.2, m1.2, m2.2, m4.2, m3.2]; simp only [I32.toInt_toI64]; omega)
    (by rw [a5.2, m1.2, m2.2, m4.2, m3.2]; simp only [I32.toInt_toI64]; omega)
  constructor
  · simp [offsetDst64Overflow, m1.1, m2.1, m3.1, m4.1, a5.1, a6.1]
  · unfold offsetDst64
    rw [a6.2, a5.2, m1.2, m2.2, m4.2, m3.2]
    simp only [I32.toInt_toI64]

/--
2D dst (one channel, one sample, so `wt = zt = 0`): for every column tile of every dst whose
column index and row count are valid `int` values, the 64-bit expression has no overflow and
returns `jt*J*stride_col_dst`. The values of the two unused strides do not matter.
-/
theorem offsetDst64_exact_2d (jt J sSample sChannel sCol : I32)
    (hjJ0 : 0 ≤ jt.toInt * J.toInt) (hjJ : jt.toInt * J.toInt < 2 ^ 31)
    (hCol : 0 ≤ sCol.toInt) :
    offsetDst64Overflow 0 0 jt J sSample sChannel sCol = false ∧
    (offsetDst64 0 0 jt J sSample sChannel sCol).toInt = jt.toInt * J.toInt * sCol.toInt := by
  have hColLt : sCol.toInt < 2 ^ 31 := BitVec.toInt_lt
  -- (2^31 - 1)^2 < 2^63, so the offset of a 2D dst always fits.
  have hb : jt.toInt * J.toInt * sCol.toInt ≤ (2 ^ 31 - 1) * (2 ^ 31 - 1) :=
    Int.mul_le_mul (by omega) (by omega) hCol (by decide)
  have h := offsetDst64_exact 0 0 jt J sSample sChannel sCol (by simp) (by simp) hjJ0 hjJ hCol
    (by simp [offsetDstExact]; omega)
  simpa [offsetDstExact] using h

/-! ## The 32-bit expression (before #32374) -/

/--
Below `2^31` the 32-bit expression was correct: same statement as `offsetDst64_exact` with the
bound `2^31` on the exact offset.
-/
theorem offsetDst32_exact (wt zt jt J sSample sChannel sCol : I32)
    (hS : 0 ≤ wt.toInt * sSample.toInt)
    (hC : 0 ≤ zt.toInt * sChannel.toInt)
    (hjJ0 : 0 ≤ jt.toInt * J.toInt) (hjJ : jt.toInt * J.toInt < 2 ^ 31)
    (hCol : 0 ≤ sCol.toInt)
    (hTot : offsetDstExact wt.toInt zt.toInt jt.toInt J.toInt
              sSample.toInt sChannel.toInt sCol.toInt < 2 ^ 31) :
    offsetDst32Overflow wt zt jt J sSample sChannel sCol = false ∧
    (offsetDst32 wt zt jt J sSample sChannel sCol).toInt =
      offsetDstExact wt.toInt zt.toInt jt.toInt J.toInt
        sSample.toInt sChannel.toInt sCol.toInt := by
  unfold offsetDstExact at hTot ⊢
  have h3 : 0 ≤ jt.toInt * J.toInt * sCol.toInt := Int.mul_nonneg hjJ0 hCol
  have m1 := I32.mul_exact (x := wt) (y := sSample) (by omega) (by omega)
  have m2 := I32.mul_exact (x := zt) (y := sChannel) (by omega) (by omega)
  have m3 := I32.mul_exact (x := jt) (y := J) (by omega) (by omega)
  have m4 := I32.mul_exact (x := jt * J) (y := sCol)
    (by rw [m3.2]; omega) (by rw [m3.2]; omega)
  have a5 := I32.add_exact (x := wt * sSample) (y := zt * sChannel)
    (by rw [m1.2, m2.2]; omega) (by rw [m1.2, m2.2]; omega)
  have a6 := I32.add_exact (x := wt * sSample + zt * sChannel) (y := jt * J * sCol)
    (by rw [a5.2, m1.2, m2.2, m4.2, m3.2]; omega)
    (by rw [a5.2, m1.2, m2.2, m4.2, m3.2]; omega)
  constructor
  · simp [offsetDst32Overflow, m1.1, m2.1, m3.1, m4.1, a5.1, a6.1]
  · unfold offsetDst32
    rw [a6.2, a5.2, m1.2, m2.2, m4.2, m3.2]

/--
2D dst: the 32-bit expression has signed overflow exactly for the column tiles whose first
element has an index of `2^31` or more. This is the bug class fixed by #32374.
-/
theorem offsetDst32Overflow_2d_iff (jt J sSample sChannel sCol : I32)
    (hjJ0 : 0 ≤ jt.toInt * J.toInt) (hjJ : jt.toInt * J.toInt < 2 ^ 31)
    (hCol : 0 ≤ sCol.toInt) :
    offsetDst32Overflow 0 0 jt J sSample sChannel sCol = true ↔
      2 ^ 31 ≤ jt.toInt * J.toInt * sCol.toInt := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hlt
    have hno := (offsetDst32_exact 0 0 jt J sSample sChannel sCol (by simp) (by simp)
      hjJ0 hjJ hCol (by simp [offsetDstExact]; omega)).1
    rw [hno] at h
    exact Bool.false_ne_true h
  · intro h
    have m3 := I32.mul_exact (x := jt) (y := J) (by omega) (by omega)
    have h4 : (jt * J).smulOverflow sCol = true := by
      simp only [BitVec.smulOverflow, m3.2, Bool.or_eq_true, decide_eq_true_eq]
      exact Or.inl h
    simp [offsetDst32Overflow, h4]

/-!
## The upstream test shape of #32374

The test case added by #32374 to `tests/test-backend-ops.cpp` (disabled with `#if 0`):
`test_mul_mat(GGML_TYPE_Q8_0, GGML_TYPE_F32, 248320, 8960, 32, {1, 1}, {1, 1})`.
The dst has 248320 rows and 8960 columns, one channel and one sample.
-/

namespace Case32374

/-- `stride_col_dst`: the number of dst rows. -/
def nrows : I32 := 248320

/-- The number of dst columns. -/
def ncols : Nat := 8960

/-- The dst has more than `2^31` elements. -/
theorem dst_elements : nrows.toInt * ncols = 2224947200 ∧ (2 : Int) ^ 31 < 2224947200 := by
  decide

/--
`stride_channel_dst` and `stride_sample_dst` as the kernel receives them. The host computes them
as `int64_t` (`nrows*ncols = 2224947200`), the kernel parameters are `int`, so the value is
converted to 32 bits. Both are multiplied by `zt = wt = 0` here.
-/
def strideNarrowed : I32 := BitVec.ofInt 32 (248320 * 8960)

/-- The converted stride is negative: the host value does not fit in `int`. -/
theorem strideNarrowed_toInt : strideNarrowed.toInt = -2070020096 := by decide

/-- A column tile overflows 32 bits iff it starts past column 8648 (the comment of the test case). -/
theorem col_threshold (col : Int) : 2 ^ 31 ≤ col * nrows.toInt ↔ 8648 < col := by
  have h : nrows.toInt = 248320 := by decide
  rw [h]
  omega

/-- With tile width `J = 128` there are 70 column tiles. Before the fix exactly the last two
(columns 8704 to 8959) have signed overflow. -/
theorem overflow32_iff :
    ∀ jt : Nat, jt < 70 →
      offsetDst32Overflow 0 0 (BitVec.ofNat 32 jt) 128 strideNarrowed strideNarrowed nrows =
        decide (68 ≤ jt) := by
  decide

/-- The overflow does not depend on the tile width the device selects: for each of the 16 widths
`J = 8, 16, ..., 128` the last column tile has signed overflow before the fix. -/
theorem overflow32_last_tile_all_J :
    ∀ k : Nat, k < 16 →
      offsetDst32Overflow 0 0 (BitVec.ofNat 32 ((ncols + 8 * (k + 1) - 1) / (8 * (k + 1)) - 1))
        (BitVec.ofNat 32 (8 * (k + 1))) strideNarrowed strideNarrowed nrows = true := by
  decide

/-- Tile 68 before the fix, wrap-around semantics: the offset is negative. -/
theorem wrapped_value :
    (offsetDst32 0 0 68 128 strideNarrowed strideNarrowed nrows).toInt = -2133590016 := by
  decide

/-- Tile 68 since the fix: the exact offset `68*128*248320`. -/
theorem fixed_value :
    (offsetDst64 0 0 68 128 strideNarrowed strideNarrowed nrows).toInt = 2161377280 := by
  decide

/-- The wrapped offset is `2^32` elements (16 GiB of `float`) before the intended element. -/
theorem wrapped_distance : (2161377280 : Int) - (-2133590016) = 2 ^ 32 := by decide

/-- Since the fix no tile of the test shape overflows, for any tile width `J = 8, ..., 128`.
This is an instance of `offsetDst64_exact_2d` and shows that its hypotheses can be met. -/
theorem fixed_no_overflow (jt J : I32) (hjt : 0 ≤ jt.toInt) (hJ : 0 < J.toInt)
    (hcol : jt.toInt * J.toInt < ncols) :
    offsetDst64Overflow 0 0 jt J strideNarrowed strideNarrowed nrows = false ∧
    (offsetDst64 0 0 jt J strideNarrowed strideNarrowed nrows).toInt =
      jt.toInt * J.toInt * 248320 := by
  have hn : nrows.toInt = 248320 := by decide
  have hc : ((ncols : Nat) : Int) = 8960 := by decide
  have h := offsetDst64_exact_2d jt J strideNarrowed strideNarrowed nrows
    (Int.mul_nonneg hjt (by omega)) (by omega) (by omega)
  rw [hn] at h
  exact h

end Case32374

end Bounds.MMQ
