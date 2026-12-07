// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use super::rerand::RerandOutput;

/// Output of the whole BitAnd reduction: the bit-index MLE-check rounds, then the batched sumcheck
/// (or, with no multiplication operands, the constraint-index MLE-check rounds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AndCheckOutput<F> {
	/// The bit-index point `r_I`, low-to-high: coordinate `i` binds bit `i` of the 64-bit word.
	///
	/// Every operation's per-bit claims fold over the bit axis with the weights `eq(r_I, ·)`.
	pub r_i: Vec<F>,
	/// The constraint-index claims. See [`super::rerand`].
	///
	/// Without multiplication operands there is no batched sumcheck: `eval_point` is the BitAnd
	/// MLE-check's constraint-index point, `bitand_evals` is `[a, b, a * b - s]` and
	/// `operand_evals` is empty.
	pub rerand: RerandOutput<F>,
}
