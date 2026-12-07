// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use binius_core::word::Word;
use binius_field::{BinaryField, field::FieldOps};
use itertools::iterate;

use crate::protocols::rerand::OperandClaims;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntMulOutput<F> {
	pub eval_point: Vec<F>,
	pub a_evals: [F; Word::BITS],
	pub b_evals: [F; Word::BITS],
	pub c_lo_evals: [F; Word::BITS],
	pub c_hi_evals: [F; Word::BITS],
}

impl<F> IntMulOutput<F> {
	/// The operand claims, in the shift operand order `[a, b, c_lo, c_hi]`.
	pub fn operand_claims(&self) -> OperandClaims<'_, F> {
		OperandClaims {
			point: &self.eval_point,
			columns: vec![
				&self.a_evals,
				&self.b_evals,
				&self.c_lo_evals,
				&self.c_hi_evals,
			],
		}
	}
}

/// Output of Phase 1: GKR reduction of the exponentiation product tree.
///
/// Contains the evaluation point after prodcheck and the $2^k$ leaf evaluations of
/// $\widetilde{Q_i}$.
pub struct Phase1Output<F> {
	pub eval_point: Vec<F>,
	pub b_leaves_evals: Vec<F>,
}

pub struct Phase2Output<F> {
	pub twisted_eval_points: Vec<Vec<F>>,
	pub twisted_evals: Vec<F>,
}

/// Output of Phase 3: batched Frobenius selector sumcheck and LO * HI product sumcheck.
///
/// Contains the new evaluation point $r$, the recombined $\widetilde{b}$ exponent claim, $A(r)$,
/// $C_{\textsf{lo}}(r)$, and $C_{\textsf{hi}}(r)$.
#[derive(Debug, Clone)]
pub struct Phase3Output<F> {
	pub eval_point: Vec<F>,
	/// The recombination point $r_I^b \in K^k$ sampled to collapse the $2^k$ per-bit
	/// $\widetilde{b}$ claims into one.
	pub r_ib: Vec<F>,
	/// The recombined exponent claim $\widetilde{b}(r_I^b, r)$, where $r$ is `eval_point`.
	pub b_recomb: F,
	/// $A(r)$, where $r$ is `eval_point`.
	pub gpow_a_eval: F,
	/// $C_{\textsf{lo}}(r)$.
	pub gpow_c_lo_eval: F,
	/// $C_{\textsf{hi}}(r)$.
	pub gpow_c_hi_eval: F,
}

/// The log2 of the number of limbs each exponent word is split into for the Phase 4S fixed-base
/// product trees. Tail-S (spec §4.5.5) makes every bit its own limb.
pub const LOG_N_LIMBS: usize = Word::LOG_BITS;

/// The number of exponent limbs per word.
pub const N_LIMBS: usize = 1 << LOG_N_LIMBS;

/// The bit width of one exponent limb.
pub const LIMB_BITS: usize = 1 << (Word::LOG_BITS - LOG_N_LIMBS);

/// Output of Phase 4S: the three fixed-base GKR product trees reduced to one claim on their
/// stacked bit leaves.
pub struct Phase4Output<F> {
	/// The tree-selector point `s'`, after the selector rounds.
	pub selector: Vec<F>,
	/// The content point `r_3`.
	pub eval_point: Vec<F>,
	/// The bit point `ρ`.
	pub rho: Vec<F>,
	/// The stacked leaves' evaluation `L*` at `(s', r_3, ρ)`.
	pub leaf_eval: F,
}

/// The fixed-base leaf powers `h_t^(2^i)`, `i < 64`, of tree `t` in `[a, c_lo, c_hi]` order:
/// `h_a = h_lo = g` and `h_hi = g^(2^64)`, `g` the multiplicative generator.
pub fn fixed_base_powers<F: BinaryField>(tree: usize) -> impl Iterator<Item = F> {
	let skip = if tree == 2 { Word::BITS } else { 0 };
	iterate(F::MULTIPLICATIVE_GENERATOR, |g| g.square())
		.skip(skip)
		.take(Word::BITS)
}

/// Compute the inverse Frobenius endomorphism $\varphi^{-i}(x)$.
///
/// The Frobenius endomorphism on $\mathbb{F}_{2^d}$ is $\varphi(x) = x^2$, so $\varphi^i(x) =
/// x^{2^i}$. Its order is $d$ (the extension degree), meaning $\varphi^d = \textsf{id}$.
/// Therefore $\varphi^{-i} = \varphi^{d - i}$, and we compute $\varphi^{-i}(x) = x^{2^{d-i}}$
/// by repeated squaring $d - i$ times.
fn inv_frobenius<F>(x: F, i: usize) -> F
where
	F: FieldOps,
	F::Scalar: BinaryField,
{
	let degree = F::Scalar::N_BITS;
	iterate(x, |g| g.clone().square())
		.nth(degree - i)
		.expect("infinite iterator")
}

/// Compute the inverse Frobenius sequence $[\varphi^{0}(x), \varphi^{-1}(x), \ldots,
/// \varphi^{-(n-1)}(x)]$ where $d$ is the extension degree of $\mathbb{F}_{2^d}$.
fn inv_frobenius_sequence<F>(x: F, n: usize) -> Vec<F>
where
	F: FieldOps,
	F::Scalar: BinaryField,
{
	let degree = F::Scalar::N_BITS;
	assert!(n <= degree + 1);
	let mut seq: Vec<F> = iterate(x, |g| g.clone().square())
		.take(degree + 1)
		.collect();
	seq.reverse();
	seq.truncate(n);
	seq
}

/// Apply inverse Frobenius twists to the leaf evaluation claims from Phase 1.
///
/// This reduces $2^k$ evaluation claims on $2^k$ separate multilinears $\widetilde{Q_i}$ at a
/// shared point $r$ to $2^k$ claims on a single multilinear $\widetilde{P}$ at $2^k$ different
/// points. Concretely, given claims $(r, s_i)$ where $s_i = \widetilde{Q_i}(r)$ and
/// $\widetilde{Q_i}(x) = \widetilde{P}(x)^{2^i}$, this applies $\varphi^{-i}$ (the inverse
/// Frobenius endomorphism) to both the evaluation point and the evaluation value. This linearizes
/// the degree-$2^i$ relation into a degree-1 claim: $\varphi^{-i}(s_i) =
/// \widetilde{P}(\varphi^{-i}(r))$, since $\varphi^{-i}(x^{2^i}) = x$ in $\mathbb{F}_{2^d}$.
///
/// # Arguments
///
/// * `k` - The log of the bit-width; there are $2^k$ leaf claims.
/// * `eval_point` - The shared evaluation point $r$.
/// * `evals` - The $2^k$ evaluations $s_0, \ldots, s_{2^k - 1}$.
pub fn frobenius_twist<F>(k: usize, eval_point: &[F], evals: &[F]) -> Phase2Output<F>
where
	F: FieldOps,
	F::Scalar: BinaryField,
{
	let n = 1 << k;
	assert_eq!(evals.len(), n);

	// Precompute inv_frobenius_sequence for each coordinate in eval_point.
	let coord_seqs: Vec<Vec<F>> = eval_point
		.iter()
		.map(|coord| inv_frobenius_sequence(coord.clone(), n))
		.collect();

	let twisted_eval_points = (0..n)
		.map(|i| coord_seqs.iter().map(|seq| seq[i].clone()).collect())
		.collect();

	let twisted_evals = evals
		.iter()
		.enumerate()
		.map(|(i, eval)| inv_frobenius(eval.clone(), i))
		.collect();

	Phase2Output {
		twisted_eval_points,
		twisted_evals,
	}
}
