// Copyright 2025 Irreducible Inc.

use std::{iter, sync::OnceLock};

use binius_field::{
	BinaryField, ExtensionField, Field, FieldOps, PackedField, arithmetic_traits::Square,
};
use binius_ip::channel::IPVerifierChannel;
use binius_math::{
	multilinear::{eq::eq_ind_partial_eval_scalars, evaluate::evaluate_inplace_scalars},
	tensor_algebra::TensorAlgebra,
};

use crate::config::{B1, B128};

#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("channel: {0}")]
	Channel(#[from] binius_ip::channel::Error),
}

/// Output of ring-switching verification.
pub struct RingSwitchVerifyOutput<F: FieldOps> {
	/// The row-batching challenges (expanded via eq_ind).
	pub eq_r_double_prime: Vec<F>,
	/// The verified sumcheck claim for BaseFold.
	pub sumcheck_claim: F,
}

/// Verify the ring-switching reduction.
///
/// Takes the expected evaluation claim and eval point, and:
/// 1. Receives s_hat_v from prover via channel
/// 2. Verifies the partial evaluation matches the expected claim
/// 3. Samples row-batching challenges
/// 4. Computes the sumcheck claim for BaseFold
///
/// Returns the eq_r_double_prime (for final check) and sumcheck claim.
///
/// ## Arguments
///
/// * `evaluation_claim` - the expected evaluation of the B1 polynomial
/// * `eval_point` - the evaluation point from shift reduction
/// * `channel` - the verifier channel for receiving/sampling
///
/// ## Preconditions
///
/// * `eval_point.len()` must equal `log_witness_elems + log_packing` where log_packing is the
///   base-2 log of the extension degree of F over B1
pub fn verify<F, C>(
	evaluation_claim: C::Elem,
	eval_point: &[C::Elem],
	channel: &mut C,
) -> Result<RingSwitchVerifyOutput<C::Elem>, Error>
where
	F: BinaryField + PackedField<Scalar = F>,
	C: IPVerifierChannel<F>,
	C::Elem: FieldOps<Scalar = F> + From<F>,
{
	let log_packing = F::LOG_DEGREE;
	let (eval_point_low, _eval_point_high) = eval_point.split_at(log_packing);

	// Receive s_hat_v
	let s_hat_v = channel.recv_many(1 << log_packing)?;

	// Verify partial eval matches expected claim
	let computed_claim = evaluate_inplace_scalars(s_hat_v.clone(), eval_point_low);
	channel.assert_zero(evaluation_claim - computed_claim)?;

	// Basis transpose
	let s_hat_u = TensorAlgebra::<B1, C::Elem>::new(s_hat_v).transpose();

	// Sample r_double_prime
	let r_double_prime = channel.sample_many(log_packing);
	let eq_r_double_prime = eq_ind_partial_eval_scalars(&r_double_prime);

	// Compute sumcheck claim
	let sumcheck_claim = evaluate_inplace_scalars(s_hat_u.elems, &r_double_prime);

	Ok(RingSwitchVerifyOutput {
		eq_r_double_prime,
		sumcheck_claim,
	})
}

/// Evaluate the ring switching equality indicator at a given point.
///
/// The ring switching equality indicator is the multilinear function $A$ from [DP24],
/// Construction 3.1. It is evaluated succinctly by computing the equality indicator over the
/// tensor algebra, where the first components live in the vertical subring and the later
/// components live in the vertical subring. Then we apply row-batching to the tensor algebra
/// element.
///
/// ## Arguments
///
/// * `z_vals` - the vertical evaluation point, with $\ell'$ components
/// * `query` - the horizontal evaluation point
/// * `expanded_row_batch_query` - the scaling elements for row-batching
///
/// ## Pre-conditions
///
/// * the lengths of `z_vals` and `query` are equal
/// * the length of `expanded_row_batch_query` must equal `FE::DEGREE`
///
/// [DP24]: <https://eprint.iacr.org/2024/504>
pub fn eval_rs_eq<F>(z_vals: &[F], query: &[F], expanded_row_batch_query: &[F]) -> F
where
	F: FieldOps<Scalar: BinaryField>,
{
	assert_eq!(z_vals.len(), query.len()); // pre-condition
	assert_eq!(expanded_row_batch_query.len(), F::Scalar::DEGREE,); // pre-condition

	let tensor_eval = iter::zip(z_vals, query).fold(
		TensorAlgebra::<B1, F>::from_vertical(F::one()),
		|eval, (vert_i, hztl_i)| {
			// This formula is specific to characteristic 2 fields
			// Here we know that $h v + (1 - h) (1 - v) = 1 + h + v$.
			let vert_scaled = eval.clone().scale_vertical(vert_i);
			let hztl_scaled = eval.clone().scale_horizontal(hztl_i);

			eval + &vert_scaled + &hztl_scaled
		},
	);

	tensor_eval.fold_vertical(expanded_row_batch_query)
}

/// [`eval_rs_eq`] in the closed form, for the wrapper circuit:
///
/// ```text
/// A(q) = Σ_{k<128} c_k · Π_i (1 + z_i^(2^k) + q_i),   c_k = Σ_{u<128} eq(r'', u) · (β*_u)^(2^k)
/// ```
///
/// with `β*` the trace-dual basis of the bit basis (`Tr(x^i · β*_j) = [i = j]`); the
/// `(β*_u)^(2^k)` are constants. It equals [`eval_rs_eq`]
/// and costs only products and squarings.
///
/// ## Pre-conditions
///
/// * the lengths of `z_vals` and `query` are equal
/// * the length of `expanded_row_batch_query` is 128
pub fn eval_rs_eq_closed<E>(z_vals: &[E], query: &[E], expanded_row_batch_query: &[E]) -> E
where
	E: FieldOps<Scalar = B128> + From<B128>,
{
	assert_eq!(z_vals.len(), query.len()); // pre-condition
	assert_eq!(expanded_row_batch_query.len(), B128::N_BITS); // pre-condition

	let powers = trace_dual_powers();
	let mut z_powers = z_vals.to_vec();
	let mut acc = E::zero();
	for k in 0..B128::N_BITS {
		let c_k = expanded_row_batch_query
			.iter()
			.enumerate()
			.map(|(u, eq_u)| eq_u.clone() * E::from(powers[u * B128::N_BITS + k]))
			.sum::<E>();
		let product = iter::zip(&z_powers, query)
			.map(|(z, q)| E::one() + z.clone() + q.clone())
			.product::<E>();
		acc += c_k * product;
		if k + 1 < B128::N_BITS {
			for z in &mut z_powers {
				*z = z.clone().square();
			}
		}
	}
	acc
}

/// `(β*_u)^(2^k)` at index `u·128 + k`, for the trace-dual basis `β*` of the bit basis `{x^i}`.
fn trace_dual_powers() -> &'static [B128] {
	static POWERS: OnceLock<Vec<B128>> = OnceLock::new();
	POWERS.get_or_init(|| {
		let n = B128::N_BITS;
		let trace = |y: B128| -> B128 {
			iter::successors(Some(y), |p| Some(p.square()))
				.take(n)
				.sum()
		};
		let x_pow = |i: usize| B128::new(1 << i);
		// Gauss-Jordan over F2 on [T | I], T_{l,i} = Tr(x^{l+i}): row j of T^-1 is β*_j's bits.
		let mut t = (0..n)
			.map(|l| {
				(0..n)
					.filter(|&i| trace(x_pow(l) * x_pow(i)) == B128::ONE)
					.fold(0u128, |row, i| row | 1 << i)
			})
			.collect::<Vec<_>>();
		let mut inverse = (0..n).map(|l| 1u128 << l).collect::<Vec<_>>();
		for col in 0..n {
			let pivot = (col..n)
				.find(|&row| (t[row] >> col) & 1 == 1)
				.expect("the trace form is non-degenerate");
			t.swap(col, pivot);
			inverse.swap(col, pivot);
			for row in 0..n {
				if row != col && (t[row] >> col) & 1 == 1 {
					t[row] ^= t[col];
					inverse[row] ^= inverse[col];
				}
			}
		}
		let dual = inverse.into_iter().map(B128::new).collect::<Vec<_>>();
		for (i, j) in (0..n).flat_map(|i| (0..n).map(move |j| (i, j))) {
			let expected = if i == j { B128::ONE } else { B128::ZERO };
			assert_eq!(trace(x_pow(i) * dual[j]), expected, "β* is the trace-dual basis");
		}
		dual.iter()
			.flat_map(|&d| iter::successors(Some(d), |p| Some(p.square())).take(n))
			.collect()
	})
}
