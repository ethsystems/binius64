// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::ops::Deref;

use binius_compute::Allocator;
use binius_core::word::Word;
use binius_field::{BinaryField, PackedField, Rijndael8b as B8};
use binius_ip::{mlecheck::RoundProof, sumcheck::RoundCoeffs};
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{ProveSingleOutput, prove_single_mlecheck, quadratic_mlecheck_prover},
};
use binius_math::multilinear::eq::eq_ind_partial_eval_scalars;
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
use binius_verifier::{
	config::PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES,
	protocols::{bitand::AndCheckOutput, rerand::RerandOutput},
};

use crate::{
	fold_word::BitAxisFolder,
	protocols::rerand::{self, OperandWitness},
};

/// Proves the AND constraint reduction over the two operand columns `A` and `B` (see
/// [`binius_verifier::verify_bitand_reduction`]).
///
/// The summand `A·B − C` runs over the constraint index `X` (low) and the bit index `I` (6
/// variables, high), and its MLE-check binds the bit variables first. Those rounds are
/// [`prove_bit_rounds`]; the constraint-index rounds then run on the columns folded by `eq(r_I,
/// ·)`, as their own MLE-check (no operands, case S, after which `A` and `B` are sent) or inside
/// the batched sumcheck of [`rerand::prove`] (case M).
///
/// The `C` operand is never passed: on a satisfying witness `C = A & B` word by word, and folding
/// is F2-linear on the word bits, so the reduction derives it.
///
/// The two columns must have equal length, but that length need not be a power of two: the
/// constraint axis is the next power of two and the rows past the columns' end read as zero, which
/// satisfies the constraint.
///
/// # Panics
///
/// Panics if the two operand columns don't have equal length.
pub fn prove<A, F, PChallenge, Channel, Data>(
	columns: [Data; 2],
	operands: &[OperandWitness<'_, F>],
	channel: &mut Channel,
	alloc: &A,
) -> AndCheckOutput<F>
where
	A: Allocator,
	F: BinaryField + From<B8>,
	PChallenge: PackedField<Scalar = F>,
	Channel: IPProverChannel<F>,
	Data: Deref<Target = [Word]>,
{
	let [a, b] = columns;
	assert_eq!(a.len(), b.len(), "the operand columns must have equal length");
	let log_constraint_count = log2_ceil_usize(a.len());

	// Pin the first few zerocheck coordinates to fixed small-field elements, draw the rest, then
	// draw the bit-index coordinates. The verifier pins and draws the same, in the same order.
	let small_field_zerocheck_challenges = PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES
		.iter()
		.copied()
		.take(log_constraint_count)
		.map(F::from)
		.collect::<Vec<_>>();
	let big_field_zerocheck_challenges =
		channel.sample_many(log_constraint_count - small_field_zerocheck_challenges.len());
	let tau_x = [
		small_field_zerocheck_challenges,
		big_field_zerocheck_challenges,
	]
	.concat();
	let tau_i = channel.sample_many(Word::LOG_BITS);

	let (r_i, bit_claim) = tracing::debug_span!("BitAnd bit-index rounds")
		.in_scope(|| prove_bit_rounds(&a, &b, &tau_x, &tau_i, channel));

	let bit_weights = eq_ind_partial_eval_scalars(&r_i);
	let folded = tracing::debug_span!("Fold bit axis").in_scope(|| {
		BitAxisFolder::new(&bit_weights).fold_bitand_operands::<PChallenge, _>(alloc, &a, &b)
	});
	let bitand = quadratic_mlecheck_prover(
		alloc,
		folded,
		|[a, b, c]| a * b - c,
		|[a, b, _]| a * b,
		tau_x,
		bit_claim,
	);

	let rerand = if operands.is_empty() {
		let ProveSingleOutput {
			multilinear_evals,
			challenges,
		} = prove_single_mlecheck(bitand, channel);
		let bitand_evals: [F; 3] = multilinear_evals
			.try_into()
			.expect("the BitAnd MLE-check reduces to its three columns");
		// C is the verifier's to derive from A, B and the MLE-check's final claim.
		channel.send_many(&bitand_evals[..2]);
		let mut eval_point = challenges;
		eval_point.reverse();
		RerandOutput {
			eval_point,
			bitand_evals,
			operand_evals: Vec::new(),
		}
	} else {
		rerand::prove::<_, PChallenge, _, _>(
			bitand,
			bit_claim,
			&bit_weights,
			operands,
			channel,
			alloc,
		)
	};
	AndCheckOutput { r_i, rerand }
}

/// The 6 bit-index rounds of the BitAnd MLE-check, `I_5` first (Gruen eq-factoring).
///
/// Round `k` binds `I_m`, `m = 5 − k`. Its polynomial is
/// `R(X) = Σ_x eq(τ_X, x) Σ_{l ∈ B_m} eq(τ_I[..m], l) · F(x, l, X, r_bound)`, quadratic in `X`,
/// where each column's bit vector is folded over the bound variables. Returns the bit point `r_I`
/// (low-to-high) and the final claim `s_I = Σ_x eq(τ_X, x)·F(x, r_I)`.
fn prove_bit_rounds<F, Channel>(
	a: &[Word],
	b: &[Word],
	tau_x: &[F],
	tau_i: &[F],
	channel: &mut Channel,
) -> (Vec<F>, F)
where
	F: BinaryField,
	Channel: IPProverChannel<F>,
{
	let eq_x = eq_ind_partial_eval_scalars(tau_x);
	let mut bound = Vec::with_capacity(Word::LOG_BITS);
	let mut claim = F::ZERO;
	for round in 0..Word::LOG_BITS {
		let n_free = Word::LOG_BITS - round;
		// Entry `h` weights the bound variables `I_{n_free + u} = bit u of h`, which round
		// `round - 1 - u` bound.
		let high_point = bound.iter().rev().copied().collect::<Vec<F>>();
		let eq_high = eq_ind_partial_eval_scalars(&high_point);
		let eq_low = eq_ind_partial_eval_scalars(&tau_i[..n_free - 1]);
		let half = 1 << (n_free - 1);
		let low_mask = (1usize << n_free) - 1;

		// The column's multilinear in the free bit variables: entry `j` sums the weights of the
		// bound variables over the set bits `i` of the word with `i mod 2^n_free = j`.
		let fold = |word: Word| {
			let mut folded = [F::ZERO; Word::BITS];
			let mut bits = word.as_u64();
			while bits != 0 {
				let i = bits.trailing_zeros() as usize;
				folded[i & low_mask] += eq_high[i >> n_free];
				bits &= bits - 1;
			}
			folded
		};

		let [at_0, at_1, at_inf] = (a, b, &eq_x[..a.len()])
			.into_par_iter()
			.map(|(&word_a, &word_b, &weight)| {
				let (fa, fb, fc) = (fold(word_a), fold(word_b), fold(word_a & word_b));
				let mut sums = [F::ZERO; 3];
				for low in 0..half {
					let (a0, a1) = (fa[low], fa[low + half]);
					let (b0, b1) = (fb[low], fb[low + half]);
					let (c0, c1) = (fc[low], fc[low + half]);
					sums[0] += eq_low[low] * (a0 * b0 - c0);
					sums[1] += eq_low[low] * (a1 * b1 - c1);
					sums[2] += eq_low[low] * ((a0 + a1) * (b0 + b1));
				}
				sums.map(|sum| sum * weight)
			})
			.reduce(
				|| [F::ZERO; 3],
				|lhs, rhs| [lhs[0] + rhs[0], lhs[1] + rhs[1], lhs[2] + rhs[2]],
			);

		let coeffs = RoundCoeffs(vec![at_0, at_1 - at_0 - at_inf, at_inf]);
		channel.send_many(RoundProof::truncate(coeffs.clone()).coeffs());
		let challenge = channel.sample();
		claim = coeffs.evaluate(&challenge);
		bound.push(challenge);
	}
	bound.reverse();
	(bound, claim)
}

#[cfg(test)]
mod tests {
	use std::{array, iter::repeat_with};

	use binius_compute::GlobalAllocator;
	use binius_field::arch::OptimalPackedB128;
	use binius_transcript::{ProverTranscript, VerifierTranscript};
	use binius_verifier::{
		config::{B128, StdChallenger},
		verify_bitand_reduction,
	};
	use rand::prelude::*;

	use super::*;

	// A column whose length is not a power of two reduces exactly as the same column zero-padded up
	// to one: byte-identical transcript, identical reduced claim, and the claim still verifies
	// against the padded row count the verifier derives from the constraint system. Adapted from
	// upstream (4428e75) to the reduction without the `C` column: `prove_bit_rounds` skips the padding rows.
	#[test]
	fn unpadded_columns_reduce_identically_to_padded_ones() {
		let mut rng = StdRng::seed_from_u64(0);

		// Row counts crossing the round-1 window of 128 words and the fold's packed width: inside a
		// single window, one word past a whole window, and several windows plus a partial one.
		for n_rows in [3, 100, 129, 1000] {
			let [a, b] = array::from_fn(|_| {
				repeat_with(|| Word(rng.random()))
					.take(n_rows)
					.collect::<Vec<_>>()
			});

			let log_rows = log2_ceil_usize(n_rows);
			let pad = |words: &[Word]| {
				let mut padded = words.to_vec();
				padded.resize(1 << log_rows, Word::ZERO);
				padded
			};

			// One proof per shape, each from a fresh transcript over the same challenger seed.
			let run = |columns: [Vec<Word>; 2]| {
				let mut transcript = ProverTranscript::new(StdChallenger::default());
				let output = prove::<_, B128, OptimalPackedB128, _, _>(
					columns,
					&[],
					&mut transcript,
					&GlobalAllocator,
				);
				(output, transcript.finalize())
			};
			let (unpadded_output, unpadded_proof) = run([a.clone(), b.clone()]);
			let (padded_output, padded_proof) = run([pad(&a), pad(&b)]);

			assert_eq!(unpadded_output, padded_output, "claim differs at n_rows = {n_rows}");
			assert_eq!(unpadded_proof, padded_proof, "transcript differs at n_rows = {n_rows}");

			let mut verifier_transcript =
				VerifierTranscript::new(StdChallenger::default(), unpadded_proof);
			let verify_output = verify_bitand_reduction(log_rows, &[], &mut verifier_transcript)
				.expect("the reduction verifies");
			verifier_transcript
				.finalize()
				.expect("no trailing proof data");
			assert_eq!(unpadded_output, verify_output, "verifier disagrees at n_rows = {n_rows}");
		}
	}
}
