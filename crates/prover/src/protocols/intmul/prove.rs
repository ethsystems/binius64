// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::{iter, marker::PhantomData};

use binius_compute::Allocator;
use binius_core::word::Word;
use binius_field::{BinaryField, Divisible, PackedField};
use binius_iop_prover::channel::IOPProverChannel;
use binius_ip::prodcheck::MultilinearEvalClaim;
use binius_ip_prover::{
	channel::IPProverChannel,
	prodcheck::{self, ProdcheckProver},
	sumcheck::{
		MleToSumCheckDecorator,
		batch::{BatchSumcheckOutput, batch_prove, batch_prove_and_write_evals},
		bivariate_product_mle,
		multilinear_eval::multilinear_eval_prover,
	},
};
use binius_math::{
	FieldSlice, FieldVec,
	field_buffer::FieldBuffer,
	inner_product::inner_product_buffers,
	multilinear::{
		eq::{eq_ind_partial_eval, eq_ind_partial_eval_scalars},
		evaluate::{evaluate, evaluate_inplace, evaluate_inplace_scalars},
	},
};
use binius_utils::{checked_arithmetics::log2_ceil_usize, rayon::prelude::*};
use binius_verifier::protocols::intmul::common::{
	IntMulOutput, LOG_N_LIMBS, Phase1Output, Phase2Output, Phase3Output, Phase4Output,
	fixed_base_powers, frobenius_twist,
};
use either::Either;
use itertools::izip;

use super::{
	bit_column_mle::BitColumnMlecheckProver,
	error::Error,
	selector_mle::{Claim, SelectorMlecheckProver},
	switchover::BinarySwitchover,
	witness::Witness,
};
use crate::fold_word::{BitAxisFolder, WordAxisFolder};

/// Proves the integer multiplication (IntMul) reduction over the four operand columns.
///
/// The four `columns` are the multiplicand `a`, the multiplicand `b`, and the product's low and
/// high words, in the order `[a, b, lo, hi]`, all of equal length. This builds the [`Witness`],
/// drives an [`IntMulProver`], and reduces the multiplication relation to per-bit evaluation claims
/// on the four columns at a common point. See [`IntMulProver::prove`] for the protocol description
/// and [`IntMulOutput`] for the output shape.
///
/// # Padding
///
/// The columns' length need not be a power of two. The reduction runs over the constraint axis of
/// `2^ceil(log2(n))` rows, with the rows past the columns' end read as `Word::ZERO`; a zero row
/// satisfies `0 * 0 = 0 || 0`, so no claim moves. The padding is never materialized as words:
/// every buffer built from the columns spans the whole axis and derives its own padding value,
/// which is the multiplicative identity in the product-check trees and zero elsewhere.
///
/// # Errors
///
/// Returns an error when the operand columns' lengths disagree.
pub fn prove<A, F, P, Channel>(
	columns: [&[Word]; 4],
	channel: &mut Channel,
	alloc: &A,
) -> Result<IntMulOutput<F>, Error>
where
	A: Allocator,
	F: BinaryField<Underlier: Divisible<u64>>,
	P: PackedField<Scalar = F>,
	Channel: IOPProverChannel<P, A>,
{
	let [a, b, lo, hi] = columns;

	let witness = tracing::debug_span!("Build IntMul witness")
		.in_scope(|| Witness::<_, P>::new(alloc, a, b, lo, hi))?;

	let mut prover = IntMulProver::new(channel, alloc);
	Ok(prover.prove(witness))
}

/// A helper structure that encapsulates the prover channel for the integer multiplication
/// protocol.
pub struct IntMulProver<'a, 'alloc, A: Allocator, P, Channel> {
	_p_marker: PhantomData<P>,

	channel: &'a mut Channel,
	/// Pool the GKR working buffers are drawn from.
	alloc: &'alloc A,
}

impl<'a, 'alloc, A: Allocator, P, Channel> IntMulProver<'a, 'alloc, A, P, Channel> {
	pub const fn new(channel: &'a mut Channel, alloc: &'alloc A) -> Self {
		Self {
			_p_marker: PhantomData,
			channel,
			alloc,
		}
	}
}

impl<'alloc, A, F, P, Channel> IntMulProver<'_, 'alloc, A, P, Channel>
where
	A: Allocator,
	F: BinaryField<Underlier: Divisible<u64>>,
	P: PackedField<Scalar = F>,
	Channel: IOPProverChannel<P, A>,
{
	/// Prove an integer multiplication statement.
	///
	/// This method consumes a `Witness` in order to reduce integer multiplication statement to
	/// evaluation claims on 1-bit multilinears. More formally:
	///  * `witness` contains po2-sized integer arrays `a`, `b`, `c_lo` and `c_hi` that satisfy `a *
	///    b = c_lo | c_hi << Word::BITS`, as well as the layers of the constant- and variable-base
	///    GKR product check circuits
	///  * The proving consists of five phases:
	///    - Phase 1: GKR tree roots for B & C are evaluated at a sampled point, after which
	///      reductions are performed to obtain evaluation claims on $(b * (G^{a_i} - 1) + 1)^{2^i}$
	///    - Phase 2: Frobenius twist is applied to obtain claims on $b * (G^{a_i} - 1) + 1$
	///    - Phase 3: Two batched sumchecks:
	///      - Selector mlecheck to reduce claims on $b * (G^{a_i} - 1) + 1$ to claims on $G^{a_i}$
	///        and $b$, then recombine the $2^k$ per-bit `b` claims into one via a sampled $r_I^b$
	///      - First layer of GPA reduction for the `c_lo || c_hi` combined `c` tree
	///    - Phase 4S (Tail-S): Batched product check over the three depth-6 fixed-base trees (`a`,
	///      `c_lo`, `c_hi`), whose leaves are the bits' powers `h^(2^i)` or 1, reducing the roots
	///      to one claim on the stacked leaves
	///    - Phase 5S: a final batched sumcheck brings the leaf claim's bit part, a single-claim
	///      rerandomization (MLE-eval) of the recombined `b` exponent claim from phase 3, and the
	///      overflow parity zerocheck to one shared point
	///
	/// The output of this protocol is a set of evaluation claims on the `b` selectors representing
	/// all of `a`, `b`, `c_lo` and `c_hi` as column-major bit matrices, at a common evaluation
	/// point. No oracle is committed.
	pub fn prove(&mut self, witness: Witness<'_, 'alloc, A, P>) -> IntMulOutput<F> {
		let Witness {
			a_exponents,
			a_prodcheck,
			a_root,
			b_exponents,
			b_leaves,
			b_prodcheck,
			b_root,
			c_lo_exponents,
			c_lo_prodcheck,
			c_lo_root,
			c_hi_exponents,
			c_hi_prodcheck,
			c_hi_root,
			tables: _,
		} = witness;

		// `b_root` (the variable-base `b`-exponent tree root) equals the full product `c` root, so
		// it serves as the MLE root that opens the protocol.
		let n_vars = b_root.log_len();

		let initial_eval_point = self.channel.sample_many(n_vars);

		// `b_root` is not needed after this, so fold it in place rather than allocating a copy.
		let exp_eval = tracing::debug_span!("Evaluate exponent root")
			.in_scope(|| evaluate_inplace(b_root, &initial_eval_point));

		self.channel.send_one(exp_eval);

		// Phase 1: Prodcheck reduction on b_leaves
		let Phase1Output {
			eval_point: phase1_eval_point,
			b_leaves_evals,
		} = self.phase1(&initial_eval_point, b_prodcheck, b_leaves.as_view(), exp_eval);

		// Phase 2
		let Phase2Output {
			twisted_eval_points,
			twisted_evals,
		} = tracing::debug_span!("IntMul phase2 (Frobenius twist)")
			.in_scope(|| frobenius_twist(Word::LOG_BITS, &phase1_eval_point, &b_leaves_evals));

		// Phase 3
		let Phase3Output {
			eval_point: phase3_eval_point,
			r_ib,
			b_recomb,
			gpow_a_eval,
			gpow_c_lo_eval,
			gpow_c_hi_eval,
		} = self.phase3(
			&twisted_eval_points,
			&twisted_evals,
			a_root,
			b_exponents,
			[c_lo_root, c_hi_root],
			&initial_eval_point,
			exp_eval,
		);

		// Phase 4S
		let phase_4_output = self.phase4(
			&phase3_eval_point,
			(gpow_a_eval, a_prodcheck),
			(gpow_c_lo_eval, c_lo_prodcheck),
			(gpow_c_hi_eval, c_hi_prodcheck),
		);

		// Phase 5S
		self.phase5(
			&phase_4_output,
			b_exponents,
			&phase3_eval_point,
			&r_ib,
			b_recomb,
			a_exponents,
			c_lo_exponents,
			c_hi_exponents,
		)
	}

	#[doc(hidden)] // exposed for benchmarking (`benches/intmul.rs`), not a stable API
	#[allow(clippy::too_many_arguments)]
	pub fn phase5(
		&mut self,
		phase_4_output: &Phase4Output<F>,
		b_exponents: &[Word],
		b_eval_point: &[F],
		r_ib: &[F],
		b_recomb: F,
		// The exponents supply the fixed-base leaves' bits, the overflow zerocheck bits (`a_0`,
		// `c_lo_0`), and the raw per-bit output evaluations.
		a_exponents: &[Word],
		c_lo_exponents: &[Word],
		c_hi_exponents: &[Word],
	) -> IntMulOutput<F> {
		let alloc = self.alloc;
		let n_vars = b_eval_point.len();
		assert_eq!(phase_4_output.eval_point.len(), n_vars);

		// The stacked leaf claim less its constant part is `c* = Σ_x eq(r_3, x)·Z(x)`, with
		// `Z(x) = Σ_{t<3, i} w_{t,i}·z_{t,i}(x)` and `w_{t,i} = eq(s', t)·eq(ρ, i)·(h_t^(2^i) −
		// 1)`.
		let selector_weights = eq_ind_partial_eval_scalars(&phase_4_output.selector);
		let bit_weights = eq_ind_partial_eval_scalars(&phase_4_output.rho);
		let c_star = phase_4_output.leaf_eval - selector_weights[..3].iter().copied().sum::<F>();
		let fold_guard = tracing::debug_span!("Fold fixed-base leaf bits").entered();
		let exponents = [a_exponents, c_lo_exponents, c_hi_exponents];
		let mut fixed_base_column = FieldBuffer::<P, _>::zeros_in(alloc, n_vars);
		for (tree, words) in exponents.into_iter().enumerate() {
			let weights = iter::zip(fixed_base_powers::<F>(tree), &bit_weights)
				.map(|(power, &weight)| selector_weights[tree] * weight * (power - F::ONE))
				.collect::<Vec<_>>();
			assert!(words.len() <= 1 << n_vars);
			let folded = BitAxisFolder::new(&weights).fold::<P, _>(alloc, words);
			for (acc, &term) in iter::zip(fixed_base_column.as_mut(), folded.as_ref()) {
				*acc += term;
			}
		}
		drop(fold_guard);
		let fixed_base_prover = MleToSumCheckDecorator::new(multilinear_eval_prover(
			alloc,
			fixed_base_column,
			&phase_4_output.eval_point,
			c_star,
		));

		// The overflow parity zerocheck `a_0 · b_0 − c_lo_0` runs over the low bit columns, which
		// stay packed in words until the switchover. It binds at the Phase-2 constraint point
		// `b_eval_point` (r_2) — reused for free from the `b` re-randomization.
		let low_bits = [a_exponents, b_exponents, c_lo_exponents]
			.map(|exponents| BinarySwitchover::<P, _>::new_bit(alloc, exponents, 0, n_vars));
		let overflow_prover = MleToSumCheckDecorator::new(BitColumnMlecheckProver::new(
			low_bits,
			b_eval_point.to_vec(),
			F::ZERO,
		));

		// Fold the 2^k b bit-columns by the recombination tensor into a single field multilinear
		// B(x) = sum_i eq(r_I^b, i) * b(i, x), then re-randomize its claim B(r_2) = b_recomb from
		// `b_eval_point` (r_2) to the shared point via a single-claim MLE-eval check.
		assert!(b_exponents.len() <= 1 << n_vars);
		let b_tensor = eq_ind_partial_eval_scalars(r_ib);
		let b_folded = BitAxisFolder::new(&b_tensor).fold::<P, _>(alloc, b_exponents);
		let b_sumcheck_prover = MleToSumCheckDecorator::new(multilinear_eval_prover(
			alloc,
			b_folded,
			b_eval_point,
			b_recomb,
		));

		let batch_guard = tracing::debug_span!("Final batched sumcheck").entered();
		let BatchSumcheckOutput {
			mut challenges,
			multilinear_evals: _,
		} = batch_prove(
			vec![
				Either::Left(fixed_base_prover),
				Either::Right(Either::Left(overflow_prover)),
				Either::Right(Either::Right(b_sumcheck_prover)),
			],
			self.channel,
		);
		drop(batch_guard);

		// `batch_prove` returns binding-order challenges; reversed, they are the shared output
		// point for all output claims.
		challenges.reverse();
		let r_out = challenges.as_slice();

		// Send the raw per-bit output evals at `r_out`, computed directly from the exponents. The
		// verifier binds the leaf claim through the weights `w_{t,i}`, the `b` evals via
		// sum_i eq(r_I^b, i) * b(i, r_out) = B(r_out), and the parity bits directly.
		let output_guard = tracing::debug_span!("Compute output bit evals").entered();
		// All four columns fold against the same point, so the lookup tables and the per-chunk
		// weights are built once and shared.
		let folder = WordAxisFolder::<F>::new(r_out);
		let [a_evals, b_evals, c_lo_evals, c_hi_evals] =
			[a_exponents, b_exponents, c_lo_exponents, c_hi_exponents]
				.into_par_iter()
				.map(|exponents| folder.fold_par(exponents))
				.collect::<Vec<_>>()
				.try_into()
				.expect("iterator over exact number of elements");
		drop(output_guard);

		self.channel.send_many(&a_evals);
		self.channel.send_many(&c_lo_evals);
		self.channel.send_many(&c_hi_evals);
		self.channel.send_many(&b_evals);

		IntMulOutput {
			eval_point: r_out.to_vec(),
			a_evals,
			b_evals,
			c_lo_evals,
			c_hi_evals,
		}
	}
}

impl<'alloc, A, F, P, Channel> IntMulProver<'_, 'alloc, A, P, Channel>
where
	A: Allocator,
	F: BinaryField,
	P: PackedField<Scalar = F>,
	Channel: IPProverChannel<F>,
{
	#[doc(hidden)] // exposed for benchmarking (`benches/intmul.rs`), not a stable API
	pub fn phase1(
		&mut self,
		eval_point: &[F],
		b_prover: ProdcheckProver<'alloc, A, P>,
		b_leaves: FieldSlice<'_, P>,
		b_root_eval: F,
	) -> Phase1Output<F> {
		let n_vars = eval_point.len();

		// Create initial claim
		let claim = MultilinearEvalClaim {
			eval: b_root_eval,
			point: eval_point.to_vec(),
		};

		// Run prodcheck - reduces to claim on concatenated b_leaves
		let MultilinearEvalClaim {
			eval: _,
			point: reduced_point,
		} = tracing::debug_span!("Variable-base product check")
			.in_scope(|| b_prover.prove(claim, self.channel));

		// Split output point: first n are x-point, last k are z-challenges
		let (x_point, _z_suffix) = reduced_point.split_at(n_vars);

		// Compute leaf evaluations at x_point
		let leaf_guard = tracing::debug_span!("Compute base layer partial evals").entered();
		let x_tensor = eq_ind_partial_eval(x_point);
		let b_leaves_evals = b_leaves
			.par_chunks(n_vars)
			.map(|b_leaf| inner_product_buffers(&b_leaf, &x_tensor))
			.collect::<Vec<_>>();
		drop(leaf_guard);

		// Write leaf evaluations to channel
		self.channel.send_many(&b_leaves_evals);

		Phase1Output {
			eval_point: x_point.to_vec(),
			b_leaves_evals,
		}
	}

	#[doc(hidden)] // exposed for benchmarking (`benches/intmul.rs`), not a stable API
	#[allow(clippy::too_many_arguments)]
	pub fn phase3(
		&mut self,
		twisted_eval_points: &[Vec<F>],
		twisted_evals: &[F],
		selector: FieldVec<P, A>,
		b_exponents: &[Word],
		c_lo_hi_roots: [FieldVec<P, A>; 2],
		c_eval_point: &[F],
		c_root_eval: F,
	) -> Phase3Output<F> {
		let alloc = self.alloc;
		let n_vars = selector.log_len();
		assert!(
			twisted_eval_points
				.iter()
				.all(|point| point.len() == n_vars)
		);
		assert!(b_exponents.len() <= 1 << n_vars);

		let selector_claims = izip!(twisted_eval_points, twisted_evals)
			.map(|(point, &value)| Claim {
				point: point.clone(),
				value,
			})
			.collect();

		// Batch the 2^k Frobenius-twisted leaf claims with eq_k(γ, i): sample γ in K^k and pass the
		// eq_k(γ, ·) weights to the selector prover, which combines its 2^k per-claim round
		// polynomials into a single weighted one. This replaces a univariate-power batch over the
		// 2^k claims with a multilinear one; the verifier mirrors it by weighting the corresponding
		// terms by eq_k(γ, ·). γ is sampled before the batched sumcheck so the round polynomials
		// are fixed against it.
		let gamma = self.channel.sample_many(Word::LOG_BITS);
		let eq_weights = eq_ind_partial_eval_scalars(&gamma);
		let selector_prover =
			SelectorMlecheckProver::new(alloc, selector, selector_claims, b_exponents, eq_weights);

		let c_root_sumcheck_prover =
			bivariate_product_mle::new(alloc, c_lo_hi_roots, c_eval_point.to_vec(), c_root_eval);

		let c_root_prover = MleToSumCheckDecorator::new(c_root_sumcheck_prover);

		let provers = vec![Either::Left(selector_prover), Either::Right(c_root_prover)];
		let sumcheck_guard = tracing::debug_span!("Batched selector + C-root sumcheck").entered();
		let BatchSumcheckOutput {
			mut challenges,
			multilinear_evals,
		} = batch_prove_and_write_evals(provers, self.channel);
		// `batch_prove` returns binding-order challenges; reverse to variable-indexed to match
		// the verifier's phase-3 evaluation point.
		challenges.reverse();
		drop(sumcheck_guard);

		let [mut selector_prover_evals, c_root_prover_evals] = multilinear_evals
			.try_into()
			.expect("batch_prove with two provers returns length-2 multilinear_evals");

		assert_eq!(selector_prover_evals.len(), 1 + Word::BITS);

		let gpow_a_eval = selector_prover_evals
			.pop()
			.expect("selector_prover_evals.len() > 0");
		let b_evals = selector_prover_evals;
		let [gpow_c_lo_eval, gpow_c_hi_eval] = c_root_prover_evals
			.try_into()
			.expect("c_root_prover with two multilinears returns two evals");

		// Recombine the 2^k per-bit b(i, r) claims into a single claim b(r_I^b, r) by sampling a
		// recombination point r_I^b in K^k, matching the verifier. This carries one exponent claim
		// (rather than 2^k) into Phases 4 and 5.
		let r_ib = self.channel.sample_many(Word::LOG_BITS);
		let b_recomb = evaluate(&FieldBuffer::<P>::from_values(&b_evals), &r_ib);

		Phase3Output {
			eval_point: challenges,
			r_ib,
			b_recomb,
			gpow_a_eval,
			gpow_c_lo_eval,
			gpow_c_hi_eval,
		}
	}

	#[doc(hidden)] // exposed for benchmarking (`benches/intmul.rs`), not a stable API
	pub fn phase4(
		&mut self,
		eval_point: &[F],
		(a_root_eval, a_prover): (F, ProdcheckProver<'alloc, A, P>),
		(gpow_c_lo_eval, c_lo_prover): (F, ProdcheckProver<'alloc, A, P>),
		(gpow_c_hi_eval, c_hi_prover): (F, ProdcheckProver<'alloc, A, P>),
	) -> Phase4Output<F> {
		let n_vars = eval_point.len();

		// Each prover is over the full fixed-base bit-leaf layer.
		assert_eq!(a_prover.n_layers(), LOG_N_LIMBS);
		assert_eq!(c_lo_prover.n_layers(), LOG_N_LIMBS);
		assert_eq!(c_hi_prover.n_layers(), LOG_N_LIMBS);

		// Sample the selector challenges that batch the 3 trees (padded to 4).
		let selector_len = log2_ceil_usize(3);
		let selector = self.channel.sample_many(selector_len);

		// Run the batched prodcheck over all LOG_N_LIMBS layers: content point is the Phase-3
		// evaluation point at which the three roots are claimed.
		let prodcheck_guard = tracing::debug_span!("Batched fixed-base prodcheck").entered();
		let prodcheck::BatchProveOutput {
			eval_point: reduced_point,
			evals: tree_evals,
		} = prodcheck::batch_prove(
			vec![a_prover, c_lo_prover, c_hi_prover],
			vec![a_root_eval, gpow_c_lo_eval, gpow_c_hi_eval],
			selector,
			eval_point.to_vec(),
			self.channel,
		);
		drop(prodcheck_guard);

		// The reduced point is [s' (2), r_3 (n_vars), ρ (LOG_N_LIMBS)].
		let (selector_point, rest) = reduced_point.split_at(selector_len);
		let (r_content, rho) = rest.split_at(n_vars);
		let mut padded_tree_evals = tree_evals;
		padded_tree_evals.resize(1 << selector_len, F::ZERO);
		let leaf_eval = evaluate_inplace_scalars(padded_tree_evals, selector_point);

		Phase4Output {
			selector: selector_point.to_vec(),
			eval_point: r_content.to_vec(),
			rho: rho.to_vec(),
			leaf_eval,
		}
	}
}
