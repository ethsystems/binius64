// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

//! Spartan-based proof generation for Binius64 constraint systems.
//!
//! This crate provides the [`Prover`] struct for generating zero-knowledge proofs
//! using the Spartan protocol adapted for Binius64's constraint system. It is the
//! prover-side counterpart to `binius_spartan_verifier`.
//!
//! # When to use this crate
//!
//! Use this crate when you have a constraint system built with `binius_spartan_frontend`
//! and need to generate a Spartan-based proof. This is an alternative to the main
//! `binius_prover` crate.
//!
//! # Key types
//!
//! - [`Prover`] - Main proving interface; call [`Prover::setup`] with a verifier, then
//!   [`Prover::prove`] with witness data
//! - [`IOPProver`] - Core IOP proving logic, independent of the compilation strategy
//!
//! # Related crates
//!
//! - `binius_spartan_verifier` - Verification counterpart
//! - `binius_spartan_frontend` - Constraint system builder for Spartan
//! - `binius_prover` - Alternative proving backend

#![warn(rustdoc::missing_crate_level_docs)]

mod error;
mod wiring;
pub mod wrapper;

use std::{
	iter::{self, repeat_n},
	marker::PhantomData,
	ops::Deref,
};

use binius_compute::{Allocator, BufferPool, VecLike};
use binius_field::{BinaryField, Field, Ghash128b, PackedField};
use binius_hash_prover::ParallelHashSuite;
use binius_iop::channel::OracleSchedule;
use binius_iop_prover::{
	basefold::compiler::BaseFoldProverCompiler,
	channel::{IOPProverChannel, merge::MergeProverChannel},
	pcs::holo::{OuterProverInstance, SharedHoloProverState},
	prover_rand::{ProverRand, label},
};
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{quadratic_mlecheck_prover, zk_mlecheck},
};
use binius_math::{
	FieldBuffer, FieldSlice, FieldVec,
	inner_product::inner_product_buffers,
	multilinear::eq::{eq_ind_partial_eval, eq_ind_partial_eval_scalars},
	ntt::{NeighborsLastMultiThread, domain_context::GaoMateerPreExpanded},
	univariate::evaluate_univariate,
};
use binius_spartan_frontend::constraint_system::{
	MulConstraint, SegmentLayout, Witness, WitnessIndex, WitnessSegment,
};
use binius_spartan_verifier::{
	Verifier,
	constraint_system::{BlindingInfo, ConstraintSystemPadded},
	mask_oracle_log_len,
	wiring::evaluate_wiring_mle_public,
};
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};
use binius_utils::{
	SerializeBytes,
	checked_arithmetics::{checked_log_2, log2_ceil_usize},
	rayon::prelude::*,
	zk_fill::fill_positions,
};
use digest::Output;
pub use error::*;
use itertools::chain;

use crate::wiring::{WiringTranspose, fold_constraints, fold_constraints_weighted};

type ProverNTT<F> = NeighborsLastMultiThread<GaoMateerPreExpanded<F>>;

/// IOP prover for a particular constraint system.
///
/// This struct encapsulates the constraint system and pre-computed wiring transpose,
/// providing the core proving logic independent of the specific IOP compilation strategy.
/// Most users should use [`Prover`] instead, which wraps this with a BaseFold compiler.
/// The outer proof's state after the mulcheck ([`IOPProver::prove_front`]).
struct Front<P: PackedField, A: Allocator, O> {
	private_oracle: O,
	mask_oracle: O,
	precommit_packed: FieldVec<P, A>,
	private_packed: FieldVec<P, A>,
	mulcheck_evals: [P::Scalar; 3],
	mask_eval: P::Scalar,
	r_x: Vec<P::Scalar>,
}

#[derive(Debug)]
pub struct IOPProver<F: Field> {
	constraint_system: ConstraintSystemPadded<F>,
	precommit_wiring_transpose: WiringTranspose,
	private_wiring_transpose: WiringTranspose,
}

/// Struct for proving instances of a particular constraint system.
///
/// The [`Self::setup`] constructor pre-processes reusable structures for proving instances of the
/// given constraint system. Then [`Self::prove`] is called one or more times with individual
/// instances.
pub struct Prover<P, H>
where
	P: PackedField<Scalar: BinaryField>,
	H: ParallelHashSuite,
{
	iop_prover: IOPProver<P::Scalar>,
	/// Every oracle the proof commits, grouped into the rounds each committed as one oracle.
	oracle_schedule: OracleSchedule,
	basefold_compiler: BaseFoldProverCompiler<P, ProverNTT<P::Scalar>>,
	/// The pool that recycles this prover's working buffers. It lives for the prover's lifetime,
	/// so blocks freed by one `prove` call are reused by the next.
	pool: BufferPool,
	/// The prover creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<F: Field> IOPProver<F> {
	/// Constructs an IOP prover for a constraint system.
	pub fn new(constraint_system: ConstraintSystemPadded<F>) -> Self {
		let precommit_wiring_transpose = WiringTranspose::transpose(
			WitnessSegment::Precommit,
			constraint_system.precommit_size(),
			constraint_system.mul_constraints(),
		);
		let private_wiring_transpose = WiringTranspose::transpose(
			WitnessSegment::Private,
			constraint_system.private_size(),
			constraint_system.mul_constraints(),
		);
		Self {
			constraint_system,
			precommit_wiring_transpose,
			private_wiring_transpose,
		}
	}

	pub const fn constraint_system(&self) -> &ConstraintSystemPadded<F> {
		&self.constraint_system
	}

	/// Packs and commits the precommit segment of a witness on the channel.
	///
	/// This must be called before [`Self::prove`], and the returned oracle handle must be passed
	/// into `prove`. Callers that wrap the IOP (e.g. the ZK wrapper) can
	/// invoke this separately so the precommit oracle handle is available before the rest of
	/// the protocol runs.
	pub fn commit_precommit<P, Channel, A>(
		&self,
		witness: &Witness<F>,
		rand: &ProverRand,
		channel: &mut Channel,
		alloc: &A,
	) -> Channel::Oracle
	where
		F: BinaryField + From<u128>,
		P: PackedField<Scalar = F>,
		Channel: IOPProverChannel<P, A>,
		A: Allocator,
	{
		let precommit_packed =
			self.blinded_segment::<P, _>(Segment::Precommit, witness.precommit(), rand, alloc);
		channel.send_oracle(precommit_packed)
	}

	/// The committed segment `segment` with its blinding: `values` (the
	/// segment's wires at their physical positions) with the fill `F_S` at the fill positions and
	/// the dummy-constraint wires written. [`Self::commit_precommit`] and [`Self::prove`] commit
	/// exactly this buffer.
	pub fn blinded_segment<P, A>(
		&self,
		segment: Segment,
		values: &[F],
		rand: &ProverRand,
		alloc: &A,
	) -> FieldVec<P, A>
	where
		F: From<u128>,
		P: PackedField<Scalar = F>,
		A: Allocator,
	{
		let cs = &self.constraint_system;
		let layout = match segment {
			Segment::Precommit => cs.precommit_layout(),
			Segment::Private => cs.private_layout(),
		};
		pack_and_blind_witness::<_, _, P>(alloc, layout, cs.blinding_info(), values, segment, rand)
	}

	/// The Libra mask buffer of the outer MLE-check (label 0x07, by buffer index) and the committed
	/// g′ built from it: `buffer[i]` at `2i + 1`, the fill `F_g′` (label
	/// 0x06) at `rev(j)`. [`Self::prove`] commits exactly this g′.
	pub fn libra_mask<P, A>(&self, rand: &ProverRand, alloc: &A) -> (FieldVec<P, A>, FieldVec<P, A>)
	where
		F: From<u128>,
		P: PackedField<Scalar = F>,
		A: Allocator,
	{
		let cs = &self.constraint_system;
		let (m_n, m_d) = cs.mask_dims();
		let masks_buffer = FieldBuffer::<P, _>::from_values_in(
			alloc,
			&(0..1u64 << (m_n + m_d))
				.map(|i| rand.element::<F>(label::LIBRA_MASK, i))
				.collect::<Vec<_>>(),
		);
		let g_prime =
			embed_odd::<_, P, _>(alloc, &masks_buffer, cs.blinding_info().n_dummy_wires, |j| {
				rand.element(label::MASK_FILL, j)
			});
		(masks_buffer, g_prime)
	}

	/// Proves using an IOP channel interface.
	///
	/// This is the core proving logic, independent of the specific IOP compilation strategy.
	/// For most users, [`Prover::prove`] is the simpler interface.
	///
	/// # Arguments
	///
	/// * `witness` - The witness values for the constraint system
	/// * `precommit_oracle` - Oracle handle obtained from [`Self::commit_precommit`]
	/// * `rand` - The proof's randomness, for the blinding and the Libra mask
	/// * `channel` - The IOP prover channel (public input must be observed on transcript before
	///   creating the channel; the precommit oracle must already have been committed on it via
	///   [`Self::commit_precommit`])
	pub fn prove<P, Channel, A>(
		&self,
		witness: &Witness<F>,
		precommit_oracle: Channel::Oracle,
		rand: &ProverRand,
		channel: &mut Channel,
		alloc: &A,
	) -> Result<(), Error>
	where
		F: BinaryField + From<u128>,
		P: PackedField<Scalar = F>,
		Channel: IOPProverChannel<P, A>,
		A: Allocator,
	{
		let Front {
			private_oracle,
			mask_oracle,
			precommit_packed,
			private_packed,
			mulcheck_evals,
			mask_eval,
			r_x,
		} = self.prove_front::<P, _, _>(witness, &precommit_oracle, rand, channel, alloc)?;
		let cs = &self.constraint_system;
		let mask_degree = 2; // quadratic composition
		let (m_n, m_d) = cs.mask_dims();

		// λ is the batching challenge for the constraint operands
		let lambda = channel.sample();

		// Batch together the constraint operand evaluation claims.
		let batched_sum = evaluate_univariate(&mulcheck_evals, &lambda);

		// Compute eq indicator tensor for r_x (shared across all segment evaluations)
		let r_x_tensor = eq_ind_partial_eval::<F>(&r_x);

		// Compute rₓ^⊤ (M_A + λ M_B + λ² M_C) x
		let public_eval = evaluate_wiring_mle_public(
			cs.mul_constraints(),
			witness.public(),
			&lambda,
			r_x_tensor.as_ref(),
		);

		// Compute the precommit segment's contribution to the wiring check.
		// The prover sends this as a scalar; the oracle relation then verifies it.
		let precommit_wiring_poly =
			fold_constraints(alloc, &self.precommit_wiring_transpose, lambda, r_x_tensor.as_ref());
		let precommit_claim = inner_product_buffers(&precommit_packed, &precommit_wiring_poly);
		channel.send_one(precommit_claim);

		let private_claim = batched_sum - public_eval - precommit_claim;

		// Fold private wiring constraints
		let private_wiring_poly =
			fold_constraints(alloc, &self.private_wiring_transpose, lambda, r_x_tensor.as_ref());

		// Compute the mask folding polynomial (libra_eval tensor), at g''s odd positions.
		let n_vars = r_x.len();
		let libra_eval_tensor =
			zk_mlecheck::expand_libra_eval::<A, P>(alloc, &r_x, n_vars, mask_degree, m_n, m_d);
		let mask_transparent = embed_odd::<_, P, _>(alloc, &libra_eval_tensor, 0, |_| F::ZERO);
		debug_assert_eq!(mask_transparent.log_len(), mask_oracle_log_len(cs));

		// Prove all oracle relations, returning each committed buffer to the channel for the
		// combined opening.
		channel.prove_oracle_relation(
			precommit_oracle.clone(),
			precommit_wiring_poly.into(),
			precommit_claim,
		);
		channel.return_oracle(precommit_oracle, precommit_packed);
		channel.prove_oracle_relation(
			private_oracle.clone(),
			private_wiring_poly.into(),
			private_claim,
		);
		channel.return_oracle(private_oracle, private_packed);
		channel.prove_oracle_relation(mask_oracle, mask_transparent.into(), mask_eval);

		Ok(())
	}

	/// The outer proof up to its operand evaluations: the private and mask oracles, then the
	/// mulcheck. Shared by [`Self::prove`] and [`IOPProver::prove_holographic`].
	fn prove_front<P, Channel, A>(
		&self,
		witness: &Witness<F>,
		precommit_oracle: &Channel::Oracle,
		rand: &ProverRand,
		channel: &mut Channel,
		alloc: &A,
	) -> Result<Front<P, A, Channel::Oracle>, Error>
	where
		F: BinaryField + From<u128>,
		P: PackedField<Scalar = F>,
		Channel: IOPProverChannel<P, A>,
		A: Allocator,
	{
		let _prove_guard =
			tracing::info_span!("Prove", operation = "prove", perfetto_category = "operation")
				.entered();

		let cs = &self.constraint_system;

		// Check that the witness segments have the expected sizes
		let expected_public_size = 1 << cs.log_public() as usize;
		let expected_precommit_size = cs.precommit_size();
		let expected_private_size = cs.private_size();
		if witness.public().len() != expected_public_size {
			return Err(Error::ArgumentError {
				arg: "witness".to_string(),
				msg: format!(
					"public segment has {} elements, expected {}",
					witness.public().len(),
					expected_public_size
				),
			});
		}
		if witness.precommit().len() != expected_precommit_size {
			return Err(Error::ArgumentError {
				arg: "witness".to_string(),
				msg: format!(
					"precommit segment has {} elements, expected {}",
					witness.precommit().len(),
					expected_precommit_size
				),
			});
		}
		if witness.private().len() != expected_private_size {
			return Err(Error::ArgumentError {
				arg: "witness".to_string(),
				msg: format!(
					"private segment has {} elements, expected {}",
					witness.private().len(),
					expected_private_size
				),
			});
		}

		let log_mul_constraints = checked_log_2(cs.mul_constraints().len());

		// Create mask buffer for the ZK mulcheck mask polynomial.
		let mask_degree = 2; // quadratic composition
		let (masks_buffer, mask_oracle_buffer) = self.libra_mask::<P, _>(rand, alloc);

		// Pack private witness into field elements and add blinding
		let private_packed =
			self.blinded_segment::<P, _>(Segment::Private, witness.private(), rand, alloc);

		// Send the private and mask oracles to the channel. The precommit oracle was committed
		// by the caller via `commit_precommit` and passed in as `precommit_oracle`.
		let private_oracle = channel.send_oracle(private_packed);
		let mask_oracle = channel.send_oracle(mask_oracle_buffer);

		// Take the committed buffers back for the reductions.
		let precommit_packed = channel.take_oracle(precommit_oracle.clone());
		let private_packed = channel.take_oracle(private_oracle.clone());

		let mulcheck_mask =
			zk_mlecheck::Mask::new(log_mul_constraints, mask_degree, masks_buffer.as_view());

		// Prove the multiplication constraints
		let (mulcheck_evals, mask_eval, r_x) = prove_mulcheck::<F, P, _, _>(
			cs.mul_constraints(),
			witness.public(),
			precommit_packed.as_view(),
			private_packed.as_view(),
			mulcheck_mask,
			&mut *channel,
			alloc,
		);

		Ok(Front {
			private_oracle,
			mask_oracle,
			precommit_packed,
			private_packed,
			mulcheck_evals,
			mask_eval,
			r_x,
		})
	}
}

impl IOPProver<Ghash128b> {
	/// The prover of [`binius_spartan_verifier::IOPVerifier::verify_holographic`]:
	/// o-batching, `k_c = K̃(r_x, o)` and `p = ⟨z_dyn, u_dyn⟩` sent before the precommit
	/// claim, and the dense transparents the opening's deferred relations and public summand read,
	/// handed over in `state`.
	pub fn prove_holographic<P, Channel, A>(
		&self,
		witness: &Witness<Ghash128b>,
		precommit_oracle: Channel::Oracle,
		rand: &ProverRand,
		channel: &mut Channel,
		alloc: &A,
		state: &SharedHoloProverState,
	) -> Result<(), Error>
	where
		P: PackedField<Scalar = Ghash128b>,
		Channel: IOPProverChannel<P, A>,
		A: Allocator,
	{
		let Front {
			private_oracle,
			mask_oracle,
			precommit_packed,
			private_packed,
			mulcheck_evals,
			mask_eval,
			r_x,
		} = self.prove_front::<P, _, _>(witness, &precommit_oracle, rand, channel, alloc)?;
		let cs = &self.constraint_system;
		let mask_degree = 2; // quadratic composition
		let (m_n, m_d) = cs.mask_dims();

		// o-batching: ω_op = eq(o, op), op two bits little-endian.
		let o = [channel.sample(), channel.sample()];
		let eq_o = eq_ind_partial_eval_scalars(&o);
		let weights = [eq_o[0], eq_o[1], eq_o[2]];
		let batched_sum = iter::zip(weights, mulcheck_evals)
			.map(|(w, eval)| w * eval)
			.sum::<Ghash128b>();
		let r_x_tensor = eq_ind_partial_eval::<Ghash128b>(&r_x);

		// The public segment [constants | z_dyn]: k_c over the constants, u_dyn over z_dyn.
		let n_const = cs.constants().len();
		let n_inout = cs.n_inout() as usize;
		let log_dyn = log2_ceil_usize(n_inout);
		let mut u_dyn = vec![Ghash128b::ZERO; 1 << log_dyn];
		let mut k_c = Ghash128b::ZERO;
		let public = witness.public();
		for (&r_x_weight, constraint) in iter::zip(r_x_tensor.as_ref(), cs.mul_constraints()) {
			for (&weight, operand) in
				iter::zip(&weights, [&constraint.a, &constraint.b, &constraint.c])
			{
				let weight = r_x_weight * weight;
				for wire in operand.wires() {
					if wire.segment != WitnessSegment::Public {
						continue;
					}
					let index = wire.index as usize;
					if index < n_const {
						k_c += weight * public[index];
					} else {
						u_dyn[index - n_const] += weight;
					}
				}
			}
		}
		let mut z_dyn = public[n_const..n_const + n_inout].to_vec();
		z_dyn.resize(1 << log_dyn, Ghash128b::ZERO);
		let p = iter::zip(&z_dyn, &u_dyn)
			.map(|(&z, &u)| z * u)
			.sum::<Ghash128b>();
		channel.send_one(k_c);
		channel.send_one(p);

		let precommit_wiring_poly = fold_constraints_weighted(
			alloc,
			&self.precommit_wiring_transpose,
			weights,
			r_x_tensor.as_ref(),
		);
		let precommit_claim = inner_product_buffers(&precommit_packed, &precommit_wiring_poly);
		channel.send_one(precommit_claim);
		let private_claim = batched_sum - k_c - p - precommit_claim;
		let private_wiring_poly = fold_constraints_weighted(
			alloc,
			&self.private_wiring_transpose,
			weights,
			r_x_tensor.as_ref(),
		);

		let n_vars = r_x.len();
		let libra_eval_tensor =
			zk_mlecheck::expand_libra_eval::<A, P>(alloc, &r_x, n_vars, mask_degree, m_n, m_d);
		let mask_transparent =
			embed_odd::<_, P, _>(alloc, &libra_eval_tensor, 0, |_| Ghash128b::ZERO);

		state.borrow_mut().outer = Some(OuterProverInstance {
			r_x,
			o,
			k_c,
			p,
			z_dyn,
			u_dyn,
			u_pre: precommit_wiring_poly.iter_scalars().collect(),
			u_priv: private_wiring_poly.iter_scalars().collect(),
		});

		channel.prove_oracle_relation(
			precommit_oracle.clone(),
			precommit_wiring_poly.into(),
			precommit_claim,
		);
		channel.return_oracle(precommit_oracle, precommit_packed);
		channel.prove_oracle_relation(
			private_oracle.clone(),
			private_wiring_poly.into(),
			private_claim,
		);
		channel.return_oracle(private_oracle, private_packed);
		channel.prove_oracle_relation(mask_oracle, mask_transparent.into(), mask_eval);
		Ok(())
	}
}

impl<F, P, H> Prover<P, H>
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	H: ParallelHashSuite,
	Output<H::LeafHash>: SerializeBytes,
{
	/// Constructs a prover corresponding to a constraint system verifier.
	///
	/// See [`Prover`] struct documentation for details.
	pub fn setup(verifier: &Verifier<F, H>) -> Result<Self, Error> {
		let log_num_shares = binius_utils::rayon::current_num_threads().ilog2() as usize;

		// Rebuild the verifier's evaluation domain, which its compiler fixed as the Gao-Mateer
		// basis of that dimension.
		let domain_context =
			GaoMateerPreExpanded::generate(verifier.iop_compiler().max_log_domain_size());
		let ntt = NeighborsLastMultiThread::new(domain_context, log_num_shares);

		// Create the BaseFold ZK compiler from verifier compiler (reuses oracle_specs and
		// fri_params)
		let basefold_compiler =
			BaseFoldProverCompiler::from_verifier_compiler(verifier.iop_compiler(), ntt);

		let iop_prover = IOPProver::new(verifier.constraint_system().clone());

		Ok(Prover {
			iop_prover,
			oracle_schedule: verifier.oracle_schedule().clone(),
			basefold_compiler,
			pool: BufferPool::new(),
			_hash_marker: PhantomData,
		})
	}

	/// Returns a reference to the IOP prover.
	pub const fn iop_prover(&self) -> &IOPProver<P::Scalar> {
		&self.iop_prover
	}

	/// Returns a reference to the BaseFold ZK prover compiler.
	pub const fn iop_compiler(&self) -> &BaseFoldProverCompiler<P, ProverNTT<F>> {
		&self.basefold_compiler
	}

	/// Generates a proof for a witness against the constraint system.
	///
	/// # Arguments
	///
	/// * `witness` - The witness values for the constraint system
	/// * `rand` - The proof's randomness
	/// * `transcript` - The prover transcript for Fiat-Shamir
	///
	/// # Preconditions
	///
	/// * The witness length must match the constraint system size
	pub fn prove<Challenger_: Challenger>(
		&self,
		witness: &Witness<F>,
		rand: ProverRand,
		transcript: &mut ProverTranscript<Challenger_>,
	) -> Result<(), Error>
	where
		F: From<u128>,
	{
		// Prover observes the public input (includes it in Fiat-Shamir).
		let public = witness.public();
		transcript.observe().write_slice(public);

		// Working buffers for this proof are drawn from the prover's pool, recycling blocks freed
		// by earlier proofs. The channel gets the same pool, so the Merkle trees it commits draw
		// their nodes from it too.
		let alloc = &self.pool;
		// Create ZK channel (its mask rows are derived from `rand` by position),
		// commit the precommit oracle, and delegate to the IOP prover. Each round's oracles are
		// committed as one.
		let masks = |oracle, position| rand.pcs_mask(oracle, position);
		let channel = self
			.basefold_compiler
			.create_channel_from_transcript::<H, Challenger_, _, _>(transcript, &masks, alloc);
		let mut channel = MergeProverChannel::new(channel, &self.oracle_schedule, alloc);
		let precommit_oracle =
			self.iop_prover
				.commit_precommit::<P, _, _>(witness, &rand, &mut channel, &alloc);
		// The IOP prover only queues the oracle relations; `finish` runs the single combined
		// opening.
		self.iop_prover
			.prove::<P, _, _>(witness, precommit_oracle, &rand, &mut channel, &alloc)?;
		channel.into_inner().finish();
		// No later step reads `rand`: zeroize the seed.
		drop(rand);
		Ok(())
	}
}

fn prove_mulcheck<F, P, Channel, A>(
	mul_constraints: &[MulConstraint<WitnessIndex>],
	public: &[F],
	precommit_packed: FieldSlice<'_, P>,
	private_packed: FieldSlice<'_, P>,
	mask: zk_mlecheck::Mask<P, impl Deref<Target = [P]>>,
	channel: &mut Channel,
	alloc: &A,
) -> ([F; 3], F, Vec<F>)
where
	F: BinaryField,
	P: PackedField<Scalar = F>,
	Channel: IPProverChannel<F>,
	A: Allocator,
{
	let mulcheck_witness = wiring::build_mulcheck_witness(
		alloc,
		mul_constraints,
		public,
		precommit_packed,
		private_packed,
	);

	// Sample random evaluation point for mulcheck
	let r_mulcheck = channel.sample_many(mask.n_vars());

	// Prove the mul-gate zerocheck a * b - c = 0 over the shared store.
	let mlecheck_prover = quadratic_mlecheck_prover(
		alloc,
		[mulcheck_witness.a, mulcheck_witness.b, mulcheck_witness.c],
		|[a, b, c]| a * b - c, // composition
		|[a, b, _c]| a * b,    // infinity_composition (quadratic term only)
		r_mulcheck,
		F::ZERO, // eval_claim: zerocheck
	);

	// Run the ZK MLE-check protocol
	let mlecheck_output = zk_mlecheck::prove(mlecheck_prover, mask, channel);

	// Extract the reduced evaluation point and multilinear evaluations
	let mut r_x = mlecheck_output.challenges;
	r_x.reverse(); // Match verifier's order

	let [a_eval, b_eval, c_eval]: [F; 3] = mlecheck_output
		.multilinear_evals
		.try_into()
		.expect("mlecheck returns 3 evaluations");

	// Write the multilinear evaluations to channel
	channel.send_many(&[a_eval, b_eval, c_eval]);

	let mulcheck_evals = [a_eval, b_eval, c_eval];
	let mask_eval = mlecheck_output.mask_eval;

	(mulcheck_evals, mask_eval, r_x)
}

/// A committed segment of the outer witness, which picks its randomness labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Segment {
	Precommit,
	Private,
}

/// Packs a committed segment, laid out by `layout`, and writes its blinding: the fill at the fill
/// positions and the inputs of the dummy constraints.
///
/// `values` holds the segment's wires at their physical positions (its length is at most the
/// segment's); the fill and dummy positions in it are overwritten.
fn pack_and_blind_witness<A: Allocator, F: Field + From<u128>, P: PackedField<Scalar = F>>(
	alloc: &A,
	layout: &SegmentLayout,
	blinding_info: &BlindingInfo,
	values: &[F],
	segment: Segment,
	rand: &ProverRand,
) -> FieldVec<P, A> {
	let log_len = layout.log_len();
	// Growing a pooled buffer past the block it was handed would reallocate and free that block at
	// the element's alignment rather than the pool's, so the fill below must fit exactly.
	let packed_len = 1 << log_len.saturating_sub(P::LOG_WIDTH);
	let mut packed = alloc.alloc::<P>(packed_len);
	if log_len < P::LOG_WIDTH {
		// The whole segment lives in one packed element's low lanes.
		debug_assert_eq!(packed_len, 1);
		let elems_iter = values.iter().copied();
		let zeros_iter = repeat_n(F::ZERO, (1 << log_len) - values.len());

		packed.push(P::from_scalars(chain!(elems_iter, zeros_iter)));
	} else {
		// Zero the block once, then overwrite the prefix holding real scalars. The zip stops at the
		// last real chunk, so the zero tail is the padding the buffer wants anyway. Collecting into
		// a `Vec` first and copying that in would cost a second allocation and a full memcpy — the
		// very thing pooling is here to remove.
		debug_assert!(values.len() <= 1 << log_len);
		packed.resize(packed_len, P::zero());
		values
			.par_chunks(P::WIDTH)
			.zip(packed.par_iter_mut())
			.for_each(|(chunk, out)| *out = P::from_scalars(chunk.iter().copied()));
	}

	let mut buffer = FieldBuffer::new(log_len, packed);

	let (fill_label, segment_index) = match segment {
		Segment::Precommit => (label::PRE_FILL, 0),
		Segment::Private => (label::WIT_FILL, 1),
	};
	for (j, &position) in layout.fill_positions().iter().enumerate() {
		buffer.set(position, rand.element(fill_label, j as u64));
	}
	for k in 0..blinding_info.n_dummy_constraints {
		let index = 4 * segment_index + 2 * k as u64;
		let a: F = rand.element(label::DUMMY_INPUT, index);
		let b: F = rand.element(label::DUMMY_INPUT, index + 1);
		for (wire, value) in [a, b, a * b].into_iter().enumerate() {
			buffer.set(layout.dummy_position(k, wire) as usize, value);
		}
	}

	buffer
}

/// g' of a Libra buffer: `buffer[i]` at position `2i + 1`, fill element
/// `j` at `rev(j)` (always even, as `n_fill <= 2^buffer.log_len()`), zero at every other even
/// position.
fn embed_odd<A: Allocator, P: PackedField, Data: Deref<Target = [P]>>(
	alloc: &A,
	buffer: &FieldBuffer<P, Data>,
	n_fill: usize,
	fill: impl Fn(u64) -> P::Scalar,
) -> FieldVec<P, A> {
	let log_len = buffer.log_len() + 1;
	assert!(n_fill <= 1 << buffer.log_len(), "the fill must sit at even positions");
	let mut out = FieldBuffer::zeros_in(alloc, log_len);
	for (i, value) in buffer.iter_scalars().enumerate() {
		out.set(2 * i + 1, value);
	}
	for (j, position) in fill_positions(log_len, n_fill).into_iter().enumerate() {
		debug_assert_eq!(position % 2, 0);
		out.set(position, fill(j as u64));
	}
	out
}
