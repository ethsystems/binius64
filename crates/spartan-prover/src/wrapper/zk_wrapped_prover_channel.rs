// Copyright 2026 The Binius Developers

//! ZK-wrapped prover channel that runs an inner proof and then proves the outer
//! wrapper constraint system.
//!
//! [`ZKWrappedProverChannel`] wraps an opening channel (the PCS,
//! `binius_iop_prover::pcs::PcsProverChannel`), behind a [`MergeProverChannel`] that commits each
//! round's oracles as one, and records all channel values.
//! On `send_*`/`sample`/`observe_*`, it delegates to the inner channel and records
//! each value. After the inner proof is run, [`finish`] replays the recorded interaction through
//! a caller-provided closure to fill the outer witness, then runs the outer IOP prover.
//!
//! [`finish`]: ZKWrappedProverChannel::finish

use std::sync::Arc;

use binius_compute::Allocator;
use binius_field::{BinaryField, Ghash128b, PackedField};
use binius_iop::channel::OracleSpec;
use binius_iop_prover::{
	channel::{
		IOPProverChannel,
		merge::{MergeOracle, MergeProverChannel},
	},
	pcs::holo::SharedHoloProverState,
	prover_rand::{ProverRand, label},
};
use binius_ip_prover::channel::{IPProverChannel, WordIPProverChannel};
use binius_math::{FieldVec, StructuredBuffer};
use binius_spartan_frontend::constraint_system::WitnessLayout;
use binius_spartan_verifier::IOPVerifier;

use crate::{Error, IOPProver, Segment, pack_and_blind_witness, wrapper::ReplayChannel};

/// A prover channel that wraps a merged opening channel `C` and an outer Spartan IOP prover.
///
/// This channel records all channel values. On
/// `send_*`/`sample`/`observe_*`, it delegates to the inner channel and records each
/// value. After the inner proof is run through this channel, call
/// [`finish`](Self::finish) to replay the interaction, fill the outer witness, and generate the
/// outer proof.
///
/// The `ReplayFn` closure is called during [`finish`](Self::finish) with a [`ReplayChannel`] to
/// replay the inner verification and fill the outer witness. This allows the channel to be generic
/// over different inner verification protocols.
pub struct ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	P: PackedField<Scalar: BinaryField>,
	C: IOPProverChannel<P, A>,
	A: Allocator,
{
	inner_channel: MergeProverChannel<'a, P, A, C>,
	outer_prover: &'a IOPProver<P::Scalar>,
	/// Allocator for the outer proof's working buffers, borrowed from the owning prover so it
	/// outlives this per-proof channel. Used in [`Self::finish`].
	alloc: &'a A,
	outer_layout: Arc<WitnessLayout<P::Scalar>>,
	/// The proof's randomness: OTP keys, the outer blinding and the Libra mask.
	rand: &'a ProverRand,
	replay_fn: ReplayFn,
	keys: Vec<P::Scalar>,
	next_key_idx: usize,
	interaction: Vec<P::Scalar>,
	/// Handle to the outer precommit oracle committed at construction time. Its buffer is purely
	/// random — it is the one-time-pad encryption key for the outer encrypted transcript (to be
	/// wired up in a follow-up; for now the outer circuit has no precommit wires that reference
	/// it).
	precommit_oracle: MergeOracle,
	/// Number of outer oracles still to be committed on `inner_channel` during `finish` (the
	/// outer prover's non-precommit oracles — private and mask).
	n_outer_suffix_oracles: usize,
}

impl<'a, F, P, C, ReplayFn, A> ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	F: BinaryField + From<u128>,
	P: PackedField<Scalar = F>,
	C: IOPProverChannel<P, A>,
	A: Allocator,
{
	/// Creates a new ZK-wrapped prover channel.
	///
	/// Commits the outer prover's precommit oracle on the inner channel as part of construction:
	/// a random [`FieldBuffer<P>`](binius_math::FieldBuffer) the size of the outer precommit oracle
	/// segment is sent to the channel, which the outer proof takes it back from in
	/// [`Self::finish`]. This random buffer is
	/// the one-time-pad encryption key for the (future) outer encrypted transcript.
	///
	/// The inner channel's oracle specs are expected to be laid out as
	/// `[outer_precommit, inner..., outer_private, outer_mask]`.
	///
	/// # Arguments
	///
	/// * `inner_channel` - The merged ZK opening channel with oracle specs for both inner and outer
	///   proofs
	/// * `outer_prover` - The IOP prover for the outer (wrapper) constraint system
	/// * `outer_layout` - The witness layout for the outer constraint system
	/// * `alloc` - Allocator for the outer proof's working buffers, borrowed from the owning prover
	/// * `rand` - The proof's randomness: OTP keys, the outer blinding and the Libra mask
	/// * `replay_fn` - Closure called during [`finish`](Self::finish) with a [`ReplayChannel`] to
	///   replay the inner verification and fill the outer witness
	pub fn new(
		mut inner_channel: MergeProverChannel<'a, P, A, C>,
		outer_prover: &'a IOPProver<F>,
		outer_layout: Arc<WitnessLayout<F>>,
		alloc: &'a A,
		rand: &'a ProverRand,
		replay_fn: ReplayFn,
	) -> Self {
		let outer_schedule =
			IOPVerifier::new(outer_prover.constraint_system().clone()).oracle_schedule();
		let outer_oracle_specs = outer_schedule.specs();
		let all_specs = inner_channel.remaining_oracle_specs();
		let n_outer = outer_oracle_specs.len();
		assert!(
			n_outer >= 1 && all_specs.len() >= n_outer,
			"outer oracle specs ({n_outer}) exceed channel oracle specs ({}) or are empty",
			all_specs.len(),
		);
		assert_eq!(
			all_specs[0], outer_oracle_specs[0],
			"outer precommit oracle spec must be the first spec on the channel",
		);
		let suffix_len = n_outer - 1;
		assert_eq!(
			&all_specs[all_specs.len() - suffix_len..],
			&outer_oracle_specs[1..],
			"outer private/mask oracle specs must be the final suffix of channel specs",
		);

		let (keys, precommit_oracle) = {
			let _scope = tracing::debug_span!("Commit Transcript Mask").entered();
			Self::commit_transcript_mask(&mut inner_channel, outer_prover, alloc, rand)
		};

		Self {
			inner_channel,
			outer_prover,
			alloc,
			outer_layout,
			rand,
			replay_fn,
			keys,
			next_key_idx: 0,
			interaction: Vec::new(),
			precommit_oracle,
			n_outer_suffix_oracles: suffix_len,
		}
	}

	/// Commits random OTP keys as the outer precommit oracle. Each key encrypts one element sent by
	/// the inner prover through this wrapped channel; the outer CS (built symbolically from the
	/// inner verifier) contains a matching precommit wire per key that the outer proof uses to
	/// decrypt. Key `i` is element `i` of label 0x03, at its position outside `z_pre`'s fill.
	fn commit_transcript_mask(
		inner_channel: &mut MergeProverChannel<'a, P, A, C>,
		outer_prover: &IOPProver<F>,
		alloc: &A,
		rand: &ProverRand,
	) -> (Vec<F>, MergeOracle) {
		let cs = outer_prover.constraint_system();
		let layout = cs.precommit_layout();
		let keys = (0..cs.n_precommit() as u64)
			.map(|i| rand.element::<F>(label::OTP_KEY, i))
			.collect::<Vec<F>>();
		let mut placed = vec![F::ZERO; 1 << layout.log_len()];
		for (i, &key) in keys.iter().enumerate() {
			placed[layout.position(i as u32) as usize] = key;
		}
		let precommit_packed = pack_and_blind_witness::<_, _, P>(
			alloc,
			layout,
			cs.blinding_info(),
			&placed,
			Segment::Precommit,
			rand,
		);
		let precommit_oracle = inner_channel.send_oracle(precommit_packed);
		(keys, precommit_oracle)
	}

	fn next_key(&mut self) -> F {
		let key = self.keys[self.next_key_idx];
		self.next_key_idx += 1;
		key
	}

	/// Consumes the channel, runs the outer proof and returns the opening channel.
	///
	/// This should be called after the inner proof has been run through this channel.
	/// It:
	/// 1. Creates a [`ReplayChannel`] from the recorded interaction
	/// 2. Calls the `replay_fn` closure to replay the inner verification and fill the outer witness
	/// 3. Validates and generates the outer IOP proof
	///
	/// The caller runs the combined opening of every committed oracle on the returned channel.
	pub fn finish(self) -> Result<C, Error>
	where
		ReplayFn: FnOnce(&mut ReplayChannel<F>),
	{
		let Self {
			mut inner_channel,
			outer_prover,
			alloc,
			outer_layout,
			rand,
			replay_fn,
			keys,
			interaction,
			precommit_oracle,
			..
		} = self;

		// Replay the inner verification through the outer witness generator.
		let witness = {
			let _scope = tracing::debug_span!("Generating ZK wrapper witness").entered();
			let mut replay_channel = ReplayChannel::new(outer_layout, keys, interaction);
			replay_fn(&mut replay_channel);
			replay_channel
				.finish()
				.expect("outer witness generation should not fail")
		};

		// Validate and generate the outer proof.
		outer_prover.prove::<P, _, _>(
			&witness,
			precommit_oracle,
			rand,
			&mut inner_channel,
			alloc,
		)?;

		// Both the inner and outer proofs queued their oracle relations onto `inner_channel`; the
		// caller runs the single combined opening over all committed oracles.
		Ok(inner_channel.into_inner())
	}

	/// Replays the interaction recorded so far through a fresh [`ReplayChannel`] and returns what
	/// `f` computes from it, leaving this channel unchanged. The prover reads values the verifier
	/// derives this way (the wiring claim's point, before the holography messages), without a
	/// second derivation of its own.
	pub fn replay_prefix<R>(&self, f: impl FnOnce(&mut ReplayChannel<F>) -> R) -> R {
		let mut replay_channel = ReplayChannel::new(
			Arc::clone(&self.outer_layout),
			self.keys.clone(),
			self.interaction.clone(),
		);
		f(&mut replay_channel)
	}
}

impl<'a, P, C, ReplayFn, A> ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	P: PackedField<Scalar = Ghash128b>,
	C: IOPProverChannel<P, A>,
	A: Allocator,
{
	/// [`Self::finish`] with the outer proof made by [`IOPProver::prove_holographic`],
	/// which hands the opening its outer instance through `state`.
	pub fn finish_holographic(self, state: &SharedHoloProverState) -> Result<C, Error>
	where
		ReplayFn: FnOnce(&mut ReplayChannel<Ghash128b>),
	{
		let Self {
			mut inner_channel,
			outer_prover,
			alloc,
			outer_layout,
			rand,
			replay_fn,
			keys,
			interaction,
			precommit_oracle,
			..
		} = self;
		let witness = {
			let _scope = tracing::debug_span!("Generating ZK wrapper witness").entered();
			let mut replay_channel = ReplayChannel::new(outer_layout, keys, interaction);
			replay_fn(&mut replay_channel);
			replay_channel
				.finish()
				.expect("outer witness generation should not fail")
		};
		outer_prover.prove_holographic::<P, _, _>(
			&witness,
			precommit_oracle,
			rand,
			&mut inner_channel,
			alloc,
			state,
		)?;
		Ok(inner_channel.into_inner())
	}
}

impl<'a, F, P, C, ReplayFn, A> IPProverChannel<F> for ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	F: BinaryField + From<u128>,
	P: PackedField<Scalar = F>,
	C: IOPProverChannel<P, A>,
	A: Allocator,
{
	fn send_one(&mut self, elem: F) {
		let key = self.next_key();
		// Encrypt the element with the OTP key before sending. Record the encrypted value in
		// `interaction` — that's what the outer witness's inout wires hold (and what the replay
		// side adds the key back to in order to recover the plaintext for the inner verifier).
		let encrypted = elem + key;
		self.inner_channel.send_one(encrypted);
		self.interaction.push(encrypted);
	}

	fn send_public_claim(&mut self, elem: F) {
		// A claim is a function of public values, so it is sent in the clear and consumes no OTP
		// key. `interaction` records the plaintext, which is what the outer witness's inout wire
		// holds and what the replay hands the inner verifier.
		self.inner_channel.send_one(elem);
		self.interaction.push(elem);
	}

	fn observe_one(&mut self, val: F) {
		self.inner_channel.observe_one(val);
		self.interaction.push(val);
	}

	fn sample(&mut self) -> F {
		let val = self.inner_channel.sample();
		self.interaction.push(val);
		val
	}
}

impl<'a, F, P, C, ReplayFn, A> WordIPProverChannel<F>
	for ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	F: BinaryField + From<u128>,
	P: PackedField<Scalar = F>,
	C: IOPProverChannel<P, A> + WordIPProverChannel<F>,
	A: Allocator,
{
	type Word = C::Word;

	fn observe_words(&mut self, words: &[Self::Word]) {
		// Only the inner Fiat-Shamir state takes the words. Nothing is recorded for replay, since
		// the replay channel observes nothing either.
		self.inner_channel.observe_words(words);
	}

	fn sample_bits(&mut self, bits: usize) -> Self::Word {
		self.inner_channel.sample_bits(bits)
	}
}

impl<'a, F, P, C, ReplayFn, A> IOPProverChannel<P, A>
	for ZKWrappedProverChannel<'a, P, C, ReplayFn, A>
where
	F: BinaryField + From<u128>,
	P: PackedField<Scalar = F>,
	C: IOPProverChannel<P, A>,
	A: Allocator,
{
	type Oracle = MergeOracle;

	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
		let remaining = self.inner_channel.remaining_oracle_specs();
		let n_inner_remaining = remaining.len() - self.n_outer_suffix_oracles;
		&remaining[..n_inner_remaining]
	}

	fn send_oracle(&mut self, buffer: FieldVec<P, A>) -> Self::Oracle {
		assert!(
			!self.remaining_oracle_specs().is_empty(),
			"send_oracle called but no inner oracle specs remaining"
		);
		self.inner_channel.send_oracle(buffer)
	}

	fn prove_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: StructuredBuffer<P, A::Vec<P>>,
		claim: P::Scalar,
	) {
		// For each oracle opening, the prover sends the decrypted evaluation. The outer verifier
		// checks in the circuit equality of this value with the expected expression over encrypted
		// values.
		self.inner_channel.send_one(claim);
		self.interaction.push(claim);

		self.inner_channel
			.prove_oracle_relation(oracle, transparent, claim);
	}

	fn prove_oracle_relation_scaled(
		&mut self,
		oracle: Self::Oracle,
		transparent: StructuredBuffer<P, A::Vec<P>>,
		target: P::Scalar,
	) {
		// `prove_oracle_relation` already sends the target in the clear and records it.
		self.prove_oracle_relation(oracle, transparent, target);
	}

	fn take_oracle(&mut self, oracle: Self::Oracle) -> FieldVec<P, A> {
		self.inner_channel.take_oracle(oracle)
	}

	fn return_oracle(&mut self, oracle: Self::Oracle, buffer: FieldVec<P, A>) {
		self.inner_channel.return_oracle(oracle, buffer);
	}
}
