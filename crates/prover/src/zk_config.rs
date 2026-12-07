// Copyright 2026 The Binius Developers

//! Zero-knowledge proving configuration for Binius64 constraint systems.
//!
//! This module provides [`ZKProver`], which wraps the Binius64 IOP prover with a
//! Spartan-based zero-knowledge wrapper. The prover counterpart to
//! [`binius_verifier::zk_config::ZKVerifier`].

use std::{cell::RefCell, marker::PhantomData, rc::Rc, sync::Arc};

use binius_compute::BufferPool;
use binius_core::constraint_system::{
	ConstraintSystem, InoutSegment, ValueVec,
	zk_pi::{PiLayout, ZkTrace},
};
use binius_field::{Ghash128b as B128, PackedField};
use binius_hash::HashSuite;
use binius_iop::{
	channel::OracleSchedule,
	pcs::{
		merkle::DigestSize,
		params::{PcsParams, Profile},
	},
};
pub use binius_iop_prover::prover_rand::ProverRand;
use binius_iop_prover::{
	channel::merge::MergeProverChannel,
	pcs::{
		PcsProverChannel,
		encode::StreamedWord,
		holo::{HoloProverState, SetupOracle},
	},
};
use binius_ip::channel::WordIPVerifierChannel;
use binius_spartan_frontend::constraint_system::WitnessLayout;
use binius_spartan_prover::wrapper::{ReplayChannel, ZKWrappedProverChannel};
use binius_spartan_verifier::wrapper::circuit_elem::CircuitElem;
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};
use binius_utils::{DeserializeBytes, SerializeBytes, serialization::SerializationError};
use binius_verifier::{
	IOPVerifier,
	holography::{InnerParams, verify_inner},
	zk_config::{AttachedSetup, ZKVerifier},
};
use bytes::{Buf, BufMut};
use digest::{Output, OutputSizeUser};

use crate::{IOPProver, holography::prove_inner, protocols::shift::KeyCollection};

/// The setup data the prover reads, computed once per VK by the VK
/// generator (outside this workspace): the inner term addresses and their packed bits `P_in` (the inner
/// holography), the setup row messages with the setup tree's coset roots (the opening), and the
/// outer term addresses (the outer GKR).
pub struct ProverSetup<'a, D> {
	pub inner_addresses: &'a [u64],
	pub p_in: &'a [B128],
	pub rows: &'a [StreamedWord],
	pub coset_roots: &'a [D],
	pub outer_addresses: &'a [u64],
}

/// Zero-knowledge prover for Binius64 constraint systems.
///
/// Wraps the Binius64 IOP prover with a Spartan-based ZK wrapper. Call [`Self::setup`] with
/// a [`ZKVerifier`], then [`Self::prove`] with witness data and a proof transcript.
///
/// The committed rounds open through the PCS with the streaming encoder:
/// `HZ` hashes the salted T0 and T1 leaves, `HF` the F-tree leaves.
pub struct ZKProver<P, HZ, HF>
where
	P: PackedField<Scalar = B128>,
	HZ: HashSuite,
	HF: HashSuite,
{
	inner_iop_prover: IOPProver,
	inner_iop_verifier: IOPVerifier,
	/// How a witness of the input constraint system maps onto the prepared one, and π's fill.
	zk_trace: ZkTrace,
	outer_iop_prover: binius_spartan_prover::IOPProver<B128>,
	/// Shared with the verifier via an `Arc`, not owned outright.
	/// Setup skips deep-cloning the layout, and each `prove` shares it with a reference-count
	/// bump.
	outer_layout: Arc<WitnessLayout<B128>>,
	/// Every oracle of the inner and outer proofs, grouped into the rounds each committed as one.
	oracle_schedule: OracleSchedule,
	/// The opening's VK constants, as the verifier holds them.
	pcs_params: PcsParams,
	/// The inner holography's constants and the setup's VK constants and digest.
	inner_params: InnerParams,
	setup_vk: Option<AttachedSetup<Output<HZ::LeafHash>>>,
	/// The KATs' mutate-and-continue site (feature `test-grinds`).
	#[cfg(feature = "test-grinds")]
	mutation: Option<binius_iop_prover::pcs::KatMutation>,
	/// The pool that recycles this prover's working buffers. It lives for the prover's lifetime,
	/// so blocks freed by one `prove` call are reused by the next. The inner IOP proof and the
	/// outer wrapper proof share it, since they run sequentially.
	pool: BufferPool,
	/// The prover hashes the committed leaves with `HZ` and `HF`.
	_hash_marker: PhantomData<(HZ, HF, P)>,
}

impl<P, HZ, HF> ZKProver<P, HZ, HF>
where
	P: PackedField<Scalar = B128>,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: SerializeBytes + DeserializeBytes,
{
	/// Constructs a ZK prover from a [`ZKVerifier`].
	pub fn setup(zk_verifier: &ZKVerifier<HZ, HF>) -> Result<Self, Error> {
		let key_collection = {
			let _guard = tracing::debug_span!("Build key collection").entered();
			KeyCollection::build(
				zk_verifier.inner_iop_verifier().constraint_system(),
				InoutSegment::Public,
			)
		};
		Self::setup_with_key_collection(zk_verifier, key_collection)
	}

	/// Constructs a ZK prover from a verifier and a prebuilt [`KeyCollection`], skipping the
	/// dominant key-collection build. Private: external callers use [`Self::setup`], or
	/// [`DeserializeBytes::deserialize`] to reuse a serialized prover.
	fn setup_with_key_collection(
		zk_verifier: &ZKVerifier<HZ, HF>,
		key_collection: KeyCollection,
	) -> Result<Self, Error> {
		// Build the inner IOPProver.
		let inner_iop_verifier = zk_verifier.inner_iop_verifier().clone();
		let inner_iop_prover = IOPProver::new(inner_iop_verifier.clone(), key_collection);

		// Reuse the padded outer constraint system and layout the verifier already built.
		//
		// Invariant: the verifier builds, pads, and lays out the wrapper circuit once.
		// - It keeps that result for its own verification.
		// - The prover's outer circuit is identical to it.
		// - Reusing the result skips a redundant rebuild.
		//
		// The layout is shared via `Arc`, so the prover and verifier hold one allocation, not two.
		let outer_cs = zk_verifier.outer_iop_verifier().constraint_system().clone();
		let outer_layout = zk_verifier.outer_layout_arc();
		let outer_iop_prover = binius_spartan_prover::IOPProver::new(outer_cs);

		Ok(Self {
			inner_iop_prover,
			inner_iop_verifier,
			zk_trace: zk_verifier.zk_trace().clone(),
			outer_iop_prover,
			outer_layout,
			oracle_schedule: zk_verifier.oracle_schedule().clone(),
			pcs_params: zk_verifier.pcs_params().clone(),
			inner_params: *zk_verifier.inner_params(),
			setup_vk: zk_verifier.attached_setup().cloned(),
			#[cfg(feature = "test-grinds")]
			mutation: None,
			pool: BufferPool::new(),
			_hash_marker: PhantomData,
		})
	}

	/// Makes [`Self::prove`] change one value of the opening and continue honestly (KATs only,
	/// feature `test-grinds`).
	#[cfg(feature = "test-grinds")]
	pub const fn with_kat_mutation(
		mut self,
		mutation: binius_iop_prover::pcs::KatMutation,
	) -> Self {
		self.mutation = Some(mutation);
		self
	}

	/// Returns a reference to the inner IOP prover.
	pub const fn inner_iop_prover(&self) -> &IOPProver {
		&self.inner_iop_prover
	}

	/// Returns a reference to the outer (IronSpartan) IOP prover.
	pub const fn outer_iop_prover(&self) -> &binius_spartan_prover::IOPProver<B128> {
		&self.outer_iop_prover
	}

	/// Returns a reference to the KeyCollection.
	pub const fn key_collection(&self) -> &crate::protocols::shift::KeyCollection {
		self.inner_iop_prover.key_collection()
	}

	/// Generates a ZK proof for a witness of the input constraint system.
	///
	/// Every random value of the proof derives from `rand`: in
	/// production [`ProverRand::from_os`] per proof attempt. Its seed is zeroized when the proof
	/// is done. A proof of work that overflows its 5-byte nonce or a degenerate fold challenge
	/// returns [`Error::Opening`]; the caller restarts with a reseeded `rand`.
	pub fn prove<Challenger_: Challenger + Clone + Send + Sync>(
		&self,
		witness: &ValueVec,
		rand: ProverRand,
		setup: &ProverSetup<'_, Output<HZ::LeafHash>>,
		transcript: &mut ProverTranscript<Challenger_>,
	) -> Result<(), Error> {
		let (setup_vk, vk_digest) = self.setup_vk.as_ref().ok_or(Error::NoSetup)?;
		// Row 1: the VK digest.
		transcript.observe().write_bytes(vk_digest);
		let witness = &self.zk_trace.map_value_vec(witness);

		// The replay closure captures the public words as a borrowed slice.
		let inout_words = witness.inout();

		// Working buffers for this proof are drawn from the prover's pool, recycling blocks freed
		// by earlier proofs. The inner IOP proof and the outer wrapper proof (run inside
		// `finish`) share it via the `A = &BufferPool` allocator.
		let alloc = &self.pool;

		// Commit through the PCS with the setup oracles and wrap with outer prover. The mask
		// rows ω_T0 and ω_T1 and the leaf salts derive from the proof's randomness by position.
		// The wrapper and the opening share the holography state.
		let state = Rc::new(RefCell::new(HoloProverState::default()));
		let setup_oracle = SetupOracle {
			rows: setup.rows,
			coset_roots: setup.coset_roots,
			m_in: setup_vk.m_in,
			m_out: setup_vk.m_out,
			outer_addresses: setup.outer_addresses,
			outer: setup_vk.outer,
		};
		let pcs_channel = PcsProverChannel::<_, Challenger_, HZ, HF, P, _>::new(
			&mut *transcript,
			&self.pcs_params,
			&rand,
			alloc,
		)
		.with_holography(&setup_oracle, Rc::clone(&state));
		#[cfg(feature = "test-grinds")]
		let pcs_channel = match self.mutation {
			Some(mutation) => pcs_channel.with_kat_mutation(mutation),
			None => pcs_channel,
		};
		let mut wrapped_channel = ZKWrappedProverChannel::new(
			MergeProverChannel::new(pcs_channel, &self.oracle_schedule, alloc),
			&self.outer_iop_prover,
			Arc::clone(&self.outer_layout),
			&alloc,
			&rand,
			{
				let inner_iop_verifier = &self.inner_iop_verifier;
				let inner_params = &self.inner_params;
				move |replay_channel: &mut ReplayChannel<B128>| {
					// A faithful replay of the verifier's call sequence, which observes the
					// statement before delegating, then runs the inner holography.
					let inout = replay_channel.observe_words(inout_words);
					let claim = inner_iop_verifier
						.verify(&inout, replay_channel)
						.expect("replay verification should not fail");
					let _ =
						verify_inner(inner_params, &claim.inputs, claim.claimed, replay_channel)
							.expect("replay holography should not fail");
				}
			},
		);

		// Run the inner IOP proof through the wrapped channel.
		{
			let inner_cs = self.inner_iop_prover.constraint_system();
			let _scope = tracing::debug_span!(
				"Binius64",
				n_hidden_words = inner_cs.n_hidden_words(InoutSegment::Public),
				n_bitand = inner_cs.and_constraints.len(),
				n_intmul = inner_cs.imul_constraints.len(),
			)
			.entered();

			self.inner_iop_prover.prove::<_, P, _>(
				witness,
				Some((self.zk_trace.fill(), &rand)),
				&mut wrapped_channel,
				&alloc,
			)?;
		}

		// The inner holography's messages, in the clear, before the private outer oracle.
		// The wiring point is the verifier's: the recorded interaction replayed through it.
		{
			let _scope = tracing::debug_span!("Inner holography").entered();
			let point = wrapped_channel.replay_prefix(|replay_channel| {
				let inout = replay_channel.observe_words(inout_words);
				let claim = self
					.inner_iop_verifier
					.verify(&inout, replay_channel)
					.expect("replay verification should not fail");
				claim.inputs.iter().map(elem_value).collect::<Vec<_>>()
			});
			let (q_prime, e) = prove_inner::<P, _, _>(
				&alloc,
				&point,
				setup.inner_addresses,
				setup.p_in,
				&mut wrapped_channel,
			);
			state.borrow_mut().inner = Some((q_prime, e));
		}

		// Finish runs the outer spartan proof.
		{
			let outer_cs = self.outer_iop_prover.constraint_system();
			let _scope = tracing::debug_span!(
				"ZK Wrapper",
				n_witness = outer_cs.n_private(),
				n_constraints = outer_cs.mul_constraints().len(),
			)
			.entered();

			wrapped_channel.finish_holographic(&state)?.finish()?;
		}

		// The proof is done: zeroize the seed.
		drop(rand);
		Ok(())
	}
}

/// The value a replayed element carries.
const fn elem_value(
	elem: &CircuitElem<B128, binius_spartan_frontend::circuit_builder::WitnessGenerator<B128>>,
) -> B128 {
	match elem {
		CircuitElem::Constant(value) => *value,
		CircuitElem::Wire { wire, .. } => wire.val(),
	}
}

/// Serializes the seed a [`ZKProver`] is built from — constraint system, `log_inv_rate`, and the
/// prebuilt [`KeyCollection`]. On [`DeserializeBytes::deserialize`] the key collection (the
/// dominant setup cost) is reused as-is while the cheaper derived state is recomputed.
impl<P, HZ, HF> SerializeBytes for ZKProver<P, HZ, HF>
where
	P: PackedField<Scalar = B128>,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: SerializeBytes + DeserializeBytes,
{
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		const VERSION: u32 = 2;
		VERSION.serialize(&mut write_buf)?;
		self.inner_iop_verifier
			.constraint_system()
			.serialize(&mut write_buf)?;
		(self.zk_trace.layout() == PiLayout::I).serialize(&mut write_buf)?;
		self.zk_trace.n_private_in().serialize(&mut write_buf)?;
		self.pcs_params
			.profile()
			.log_inv_rate()
			.serialize(&mut write_buf)?;
		self.inner_iop_prover.key_collection().serialize(write_buf)
	}
}

impl<P, HZ, HF> DeserializeBytes for ZKProver<P, HZ, HF>
where
	P: PackedField<Scalar = B128>,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: SerializeBytes + DeserializeBytes,
{
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError> {
		const VERSION: u32 = 2;
		let version = u32::deserialize(&mut read_buf)?;
		if version != VERSION {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKProver::version",
			});
		}
		let constraint_system = ConstraintSystem::deserialize(&mut read_buf)?;
		let layout = if bool::deserialize(&mut read_buf)? {
			PiLayout::I
		} else {
			PiLayout::H
		};
		let n_private_in = usize::deserialize(&mut read_buf)?;
		// The rate names the profile; any other rate is not a VK of this
		// design.
		let profile = Profile::from_log_inv_rate(usize::deserialize(&mut read_buf)?).ok_or(
			SerializationError::InvalidConstruction {
				name: "ZKProver::log_inv_rate",
			},
		)?;
		let key_collection = KeyCollection::deserialize(&mut read_buf)?;
		let zk_trace =
			ZkTrace::from_prepared(&constraint_system, layout, profile.n_queries(), n_private_in)
				.map_err(|_| SerializationError::InvalidConstruction {
				name: "ZKProver::zk_trace",
			})?;
		let zk_verifier = ZKVerifier::from_prepared(constraint_system, zk_trace, profile)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKProver" })?;
		Self::setup_with_key_collection(&zk_verifier, key_collection)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKProver" })
	}
}

/// Error type for ZK proving.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("inner proving error: {0}")]
	InnerProving(#[from] crate::error::Error),
	#[error("outer proving error: {0}")]
	OuterProving(#[from] binius_spartan_prover::Error),
	#[error("opening: {0}")]
	Opening(#[from] binius_iop_prover::pcs::ProveError),
	#[error("the prover has no setup attached")]
	NoSetup,
}
