// Copyright 2026 The Binius Developers

//! Zero-knowledge verification configuration for Binius64 constraint systems.
//!
//! This module provides [`ZKVerifier`], which wraps the Binius64 IOP verifier with a
//! Spartan-based zero-knowledge wrapper. The wrapper transforms the non-ZK Binius64
//! verification into a ZK proof by:
//!
//! 1. Symbolically executing the inner verifier to build an outer Spartan constraint system
//! 2. Combining inner and outer oracles into the two committed rounds T0 and T1 of the PCS
//!    (`binius_iop::pcs`), each round's oracles merged into one
//! 3. At verification time, running the inner verifier through a [`ZKWrappedVerifierChannel`] that
//!    records all values as outer public inputs, then finishing with outer Spartan verification
//!
//! [`ZKWrappedVerifierChannel`]: binius_spartan_verifier::wrapper::ZKWrappedVerifierChannel

use std::{cell::RefCell, marker::PhantomData, rc::Rc, sync::Arc};

use binius_core::{
	constraint_system::{
		ConstraintSystem, InoutSegment,
		zk_pi::{self, PiFill, PiLayout, ZkTrace},
	},
	word::Word,
};
use binius_field::Ghash128b as B128;
use binius_hash::HashSuite;
use binius_iop::{
	channel::{
		IOPVerifierChannel, OracleSchedule,
		merge::MergeVerifierChannel,
		oracle_setup::{DummyElem, OracleSetupChannel},
	},
	pcs::{
		PcsVerifierChannel,
		holo::{HoloState, OuterParams, SetupVk},
		merkle::DigestSize,
		params::{MAX_LOG_DIM, PcsParams, Profile, log_dim_rule},
	},
};
use binius_ip::channel::WordIPVerifierChannel;
use binius_spartan_frontend::{
	compiler::compile,
	constraint_system::{BlindingInfo, WitnessLayout, WitnessSegment},
};
use binius_spartan_verifier::{
	IOPVerifier as IronSpartanIOPVerifier,
	constraint_system::ConstraintSystemPadded,
	wrapper::{InoutKind, IronSpartanBuilderChannel, ZKWrappedVerifierChannel},
};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::{
	DeserializeBytes, SerializeBytes,
	checked_arithmetics::{checked_log_2, log2_ceil_usize},
	serialization::SerializationError,
};
use bytes::{Buf, BufMut};
use digest::{Output, OutputSizeUser};

use crate::{
	holography::{self, InnerParams, LOG_PACKING, LOG_SLOTS, verify_inner},
	verify::IOPVerifier,
};

/// The setup a verifier opens against: its VK constants with the cap, and the VK digest.
pub type AttachedSetup<D> = (SetupVk<D>, [u8; 32]);

/// The VK cap on π: `ℓπ ≤ 21`.
pub const MAX_LOG_PI: usize = 21;

/// The VK cap on the inner wiring: `T ≤ 2^26` terms.
pub const MAX_LOG_TERMS: usize = 26;

/// A VK pads its wiring terms to at least `2^7`.
pub const MIN_LOG_TERMS: usize = 7;

/// Zero-knowledge verifier for Binius64 constraint systems.
///
/// Wraps the Binius64 IOP verifier with a Spartan-based ZK wrapper. Call [`Self::setup`] with
/// a constraint system, then [`Self::verify`] with public inputs and a proof transcript.
///
/// The committed rounds open through the PCS of `binius_iop::pcs`: `HZ` hashes
/// the salted T0 and T1 leaves, `HF` the F-tree leaves, and the two share one node compression.
#[derive(Clone)]
pub struct ZKVerifier<HZ: HashSuite, HF: HashSuite> {
	inner_iop_verifier: IOPVerifier,
	/// How the input constraint system was padded and relabelled for the hiding trace.
	zk_trace: ZkTrace,
	outer_iop_verifier: IronSpartanIOPVerifier<B128>,
	outer_layout: Arc<WitnessLayout<B128>>,
	/// Every oracle of the inner and outer proofs, grouped into the rounds each committed as one.
	oracle_schedule: OracleSchedule,
	/// What each inout wire of the wrapper circuit carries, in allocation order (`z_dyn`).
	inout_kinds: Vec<InoutKind>,
	/// The inner holography's VK constants: `τ`, `par`, `n_I`.
	inner_params: InnerParams,
	/// The outer term table's VK constants.
	outer_params: OuterParams,
	/// The opening's VK constants: `D0` by its sizing rule, `D1`, the fold schedule and grinds.
	pcs_params: PcsParams,
	/// The setup's cap and the VK digest the transcript starts with,
	/// attached by [`Self::with_setup`].
	setup: Option<AttachedSetup<Output<HZ::LeafHash>>>,
	/// The verifier hashes the opened leaves with `HZ` and `HF`.
	_hash_marker: PhantomData<(HZ, HF)>,
}

impl<HZ, HF> ZKVerifier<HZ, HF>
where
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	/// Constructs a ZK verifier for a constraint system under `profile`.
	///
	/// The system is first prepared for the hiding trace π (`zk_pi::prepare` at the profile's
	/// `q`): padded, and relabelled when Layout-H fits.
	/// [`Self::constraint_system`] is the prepared system, and a witness of the input system maps
	/// onto it with [`Self::zk_trace`].
	pub fn setup(constraint_system: ConstraintSystem, profile: Profile) -> Result<Self, Error> {
		constraint_system.validate()?;
		let (constraint_system, zk_trace) = zk_pi::prepare(constraint_system, profile.n_queries());
		Self::from_prepared(constraint_system, zk_trace, profile)
	}

	/// Constructs a ZK verifier under `profile` for a system that `zk_pi::prepare` returned with
	/// `zk_trace` at the profile's `q`.
	///
	/// The opening, the π fill and the outer fills all read the profile's query count `q`
	/// at its rate `2^-R`.
	///
	/// # Errors
	///
	/// Returns an error when the system is invalid, not laid out for the hiding trace at `q`, or
	/// outside the VK caps `ℓπ ≤ 21`, `T ≤ 2^26` and `D0 ≤ 22`.
	/// See [`check_vk_caps`].
	pub fn from_prepared(
		constraint_system: ConstraintSystem,
		zk_trace: ZkTrace,
		profile: Profile,
	) -> Result<Self, Error> {
		let _setup_guard = tracing::debug_span!("Setup ZK verifier").entered();

		constraint_system.validate()?;
		let n_test_queries = profile.n_queries();
		zk_pi::check(&constraint_system, zk_trace.layout(), n_test_queries)?;
		if *zk_trace.fill() != PiFill::new(&constraint_system, zk_trace.layout(), n_test_queries) {
			return Err(binius_core::ConstraintSystemError::ZkLayout(
				"the trace's fill is not the profile's q + 1 elements",
			)
			.into());
		}

		let log_public_words = constraint_system.log_public_words(InoutSegment::Public);

		let inner_iop_verifier =
			IOPVerifier::new(constraint_system, log_public_words, Some(zk_trace.layout()));
		let log_pi = inner_iop_verifier.log_witness_elems();
		let n_terms = {
			let wiring = inner_iop_verifier.wiring();
			wiring.public_segment().indices().len() + wiring.hidden_segment().indices().len()
		};
		let log_terms = log2_ceil_usize(n_terms).max(MIN_LOG_TERMS);
		let inner_params = InnerParams {
			log_terms,
			parity: ((1usize << log_terms) - n_terms.min(1 << log_terms)) & 1 == 1,
			n_vars: 1 + inner_iop_verifier.wiring().hidden_segment().log_len(),
		};

		// Symbolically execute the inner verifier to build the outer constraint system.
		let dummy_inout_words =
			vec![Word::from_u64(0); inner_iop_verifier.constraint_system().n_inout];

		let (outer_builder, inout_kinds) = {
			let _guard = tracing::debug_span!("Build ZK wrapper circuit").entered();
			let mut builder_channel = IronSpartanBuilderChannel::new();
			// The wiring claim is discharged in the circuit by the inner holography; its
			// setup claim leaves the circuit for the opening.
			let claim = inner_iop_verifier
				.verify(&dummy_inout_words, &mut builder_channel)
				.expect("symbolic verify should not fail");
			let _ = verify_inner(&inner_params, &claim.inputs, claim.claimed, &mut builder_channel)
				.expect("symbolic holography should not fail");
			let inout_kinds = builder_channel.inout_kinds().to_vec();
			(builder_channel.finish(), inout_kinds)
		};
		let (outer_cs, outer_layout) = {
			let _guard = tracing::debug_span!("Compile ZK wrapper circuit").entered();
			compile(outer_builder)
		};

		tracing::debug!(
			n_public = outer_cs.n_public(),
			n_precommit = outer_cs.n_precommit(),
			n_private = outer_cs.n_private(),
			n_mul_constraints = outer_cs.mul_constraints().len(),
			"ZK wrapper circuit stats"
		);

		// Pad the outer constraint system for zero-knowledge.
		let blinding_info = BlindingInfo::for_fri_queries(n_test_queries);
		let outer_cs = ConstraintSystemPadded::new(outer_cs, blinding_info);
		let outer_layout = Arc::new(outer_layout.with_blinding(*outer_cs.blinding_info()));
		let outer_iop_verifier = IronSpartanIOPVerifier::new(outer_cs);

		// Transcript layout: outer precommit oracle first (committed at wrapper construction),
		// then all inner oracles, then the remaining outer oracles (private, mask). Replaying that
		// sequence against one setup channel also records where each round ends, which no
		// concatenation of the two proofs' own schedules can say.
		let mut oracle_schedule = {
			let mut channel = OracleSetupChannel::new(true);
			<OracleSetupChannel as IOPVerifierChannel<B128>>::recv_oracle(
				&mut channel,
				outer_iop_verifier.constraint_system().precommit_len(),
				outer_iop_verifier.constraint_system().log_precommit() as usize,
				true,
			)
			.expect("OracleSetupChannel::recv_oracle is infallible");
			// Discarded: the setup channel performs no real verification.
			let _ = inner_iop_verifier.verify(&dummy_inout_words, &mut channel);
			let public = vec![
				DummyElem::<B128>::default();
				1 << outer_iop_verifier.constraint_system().log_public()
			];
			let _ = outer_iop_verifier.verify((), &public, &mut channel);
			channel.into_oracle_schedule()
		};

		// The opening sizing rule over T0 = [π ‖ z_pre] and T1 = [z_wit ‖ g′].
		let merged_specs = oracle_schedule.merged_specs();
		assert_eq!(merged_specs.len(), 2, "the wrapper commits two rounds, T0 and T1");
		let t1_log_dim = merged_specs[1].log_msg_len;
		let log_mul_constraints = checked_log_2(
			outer_iop_verifier
				.constraint_system()
				.mul_constraints()
				.len(),
		);
		let log_dim = log_dim_rule(
			log_pi,
			outer_iop_verifier.constraint_system().log_precommit() as usize,
			log_terms,
			t1_log_dim,
			log_mul_constraints,
		);
		check_vk_caps(log_pi, n_terms, log_dim)?;
		let outer_params = outer_params(outer_iop_verifier.constraint_system())?;
		// The public summand reads z̃_dyn at a[..ℓdyn] of the D0-variable Phase A point.
		if outer_params.log_dyn > log_dim {
			return Err(Error::VkCap {
				name: "log_dyn",
				value: outer_params.log_dyn,
				cap: log_dim,
			});
		}
		let pcs_params = PcsParams::new(profile, log_dim, t1_log_dim)
			.expect("10 <= D0 <= 22 and 1 <= D1 <= D0 - 1");
		// T0 is zero-padded to 2^D0 (the sizing rule).
		oracle_schedule.pad_round(0, log_dim);

		Ok(Self {
			inner_iop_verifier,
			zk_trace,
			outer_iop_verifier,
			outer_layout,
			oracle_schedule,
			inout_kinds,
			inner_params,
			outer_params,
			pcs_params,
			setup: None,
			_hash_marker: PhantomData,
		})
	}

	/// Attaches the setup: its `2^(R−1)` cap and the VK digest the transcript starts with. Both
	/// come from the VK generator, which computes them from this verifier's system.
	///
	/// # Errors
	///
	/// A cap without `2^(R−1)` nodes is not a cap of this VK.
	pub fn with_setup(
		mut self,
		cap: Vec<Output<HZ::LeafHash>>,
		vk_digest: [u8; 32],
	) -> Result<Self, Error> {
		if cap.len() != 1 << self.pcs_params.profile().log_setup_cap() {
			return Err(Error::SetupCap(cap.len()));
		}
		let setup = SetupVk {
			cap,
			m_in: self.m_in(),
			m_out: self.m_out(),
			outer: self.outer_params,
		};
		self.setup = Some((setup, vk_digest));
		Ok(self)
	}

	/// The attached setup and VK digest.
	pub const fn attached_setup(&self) -> Option<&AttachedSetup<Output<HZ::LeafHash>>> {
		self.setup.as_ref()
	}

	/// The inner holography's VK constants: `τ`, `par`, `n_I`.
	pub const fn inner_params(&self) -> &InnerParams {
		&self.inner_params
	}

	/// The outer term table's VK constants.
	pub const fn outer_params(&self) -> &OuterParams {
		&self.outer_params
	}

	/// `m_in = max(1, ⌈n_I·2^(τ−7−D0)⌉)`: the inner setup rows.
	pub fn m_in(&self) -> usize {
		(self.inner_params.n_vars << (self.inner_params.log_terms - LOG_PACKING))
			.div_ceil(1 << self.pcs_params.log_dim())
			.max(1)
	}

	/// `m_out = ⌈n_out·2^(τ_out − D0)⌉`: the outer setup rows.
	pub const fn m_out(&self) -> usize {
		(self.outer_params.n_vars << self.outer_params.log_terms)
			.div_ceil(1 << self.pcs_params.log_dim())
	}

	/// What each inout wire of the wrapper circuit carries, in allocation order: the order of
	/// `z_dyn`.
	pub fn inout_kinds(&self) -> &[InoutKind] {
		&self.inout_kinds
	}

	/// `τ = max(7, ⌈log2 T⌉)` of the inner wiring's `T` terms.
	pub const fn log_terms(&self) -> usize {
		self.inner_params.log_terms
	}

	/// The opening's VK constants: `D0`, `D1`, the fold schedule and the grind vector.
	pub const fn pcs_params(&self) -> &PcsParams {
		&self.pcs_params
	}

	/// This verifier with the grind vector replaced: `g_γ = g_r′ = batch`, `g_j = folds[j − 1]`,
	/// `g_q = query` (`PcsParams::with_test_grinds`). Only for KATs, which must not pay the
	/// production grinds at test time; a verifier built from a VK keeps the VK's vector.
	#[cfg(feature = "test-grinds")]
	pub fn with_test_grinds(
		mut self,
		batch: usize,
		folds: Vec<usize>,
		query: usize,
	) -> Result<Self, binius_iop::pcs::params::ParamsError> {
		self.pcs_params = PcsParams::with_test_grinds(
			self.pcs_params.profile(),
			self.pcs_params.log_dim(),
			self.pcs_params.t1_log_dim(),
			batch,
			folds,
			query,
		)?;
		Ok(self)
	}

	/// Returns a reference to the inner IOP verifier.
	pub const fn inner_iop_verifier(&self) -> &IOPVerifier {
		&self.inner_iop_verifier
	}

	/// How the input constraint system was prepared for the hiding trace π.
	pub const fn zk_trace(&self) -> &ZkTrace {
		&self.zk_trace
	}

	/// Returns a reference to the outer spartan IOP verifier.
	pub const fn outer_iop_verifier(&self) -> &IronSpartanIOPVerifier<B128> {
		&self.outer_iop_verifier
	}

	/// Returns the witness layout of the outer Spartan constraint system.
	///
	/// The layout maps each logical wire to its position in the witness vector.
	pub fn outer_layout(&self) -> &WitnessLayout<B128> {
		&self.outer_layout
	}

	/// Returns the shared handle to the outer witness layout.
	///
	/// The prover clones this `Arc` to share the layout instead of deep-cloning it.
	pub fn outer_layout_arc(&self) -> Arc<WitnessLayout<B128>> {
		Arc::clone(&self.outer_layout)
	}

	/// Returns the oracle schedule: the two committed rounds, T0 padded to `2^D0`.
	pub const fn oracle_schedule(&self) -> &OracleSchedule {
		&self.oracle_schedule
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		self.inner_iop_verifier.constraint_system()
	}

	/// Returns log2 of the number of public words.
	pub const fn log_public_words(&self) -> usize {
		self.inner_iop_verifier.log_public_words()
	}

	/// Verifies a ZK proof against the constraint system.
	///
	/// The caller finalizes the transcript afterwards, which rejects trailing bytes.
	/// That check is the caller's, not this method's.
	pub fn verify<Challenger_: Challenger>(
		&self,
		inout: &[Word],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error> {
		let (setup_vk, vk_digest) = self.setup.as_ref().ok_or(Error::NoSetup)?;
		// The VK digest, from the VK, not from the proof.
		transcript.observe().write_bytes(vk_digest);

		// Open through the PCS with the setup oracles, merge each round's oracles, and wrap
		// with the outer verifier. The wrapper and the opening share the holography state.
		let state = Rc::new(RefCell::new(HoloState::default()));
		let channel =
			PcsVerifierChannel::<_, Challenger_, HZ, HF>::new(&mut *transcript, &self.pcs_params)
				.with_holography(setup_vk, Rc::clone(&state));
		let mut wrapped_channel = ZKWrappedVerifierChannel::new(
			MergeVerifierChannel::new(channel, &self.oracle_schedule),
			&self.outer_iop_verifier,
			Arc::clone(&self.outer_layout),
		)?;

		// Run the inner IOP verification through the wrapped channel.
		{
			let inner_cs = self.inner_iop_verifier.constraint_system();
			let _scope = tracing::debug_span!(
				"Binius64",
				n_hidden_words = inner_cs.n_hidden_words(InoutSegment::Public),
				n_bitand = inner_cs.and_constraints.len(),
				n_intmul = inner_cs.imul_constraints.len(),
			)
			.entered();

			// The statement is observed here, and what comes back is what the IOP verifies
			// against — the same split the transparent verifier makes.
			let inout = wrapped_channel.observe_words(inout);
			let claim = self
				.inner_iop_verifier
				.verify(&inout, &mut wrapped_channel)?;

			// The inner holography discharges the wiring claim in the wrapper circuit and
			// leaves a claim on the setup row S_in, whose values are public wires.
			let setup_claim = verify_inner(
				&self.inner_params,
				&claim.inputs,
				claim.claimed,
				&mut wrapped_channel,
			)?;
			let public_value = |elem| {
				wrapped_channel
					.public_value(elem)
					.expect("the holography's values are public wires")
			};
			let point = setup_claim.point.iter().map(public_value).collect();
			let eval = public_value(&setup_claim.eval);
			state.borrow_mut().inner = Some((point, eval));
		};

		// Finish runs the outer spartan verification.
		{
			let outer_cs = self.outer_iop_verifier.constraint_system();
			let _scope = tracing::debug_span!(
				"ZK Wrapper",
				n_witness = outer_cs.n_private(),
				n_constraints = outer_cs.mul_constraints().len(),
			)
			.entered();

			wrapped_channel
				.finish_holographic(&state, |channel| channel.finish().map(|_| ()))??;
		}

		Ok(())
	}
}

/// The outer term table's constants: `ℓM`, the segments' column variables,
/// `n_out = ℓM + ℓcol + 5` (at most 64 address slots) and `τ_out = ⌈log2(T_out + 1)⌉` over the
/// terms outside the constants.
pub fn outer_params(cs: &ConstraintSystemPadded<B128>) -> Result<OuterParams, Error> {
	let log_rows = checked_log_2(cs.mul_constraints().len());
	let n_const = cs.constants().len() as u32;
	let n_terms = cs
		.mul_constraints()
		.iter()
		.flat_map(|constraint| [&constraint.a, &constraint.b, &constraint.c])
		.flat_map(|operand| operand.wires())
		.filter(|wire| !(wire.segment == WitnessSegment::Public && wire.index < n_const))
		.count();
	let log_pre = cs.log_precommit() as usize;
	let log_priv = cs.log_private() as usize;
	let log_dyn = log2_ceil_usize(cs.n_inout() as usize);
	let log_col = log_pre.max(log_priv).max(log_dyn);
	let n_vars = log_rows + log_col + 5;
	if n_vars > 1 << LOG_SLOTS {
		return Err(Error::VkCap {
			name: "n_out",
			value: n_vars,
			cap: 1 << LOG_SLOTS,
		});
	}
	Ok(OuterParams {
		log_rows,
		log_pre,
		log_priv,
		log_dyn,
		log_col,
		n_vars,
		log_terms: log2_ceil_usize(n_terms + 1),
	})
}

/// The VK caps: `ℓπ ≤ 21`, `T ≤ 2^26` inner wiring terms and
/// `D0 ≤ 22`.
pub fn check_vk_caps(log_pi: usize, n_terms: usize, log_dim: usize) -> Result<(), Error> {
	for (name, value, cap) in [
		("log_pi", log_pi, MAX_LOG_PI),
		("n_terms", n_terms, 1 << MAX_LOG_TERMS),
		("log_dim", log_dim, MAX_LOG_DIM),
	] {
		if value > cap {
			return Err(Error::VkCap { name, value, cap });
		}
	}
	Ok(())
}

/// Serializes the seed a [`ZKVerifier`] is built from — its prepared constraint system, the π
/// layout, the input system's private count and `log_inv_rate`. The derived state (outer
/// constraint system, oracle specs, BaseFold compiler) is recomputed on
/// [`DeserializeBytes::deserialize`], which is cheap relative to proving.
impl<HZ, HF> SerializeBytes for ZKVerifier<HZ, HF>
where
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		const VERSION: u32 = 2;
		VERSION.serialize(&mut write_buf)?;
		self.constraint_system().serialize(&mut write_buf)?;
		(self.zk_trace.layout() == PiLayout::I).serialize(&mut write_buf)?;
		self.zk_trace.n_private_in().serialize(&mut write_buf)?;
		self.pcs_params
			.profile()
			.log_inv_rate()
			.serialize(write_buf)
	}
}

impl<HZ, HF> DeserializeBytes for ZKVerifier<HZ, HF>
where
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError> {
		const VERSION: u32 = 2;
		let version = u32::deserialize(&mut read_buf)?;
		if version != VERSION {
			return Err(SerializationError::InvalidConstruction {
				name: "ZKVerifier::version",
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
		// verifier.
		let profile = Profile::from_log_inv_rate(usize::deserialize(&mut read_buf)?).ok_or(
			SerializationError::InvalidConstruction {
				name: "ZKVerifier::log_inv_rate",
			},
		)?;
		let zk_trace =
			ZkTrace::from_prepared(&constraint_system, layout, profile.n_queries(), n_private_in)
				.map_err(|_| SerializationError::InvalidConstruction {
				name: "ZKVerifier::zk_trace",
			})?;
		Self::from_prepared(constraint_system, zk_trace, profile)
			.map_err(|_| SerializationError::InvalidConstruction { name: "ZKVerifier" })
	}
}

/// Error type for ZK verification.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("inner verification error: {0}")]
	InnerVerification(#[from] crate::error::Error),
	#[error("outer verification error: {0}")]
	OuterVerification(#[from] binius_spartan_verifier::Error),
	#[error("opening: {0}")]
	Opening(#[from] binius_iop::pcs::Error),
	#[error("holography: {0}")]
	Holography(#[from] holography::Error),
	#[error("the verifier has no setup attached")]
	NoSetup,
	#[error("a setup cap has 2^(R − 1) nodes, not {0}")]
	SetupCap(usize),
	#[error("constraint system error: {0}")]
	ConstraintSystem(#[from] binius_core::ConstraintSystemError),
	#[error("the VK is outside its caps: {name} = {value} exceeds {cap}")]
	VkCap {
		name: &'static str,
		value: usize,
		cap: usize,
	},
}
