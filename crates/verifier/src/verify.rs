// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::marker::PhantomData;

use binius_core::{
	constraint_system::{ConstraintSystem, InoutSegment, zk_pi::PiLayout},
	word::Word,
};
use binius_field::{ExtensionField, Field, FieldOps};
use binius_hash::HashSuite;
use binius_iop::{
	basefold::compiler::BaseFoldVerifierCompiler,
	channel::{IOPVerifierChannel, OracleSpec, oracle_setup::OracleSetupChannel},
};
use binius_ip::{
	channel::{IPVerifierChannel, WordIPVerifierChannel},
	mlecheck,
	sumcheck::{SumcheckOutput, verify as verify_sumcheck},
};
use binius_math::multilinear::eq::{eq_ind, eq_ind_partial_eval_scalars};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::DeserializeBytes;
use digest::Output;
use itertools::chain;

use super::error::Error;
use crate::{
	config::{B1, B128, LOG_WORDS_PER_ELEM, PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES},
	fri::{ConstantArityStrategy, FRIParams, calculate_n_test_queries},
	merkle_tree::BinaryMerkleTreeScheme,
	protocols::{
		bitand::AndCheckOutput,
		rerand::{self, OperandClaims, RerandOutput},
		shift::{self, WiringEvalClaim, WiringInfo},
	},
	reduction::{ReductionOutput, reduce_constraints},
	ring_switch,
};

pub const SECURITY_BITS: usize = 96;

/// IOP verifier for a particular constraint system.
///
/// This struct encapsulates the constraint system, providing the core verification logic
/// independent of the specific IOP compilation strategy. Most users should use [`Verifier`]
/// instead, which wraps this with a BaseFold compiler.
#[derive(Debug, Clone)]
pub struct IOPVerifier {
	constraint_system: ConstraintSystem,
	log_public_words: usize,
	/// The constraint system's wiring matrix.
	wiring: WiringInfo,
	/// How the committed trace π holds the hidden words: `None` for a transparent proof (the words
	/// packed in order, no fill), else the hiding layout.
	pi_layout: Option<PiLayout>,
}

impl IOPVerifier {
	/// Constructs an IOP verifier for a constraint system.
	///
	/// The constraint system must already be validated via [`ConstraintSystem::validate`]; with a
	/// hiding layout it must be the one `binius_core::constraint_system::zk_pi::prepare` returned.
	///
	/// # Panics
	///
	/// Panics if the wiring matrix's addresses do not fit; see [`WiringInfo::new`].
	pub fn new(
		constraint_system: ConstraintSystem,
		log_public_words: usize,
		pi_layout: Option<PiLayout>,
	) -> Self {
		let wiring = WiringInfo::new(&constraint_system, InoutSegment::Public);
		Self {
			constraint_system,
			log_public_words,
			wiring,
			pi_layout,
		}
	}

	/// The layout of the hiding trace π, `None` for a transparent proof.
	pub const fn pi_layout(&self) -> Option<PiLayout> {
		self.pi_layout
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		&self.constraint_system
	}

	/// Consumes the IOP verifier and returns the inner constraint system.
	pub fn into_constraint_system(self) -> ConstraintSystem {
		self.constraint_system
	}

	/// Returns the wiring matrix, which a wiring claim is settled against.
	pub const fn wiring(&self) -> &WiringInfo {
		&self.wiring
	}

	/// Returns log2 of the number of public constants and input/output words.
	pub const fn log_public_words(&self) -> usize {
		self.log_public_words
	}

	/// Returns log2 of the number of field elements in the packed trace π, `ℓπ`.
	///
	/// The trace oracle commits only the witness's hidden segment; the public segment is a
	/// verifier-known polynomial. The shift reduction claims that segment over the shared
	/// word-index space, which spans the wider of the two segments, so the oracle covers
	/// `log_segment_words` words, plus the parity variable of Layout-I.
	///
	/// ## Preconditions
	/// * the wider segment spans at least one field element's worth of words, which every system
	///   with more than one public or private value satisfies
	pub const fn log_witness_elems(&self) -> usize {
		let log_segment_words = self
			.constraint_system
			.log_segment_words(InoutSegment::Public);
		assert!(
			log_segment_words >= LOG_WORDS_PER_ELEM,
			"the committed trace is a whole number of field elements, so the wider value \
			 segment spans at least that many words"
		);
		let parity_vars = match self.pi_layout {
			Some(layout) => layout.parity_vars(),
			None => 0,
		};
		log_segment_words - LOG_WORDS_PER_ELEM + parity_vars
	}

	/// Returns the number of field elements of π that carry content: the packed words, or, with
	/// a hiding layout, all of π (its fill reaches the top elements).
	pub const fn n_witness_elems(&self) -> usize {
		match self.pi_layout {
			Some(_) => 1 << self.log_witness_elems(),
			None => self
				.constraint_system
				.n_hidden_words(InoutSegment::Public)
				.div_ceil(1 << LOG_WORDS_PER_ELEM),
		}
	}

	/// Returns log2 of the number of words in the committed trace.
	pub const fn log_witness_words(&self) -> usize {
		self.log_witness_elems() + LOG_WORDS_PER_ELEM
	}

	/// Returns the oracle specs for the IOP channel.
	///
	/// These describe the oracles (the witness) that the prover commits to.
	///
	/// `is_zk` is the protocol-level zero-knowledge flag: in a ZK proof the witness oracle is
	/// masked, in a transparent proof it is not. The flag is taken per call so that a non-ZK
	/// oracle can still participate in a ZK protocol (e.g. indexed relation openings).
	///
	/// The specs are derived by running [`Self::verify`] against an [`OracleSetupChannel`], which
	/// records each oracle received (via `recv_oracle`) without performing any real verification.
	/// This keeps the spec sequence automatically in lockstep with the `recv_oracle` calls in
	/// `verify`, rather than duplicating it here.
	pub fn oracle_specs(&self, is_zk: bool) -> Vec<OracleSpec> {
		let mut channel = OracleSetupChannel::new(is_zk);
		// The setup channel carries concrete words, so the statement it verifies against is just
		// words — handing them through `observe_words` to get them back buys nothing.
		let inout = vec![Word::ZERO; self.constraint_system.n_inout];
		// The result is discarded: the setup channel performs no real verification (all `recv_*`
		// return zero, `assert_zero` is a no-op), so we only read back the recorded oracle specs.
		// Its wiring claim goes with it, since discharging one records no oracle.
		let _ = self.verify(&inout, &mut channel);
		channel.into_oracle_specs()
	}

	/// Verifies a proof using an IOP channel.
	///
	/// This is the core verification logic, independent of the specific IOP compilation strategy.
	/// For most users, [`Verifier::verify`] is the simpler interface.
	///
	/// `inout` is the statement as the channel carries it, which is what
	/// [`WordIPVerifierChannel::observe_words`] returns: the caller observes the concrete words and
	/// passes on what comes back. A channel that carries words as wires introduces them there, so
	/// the verification below reads the statement symbolically rather than as fixed data.
	///
	/// The reduction's wiring evaluation comes back as a [`WiringEvalClaim`] rather than being
	/// checked here, so the caller chooses how the constraint system is read: by computing the
	/// evaluation, or by any other argument that opens the claim.
	pub fn verify<Channel>(
		&self,
		inout: &[Channel::Word],
		channel: &mut Channel,
	) -> Result<WiringEvalClaim<'_, Channel::Elem>, Error>
	where
		Channel: IOPVerifierChannel<B128> + WordIPVerifierChannel<B128>,
		Channel::Elem: FieldOps<Scalar = B128> + From<B128>,
	{
		// The caller passes only the inout values. The constants are already part of the
		// constraint system, so restating them would be redundant — and a caller that restated
		// them wrongly would be describing a different system.
		if inout.len() != self.constraint_system.n_inout {
			return Err(Error::IncorrectPublicInputLength {
				expected: self.constraint_system.n_inout,
				actual: inout.len(),
			});
		}

		let _verify_guard =
			tracing::info_span!("Verify", operation = "verify", perfetto_category = "operation")
				.entered();

		// Receive the trace oracle commitment via channel. The trace is the witness, so it is
		// witness-dependent (masked in a ZK proof).
		let trace_oracle =
			channel.recv_oracle(self.n_witness_elems(), self.log_witness_elems(), true)?;

		// Reduce every constraint to one claim on the committed trace.
		let cs = self.constraint_system();
		// A single circuit has no instance coordinates, so `r_rho` is empty.
		let ReductionOutput {
			r_x,
			r_i,
			operand_claims,
			..
		} = reduce_constraints(cs, 0, channel)?;

		// Reduce the operand claims to one witness evaluation.
		let shift_output = {
			let _guard = tracing::info_span!(
				"[phase] Verify Shift Reduction",
				phase = "verify_shift_reduction",
				perfetto_category = "phase"
			)
			.entered();
			shift::verify::<B128, _>(
				cs.log_segment_words(InoutSegment::Public),
				&operand_claims,
				channel,
			)?
		};
		let shift::VerifyOutput {
			r_j,
			r_y,
			witness_eval,
			..
		} = &shift_output;

		// Tie in the public values, then close the shift reduction against them.
		let wiring = {
			let _guard = tracing::info_span!(
				"[phase] Verify Public Input",
				phase = "verify_public_input",
				perfetto_category = "phase"
			)
			.entered();
			// M1: the public segment is evaluated from the statement, with no prover message.
			let public_eval = channel.eval_public_words(&cs.constants, inout, r_j, r_y);
			shift::check_eval::<B128, _>(
				&self.wiring,
				public_eval,
				&r_x,
				&r_i,
				&shift_output,
				channel,
			)?
		};

		// [phase] Ring-Switching + Verify PCS Opening
		let pcs_guard = tracing::info_span!(
			"[phase] Verify PCS Opening",
			phase = "verify_pcs_opening",
			perfetto_category = "phase"
		)
		.entered();

		// Ring-switching verification of the witness claim. Without instance coordinates, the
		// trace opens at `r_j || r_y` (Layout-I: with the parity coordinate 1).
		let eval_point = trace_point(self.pi_layout, r_j, r_y);
		let ring_switch::RingSwitchVerifyOutput {
			eq_r_double_prime,
			sumcheck_claim,
		} = ring_switch::verify(witness_eval.clone(), &eval_point, channel)?;

		// M8 (DP24 Cons. 3.1 steps 6-9): reduce the ring-switch claim `Σ_w π(w)·A(w)` to the
		// point q', where `s_8 = A(q')·π(q')`. The trace target `t = π(q')` comes in the clear and
		// the PCS opens `<π, eq(q', ·)> = t`.
		let SumcheckOutput {
			eval: s_8,
			challenges: mut q_prime,
		} = verify_sumcheck(self.log_witness_elems(), 2, sumcheck_claim, channel)?;
		q_prime.reverse();

		let log_packing = <B128 as ExtensionField<B1>>::LOG_DEGREE;
		let a_q = ring_switch::eval_rs_eq_closed(
			&eval_point[log_packing..],
			&q_prime,
			eq_r_double_prime.as_ref(),
		);
		let transparent = Box::new(move |point: &[Channel::Elem]| eq_ind(&q_prime, point));
		channel.verify_oracle_relation_scaled(trace_oracle, transparent, s_8, a_q)?;

		drop(pcs_guard);

		Ok(wiring)
	}

	/// Observes the statement, verifies against it, and discharges the wiring claim in the field.
	///
	/// This is the whole verification for a channel that carries field values rather than wires.
	/// Observing is done here rather than by the caller.
	/// Such a channel has no other use for the concrete words.
	pub fn verify_statement<Channel>(
		&self,
		inout: &[Word],
		channel: &mut Channel,
	) -> Result<(), Error>
	where
		Channel: IOPVerifierChannel<B128, Elem = B128> + WordIPVerifierChannel<B128>,
	{
		let inout = channel.observe_words(inout);
		self.verify(&inout, channel)?.check_native()?;
		Ok(())
	}
}

/// Struct for verifying instances of a particular constraint system.
///
/// The [`Self::setup`] constructor determines public parameters for proving instances of the given
/// constraint system. Then [`Self::verify`] is called one or more times with individual instances.
#[derive(Clone)]
pub struct Verifier<H: HashSuite> {
	/// The constraint system and the reduction that opens it, independent of the commitment.
	iop_verifier: IOPVerifier,
	/// The commitment scheme's parameters, chosen once at setup.
	iop_compiler: BaseFoldVerifierCompiler<B128>,
	/// The verifier creates its Merkle transcript channels with the hash suite `H`.
	_hash_marker: PhantomData<H>,
}

impl<H> Verifier<H>
where
	H: HashSuite,
	Output<H::LeafHash>: DeserializeBytes,
{
	/// Constructs a verifier for a constraint system.
	///
	/// See [`Verifier`] struct documentation for details.
	///
	/// # Errors
	///
	/// Returns an error when the constraint system is invalid.
	pub fn setup(constraint_system: ConstraintSystem, log_inv_rate: usize) -> Result<Self, Error> {
		constraint_system.validate()?;

		let log_public_words = constraint_system.log_public_words(InoutSegment::Public);

		let iop_verifier = IOPVerifier::new(constraint_system, log_public_words, None);

		// A plain `Verifier` produces a transparent (non-ZK) proof, so the witness oracle is not
		// masked.
		let oracle_specs = iop_verifier.oracle_specs(false);

		let merkle_scheme = BinaryMerkleTreeScheme::<B128, H>::new();

		// Pick the proof-size-optimal FRI fold arity for this codeword length.
		let log_code_len = oracle_specs[0].log_msg_len + log_inv_rate;
		let fri_arity =
			ConstantArityStrategy::with_optimal_arity::<B128, _>(&merkle_scheme, log_code_len)
				.arity;

		// The query count is fixed by the rate and the soundness target.
		let n_test_queries = calculate_n_test_queries(SECURITY_BITS, log_inv_rate);

		let iop_compiler = BaseFoldVerifierCompiler::new(
			&merkle_scheme,
			oracle_specs,
			log_inv_rate,
			n_test_queries,
			&ConstantArityStrategy::new(fri_arity),
		);

		Ok(Self {
			iop_verifier,
			iop_compiler,
			_hash_marker: PhantomData,
		})
	}

	/// Returns a reference to the IOP verifier.
	pub const fn iop_verifier(&self) -> &IOPVerifier {
		&self.iop_verifier
	}

	/// Consumes the verifier and returns the inner IOP verifier.
	pub fn into_iop_verifier(self) -> IOPVerifier {
		self.iop_verifier
	}

	/// Returns log2 of the number of words in the witness.
	pub const fn log_witness_words(&self) -> usize {
		self.iop_verifier.log_witness_words()
	}

	/// Returns log2 of the number of field elements in the packed trace.
	pub const fn log_witness_elems(&self) -> usize {
		self.iop_verifier.log_witness_elems()
	}

	/// Returns the constraint system.
	pub const fn constraint_system(&self) -> &ConstraintSystem {
		self.iop_verifier.constraint_system()
	}

	/// Returns the chosen FRI parameters.
	pub const fn fri_params(&self) -> &FRIParams<B128> {
		self.iop_compiler.fri_params()
	}

	/// Returns log2 of the number of public constants and input/output words.
	pub const fn log_public_words(&self) -> usize {
		self.iop_verifier.log_public_words()
	}

	/// Returns the IOP compiler for creating verifier channels.
	pub const fn iop_compiler(&self) -> &BaseFoldVerifierCompiler<B128> {
		&self.iop_compiler
	}

	pub fn verify<Challenger_: Challenger>(
		&self,
		inout: &[Word],
		transcript: &mut VerifierTranscript<Challenger_>,
	) -> Result<(), Error> {
		let cs = self.iop_verifier.constraint_system();

		let _verify_scope = tracing::info_span!(
			"Verify",
			n_hidden_words = cs.n_hidden_words(InoutSegment::Public),
			n_bitand = cs.and_constraints.len(),
			n_intmul = cs.imul_constraints.len(),
		)
		.entered();

		let mut channel = self
			.iop_compiler
			.create_channel_from_transcript::<H, Challenger_, _>(transcript);
		self.iop_verifier.verify_statement(inout, &mut channel)?;
		channel.finish()?;
		Ok(())
	}
}

/// The point π is opened at for a hidden-segment claim at `r_j ‖ r_y`: the same point, with the
/// coordinate 1 inserted after `r_y,0` in Layout-I, whose words sit at odd
/// elements.
pub fn trace_point<E: Clone + From<B128>>(
	pi_layout: Option<PiLayout>,
	r_j: &[E],
	r_y: &[E],
) -> Vec<E> {
	let (r_y_low, r_y_high) = r_y.split_at(LOG_WORDS_PER_ELEM);
	let parity = match pi_layout {
		Some(PiLayout::I) => vec![E::from(B128::ONE)],
		_ => Vec::new(),
	};
	chain!(r_j, r_y_low, &parity, r_y_high).cloned().collect()
}

/// Verifies the BitAnd reduction: `A & B == C` on every row (M2 + M3 and M7′, no
/// univariate skip).
///
/// The summand `F(X, I) = A(X, I)·B(X, I) − C(X, I)` runs over the constraint index `X`, low, and
/// the bit index `I` (6 variables, `I_0` the word's LSB), high. Its zerocheck point is
/// `τ_X ‖ τ_I`: `τ_X` opens with the fixed small-field constants, then samples the rest; `τ_I` is
/// sampled after it. The MLE-check binds from the top, so the 6 bit variables go first, which
/// yields the bit point `r_I` and the claim `s_I = Σ_x eq(τ_X, x)·F(x, r_I)`.
///
/// - **Case S** (no multiplication operands): the MLE-check runs on through `X`; the prover sends
///   `A`, `B` at `(r_X, r_I)` and `C` is derived as `A·B − s` (M7′).
/// - **Case M**: `s_I` is proven by the batched sumcheck of [`rerand`] with the bit weights
///   `eq(r_I, ·)`.
///
/// # Arguments
///
/// - `log_constraint_count`: base-2 logarithm of the row count — the operand column length, which
///   the prover zero-pads up to a power of two. The single-instance verifier passes `ceil(log2(n))`
///   for `n` AND constraints; the batched M4 verifier adds its log instance count.
/// - `operands`: the multiplication reductions' per-bit operand claims. They must be in the
///   transcript before this runs, since it draws the bit point that folds them.
/// - `channel`: the verifier channel that reads messages and redraws Fiat-Shamir challenges.
///
/// # Errors
///
/// Returns an error if any round message or the final consistency check fails.
pub fn verify_bitand_reduction<C>(
	log_constraint_count: usize,
	operands: &[OperandClaims<'_, C::Elem>],
	channel: &mut C,
) -> Result<AndCheckOutput<C::Elem>, Error>
where
	C: IPVerifierChannel<B128>,
	C::Elem: From<B128>,
{
	let small_field_zerocheck_challenges = PROVER_SMALL_FIELD_ZEROCHECK_CHALLENGES
		.into_iter()
		.take(log_constraint_count)
		.map(|b8_val| C::Elem::from(B128::from(b8_val)))
		.collect::<Vec<_>>();
	let big_field_zerocheck_challenges =
		channel.sample_many(log_constraint_count - small_field_zerocheck_challenges.len());
	let tau_x = chain!(small_field_zerocheck_challenges, big_field_zerocheck_challenges)
		.collect::<Vec<_>>();
	let tau_i = channel.sample_many(Word::LOG_BITS);

	if operands.is_empty() {
		let point = [tau_x.as_slice(), &tau_i].concat();
		let SumcheckOutput {
			eval,
			challenges: mut r,
		} = mlecheck::verify(&point, 2, C::Elem::zero(), channel)?;
		r.reverse();
		let r_i = r.split_off(log_constraint_count);
		let [a, b] = channel.recv_array::<2>()?;
		let c = a.clone() * b.clone() - eval;
		return Ok(AndCheckOutput {
			r_i,
			rerand: RerandOutput {
				eval_point: r,
				bitand_evals: [a, b, c],
				operand_evals: Vec::new(),
			},
		});
	}

	let SumcheckOutput {
		eval: s_i,
		challenges: mut r_i,
	} = mlecheck::verify(&tau_i, 2, C::Elem::zero(), channel)?;
	r_i.reverse();
	let bit_weights = eq_ind_partial_eval_scalars(&r_i);
	let rerand = rerand::verify(&tau_x, s_i, &bit_weights, operands, channel)?;
	Ok(AndCheckOutput { r_i, rerand })
}
