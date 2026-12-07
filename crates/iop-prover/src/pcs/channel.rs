// Copyright 2026 The Binius Developers

//! The IOP prover channel over the opening, in place of
//! [`BaseFoldProverChannel`](crate::basefold::channel::BaseFoldProverChannel).

use std::{borrow::BorrowMut, marker::PhantomData};

use binius_compute::Allocator;
use binius_core::word::Word;
use binius_field::{Ghash128b as B128, PackedField};
use binius_hash::HashSuite;
use binius_iop::{
	channel::OracleSpec,
	pcs::{merkle::DigestSize, params::PcsParams},
};
use binius_ip_prover::channel::{IPProverChannel, WordIPProverChannel};
use binius_math::{
	FieldVec, StructuredBuffer,
	ntt::{NeighborsLastSingleThread, domain_context::GaoMateerOnTheFly},
};
use binius_transcript::{ProverTranscript, fiat_shamir::Challenger};
use binius_utils::{SerializeBytes, rayon::prelude::*};
use digest::{Output, OutputSizeUser};

#[cfg(feature = "test-grinds")]
use super::prove::KatMutation;
use super::{
	encode::{CosetNtt, StreamedWord, commit},
	holo::{SetupOracle, SharedHoloProverState},
	prove::{CommittedOracle, ProveError, prove_opening},
};
use crate::{
	basefold::channel::QueuedRelation,
	channel::IOPProverChannel,
	prover_rand::{ProverRand, label},
};

/// ProverRand labels of the T0 and T1 leaf salts.
const SALT_LABELS: [u8; 2] = [label::T0_SALT, label::T1_SALT];
/// Positions per leaf, as `log2`: T0 holds the coset `{2p, 2p+1}`, T1 one position.
const LOG_LEAF_POSITIONS: [usize; 2] = [1, 0];

/// Oracle handle of [`PcsProverChannel`]: 0 for T0, 1 for T1.
#[derive(Debug, Clone, Copy)]
pub struct PcsOracle {
	index: usize,
}

/// A prover channel that commits T0 and T1 and opens both in [`Self::finish`].
///
/// Mirrors `binius_iop::pcs::PcsVerifierChannel`. Every random value it draws (the masks ω, the
/// leaf salts) is derived from [`ProverRand`] by label and index, so a proof is a
/// function of the witness and the seed, and the committer can re-derive a coset's salts.
pub struct PcsProverChannel<'a, T, C, HZ, HF, P, A>
where
	HZ: HashSuite,
	P: PackedField<Scalar = B128>,
	A: Allocator,
{
	transcript: T,
	params: &'a PcsParams,
	ntt: CosetNtt,
	rand: &'a ProverRand,
	specs: [OracleSpec; 2],
	committed: Vec<CommittedOracle<Output<HZ::LeafHash>>>,
	/// The caller's buffers, lent back by `take_oracle`.
	buffers: Vec<Option<FieldVec<P, A>>>,
	queue: Vec<Vec<QueuedRelation<P, A::Vec<P>>>>,
	alloc: A,
	/// The setup oracles of a holographic opening and the state the wrapper fills.
	holo: Option<(&'a SetupOracle<'a, Output<HZ::LeafHash>>, SharedHoloProverState)>,
	#[cfg(feature = "test-grinds")]
	mutation: Option<KatMutation>,
	_marker: PhantomData<(C, HF)>,
}

impl<'a, T, C, HZ, HF, P, A> PcsProverChannel<'a, T, C, HZ, HF, P, A>
where
	T: BorrowMut<ProverTranscript<C>>,
	C: Challenger + Clone + Send + Sync,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	P: PackedField<Scalar = B128>,
	A: Allocator,
	Output<HZ::LeafHash>: SerializeBytes,
{
	/// A channel writing the proof to `transcript`, drawing randomness from `rand`.
	pub fn new(transcript: T, params: &'a PcsParams, rand: &'a ProverRand, alloc: A) -> Self {
		Self {
			transcript,
			params,
			ntt: NeighborsLastSingleThread::new(GaoMateerOnTheFly::generate(params.index_bits())),
			rand,
			specs: [
				OracleSpec::new_zk(params.log_dim()),
				OracleSpec::new_zk(params.t1_log_dim()),
			],
			committed: Vec::with_capacity(2),
			buffers: Vec::with_capacity(2),
			queue: Vec::with_capacity(2),
			alloc,
			holo: None,
			#[cfg(feature = "test-grinds")]
			mutation: None,
			_marker: PhantomData,
		}
	}

	/// Makes the opening holographic: the setup oracles join A′, the combined
	/// word and the openings, and the wrapper hands the outer instance and the inner setup claim
	/// through `state`.
	pub fn with_holography(
		mut self,
		setup: &'a SetupOracle<'a, Output<HZ::LeafHash>>,
		state: SharedHoloProverState,
	) -> Self {
		self.holo = Some((setup, state));
		self
	}

	/// Makes [`Self::finish`] apply `mutation` and continue honestly (KATs only, feature
	/// `test-grinds`).
	#[cfg(feature = "test-grinds")]
	pub const fn with_kat_mutation(mut self, mutation: KatMutation) -> Self {
		self.mutation = Some(mutation);
		self
	}

	/// Proves the opening of every queued relation and returns the transcript.
	///
	/// ## Preconditions
	///
	/// * Both oracles are committed, every lent buffer is returned, and each oracle carries at
	///   least one relation.
	pub fn finish(mut self) -> Result<T, ProveError> {
		assert_eq!(self.committed.len(), 2, "precondition: finish needs T0 and T1 committed");
		assert!(
			self.buffers.iter().all(Option::is_some),
			"precondition: every taken oracle is returned before the opening"
		);
		prove_opening::<C, HZ, HF, P, A>(
			self.params,
			self.transcript.borrow_mut(),
			&self.ntt,
			self.rand,
			&self.committed,
			self.queue,
			&self.alloc,
			self.holo
				.as_ref()
				.map(|(setup, state)| (*setup, state.as_ref())),
			#[cfg(feature = "test-grinds")]
			self.mutation,
		)?;
		Ok(self.transcript)
	}
}

impl<T, C, HZ, HF, P, A> IPProverChannel<B128> for PcsProverChannel<'_, T, C, HZ, HF, P, A>
where
	T: BorrowMut<ProverTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
	P: PackedField<Scalar = B128>,
	A: Allocator,
{
	fn send_one(&mut self, elem: B128) {
		self.transcript.borrow_mut().send_one(elem);
	}

	fn send_many(&mut self, elems: &[B128]) {
		self.transcript.borrow_mut().send_many(elems);
	}

	fn observe_one(&mut self, val: B128) {
		self.transcript.borrow_mut().observe_one(val);
	}

	fn observe_many(&mut self, vals: &[B128]) {
		self.transcript.borrow_mut().observe_many(vals);
	}

	fn sample(&mut self) -> B128 {
		IPProverChannel::sample(self.transcript.borrow_mut())
	}
}

impl<T, C, HZ, HF, P, A> WordIPProverChannel<B128> for PcsProverChannel<'_, T, C, HZ, HF, P, A>
where
	T: BorrowMut<ProverTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
	P: PackedField<Scalar = B128>,
	A: Allocator,
{
	type Word = Word;

	fn observe_words(&mut self, words: &[Word]) {
		WordIPProverChannel::<B128>::observe_words(self.transcript.borrow_mut(), words);
	}

	fn sample_bits(&mut self, bits: usize) -> Word {
		WordIPProverChannel::<B128>::sample_bits(self.transcript.borrow_mut(), bits)
	}
}

impl<T, C, HZ, HF, P, A> IOPProverChannel<P, A> for PcsProverChannel<'_, T, C, HZ, HF, P, A>
where
	T: BorrowMut<ProverTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
	P: PackedField<Scalar = B128>,
	A: Allocator,
	Output<HZ::LeafHash>: SerializeBytes,
{
	type Oracle = PcsOracle;

	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
		&self.specs[self.committed.len()..]
	}

	fn send_oracle(&mut self, buffer: FieldVec<P, A>) -> Self::Oracle {
		let index = self.committed.len();
		let spec = *self
			.remaining_oracle_specs()
			.first()
			.expect("send_oracle called but no remaining oracle specs");
		assert_eq!(buffer.log_len(), spec.log_msg_len, "oracle size must match its spec");

		let log_dim = spec.log_msg_len;
		let mask = (0..1u64 << log_dim)
			.into_par_iter()
			.map(|position| self.rand.pcs_mask::<B128>(index, position));
		let mut rows = Vec::with_capacity(2 << log_dim);
		rows.extend(buffer.iter_scalars());
		rows.par_extend(mask);
		let word = StreamedWord::new(
			rows,
			log_dim,
			self.params.profile().log_inv_rate(),
			1,
			LOG_LEAF_POSITIONS[index],
			Some(SALT_LABELS[index]),
		);
		let tree = tracing::info_span!("commit", oracle = index)
			.in_scope(|| commit::<HZ>(&word, &self.ntt, self.rand));
		self.transcript.borrow_mut().message().write(&tree.root());

		self.committed.push(CommittedOracle { word, tree });
		self.buffers.push(Some(buffer));
		self.queue.push(Vec::new());
		PcsOracle { index }
	}

	fn take_oracle(&mut self, oracle: Self::Oracle) -> FieldVec<P, A> {
		self.buffers[oracle.index]
			.take()
			.unwrap_or_else(|| panic!("oracle {} is already taken", oracle.index))
	}

	fn return_oracle(&mut self, oracle: Self::Oracle, buffer: FieldVec<P, A>) {
		let slot = &mut self.buffers[oracle.index];
		assert!(slot.is_none(), "oracle {} was not taken", oracle.index);
		*slot = Some(buffer);
	}

	fn prove_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: StructuredBuffer<P, A::Vec<P>>,
		claim: B128,
	) {
		assert_eq!(
			transparent.log_len(),
			self.specs[oracle.index].log_msg_len,
			"transparent log_len must match the oracle's"
		);
		self.queue[oracle.index].push(QueuedRelation { transparent, claim });
	}
}
