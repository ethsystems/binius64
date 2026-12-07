// Copyright 2026 The Binius Developers

//! The IOP verifier channel over the opening, in place of
//! [`BaseFoldVerifierChannel`](crate::basefold::channel::BaseFoldVerifierChannel).

use std::{borrow::BorrowMut, marker::PhantomData};

use binius_core::word::Word;
use binius_field::Ghash128b as B128;
use binius_hash::HashSuite;
use binius_ip::channel::{IPVerifierChannel, WordIPVerifierChannel};
use binius_transcript::{VerifierTranscript, fiat_shamir::Challenger};
use binius_utils::DeserializeBytes;
use digest::{Output, OutputSizeUser};

use super::{
	error::Error,
	holo::{SetupVk, SharedHoloState},
	merkle::DigestSize,
	params::PcsParams,
	verify::{Holo, verify_opening},
};
use crate::{
	basefold::channel::QueuedRelation,
	channel::{self, IOPVerifierChannel, OracleSpec, TransparentEvalFn},
};

/// Oracle handle of [`PcsVerifierChannel`]: 0 for T0, 1 for T1.
#[derive(Debug, Clone, Copy)]
pub struct PcsOracle {
	index: usize,
}

/// A verifier channel that receives T0 and T1 and opens both in [`Self::finish`].
///
/// The channel is configured with the two merged ZK oracles: T0 with `2^D0`
/// entries (the `D0` padding included) and T1 with `2^D1`. Every relation the caller queues is
/// opened together at the end.
pub struct PcsVerifierChannel<'a, T, C, HZ, HF>
where
	HZ: HashSuite,
{
	transcript: T,
	params: &'a PcsParams,
	specs: [OracleSpec; 2],
	roots: Vec<Output<HZ::LeafHash>>,
	queue: Vec<Vec<QueuedRelation<B128>>>,
	/// The setup oracles of a holographic opening and the state the wrapper fills.
	holo: Option<(&'a SetupVk<Output<HZ::LeafHash>>, SharedHoloState)>,
	_marker: PhantomData<(C, HF)>,
}

impl<'a, T, C, HZ, HF> PcsVerifierChannel<'a, T, C, HZ, HF>
where
	T: BorrowMut<VerifierTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	/// A channel reading the proof from `transcript`.
	pub fn new(transcript: T, params: &'a PcsParams) -> Self {
		Self {
			transcript,
			params,
			specs: [
				OracleSpec::new_zk(params.log_dim()),
				OracleSpec::new_zk(params.t1_log_dim()),
			],
			roots: Vec::with_capacity(2),
			queue: Vec::with_capacity(2),
			holo: None,
			_marker: PhantomData,
		}
	}

	/// Makes the opening holographic: the setup oracles of `vk` join A′, the
	/// `r′` tensor and the queries, and the wrapper hands the outer instance, the inner setup
	/// claim and the deferred values through `state`.
	pub fn with_holography(
		mut self,
		vk: &'a SetupVk<Output<HZ::LeafHash>>,
		state: SharedHoloState,
	) -> Self {
		self.holo = Some((vk, state));
		self
	}

	/// Verifies the opening of every queued relation and returns the transcript.
	///
	/// The caller finalizes the transcript, which rejects trailing bytes.
	///
	/// ## Preconditions
	///
	/// * Both oracles are received and each carries at least one relation.
	pub fn finish(mut self) -> Result<T, Error> {
		assert_eq!(self.roots.len(), 2, "precondition: finish needs T0 and T1 received");
		let roots = [self.roots[0].clone(), self.roots[1].clone()];
		let holo = self.holo.as_ref().map(|(vk, state)| Holo {
			vk,
			state: state.as_ref(),
		});
		verify_opening::<C, HZ, HF>(
			self.params,
			self.transcript.borrow_mut(),
			&roots,
			self.queue,
			holo.as_ref(),
		)?;
		Ok(self.transcript)
	}
}

impl<T, C, HZ, HF> IPVerifierChannel<B128> for PcsVerifierChannel<'_, T, C, HZ, HF>
where
	T: BorrowMut<VerifierTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
{
	type Elem = B128;

	fn recv_one(&mut self) -> Result<B128, binius_ip::channel::Error> {
		self.transcript.borrow_mut().recv_one()
	}

	fn recv_many(&mut self, n: usize) -> Result<Vec<B128>, binius_ip::channel::Error> {
		self.transcript.borrow_mut().recv_many(n)
	}

	fn recv_array<const N: usize>(&mut self) -> Result<[B128; N], binius_ip::channel::Error> {
		self.transcript.borrow_mut().recv_array()
	}

	fn sample(&mut self) -> B128 {
		IPVerifierChannel::sample(self.transcript.borrow_mut())
	}

	fn observe_one(&mut self, val: B128) -> B128 {
		self.transcript.borrow_mut().observe_one(val)
	}

	fn observe_many(&mut self, vals: &[B128]) -> Vec<B128> {
		self.transcript.borrow_mut().observe_many(vals)
	}

	fn assert_zero(&mut self, val: B128) -> Result<(), binius_ip::channel::Error> {
		IPVerifierChannel::<B128>::assert_zero(self.transcript.borrow_mut(), val)
	}
}

impl<T, C, HZ, HF> WordIPVerifierChannel<B128> for PcsVerifierChannel<'_, T, C, HZ, HF>
where
	T: BorrowMut<VerifierTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
{
	type Word = Word;

	fn observe_words(&mut self, words: &[Word]) -> Vec<Word> {
		WordIPVerifierChannel::<B128>::observe_words(self.transcript.borrow_mut(), words)
	}

	fn subset_sum(&mut self, elems: &[B128], word: &Word) -> B128 {
		WordIPVerifierChannel::<B128>::subset_sum(self.transcript.borrow_mut(), elems, word)
	}

	fn select(&mut self, elems: &[B128], word: &Word) -> B128 {
		WordIPVerifierChannel::<B128>::select(self.transcript.borrow_mut(), elems, word)
	}

	fn sample_bits(&mut self, bits: usize) -> Word {
		WordIPVerifierChannel::<B128>::sample_bits(self.transcript.borrow_mut(), bits)
	}

	fn pack_words(&mut self, words: &[Word]) -> Vec<B128> {
		WordIPVerifierChannel::<B128>::pack_words(self.transcript.borrow_mut(), words)
	}
}

impl<T, C, HZ, HF> IOPVerifierChannel<B128> for PcsVerifierChannel<'_, T, C, HZ, HF>
where
	T: BorrowMut<VerifierTranscript<C>>,
	C: Challenger,
	HZ: HashSuite,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	type Oracle = PcsOracle;

	fn remaining_oracle_specs(&self) -> &[OracleSpec] {
		&self.specs[self.roots.len()..]
	}

	fn recv_oracle(
		&mut self,
		_len: usize,
		log_msg_len: usize,
		is_witness_dependent: bool,
	) -> Result<Self::Oracle, channel::Error> {
		let spec = *self
			.remaining_oracle_specs()
			.first()
			.expect("recv_oracle called but no remaining oracle specs");
		assert_eq!(log_msg_len, spec.log_msg_len, "oracle size must match its spec");
		assert!(is_witness_dependent, "T0 and T1 are zero-knowledge oracles");

		let root = self
			.transcript
			.borrow_mut()
			.message()
			.read()
			.map_err(|_| binius_ip::channel::Error::ProofEmpty)?;
		let index = self.roots.len();
		self.roots.push(root);
		self.queue.push(Vec::new());
		Ok(PcsOracle { index })
	}

	fn verify_oracle_relation(
		&mut self,
		oracle: Self::Oracle,
		transparent: TransparentEvalFn<B128>,
		claim: B128,
	) -> Result<(), channel::Error> {
		self.queue[oracle.index].push(QueuedRelation { transparent, claim });
		Ok(())
	}
}
