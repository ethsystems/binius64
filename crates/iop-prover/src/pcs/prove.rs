// Copyright 2026 The Binius Developers

//! The opening prover: the opening transcript, then the advice.

use binius_compute::Allocator;
use binius_field::{Field, Ghash128b as B128, PackedField, arithmetic_traits::InvertOrZero};
use binius_hash::HashSuite;
use binius_iop::pcs::{
	GrindSite,
	holo::{SetupClaim, address_bits_eval, const_claim_at, outer_slots},
	merkle::{DigestSize, leaf_digest, multiproof_cap, node_digest},
	params::{LOG_N_ORACLE_SLOTS, LOG_TERMINAL_DIM, NONCE_BITS, PcsParams},
	query::{Points, QueryLayout},
};
use binius_ip::{mlecheck, sumcheck::RoundCoeffs};
use binius_ip_prover::{
	channel::{IPProverChannel, WordIPProverChannel},
	sumcheck::{
		self, PaddedSumcheckDecorator,
		batch::BatchSumcheckOutput,
		bivariate_product_evaluator::BivariateProductEvaluator,
		common::{MleCheckProver, SumcheckProver},
		mle_store::MleStore,
		multilinear_eval::multilinear_eval_prover,
		round_evaluator::SharedSumcheckProver,
	},
};
use binius_math::{
	FieldBuffer, FieldVec,
	bit_reverse::reverse_bits,
	line::extrapolate_line,
	multilinear::eq::{eq_ind_partial_eval_in, eq_ind_partial_eval_scalars, eq_ind_zero},
};
use binius_transcript::{
	ProverTranscript,
	fiat_shamir::{CanSample, Challenger},
};
use binius_utils::{SerializeBytes, rayon::prelude::*};
use digest::{Output, OutputSizeUser};

use super::{
	encode::{CosetNtt, StreamedTree, StreamedWord, Wiped, commit, open},
	holo::{HoloProverState, SetupOracle},
};
use crate::{
	basefold::channel::{QueuedRelation, batch_relations_per_oracle},
	prover_rand::ProverRand,
};

/// Why the prover stops. Both are negligible events; the caller restarts with a fresh seed
/// (randomness label 0xFF).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ProveError {
	/// A nonce does not fit the 5 bytes calldata carries it in.
	#[error("the nonce {nonce} before {site} needs more than 40 bits")]
	NonceOverflow { site: GrindSite, nonce: u64 },
	/// `r_j = 1` or `e0 = 0`, so a fold hint or `e0inv` does not exist.
	#[error("a fold challenge is 1 or e0 is 0")]
	DegenerateChallenge,
}

/// A mutate-and-continue site for KATs. Feature
/// `test-grinds` only: it never exists in a production build.
///
/// The prover changes one value just before it is sent, then continues the protocol honestly on
/// the changed transcript: it samples every later challenge, grinds every later nonce and computes
/// everything downstream from it. Every later proof of work and Merkle path is then valid, so the
/// verifier's first failing check is the semantic check that guards the value.
#[cfg(feature = "test-grinds")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KatMutation {
	/// `α′_o += delta`, `o = 0` for T0, 1 for T1, 2..4 for `S_in`, `S_out`, `S_const`. Phase B
	/// starts from the sent value.
	AlphaPrime { oracle: usize, delta: B128 },
	/// Deferred value `index` (0 = `v_pre`, 1 = `v_priv`, 2 = `v_dyn`) `+= delta`.
	Deferred { index: usize, delta: B128 },
	/// `eval_1 += delta` of outer GKR layer `layer` (0..=5).
	OuterGkrEval { layer: usize, delta: B128 },
	/// Adds `delta` to the constant coefficient of oracle `oracle`'s round polynomial in A′ round
	/// `round` (from 0), before batching, so the sent coefficient changes.
	APrimeRound {
		oracle: usize,
		round: usize,
		delta: B128,
	},
}

/// A sumcheck prover whose round polynomial in one round has `delta` added to its constant
/// coefficient (`KatMutation::APrimeRound`).
#[cfg(feature = "test-grinds")]
struct ShiftedRound<S> {
	inner: S,
	/// `(n_vars at the shifted round, delta)`.
	shift: Option<(usize, B128)>,
}

#[cfg(feature = "test-grinds")]
impl<S: SumcheckProver<B128>> SumcheckProver<B128> for ShiftedRound<S> {
	fn n_vars(&self) -> usize {
		self.inner.n_vars()
	}

	fn execute(&mut self) -> Vec<RoundCoeffs<B128>> {
		let n_vars = self.inner.n_vars();
		let mut coeffs = self.inner.execute();
		if let Some((at, delta)) = self.shift
			&& at == n_vars
		{
			coeffs[0].0[0] += delta;
		}
		coeffs
	}

	fn fold(&mut self, challenge: B128) {
		self.inner.fold(challenge);
	}

	fn finish(self) -> Vec<B128> {
		self.inner.finish()
	}
}

/// A committed T0 or T1: its rows `[m ‖ ω]` and its tree.
pub(crate) struct CommittedOracle<D> {
	pub(crate) word: StreamedWord,
	pub(crate) tree: StreamedTree<D>,
}

/// A holographic opening's setup oracles and the state the wrapper fills.
pub(crate) type HoloInput<'s, 'a, D> =
	(&'s SetupOracle<'a, D>, &'s std::cell::RefCell<HoloProverState>);

/// Proves the opening of T0 and T1. Mirrors `binius_iop::pcs` verification step by step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_opening<C, HZ, HF, P, A>(
	params: &PcsParams,
	transcript: &mut ProverTranscript<C>,
	ntt: &CosetNtt,
	rand: &ProverRand,
	oracles: &[CommittedOracle<Output<HZ::LeafHash>>],
	relations: Vec<Vec<QueuedRelation<P, A::Vec<P>>>>,
	alloc: &A,
	holo: Option<HoloInput<'_, '_, Output<HZ::LeafHash>>>,
	#[cfg(feature = "test-grinds")] mutation: Option<KatMutation>,
) -> Result<(), ProveError>
where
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
	assert_eq!(oracles.len(), 2, "precondition: the opening covers T0 and T1");
	assert!(
		relations.iter().all(|relations| !relations.is_empty()),
		"precondition: every committed oracle carries at least one relation"
	);
	let d0 = params.log_dim();
	let d1 = params.t1_log_dim();
	let n_folds = params.n_oracle_folds();

	// Row 8: λ_B, σ_o = ⟨ω_o, T_o⟩, the γ grind and γ; then u_o = m_o + γ(m_o + ω_o).
	let relations = batch_relations_per_oracle::<A, B128, P, _>(transcript, relations, alloc);
	let sigmas = relations
		.iter()
		.zip(oracles)
		.map(|(relation, oracle)| {
			let mask = &oracle.word.rows()[1 << oracle.word.log_dim()..];
			relation
				.transparent
				.iter_scalars()
				.zip(mask)
				.map(|(t, &w)| t * w)
				.sum::<B128>()
		})
		.collect::<Vec<_>>();
	transcript.send_many(&sigmas);
	grind(transcript, GrindSite::Gamma, params.batch_grind_bits())?;
	let gamma = sample(transcript);
	let masked = oracles
		.iter()
		.map(|oracle| {
			let (message, mask) = oracle.word.rows().split_at(1 << oracle.word.log_dim());
			Wiped(
				message
					.iter()
					.zip(mask)
					.map(|(&m, &w)| extrapolate_line(m, w, gamma))
					.collect(),
			)
		})
		.collect::<Vec<_>>();

	// Rows 9–10: Phase A, then α_o = ũ_o(a[..n_o]); with holography the public summand
	// ⟨z_dyn, u_dyn⟩ = p is the third claim.
	let n_vars = [d0, d1];
	let outer = holo.map(|(_, state)| {
		state
			.borrow()
			.outer
			.clone()
			.expect("precondition: the wrapper set the outer instance")
	});
	let mut provers = relations
		.into_iter()
		.zip(&masked)
		.zip(n_vars)
		.zip(&sigmas)
		.map(|(((relation, message), n), &sigma)| {
			let sum = extrapolate_line(relation.claim, sigma, gamma);
			padded_product_prover(alloc, message, relation.transparent, n, d0, sum)
		})
		.collect::<Vec<_>>();
	if let (Some((setup, _)), Some(outer)) = (holo, &outer) {
		let u_dyn = FieldBuffer::<P, _>::from_values_in(alloc, &outer.u_dyn);
		provers.push(padded_product_prover(
			alloc,
			&outer.z_dyn,
			u_dyn,
			setup.outer.log_dyn,
			d0,
			outer.p,
		));
	}
	let BatchSumcheckOutput {
		challenges,
		multilinear_evals,
	} = tracing::info_span!("phase_a").in_scope(|| sumcheck::batch_prove(provers, transcript));
	let alphas = multilinear_evals[..2]
		.iter()
		.map(|evals| evals[0])
		.collect::<Vec<_>>();
	transcript.send_many(&alphas);
	let a = challenges.into_iter().rev().collect::<Vec<_>>();

	// Rows 10–11: the deferred values v_pre, v_priv, v_dyn, then the outer GKR (H1–H3). The setup
	// claims S_in, S_out, S_const join A′ with their combined rows O_c = Σ_k κ_{c,k}·R_k.
	let mut setup_claims: Vec<(SetupClaim, Vec<B128>)> = Vec::new();
	if let (Some((setup, state)), Some(outer)) = (holo, &outer) {
		let params = &setup.outer;
		let v_pre = mle_eval(&outer.u_pre, &a[..params.log_pre]);
		let v_priv = mle_eval(&outer.u_priv, &a[..params.log_priv]);
		let v_dyn = multilinear_evals[2][1];
		#[cfg_attr(not(feature = "test-grinds"), expect(unused_mut))]
		let mut deferred = [v_pre, v_priv, v_dyn];
		#[cfg(feature = "test-grinds")]
		if let Some(KatMutation::Deferred { index, delta }) = mutation {
			deferred[index] += delta;
		}
		transcript.send_many(&deferred);
		let sigma = [sample(transcript), sample(transcript)];
		let slots = outer_slots(params, &outer.r_x, &outer.o, &a, sigma);
		#[cfg(feature = "test-grinds")]
		let gkr = match mutation {
			Some(KatMutation::OuterGkrEval { layer, delta }) => {
				// Sends before layer i's (eval_0, eval_1): τ_out top rounds, then per earlier
				// layer j its τ_out + j rounds and its pair, then layer i's τ_out + i rounds.
				let log_terms = params.log_terms;
				let target = log_terms
					+ (0..layer).map(|j| log_terms + j + 1).sum::<usize>()
					+ log_terms + layer;
				let mut channel = MutateSend {
					inner: &mut *transcript,
					sent: 0,
					target,
					delta,
				};
				binius_holo_prover::prove(setup.outer_addresses, &slots, &mut channel)
			}
			_ => binius_holo_prover::prove(setup.outer_addresses, &slots, transcript),
		};
		#[cfg(not(feature = "test-grinds"))]
		let gkr = binius_holo_prover::prove(setup.outer_addresses, &slots, transcript);
		let d_out = address_bits_eval(gkr.eval, &gkr.point, params.log_terms, &slots);
		let (inner_point, inner_eval) = state
			.borrow()
			.inner
			.clone()
			.expect("precondition: the wrapper set the inner setup claim");
		let claims = [
			SetupClaim::from_point(&inner_point, d0, setup.m_in, inner_eval),
			SetupClaim::from_point(&gkr.point, d0, setup.m_out, d_out),
			const_claim_at(&outer.r_x, &outer.o, d0, outer.k_c),
		];
		let mut rows = setup.rows.iter();
		for claim in claims {
			let combined = combine_rows(rows.by_ref().take(claim.kappa.len()), &claim.kappa, d0);
			setup_claims.push((claim, combined));
		}
	}

	// Row 12: A′ over the claims α_o = ⟨u_o, eq(a[..n_o], ·)⟩, then the setup claims
	// ⟨O_c, eq(z_c, ·)⟩ = v_c.
	let provers = masked
		.iter()
		.zip(n_vars)
		.zip(&alphas)
		.map(|((message, n), &alpha)| {
			let transparent = eq_ind_partial_eval_in::<A, P>(alloc, &a[..n]);
			padded_product_prover(alloc, message, transparent, n, d0, alpha)
		})
		.chain(setup_claims.iter().map(|(claim, combined)| {
			let transparent = eq_ind_partial_eval_in::<A, P>(alloc, &claim.z);
			padded_product_prover(alloc, combined, transparent, d0, d0, claim.eval)
		}))
		.collect::<Vec<_>>();
	#[cfg(feature = "test-grinds")]
	let provers = provers
		.into_iter()
		.enumerate()
		.map(|(o, inner)| ShiftedRound {
			inner,
			shift: match mutation {
				Some(KatMutation::APrimeRound {
					oracle,
					round,
					delta,
				}) if oracle == o => Some((d0 - round, delta)),
				_ => None,
			},
		})
		.collect::<Vec<_>>();
	let BatchSumcheckOutput {
		challenges,
		multilinear_evals,
	} = tracing::info_span!("a_prime").in_scope(|| sumcheck::batch_prove(provers, transcript));
	#[cfg_attr(not(feature = "test-grinds"), expect(unused_mut))]
	let mut alpha_primes = multilinear_evals
		.iter()
		.map(|evals| evals[0])
		.collect::<Vec<_>>();
	#[cfg(feature = "test-grinds")]
	if let Some(KatMutation::AlphaPrime { oracle, delta }) = mutation {
		alpha_primes[oracle] += delta;
	}
	transcript.send_many(&alpha_primes);
	let a_prime = challenges.into_iter().rev().collect::<Vec<_>>();

	// Row 13: the r′ grind and r′; the combined message Σ_o eq(o, r′)·u_o↑.
	grind(transcript, GrindSite::RPrime, params.batch_grind_bits())?;
	let r_prime = (0..LOG_N_ORACLE_SLOTS)
		.map(|_| sample(transcript))
		.collect::<Vec<_>>();
	let oracle_weights = eq_ind_partial_eval_scalars(&r_prime);
	let (e0, e1) = (oracle_weights[0], oracle_weights[1]);
	let mut message = Wiped(
		(0..1usize << d0)
			.map(|h| {
				e0 * masked[0][h]
					+ masked[1].get(h).map_or(B128::ZERO, |&u| e1 * u)
					+ setup_claims
						.iter()
						.zip(&oracle_weights[2..])
						.map(|((_, combined), &weight)| weight * combined[h])
						.sum::<B128>()
			})
			.collect(),
	);
	let target = e0 * alpha_primes[0]
		+ e1 * alpha_primes[1] * eq_ind_zero(&a_prime[d1..])
		+ alpha_primes[2..]
			.iter()
			.zip(&oracle_weights[2..])
			.map(|(&alpha, &weight)| alpha * weight)
			.sum::<B128>();

	// Row 14: Phase B; the F-trees at their rounds, the terminal message, the fold grinds.
	let mut mlecheck = multilinear_eval_prover(
		alloc,
		FieldBuffer::<P, _>::from_values_in(alloc, &message),
		&a_prime,
		target,
	);
	let mut f_trees = Vec::with_capacity(params.fold_arities().len());
	let mut terminal = Vec::new();
	let mut r = Vec::with_capacity(d0);
	for round in 1..=d0 {
		let _round_span = tracing::info_span!("phase_b_round", round).entered();
		let coeffs = mlecheck
			.execute()
			.pop()
			.expect("the evaluation prover proves one claim");
		transcript.send_many(mlecheck::RoundProof::truncate(coeffs).coeffs());
		let k = f_trees.len() + 1;
		if k <= params.fold_arities().len() && round == params.commit_round(k) {
			let word = StreamedWord::new(
				message.to_vec(),
				d0 - (round - 1),
				params.profile().log_inv_rate(),
				0,
				params.fold_arities()[k - 1],
				None,
			);
			let tree = tracing::info_span!("f_tree_commit", tree = k)
				.in_scope(|| commit::<HF>(&word, ntt, rand));
			transcript.message().write(&tree.root());
			f_trees.push((word, tree));
		}
		if round == params.terminal_round() {
			terminal = (0..1usize << LOG_TERMINAL_DIM)
				.map(|j| message[reverse_bits(j, LOG_TERMINAL_DIM as u32)])
				.collect();
			transcript.send_many(&terminal);
		}
		if round <= n_folds {
			grind(transcript, GrindSite::Fold(round), params.fold_grind_bits(round))?;
		}
		let challenge = sample(transcript);
		mlecheck.fold(challenge);
		message = Wiped(fold_top(&message, challenge));
		r.push(challenge);
	}

	// Row 15: the query grind and the indices.
	grind(transcript, GrindSite::Queries, params.query_grind_bits())?;
	let indices = (0..params.profile().n_queries())
		.map(|_| {
			WordIPProverChannel::<B128>::sample_bits(transcript, params.index_bits()).as_u64()
				as usize
		})
		.collect::<Vec<_>>();

	// Row 16: the batched terminal sumcheck over every query, in sampled order.
	let points = Points::new(params.index_bits());
	let gamma_t = sample(transcript);
	tracing::info_span!("terminal_sumcheck").in_scope(|| {
		prove_terminal(transcript, &points, &terminal, &indices, n_folds, gamma_t, &r[n_folds..]);
	});

	// Advice: the hints ϱ_j = r_j/(1 + r_j) and e0inv, then per tree its leaves and siblings.
	if r[..n_folds].contains(&B128::ONE) || e0 == B128::ZERO {
		return Err(ProveError::DegenerateChallenge);
	}
	let mut hints = r[..n_folds]
		.iter()
		.map(|&r_j| (B128::ONE + r_j).invert_or_zero() * r_j)
		.collect::<Vec<_>>();
	hints.push(e0.invert_or_zero());
	let layout = QueryLayout::new(params, &indices);
	let mut advice = transcript.decommitment();
	advice.write_scalar_slice(&hints);
	for (oracle, leaves) in oracles.iter().zip([&layout.t0_leaves, &layout.t1_leaves]) {
		let opening = tracing::info_span!("open_t", n_leaves = leaves.len())
			.in_scope(|| open::<HZ>(&oracle.word, &oracle.tree, ntt, rand, leaves));
		for (salt, values) in opening.salts.iter().zip(&opening.values) {
			advice.write_bytes(&salt.expect("T0 and T1 leaves are salted"));
			advice.write_scalar_slice(values);
		}
		advice.write_slice(&opening.siblings);
	}
	for ((word, tree), tree_layout) in f_trees.iter().zip(&layout.f_trees) {
		let opening = tracing::info_span!("open_f", n_leaves = tree_layout.leaves.len())
			.in_scope(|| open::<HF>(word, tree, ntt, rand, &tree_layout.leaves));
		for (&leaf, values) in tree_layout.leaves.iter().zip(&opening.values) {
			advice.write_scalar_iter(tree_layout.sent_offsets(leaf).map(|offset| values[offset]));
		}
		advice.write_slice(&opening.siblings);
	}
	if let Some((setup, _)) = holo {
		let (values, siblings) = tracing::info_span!("open_setup")
			.in_scope(|| open_setup::<HZ, HF>(setup, ntt, params, &layout.t0_leaves));
		advice.write_scalar_slice(&values);
		advice.write_slice(&siblings);
	}
	Ok(())
}

/// A channel that adds `delta` to the second element of its `target`-th `send_many`
/// (`KatMutation::OuterGkrEval`).
#[cfg(feature = "test-grinds")]
struct MutateSend<'a, C> {
	inner: &'a mut C,
	sent: usize,
	target: usize,
	delta: B128,
}

#[cfg(feature = "test-grinds")]
impl<C: IPProverChannel<B128>> IPProverChannel<B128> for MutateSend<'_, C> {
	fn send_one(&mut self, elem: B128) {
		self.inner.send_one(elem);
	}

	fn send_many(&mut self, elems: &[B128]) {
		let mut elems = elems.to_vec();
		if self.sent == self.target {
			elems[1] += self.delta;
		}
		self.sent += 1;
		self.inner.send_many(&elems);
	}

	fn observe_one(&mut self, val: B128) {
		self.inner.observe_one(val);
	}

	fn sample(&mut self) -> B128 {
		self.inner.sample()
	}
}

/// `Σ_x eq(point, x)·values[x]`.
fn mle_eval(values: &[B128], point: &[B128]) -> B128 {
	let weights = eq_ind_partial_eval_scalars(point);
	values.iter().zip(&weights).map(|(&v, &w)| v * w).sum()
}

/// `Σ_k κ_k·R_k` over the rows `rows` of `2^d0` entries.
fn combine_rows<'a>(
	rows: impl Iterator<Item = &'a StreamedWord>,
	kappa: &[B128],
	d0: usize,
) -> Vec<B128> {
	let mut combined = vec![B128::ZERO; 1 << d0];
	for (row, &weight) in rows.zip(kappa) {
		for (out, &value) in combined.iter_mut().zip(row.rows()) {
			*out += weight * value;
		}
	}
	combined
}

/// The setup leaves at the opened T0 leaves (both positions × all rows, position-major) and the
/// siblings of their multiproof below the cap (with `c = R − 1`), in walk order.
fn open_setup<HZ, HF>(
	setup: &SetupOracle<'_, Output<HZ::LeafHash>>,
	ntt: &CosetNtt,
	params: &PcsParams,
	leaves: &[usize],
) -> (Vec<B128>, Vec<Output<HZ::LeafHash>>)
where
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
{
	let coset_depth = params.log_dim() - 1;
	let mask = (1usize << coset_depth) - 1;
	let leaf_values = |codewords: &[Vec<B128>], local: usize| -> Vec<B128> {
		(2 * local..2 * local + 2)
			.flat_map(|position| codewords.iter().map(move |codeword| codeword[position]))
			.collect()
	};
	// Per opened coset: its row codewords and every level of its subtree.
	let cosets = leaves
		.iter()
		.map(|&leaf| leaf >> coset_depth)
		.collect::<std::collections::BTreeSet<_>>()
		.into_par_iter()
		.map(|coset| {
			let codewords = setup
				.rows
				.par_iter()
				.map(|row| row.encode_coset(ntt, coset))
				.collect::<Vec<_>>();
			let mut levels = vec![
				(0..1usize << coset_depth)
					.into_par_iter()
					.map(|local| leaf_digest::<HF>(&leaf_values(&codewords, local)))
					.collect::<Vec<_>>(),
			];
			while levels.last().expect("non-empty").len() > 1 {
				let next = levels
					.last()
					.expect("non-empty")
					.as_chunks::<2>()
					.0
					.par_iter()
					.map(|[left, right]| node_digest::<HZ>(left.clone(), right.clone()))
					.collect();
				levels.push(next);
			}
			(coset, (codewords, levels))
		})
		.collect::<std::collections::BTreeMap<_, _>>();

	let values = leaves
		.iter()
		.flat_map(|&leaf| leaf_values(&cosets[&(leaf >> coset_depth)].0, leaf & mask))
		.collect();
	let node = |level: usize, index: usize| {
		if level < coset_depth {
			let local = index & ((1usize << (coset_depth - level)) - 1);
			cosets[&(index >> (coset_depth - level))].1[level][local].clone()
		} else {
			setup.coset_roots[index].clone()
		}
	};
	let mut siblings = Vec::new();
	multiproof_cap(
		leaves,
		params.index_bits() - 1,
		params.profile().log_setup_cap(),
		leaves.iter().map(|&leaf| node(0, leaf)),
		|level, index| {
			let sibling = node(level, index);
			siblings.push(sibling.clone());
			sibling
		},
		node_digest::<HZ>,
	);
	(values, siblings)
}

/// The terminal sumcheck over `C(h) E(h)` on the 7-cube: `C` is the
/// monomial-form message, `E` batches `eq(h, w_k)` over the queries and the kernel of `s_{D0}`.
fn prove_terminal<C: Challenger>(
	transcript: &mut ProverTranscript<C>,
	points: &Points,
	terminal: &[B128],
	indices: &[usize],
	n_folds: usize,
	gamma_t: B128,
	r_final: &[B128],
) {
	// C(h) = Σ_{j ⊆ h} c_j.
	let mut c_table = terminal.to_vec();
	for b in 0..LOG_TERMINAL_DIM {
		for h in 0..c_table.len() {
			if (h >> b) & 1 == 1 {
				let lower = c_table[h ^ (1 << b)];
				c_table[h] += lower;
			}
		}
	}
	let gamma_powers = std::iter::successors(Some(B128::ONE), |&power| Some(power * gamma_t))
		.take(indices.len() + 1)
		.collect::<Vec<_>>();
	let coords = indices
		.iter()
		.map(|&idx| points.terminal_coords(idx >> n_folds))
		.collect::<Vec<_>>();
	let mut e_table = (0..1usize << LOG_TERMINAL_DIM)
		.map(|h| {
			let bit = |b: usize| B128::from(((h >> b) & 1) as u128);
			let queries = coords
				.iter()
				.zip(&gamma_powers)
				.map(|(w, &power)| {
					power
						* (0..LOG_TERMINAL_DIM)
							.map(|b| B128::ONE + bit(b) + w[b])
							.product::<B128>()
				})
				.sum::<B128>();
			let value = (0..LOG_TERMINAL_DIM)
				.map(|b| B128::ONE + bit(b) * (B128::ONE + r_final[b]))
				.product::<B128>();
			queries + gamma_powers[indices.len()] * value
		})
		.collect::<Vec<_>>();
	for _ in 0..LOG_TERMINAL_DIM {
		let (mut a0, mut a1, mut a2) = (B128::ZERO, B128::ZERO, B128::ZERO);
		for (&[c0, c1], &[e0, e1]) in c_table
			.as_chunks::<2>()
			.0
			.iter()
			.zip(e_table.as_chunks::<2>().0)
		{
			let (dc, de) = (c1 + c0, e1 + e0);
			a0 += c0 * e0;
			a1 += c0 * de + dc * e0;
			a2 += dc * de;
		}
		transcript.send_many(RoundCoeffs(vec![a0, a1, a2]).truncate().coeffs());
		let challenge = sample(transcript);
		for table in [&mut c_table, &mut e_table] {
			*table = table
				.as_chunks::<2>()
				.0
				.iter()
				.map(|&[lo, hi]| lo + challenge * (hi + lo))
				.collect();
		}
	}
}

/// Binds the top variable of a multilinear: `m′ = m_lo + r·(m_hi + m_lo)`.
fn fold_top(message: &[B128], challenge: B128) -> Vec<B128> {
	let (lo, hi) = message.split_at(message.len() / 2);
	lo.iter()
		.zip(hi)
		.map(|(&lo, &hi)| lo + challenge * (hi + lo))
		.collect()
}

/// `⟨message, transparent⟩` over `n_vars` variables, padded with zero to `total` variables.
fn padded_product_prover<'a, A, P>(
	alloc: &'a A,
	message: &[B128],
	transparent: FieldVec<P, A>,
	n_vars: usize,
	total: usize,
	claim: B128,
) -> impl SumcheckProver<B128> + 'a
where
	A: Allocator,
	P: PackedField<Scalar = B128>,
{
	let mut store = MleStore::new(n_vars, alloc);
	let message_col = store.push_owned(FieldBuffer::from_values_in(alloc, message));
	let transparent_col = store.push_owned(transparent);
	let inner = SharedSumcheckProver::new(
		store,
		[(claim, BivariateProductEvaluator::new([message_col, transparent_col]))],
	);
	PaddedSumcheckDecorator::new(inner, total - n_vars, vec![claim], 2)
}

fn sample<C: Challenger>(transcript: &mut ProverTranscript<C>) -> B128 {
	CanSample::sample(transcript)
}

/// Grinds and keeps the nonce within the 5 bytes calldata carries.
fn grind<C: Challenger + Clone + Send + Sync>(
	transcript: &mut ProverTranscript<C>,
	site: GrindSite,
	bits: usize,
) -> Result<(), ProveError> {
	let _span = tracing::info_span!("grind", %site, bits).entered();
	let nonce = transcript.grind(bits);
	if nonce >> NONCE_BITS != 0 {
		return Err(ProveError::NonceOverflow { site, nonce });
	}
	Ok(())
}
