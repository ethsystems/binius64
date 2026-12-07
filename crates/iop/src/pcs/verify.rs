// Copyright 2026 The Binius Developers

//! The opening verifier: the transcript replay, then checks 5–8 on the advice.

use std::collections::HashMap;

use binius_field::{Field, Ghash128b as B128};
use binius_hash::HashSuite;
use binius_ip::{
	channel::{IPVerifierChannel, WordIPVerifierChannel},
	mlecheck,
	sumcheck::{self, RoundCoeffs, RoundProof},
};
use binius_math::{
	line::extrapolate_line,
	multilinear::eq::{eq_ind, eq_ind_partial_eval_scalars, eq_ind_zero},
	univariate::evaluate_univariate,
};
use binius_transcript::{
	Buf, TranscriptReader, VerifierTranscript,
	fiat_shamir::{CanSample, Challenger},
};
use binius_utils::DeserializeBytes;
use digest::{Output, OutputSizeUser};

use super::{
	error::{Error, GrindSite, Tree},
	holo::{
		HoloState, SetupClaim, SetupVk, const_claim, public_summand_weight, setup_weight,
		verify_outer_gkr,
	},
	merkle::{
		DigestSize, leaf_digest, multiproof_cap, multiproof_cap_len, multiproof_len,
		multiproof_root, node_digest, salted_leaf_digest,
	},
	params::{LOG_N_ORACLE_SLOTS, LOG_TERMINAL_DIM, NONCE_BITS, PcsParams},
	query::{FTreeLayout, Points, QueryLayout},
};
use crate::basefold::channel::{QueuedRelation, batch_relations_per_oracle};

/// Values per T0 leaf: positions `2p, 2p+1`, each `(m, ω)`.
const T0_LEAF_LEN: usize = 4;
/// Values per T1 leaf: one position `(m, ω)`.
const T1_LEAF_LEN: usize = 2;

/// An opened T0 or T1 leaf.
struct SaltedLeaf {
	salt: [u8; 16],
	values: Vec<B128>,
}

/// The setup oracles of a holographic opening: their VK constants and the state the wrapper fills.
pub(crate) struct Holo<'a, D> {
	pub(crate) vk: &'a SetupVk<D>,
	pub(crate) state: &'a std::cell::RefCell<HoloState>,
}

/// Verifies the opening of T0 and T1 against their roots and queued relations.
///
/// `relations[0]` and `relations[1]` are the relations of T0 and T1, each non-empty, in the order
/// they were queued. The transcript stands after the T1 root and the claims the relations read.
///
/// With `holo`, the opening carries the holography: the public summand in
/// Phase A, the deferred values after α, the outer GKR, and the setup oracles `S_in`, `S_out`,
/// `S_const` in A′, in the `r′` tensor (oracles 2..4) and at the query positions.
///
/// The salted hash suite `HZ` hashes T0 and T1 leaves, `HF` the F-tree and setup leaves, and both
/// share one compression.
pub(crate) fn verify_opening<C, HZ, HF>(
	params: &PcsParams,
	transcript: &mut VerifierTranscript<C>,
	roots: &[Output<HZ::LeafHash>; 2],
	relations: Vec<Vec<QueuedRelation<B128>>>,
	holo: Option<&Holo<'_, Output<HZ::LeafHash>>>,
) -> Result<(), Error>
where
	C: Challenger,
	HZ: HashSuite,
	HF: HashSuite<
			LeafHash: OutputSizeUser<OutputSize = DigestSize<HZ>>,
			Compression = HZ::Compression,
		>,
	Output<HZ::LeafHash>: DeserializeBytes,
{
	assert_eq!(relations.len(), 2, "precondition: the opening covers T0 and T1");
	assert!(
		relations.iter().all(|relations| !relations.is_empty()),
		"precondition: every committed oracle carries at least one relation"
	);
	let d0 = params.log_dim();
	let n_vars = [d0, params.t1_log_dim()];

	// λ_B, σ, the γ grind and γ.
	let relations = batch_relations_per_oracle::<B128, _>(transcript, relations);
	let sigmas: [B128; 2] = transcript.recv_array().map_err(|_| Error::short_read())?;
	grind(transcript, GrindSite::Gamma, params.batch_grind_bits())?;
	let gamma = sample(transcript);
	let mut sums = relations
		.iter()
		.zip(sigmas)
		.map(|(relation, sigma)| extrapolate_line(relation.claim, sigma, gamma))
		.collect::<Vec<_>>();
	// The public summand ⟨z_dyn, u_dyn⟩ = p is the third Phase A claim.
	let outer = holo.as_ref().map(|holo| {
		holo.state
			.borrow()
			.outer
			.clone()
			.expect("precondition: the wrapper set the outer instance")
	});
	if let Some(outer) = &outer {
		sums.push(outer.p);
	}

	// Phase A over D0 variables, then α_T0, α_T1 (and v_pre, v_priv, v_dyn). Its
	// final check (4a) runs after the replay, in check order.
	let phase_a = sumcheck::batch_verify::<B128, _>(d0, 2, &sums, transcript)
		.map_err(|_| Error::short_read())?;
	let alphas: [B128; 2] = transcript.recv_array().map_err(|_| Error::short_read())?;
	// Variable-indexed: a_i is the challenge of round D0 − 1 − i.
	let a = phase_a.challenges.iter().rev().copied().collect::<Vec<_>>();

	// The deferred values, then the outer GKR. The setup claims join A′.
	let mut setup_claims: Vec<SetupClaim> = Vec::new();
	let mut gkr_failure = None;
	let mut deferred = [B128::ZERO; 3];
	if let (Some(holo), Some(outer)) = (&holo, &outer) {
		deferred = transcript.recv_array().map_err(|_| Error::short_read())?;
		let inner = {
			let mut state = holo.state.borrow_mut();
			state.deferred = Some(deferred);
			state
				.inner
				.clone()
				.expect("precondition: the wrapper set the inner setup claim")
		};
		let (s_out, failure) =
			verify_outer_gkr(&holo.vk.outer, outer, &a, deferred, d0, holo.vk.m_out, transcript)
				.map_err(|_| Error::short_read())?;
		gkr_failure = failure;
		setup_claims = vec![
			SetupClaim::from_point(&inner.0, d0, holo.vk.m_in, inner.1),
			s_out,
			const_claim(outer, d0),
		];
	}

	// A′ merges the claims at a into one point a′: T0, T1, then S_in, S_out, S_const
	// Its final check (5a) runs after 4a.
	let a_prime_claims = alphas
		.iter()
		.copied()
		.chain(setup_claims.iter().map(|claim| claim.eval))
		.collect::<Vec<_>>();
	let a_prime_sumcheck = sumcheck::batch_verify::<B128, _>(d0, 2, &a_prime_claims, transcript)
		.map_err(|_| Error::short_read())?;
	let alpha_primes: Vec<B128> = transcript
		.recv_many(a_prime_claims.len())
		.map_err(|_| Error::short_read())?;
	let a_prime = a_prime_sumcheck
		.challenges
		.iter()
		.rev()
		.copied()
		.collect::<Vec<_>>();

	// The r′ grind and r′. Bit t of the oracle index pairs with r′_t.
	grind(transcript, GrindSite::RPrime, params.batch_grind_bits())?;
	let r_prime = (0..LOG_N_ORACLE_SLOTS)
		.map(|_| sample(transcript))
		.collect::<Vec<_>>();
	let oracle_weights = eq_ind_partial_eval_scalars(&r_prime);
	let (e0, e1) = (oracle_weights[0], oracle_weights[1]);

	// Phase B. Round j binds variable D0 − j; T1 is zero-padded on its λ_1 top variables;
	// the setup oracles 2..4 enter with their r′ weights.
	let mut sum = e0 * alpha_primes[0]
		+ e1 * alpha_primes[1] * eq_ind_zero(&a_prime[params.t1_log_dim()..])
		+ alpha_primes[2..]
			.iter()
			.zip(&oracle_weights[2..])
			.map(|(&alpha, &weight)| alpha * weight)
			.sum::<B128>();
	let mut r = Vec::with_capacity(d0);
	let mut f_roots = Vec::with_capacity(params.fold_arities().len());
	let mut terminal: Vec<B128> = Vec::new();
	for round in 1..=d0 {
		let coeff = transcript.recv_one().map_err(|_| Error::short_read())?;
		if f_roots.len() < params.fold_arities().len()
			&& round == params.commit_round(f_roots.len() + 1)
		{
			f_roots.push(transcript.message().read::<Output<HZ::LeafHash>>()?);
		}
		if round == params.terminal_round() {
			terminal = transcript
				.recv_many(1 << LOG_TERMINAL_DIM)
				.map_err(|_| Error::short_read())?;
		}
		if round <= params.n_oracle_folds() {
			grind(transcript, GrindSite::Fold(round), params.fold_grind_bits(round))?;
		}
		let challenge = sample(transcript);
		sum = mlecheck::RoundProof(RoundCoeffs(vec![coeff]))
			.recover(sum, a_prime[d0 - round])
			.evaluate(&challenge);
		r.push(challenge);
	}

	// The query grind and the indices, in sampled order with duplicates.
	grind(transcript, GrindSite::Queries, params.query_grind_bits())?;
	let indices = (0..params.profile().n_queries())
		.map(|_| {
			WordIPVerifierChannel::<B128>::sample_bits(transcript, params.index_bits()).as_u64()
				as usize
		})
		.collect::<Vec<_>>();

	// The terminal sumcheck messages. Their check needs the y_k of the advice.
	let gamma_t = sample(transcript);
	let mut terminal_rounds = Vec::with_capacity(LOG_TERMINAL_DIM);
	for _ in 0..LOG_TERMINAL_DIM {
		let coeffs = transcript.recv_many(2).map_err(|_| Error::short_read())?;
		let challenge = sample(transcript);
		terminal_rounds.push((coeffs, challenge));
	}

	// Advice: hints, then per tree its leaves and multiproof.
	let layout = QueryLayout::new(params, &indices);
	let n_hints = params.n_oracle_folds() + 1;
	let mut advice = transcript.decommitment();
	let hints = advice.read_scalar_slice::<B128>(n_hints)?;
	let t0_depth = params.index_bits() - 1;
	let t1_depth = params.index_bits() - params.t1_log_lift();
	let t0_leaves = read_salted_leaves(&mut advice, layout.t0_leaves.len(), T0_LEAF_LEN)?;
	let t0_siblings = advice.read_vec(multiproof_len(&layout.t0_leaves, t0_depth))?;
	let t1_leaves = read_salted_leaves(&mut advice, layout.t1_leaves.len(), T1_LEAF_LEN)?;
	let t1_siblings = advice.read_vec(multiproof_len(&layout.t1_leaves, t1_depth))?;
	let mut f_sent = Vec::with_capacity(layout.f_trees.len());
	let mut f_siblings = Vec::with_capacity(layout.f_trees.len());
	for (k, tree) in layout.f_trees.iter().enumerate() {
		let n_sent = tree
			.leaves
			.iter()
			.map(|&leaf| tree.sent_offsets(leaf).count())
			.sum();
		f_sent.push(advice.read_scalar_slice::<B128>(n_sent)?);
		f_siblings.push(advice.read_vec(multiproof_len(&tree.leaves, params.tree_depth(k + 1)))?);
	}
	// The setup tree S: per opened T0 leaf, both positions × m rows; siblings below the cap.
	let (setup_values, setup_siblings) = match &holo {
		Some(holo) => {
			let leaf_len = 2 * holo.vk.n_rows();
			let values = advice.read_scalar_slice::<B128>(layout.t0_leaves.len() * leaf_len)?;
			let siblings = advice.read_vec(multiproof_cap_len(
				&layout.t0_leaves,
				t0_depth,
				params.profile().log_setup_cap(),
			))?;
			(values, siblings)
		}
		None => (Vec::new(), Vec::new()),
	};

	// Step 4a: the Phase A final check, each oracle α_o·T_o(a[..n_o])·eq(a[n_o..], 0).
	let contributions = relations
		.iter()
		.zip(n_vars)
		.zip(alphas)
		.map(|((relation, n), alpha)| {
			alpha * (relation.transparent)(&a[..n]) * eq_ind_zero(&a[n..])
		})
		.collect::<Vec<_>>();
	let mut contributions = contributions;
	if let Some(outer) = &outer {
		let log_dyn = holo.as_ref().expect("outer implies holo").vk.outer.log_dyn;
		contributions.push(public_summand_weight(&outer.z_dyn, log_dyn, &a) * deferred[2]);
	}
	if phase_a.eval != evaluate_univariate(&contributions, &phase_a.batch_coeff) {
		return Err(Error::PhaseA);
	}

	// Step 4b: the outer GKR's product checks, eval_0·eval_1 = s per layer.
	if let Some(layer) = gkr_failure {
		return Err(Error::OuterGkr { layer });
	}

	// Step 5a: the A′ final check, α′_o·eq(a[..n_o], a′[..n_o])·eq(a′[n_o..], 0) for T0 and T1,
	// α′_c·eq(z_c, a′) for the setup claims.
	let contributions = n_vars
		.iter()
		.zip(&alpha_primes)
		.map(|(&n, &alpha)| alpha * eq_ind(&a[..n], &a_prime[..n]) * eq_ind_zero(&a_prime[n..]))
		.chain(
			setup_claims
				.iter()
				.zip(&alpha_primes[2..])
				.map(|(claim, &alpha)| alpha * setup_weight(claim, &a_prime)),
		)
		.collect::<Vec<_>>();
	if a_prime_sumcheck.eval != evaluate_univariate(&contributions, &a_prime_sumcheck.batch_coeff) {
		return Err(Error::APrime);
	}

	// Step 5b: ϱ_j·(1 + r_j) = r_j and e0·e0inv = 1. A failing r_j = 1 or e0 = 0 fails here too.
	let (fold_hints, e0_inv) = hints.split_at(params.n_oracle_folds());
	for (round, (&hint, &r_j)) in (1..).zip(fold_hints.iter().zip(&r)) {
		if hint * (B128::ONE + r_j) != r_j {
			return Err(Error::FoldHint { round });
		}
	}
	let e0_inv = e0_inv[0];
	if e0 * e0_inv != B128::ONE {
		return Err(Error::E0Hint);
	}

	// Step 6: W(x) at both positions of each T0 coset, the first fold, then each F-tree fold.
	let points = Points::new(params.index_bits());
	let eps = e1 * e0_inv;
	let lift = params.t1_log_lift();
	let masked = |m: B128, w: B128| m + gamma * (m + w);
	// Setup row k's weight in W: eq(2 + c, r′)·κ_{c,k}/e0 for the oracle c that holds the row.
	let setup_row_weights = setup_claims
		.iter()
		.zip(&oracle_weights[2..])
		.flat_map(|(claim, &weight)| {
			claim
				.kappa
				.iter()
				.map(move |&kappa| weight * kappa * e0_inv)
		})
		.collect::<Vec<_>>();
	let n_setup_rows = setup_row_weights.len();
	let mut level: HashMap<usize, B128> = layout
		.t0_leaves
		.iter()
		.zip(&t0_leaves)
		.enumerate()
		.map(|(leaf_index, (&p, leaf))| {
			let z = (2 * p) >> lift;
			let t1 = &t1_leaves[layout
				.t1_leaves
				.binary_search(&z)
				.expect("every query opens its T1 position")]
			.values;
			let u1 = eps * masked(t1[0], t1[1]);
			let v = &leaf.values;
			let mut pair = [masked(v[0], v[1]) + u1, masked(v[2], v[3]) + u1];
			if n_setup_rows > 0 {
				let rows = &setup_values[leaf_index * 2 * n_setup_rows..][..2 * n_setup_rows];
				for (position, value) in pair.iter_mut().enumerate() {
					*value += rows[position * n_setup_rows..][..n_setup_rows]
						.iter()
						.zip(&setup_row_weights)
						.map(|(&r, &w)| r * w)
						.sum::<B128>();
				}
			}
			(p, e0 * fold_coset(&points, p, pair.to_vec(), &fold_hints[..1], &r[..1]))
		})
		.collect();
	let mut f_leaf_values = Vec::with_capacity(layout.f_trees.len());
	for (k, (tree, sent)) in layout.f_trees.iter().zip(&f_sent).enumerate() {
		let start = params.tree_shift(k + 1);
		let challenges = start..start + tree.arity;
		let leaves = assemble_leaves(tree, sent, &level);
		level = tree
			.leaves
			.iter()
			.zip(&leaves)
			.map(|(&leaf, values)| {
				let value = fold_coset(
					&points,
					leaf,
					values.clone(),
					&fold_hints[challenges.clone()],
					&r[challenges.clone()],
				);
				(leaf, value)
			})
			.collect();
		f_leaf_values.push(leaves);
	}

	// Step 7: the multiproofs, T0, T1, F_1, …, F_K.
	let t0_digests = t0_leaves
		.iter()
		.map(|leaf| salted_leaf_digest::<HZ>(&leaf.salt, &leaf.values));
	check_root::<HZ>(Tree::T0, &layout.t0_leaves, t0_depth, t0_digests, &t0_siblings, &roots[0])?;
	let t1_digests = t1_leaves
		.iter()
		.map(|leaf| salted_leaf_digest::<HZ>(&leaf.salt, &leaf.values));
	check_root::<HZ>(Tree::T1, &layout.t1_leaves, t1_depth, t1_digests, &t1_siblings, &roots[1])?;
	for (k, ((tree, leaves), siblings)) in layout
		.f_trees
		.iter()
		.zip(&f_leaf_values)
		.zip(&f_siblings)
		.enumerate()
	{
		let digests = leaves.iter().map(|values| leaf_digest::<HF>(values));
		check_root::<HZ>(
			Tree::F(k + 1),
			&tree.leaves,
			params.tree_depth(k + 1),
			digests,
			siblings,
			&f_roots[k],
		)?;
	}
	if let Some(holo) = &holo {
		let leaf_len = 2 * holo.vk.n_rows();
		let mut siblings = setup_siblings.iter().cloned();
		let caps = multiproof_cap(
			&layout.t0_leaves,
			t0_depth,
			params.profile().log_setup_cap(),
			setup_values.chunks_exact(leaf_len).map(leaf_digest::<HF>),
			|_, _| {
				siblings
					.next()
					.expect("the advice holds the multiproof's sibling count")
			},
			node_digest::<HZ>,
		);
		if caps
			.iter()
			.any(|(index, node)| *node != holo.vk.cap[*index])
		{
			return Err(Error::Multiproof(Tree::S));
		}
	}

	// Step 8: the batched terminal check over all q queries in sampled order.
	let n_folds = params.n_oracle_folds();
	let x = indices
		.iter()
		.map(|&idx| idx >> n_folds)
		.collect::<Vec<_>>();
	let y = x.iter().map(|x| level[x]).collect::<Vec<_>>();
	let gamma_powers = powers(gamma_t, params.profile().n_queries() + 1);
	let mut terminal_sum = y
		.iter()
		.zip(&gamma_powers)
		.map(|(&y, &power)| y * power)
		.sum::<B128>()
		+ gamma_powers[params.profile().n_queries()] * sum;
	let mut folded_message = terminal;
	let r_final = &r[n_folds..];
	let kernel_at = |rho: &[B128]| -> B128 {
		let queries = x
			.iter()
			.zip(&gamma_powers)
			.map(|(&x, &power)| {
				let w = points.terminal_coords(x);
				power
					* rho
						.iter()
						.zip(w)
						.map(|(&rho_b, w_b)| B128::ONE + rho_b + w_b)
						.product::<B128>()
			})
			.sum::<B128>();
		let value = rho
			.iter()
			.zip(r_final)
			.map(|(&rho_b, &r_b)| B128::ONE + rho_b * (B128::ONE + r_b))
			.product::<B128>();
		queries + gamma_powers[params.profile().n_queries()] * value
	};
	let mut rho = Vec::with_capacity(LOG_TERMINAL_DIM);
	for (coeffs, challenge) in terminal_rounds {
		terminal_sum = RoundProof(RoundCoeffs(coeffs))
			.recover(terminal_sum)
			.evaluate(&challenge);
		folded_message = folded_message
			.as_chunks::<2>()
			.0
			.iter()
			.map(|&[c0, c1]| c0 + challenge * c1)
			.collect();
		rho.push(challenge);
	}
	if terminal_sum != folded_message[0] * kernel_at(&rho) {
		return Err(Error::Terminal);
	}
	Ok(())
}

fn sample<C: Challenger>(transcript: &mut VerifierTranscript<C>) -> B128 {
	CanSample::sample(transcript)
}

/// Checks one proof of work and names its site on failure. The nonce's range is a decode rule
/// (check `1a`), so it is checked before the work (2.s), in check order.
fn grind<C: Challenger>(
	transcript: &mut VerifierTranscript<C>,
	site: GrindSite,
	bits: usize,
) -> Result<(), Error> {
	let nonce = transcript.message().read::<u64>()?;
	if nonce >> NONCE_BITS != 0 {
		return Err(Error::NonceOverflow { site, nonce });
	}
	transcript
		.verify_grind_sample(bits)
		.map_err(|source| Error::Grind { site, source })
}

fn read_salted_leaves<B: Buf>(
	advice: &mut TranscriptReader<'_, B>,
	n_leaves: usize,
	leaf_len: usize,
) -> Result<Vec<SaltedLeaf>, Error> {
	(0..n_leaves)
		.map(|_| {
			let mut salt = [0u8; 16];
			advice.read_bytes(&mut salt)?;
			let values = advice.read_scalar_slice::<B128>(leaf_len)?;
			Ok(SaltedLeaf { salt, values })
		})
		.collect()
}

/// Rebuilds each opened F-tree leaf from the values folded at the level below (`computed`) and
/// the values the proof sends, in leaf and offset order.
fn assemble_leaves(
	tree: &FTreeLayout,
	sent: &[B128],
	computed: &HashMap<usize, B128>,
) -> Vec<Vec<B128>> {
	let mut sent = sent.iter();
	tree.leaves
		.iter()
		.map(|&leaf| {
			(0..1usize << tree.arity)
				.map(|offset| {
					let position = (leaf << tree.arity) | offset;
					computed.get(&position).copied().unwrap_or_else(|| {
						*sent
							.next()
							.expect("the advice holds one value per position not computed")
					})
				})
				.collect()
		})
		.collect()
}

/// Folds a coset of `2^a` values to one, in the one-multiplication form:
/// layer `ℓ`, pair `i` has twiddle `S(c << (a − ℓ)) + S(2i)`, and
/// `f′ = f_0 + (t + ϱ)(f_0 + f_1)`; the result is rescaled by `Π (1 + r)`.
fn fold_coset(
	points: &Points,
	coset: usize,
	mut values: Vec<B128>,
	hints: &[B128],
	challenges: &[B128],
) -> B128 {
	let arity = hints.len();
	debug_assert_eq!(values.len(), 1 << arity);
	for (layer, &hint) in hints.iter().enumerate() {
		let base = points.s(coset << (arity - layer));
		for i in 0..1usize << (arity - 1 - layer) {
			let twiddle = base + points.s(2 * i);
			let (f0, f1) = (values[2 * i], values[2 * i + 1]);
			values[i] = f0 + (twiddle + hint) * (f0 + f1);
		}
	}
	values[0] * challenges.iter().map(|&r| B128::ONE + r).product::<B128>()
}

fn check_root<H: HashSuite>(
	tree: Tree,
	leaves: &[usize],
	depth: usize,
	digests: impl Iterator<Item = Output<H::LeafHash>>,
	siblings: &[Output<H::LeafHash>],
	root: &Output<H::LeafHash>,
) -> Result<(), Error> {
	let mut siblings = siblings.iter().cloned();
	let computed = multiproof_root(
		leaves,
		depth,
		digests,
		|_, _| {
			siblings
				.next()
				.expect("the advice holds the multiproof's sibling count")
		},
		node_digest::<H>,
	);
	if computed != *root {
		return Err(Error::Multiproof(tree));
	}
	Ok(())
}

fn powers(base: B128, n: usize) -> Vec<B128> {
	std::iter::successors(Some(B128::ONE), |&power| Some(power * base))
		.take(n)
		.collect()
}
