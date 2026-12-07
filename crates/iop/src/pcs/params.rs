// Copyright 2026 The Binius Developers

//! Fixed parameters and the VK rules of the opening.

/// A parameter profile of the opening: the rate `2^-R`, the query count `q`, the query grind
/// `g_q` and the commit grind rule. A VK names its profile by `R`; there are exactly two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
	/// `R = 10`, Johnson `m = 3`, `q = 14`, `g_q = ⌈100.05 − 14·4.7776⌉ = 34`.
	R10,
	/// `R = 6`, Johnson `m = 4`, `q = 27`, `g_q = ⌈100.05 − 27·2.8301⌉ = 24`.
	R6,
}

impl Profile {
	/// The profile of rate `2^-log_inv_rate`, if there is one.
	pub const fn from_log_inv_rate(log_inv_rate: usize) -> Option<Self> {
		match log_inv_rate {
			10 => Some(Self::R10),
			6 => Some(Self::R6),
			_ => None,
		}
	}

	/// `R`: the code rate is `2^-R` for every committed word.
	pub const fn log_inv_rate(self) -> usize {
		match self {
			Self::R10 => 10,
			Self::R6 => 6,
		}
	}

	/// `q`.
	pub const fn n_queries(self) -> usize {
		match self {
			Self::R10 => 14,
			Self::R6 => 27,
		}
	}

	/// `g_q`, on the 8-byte sampler.
	pub const fn query_grind_bits(self) -> usize {
		match self {
			Self::R10 => 34,
			Self::R6 => 24,
		}
	}

	/// `log2` of the setup tree's cap: the `2^R` coset subtree roots pair into `2^(R−1)` nodes at
	/// level `D0`.
	pub const fn log_setup_cap(self) -> usize {
		self.log_inv_rate() - 1
	}

	/// `g_γ = g_r′` at `D0`; `g_j` is this minus `j` (see [`commit_grind_bits`]).
	const fn batch_grind_bits(self, log_dim: usize) -> usize {
		match self {
			Self::R10 => log_dim + 6,
			Self::R6 => log_dim - 2,
		}
	}
}

/// A nonce is 5 bytes on calldata: it must be below `2^40`.
pub const NONCE_BITS: usize = 40;

/// The terminal message holds `2^7` coefficients.
pub const LOG_TERMINAL_DIM: usize = 7;

/// `r′` has three coordinates, one per bit of the oracle index `T0 = 0, T1 = 1, S_in = 2,
/// S_out = 3, S_const = 4`.
pub const LOG_N_ORACLE_SLOTS: usize = 3;

/// The `D0` rule below never gives less: the fold schedule needs `D0 − 8 ≥ 2`.
pub const MIN_LOG_DIM: usize = 10;

/// The VK caps (`ℓπ ≤ 21`, `τ ≤ 26`) bound `D0` by 22, and `D0 + R ≤ 32` (both profiles) keeps a
/// query index in the 4-byte sampler.
pub const MAX_LOG_DIM: usize = 22;

/// The `D0` rule: `D0 = max(10, max(ℓπ, n_pre) + 1, τ − 5,
/// D1 + 1, ℓM + 2)`.
///
/// `log_pi` is `ℓπ`, `log_precommit` is `n_pre` (T0 holds `[π ‖ z_pre]`), `log_terms` is the
/// inner wiring's `τ` (it keeps the inner setup rows at 16 or fewer), `t1_log_dim` is `D1` (the T1
/// lift `λ_1 = D0 − D1` is at least 1) and `log_mul_constraints` is the outer R1CS's `ℓM` (the
/// constants row of `ℓM + 2` variables is one row of `2^D0`). The result may exceed
/// [`MAX_LOG_DIM`]; [`PcsParams::new`] rejects such a `D0`.
pub fn log_dim_rule(
	log_pi: usize,
	log_precommit: usize,
	log_terms: usize,
	t1_log_dim: usize,
	log_mul_constraints: usize,
) -> usize {
	[
		MIN_LOG_DIM,
		log_pi.max(log_precommit) + 1,
		log_terms.saturating_sub(5),
		t1_log_dim + 1,
		log_mul_constraints + 2,
	]
	.into_iter()
	.max()
	.expect("the rule has five terms")
}

/// The fold arities `a_1, …, a_K` of the F-trees.
///
/// `K = ⌈(D0 − 8)/4⌉` arities sum to `D0 − 8`, as equal as possible, larger first. The arity
/// `a_0 = 1` of the T0 coset leaf is not part of the vector.
///
/// ## Preconditions
///
/// * `MIN_LOG_DIM <= log_dim <= MAX_LOG_DIM`
pub fn fold_arities(log_dim: usize) -> Vec<usize> {
	assert!((MIN_LOG_DIM..=MAX_LOG_DIM).contains(&log_dim), "precondition: D0 in [10, 22]");
	let total = log_dim - 8;
	let n_trees = total.div_ceil(4);
	(1..=n_trees)
		.map(|i| total / n_trees + usize::from(i <= total % n_trees))
		.collect()
}

/// The commit grinds `(g_γ = g_r′, [g_1, …, g_{D0−7}])` of `profile`
///
///
/// The rule is `g = ⌈100.05 − CA bits⌉` with the CA bits at the profile's rate and
/// Johnson multiplicity. At every `D0 ∈ [10, 22]` it equals `g_γ = g_r′ = b` and `g_j = b − j`,
/// with `b = D0 + 6` at R10 and `b = D0 − 2` at R6,
/// which is what this returns.
///
/// ## Preconditions
///
/// * `MIN_LOG_DIM <= log_dim <= MAX_LOG_DIM`
pub fn commit_grind_bits(profile: Profile, log_dim: usize) -> (usize, Vec<usize>) {
	assert!((MIN_LOG_DIM..=MAX_LOG_DIM).contains(&log_dim), "precondition: D0 in [10, 22]");
	let batch = profile.batch_grind_bits(log_dim);
	let folds = (1..=log_dim - LOG_TERMINAL_DIM)
		.map(|j| batch - j)
		.collect();
	(batch, folds)
}

/// The VK constants of one opening: dimensions, fold schedule and grind vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcsParams {
	profile: Profile,
	log_dim: usize,
	t1_log_dim: usize,
	fold_arities: Vec<usize>,
	batch_grind_bits: usize,
	fold_grind_bits: Vec<usize>,
	query_grind_bits: usize,
}

/// A dimension pair outside the rules of [`log_dim_rule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ParamsError {
	#[error("D0 = {0} is outside [10, 22]")]
	LogDim(usize),
	#[error("D1 = {t1_log_dim} must satisfy 1 <= D1 <= D0 - 1 = {}", log_dim - 1)]
	T1LogDim { log_dim: usize, t1_log_dim: usize },
	#[cfg(feature = "test-grinds")]
	#[error("a test grind vector needs D0 - 7 fold widths, each grind at most 32 bits")]
	TestGrinds,
}

impl PcsParams {
	/// The parameters for a VK of `profile` with T0 of `2^log_dim` and T1 of `2^t1_log_dim`
	/// entries.
	///
	/// `log_dim` is `D0` from [`log_dim_rule`] and `t1_log_dim` is `D1`. The rule's term `D1 + 1` makes
	/// the T1 lift `λ_1 = D0 − D1` at least 1, so the two positions of a T0 coset leaf share one
	/// T1 position.
	pub fn new(profile: Profile, log_dim: usize, t1_log_dim: usize) -> Result<Self, ParamsError> {
		if !(MIN_LOG_DIM..=MAX_LOG_DIM).contains(&log_dim) {
			return Err(ParamsError::LogDim(log_dim));
		}
		if t1_log_dim == 0 || t1_log_dim >= log_dim {
			return Err(ParamsError::T1LogDim {
				log_dim,
				t1_log_dim,
			});
		}
		let (batch_grind_bits, fold_grind_bits) = commit_grind_bits(profile, log_dim);
		Ok(Self {
			profile,
			log_dim,
			t1_log_dim,
			fold_arities: fold_arities(log_dim),
			batch_grind_bits,
			fold_grind_bits,
			query_grind_bits: profile.query_grind_bits(),
		})
	}

	/// The parameters of [`Self::new`] with the grind vector replaced: `g_γ = g_r′ = batch`,
	/// `g_j = folds[j − 1]`, `g_q = query`. Only for KATs, which must not pay the production
	/// grinds at test time; a verifier built from a VK uses [`Self::new`].
	#[cfg(feature = "test-grinds")]
	pub fn with_test_grinds(
		profile: Profile,
		log_dim: usize,
		t1_log_dim: usize,
		batch: usize,
		folds: Vec<usize>,
		query: usize,
	) -> Result<Self, ParamsError> {
		let mut params = Self::new(profile, log_dim, t1_log_dim)?;
		if folds.len() != params.n_oracle_folds()
			|| batch > 32
			|| query > 32
			|| folds.iter().any(|&g| g > 32)
		{
			return Err(ParamsError::TestGrinds);
		}
		params.batch_grind_bits = batch;
		params.fold_grind_bits = folds;
		params.query_grind_bits = query;
		Ok(params)
	}

	/// The profile: `R`, `q`, and the rule the grinds of [`Self::new`] follow.
	pub const fn profile(&self) -> Profile {
		self.profile
	}

	/// `D0`: the variables of T0, of Phase A, A′ and Phase B.
	pub const fn log_dim(&self) -> usize {
		self.log_dim
	}

	/// `D1`: the variables of T1.
	pub const fn t1_log_dim(&self) -> usize {
		self.t1_log_dim
	}

	/// `λ_1 = D0 − D1`: T1 position `z = idx >> λ_1`.
	pub const fn t1_log_lift(&self) -> usize {
		self.log_dim - self.t1_log_dim
	}

	/// The arities `a_1, …, a_K` of the F-trees.
	pub fn fold_arities(&self) -> &[usize] {
		&self.fold_arities
	}

	/// `D0 + R`: the bits of a query index into the combined codeword.
	pub const fn index_bits(&self) -> usize {
		self.log_dim + self.profile.log_inv_rate()
	}

	/// `D0 − 7`: the folds on prover oracles, each with a grind and a hint.
	pub const fn n_oracle_folds(&self) -> usize {
		self.log_dim - LOG_TERMINAL_DIM
	}

	/// The Phase B round `j` (from 1) that sends the terminal message: `D0 − 6`.
	pub const fn terminal_round(&self) -> usize {
		self.n_oracle_folds() + 1
	}

	/// `g_γ`, which equals `g_r′`.
	pub const fn batch_grind_bits(&self) -> usize {
		self.batch_grind_bits
	}

	/// `g_q`, the grind before the query indices.
	pub const fn query_grind_bits(&self) -> usize {
		self.query_grind_bits
	}

	/// `g_j` of Phase B round `j`, for `1 <= j <= D0 − 7`.
	pub fn fold_grind_bits(&self, round: usize) -> usize {
		self.fold_grind_bits[round - 1]
	}

	/// The Phase B round that sends the root of F_k (`k` from 1): `j = 1 + Σ_{i<k} a_i`, with
	/// `a_0 = 1`.
	pub fn commit_round(&self, tree: usize) -> usize {
		2 + self.fold_arities[..tree - 1].iter().sum::<usize>()
	}

	/// `Σ_{i<k} a_i` with `a_0 = 1`: F_k position of query `idx` is `idx >> shift`.
	pub fn tree_shift(&self, tree: usize) -> usize {
		1 + self.fold_arities[..tree - 1].iter().sum::<usize>()
	}

	/// The Merkle depth of F_k: its codeword has `2^(D0 + R − shift)` positions in cosets of
	/// `2^a_k`.
	pub fn tree_depth(&self, tree: usize) -> usize {
		self.index_bits() - self.tree_shift(tree) - self.fold_arities[tree - 1]
	}
}
