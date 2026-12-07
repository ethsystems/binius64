// Copyright 2026 The Binius Developers

//! What a set of query indices opens in each tree.

use binius_field::Ghash128b as B128;
use binius_math::ntt::{DomainContext, domain_context::GaoMateerOnTheFly};

use super::params::{LOG_TERMINAL_DIM, PcsParams};

/// The domain points `S(n) = Σ_t n_t·β_t` over the Gao–Mateer basis.
///
/// The basis is nested, so one table serves every level of every codeword.
#[derive(Debug, Clone)]
pub struct Points {
	basis: Vec<B128>,
}

impl Points {
	/// The points of a domain of `2^log_len` positions.
	pub fn new(log_len: usize) -> Self {
		Self {
			basis: GaoMateerOnTheFly::<B128>::generate(log_len)
				.subspace(log_len)
				.basis()
				.to_vec(),
		}
	}

	/// `S(n)`: the XOR of `β_t` over the set bits `t` of `n`.
	///
	/// ## Preconditions
	///
	/// * `n < 2^log_len`
	pub fn s(&self, n: usize) -> B128 {
		assert!(n >> self.basis.len() == 0, "precondition: n must lie in the domain");
		self.basis
			.iter()
			.enumerate()
			.filter(|&(t, _)| (n >> t) & 1 == 1)
			.map(|(_, &beta)| beta)
			.sum()
	}

	/// `w_b = S(x >> b)` for `b < 7`: the terminal-domain coordinates of terminal index `x`.
	///
	pub fn terminal_coords(&self, x: usize) -> [B128; LOG_TERMINAL_DIM] {
		std::array::from_fn(|b| self.s(x >> b))
	}
}

/// The leaves an F-tree opens and the positions in it the verifier computes itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FTreeLayout {
	/// `a_k`: a leaf is a coset of `2^arity` positions.
	pub arity: usize,
	/// The opened leaves, increasing.
	pub leaves: Vec<usize>,
	/// The positions some query reaches, increasing. Their values are folded from the level
	/// below, so the proof omits them.
	pub computed: Vec<usize>,
}

impl FTreeLayout {
	/// Whether the proof omits the value at `position`.
	pub fn is_computed(&self, position: usize) -> bool {
		self.computed.binary_search(&position).is_ok()
	}

	/// The offsets inside leaf `leaf` whose values the proof sends, increasing.
	pub fn sent_offsets(&self, leaf: usize) -> impl Iterator<Item = usize> + '_ {
		(0..1usize << self.arity)
			.filter(move |&offset| !self.is_computed((leaf << self.arity) | offset))
	}
}

/// The leaves every tree opens for one set of query indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryLayout {
	/// T0 leaves `idx >> 1`, increasing.
	pub t0_leaves: Vec<usize>,
	/// T1 positions `idx >> λ_1`, increasing.
	pub t1_leaves: Vec<usize>,
	/// F_1, …, F_K.
	pub f_trees: Vec<FTreeLayout>,
}

impl QueryLayout {
	/// The layout of the query indices `indices`, each below `2^(D0 + R)`.
	pub fn new(params: &PcsParams, indices: &[usize]) -> Self {
		let f_trees = params
			.fold_arities()
			.iter()
			.enumerate()
			.map(|(k, &arity)| {
				let shift = params.tree_shift(k + 1);
				FTreeLayout {
					arity,
					leaves: sorted_dedup(indices.iter().map(|&idx| idx >> (shift + arity))),
					computed: sorted_dedup(indices.iter().map(|&idx| idx >> shift)),
				}
			})
			.collect();
		Self {
			t0_leaves: sorted_dedup(indices.iter().map(|&idx| idx >> 1)),
			t1_leaves: sorted_dedup(indices.iter().map(|&idx| idx >> params.t1_log_lift())),
			f_trees,
		}
	}
}

fn sorted_dedup(values: impl Iterator<Item = usize>) -> Vec<usize> {
	let mut values = values.collect::<Vec<_>>();
	values.sort_unstable();
	values.dedup();
	values
}
