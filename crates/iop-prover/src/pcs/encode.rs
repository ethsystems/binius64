// Copyright 2026 The Binius Developers

//! Streaming encoder and committer.
//!
//! A word of `2^(log_dim + R)` positions is never materialized. It is encoded one NTT coset of
//! `2^log_dim` positions at a time: the coset is one block of the full transform, so the upstream
//! NTT runs on it alone. Each coset's leaves hash into a subtree root; the tree keeps only the
//! `2^R` subtree roots and the levels above them. Opening a leaf encodes its coset again.

use std::{collections::BTreeMap, ops::Deref};

use binius_field::Ghash128b as B128;
use binius_hash::HashSuite;
use binius_iop::pcs::merkle::{leaf_digest, multiproof_root, node_digest, salted_leaf_digest};
use binius_math::{
	FieldSliceMut,
	bit_reverse::reverse_bits,
	ntt::{NeighborsLastSingleThread, domain_context::GaoMateerOnTheFly},
};
use binius_utils::rayon::prelude::*;
use digest::Output;
use zeroize::Zeroize;

use crate::prover_rand::ProverRand;

/// Field elements wiped on drop: a word's rows (message and mask ω), a coset of its codeword, a
/// masked or folded message. Upstream buffers they are copied into (the sumcheck and MLE-check
/// provers' `FieldBuffer`s) are not wiped.
pub(crate) struct Wiped(pub(crate) Vec<B128>);

impl Deref for Wiped {
	type Target = Vec<B128>;

	fn deref(&self) -> &Vec<B128> {
		&self.0
	}
}

impl Drop for Wiped {
	fn drop(&mut self) {
		bytemuck::cast_slice_mut::<B128, u8>(&mut self.0).zeroize();
	}
}

/// The NTT every word is encoded with: the Gao–Mateer domain of `2^(D0 + R)` points, twiddles
/// computed on demand, so no table grows with the codeword.
pub type CosetNtt = NeighborsLastSingleThread<GaoMateerOnTheFly<B128>>;

/// A word to commit: `2^log_rows` messages of `2^log_dim` entries, encoded at rate `2^-R` and
/// interleaved, with a leaf per `2^log_leaf_positions` consecutive positions.
pub struct StreamedWord {
	/// Row-major: row `b` is `rows[b << log_dim..(b + 1) << log_dim]`.
	rows: Wiped,
	log_dim: usize,
	/// `R`: the codeword has `2^(log_dim + R)` positions in `2^R` cosets.
	log_inv_rate: usize,
	log_rows: usize,
	log_leaf_positions: usize,
	/// The ProverRand label of the leaf salts; `None` for an unsalted word.
	salt_label: Option<u8>,
}

impl StreamedWord {
	/// ## Preconditions
	///
	/// * `rows.len() == 2^(log_dim + log_rows)`
	/// * `log_leaf_positions <= log_dim`
	/// * a salted word has at least two leaves per coset (`log_leaf_positions < log_dim`): leaves
	///   `2k` and `2k + 1` take their salts from one ProverRand output
	pub fn new(
		rows: Vec<B128>,
		log_dim: usize,
		log_inv_rate: usize,
		log_rows: usize,
		log_leaf_positions: usize,
		salt_label: Option<u8>,
	) -> Self {
		assert_eq!(rows.len(), 1 << (log_dim + log_rows), "precondition: rows fill the word");
		assert!(log_leaf_positions <= log_dim, "precondition: a leaf fits in one coset");
		assert!(
			salt_label.is_none() || log_leaf_positions < log_dim,
			"precondition: a salted coset holds whole leaf pairs"
		);
		Self {
			rows: Wiped(rows),
			log_dim,
			log_inv_rate,
			log_rows,
			log_leaf_positions,
			salt_label,
		}
	}

	/// The rows, row-major.
	pub fn rows(&self) -> &[B128] {
		&self.rows
	}

	/// `log2` of the entries per row.
	pub const fn log_dim(&self) -> usize {
		self.log_dim
	}

	/// Merkle levels inside one coset: `log2` of the leaves per coset.
	pub const fn coset_depth(&self) -> usize {
		self.log_dim - self.log_leaf_positions
	}

	/// The depth of the whole tree.
	pub const fn depth(&self) -> usize {
		self.coset_depth() + self.log_inv_rate
	}

	/// Values per leaf.
	pub const fn leaf_len(&self) -> usize {
		1 << (self.log_leaf_positions + self.log_rows)
	}

	/// The interleaved codeword on positions `[coset·2^log_dim, (coset + 1)·2^log_dim)`, position
	/// major and row minor, as upstream `ReedSolomonCode::encode_batch` lays it out.
	pub fn encode_coset(&self, ntt: &CosetNtt, coset: usize) -> Vec<B128> {
		let log_len = self.log_dim + self.log_rows;
		let mut values = (0..1usize << log_len)
			.map(|i| self.rows[reverse_bits(i, log_len as u32)])
			.collect::<Vec<_>>();
		ntt.forward_transform_block(
			FieldSliceMut::from_slice(log_len, &mut values),
			self.log_inv_rate,
			coset,
			self.log_rows,
		);
		values
	}

	/// The salt of leaf `leaf`, if the word is salted.
	pub fn salt(&self, rand: &ProverRand, leaf: usize) -> Option<[u8; 16]> {
		self.salt_label.map(|label| rand.bytes(label, leaf as u64))
	}

	fn leaf_digests<H: HashSuite>(
		&self,
		rand: &ProverRand,
		coset: usize,
		values: &[B128],
	) -> Vec<Output<H::LeafHash>> {
		let leaf_len = self.leaf_len();
		let Some(label) = self.salt_label else {
			return values
				.chunks_exact(leaf_len)
				.map(leaf_digest::<H>)
				.collect();
		};
		// The salts of leaves 2k and 2k + 1 are the halves of o(label, k).
		let first_pair = (coset << self.coset_depth()) / 2;
		values
			.chunks_exact(2 * leaf_len)
			.enumerate()
			.flat_map(|(k, pair)| {
				let salts = rand.byte_pair(label, (first_pair + k) as u64);
				let (even, odd) = pair.split_at(leaf_len);
				let (salt_even, salt_odd) = salts.split_at(16);
				[
					salted_leaf_digest::<H>(salt_even.try_into().expect("16 bytes"), even),
					salted_leaf_digest::<H>(salt_odd.try_into().expect("16 bytes"), odd),
				]
			})
			.collect()
	}
}

/// The levels of a tree above its coset subtrees: `top[0]` holds the `2^R` subtree roots, the
/// last level the root.
pub struct StreamedTree<D> {
	top: Vec<Vec<D>>,
}

impl<D: Clone> StreamedTree<D> {
	/// The root.
	pub fn root(&self) -> D {
		self.top
			.last()
			.and_then(|level| level.first())
			.expect("a tree has a root")
			.clone()
	}
}

/// Commits a word coset by coset, in parallel over the cosets. `H` hashes the leaves; every tree
/// shares its compression.
pub fn commit<H: HashSuite>(
	word: &StreamedWord,
	ntt: &CosetNtt,
	rand: &ProverRand,
) -> StreamedTree<Output<H::LeafHash>> {
	let roots = (0..1usize << word.log_inv_rate)
		.into_par_iter()
		.map(|coset| {
			let values = Wiped(word.encode_coset(ntt, coset));
			let leaves = word.leaf_digests::<H>(rand, coset, &values);
			subtree_levels::<H>(leaves)
				.pop()
				.and_then(|mut root| root.pop())
				.expect("a subtree has a root")
		})
		.collect::<Vec<_>>();
	StreamedTree {
		top: subtree_levels::<H>(roots),
	}
}

/// The opened leaves of a word, in increasing leaf order, and the siblings of their multiproof in
/// the order the verifier reads them.
pub struct Opening<D> {
	pub salts: Vec<Option<[u8; 16]>>,
	pub values: Vec<Vec<B128>>,
	pub siblings: Vec<D>,
}

/// Opens the leaves `leaves` (increasing) of a committed word, encoding each coset they lie in
/// again.
pub fn open<H: HashSuite>(
	word: &StreamedWord,
	tree: &StreamedTree<Output<H::LeafHash>>,
	ntt: &CosetNtt,
	rand: &ProverRand,
	leaves: &[usize],
) -> Opening<Output<H::LeafHash>> {
	let coset_depth = word.coset_depth();
	let mask = (1usize << coset_depth) - 1;
	// Per opened coset: its codeword values and every level of its subtree.
	type Coset<D> = (Wiped, Vec<Vec<D>>);
	let cosets: BTreeMap<usize, Coset<Output<H::LeafHash>>> = leaves
		.iter()
		.map(|&leaf| leaf >> coset_depth)
		.collect::<std::collections::BTreeSet<_>>()
		.into_par_iter()
		.map(|coset| {
			let values = Wiped(word.encode_coset(ntt, coset));
			let levels = subtree_levels::<H>(word.leaf_digests::<H>(rand, coset, &values));
			(coset, (values, levels))
		})
		.collect();

	let leaf_len = word.leaf_len();
	let values = leaves
		.iter()
		.map(|&leaf| {
			let offset = (leaf & mask) * leaf_len;
			cosets[&(leaf >> coset_depth)].0[offset..offset + leaf_len].to_vec()
		})
		.collect();
	let salts = leaves.iter().map(|&leaf| word.salt(rand, leaf)).collect();

	let node = |level: usize, index: usize| {
		if level < coset_depth {
			let local = index & ((1usize << (coset_depth - level)) - 1);
			cosets[&(index >> (coset_depth - level))].1[level][local].clone()
		} else {
			tree.top[level - coset_depth][index].clone()
		}
	};
	let mut siblings = Vec::new();
	let root = multiproof_root(
		leaves,
		word.depth(),
		leaves.iter().map(|&leaf| node(0, leaf)),
		|level, index| {
			let sibling = node(level, index);
			siblings.push(sibling.clone());
			sibling
		},
		node_digest::<H>,
	);
	assert!(root == tree.root(), "the opened cosets encode to the committed tree");
	Opening {
		salts,
		values,
		siblings,
	}
}

/// Every level of the binary tree over `leaves`, from the leaves up to the root.
fn subtree_levels<H: HashSuite>(leaves: Vec<Output<H::LeafHash>>) -> Vec<Vec<Output<H::LeafHash>>> {
	assert!(leaves.len().is_power_of_two(), "precondition: a power-of-two leaf count");
	let mut levels = vec![leaves];
	while levels.last().expect("levels is non-empty").len() > 1 {
		let next = levels
			.last()
			.expect("levels is non-empty")
			.as_chunks::<2>()
			.0
			.iter()
			.map(|[left, right]| node_digest::<H>(left.clone(), right.clone()))
			.collect();
		levels.push(next);
	}
	levels
}
