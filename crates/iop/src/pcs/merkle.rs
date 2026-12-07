// Copyright 2026 The Binius Developers

//! Leaf hashes and the deduplicated multiproof walk
//! at cap height 0.

use binius_field::Ghash128b as B128;
use binius_hash::{CompressionFunction, HashSuite};
use binius_utils::SerializeBytes;
use digest::{Digest, Output, OutputSizeUser};

/// The digest length of a suite's leaf hash, as a type: the salted and the unsalted suite of one
/// opening must agree on it.
pub type DigestSize<H> = <<H as HashSuite>::LeafHash as OutputSizeUser>::OutputSize;

/// The 16 bytes an element has on the transcript and in a leaf preimage: the `u128`, little-endian.
pub fn element_bytes(value: B128) -> [u8; 16] {
	let mut bytes = [0u8; 16];
	value
		.serialize(&mut bytes[..])
		.expect("an element serializes to exactly 16 bytes");
	bytes
}

/// The leaf digest of a T0 or T1 leaf: `LeafHash(salt ‖ values)`, the salt first.
///
/// With the Keccak suite's salted leaf hash this is `K256(0x00 ‖ salt ‖ rev16(values))[0..26]`.
pub fn salted_leaf_digest<H: HashSuite>(salt: &[u8; 16], values: &[B128]) -> Output<H::LeafHash> {
	let mut hasher = <H::LeafHash as Digest>::new();
	Digest::update(&mut hasher, salt);
	for &value in values {
		Digest::update(&mut hasher, element_bytes(value));
	}
	hasher.finalize()
}

/// The leaf digest of an F-tree leaf: `LeafHash(values)`.
pub fn leaf_digest<H: HashSuite>(values: &[B128]) -> Output<H::LeafHash> {
	let mut hasher = <H::LeafHash as Digest>::new();
	for &value in values {
		Digest::update(&mut hasher, element_bytes(value));
	}
	hasher.finalize()
}

/// The inner node over two children.
pub fn node_digest<H: HashSuite>(
	left: Output<H::LeafHash>,
	right: Output<H::LeafHash>,
) -> Output<H::LeafHash> {
	H::Compression::default().compress([left, right])
}

/// Climbs from a sorted set of leaves of a depth-`depth` tree to its root.
///
/// `leaves` yields one leaf digest per index of `indices`, in the same order. When the climb needs
/// a node that no earlier leaf produced, it calls `sibling(level, index)` for the node at that
/// level (0 for the leaves) and index. The calls come in the order the multiproof stores siblings,
/// which is the order a verifier reads them back. A node over two climbed children is formed from
/// the stack, not from a sibling. Returns the root the climb reaches.
///
/// ## Preconditions
///
/// * `indices` is non-empty and strictly increasing, and every index is below `2^depth`.
pub fn multiproof_root<D>(
	indices: &[usize],
	depth: usize,
	leaves: impl IntoIterator<Item = D>,
	mut sibling: impl FnMut(usize, usize) -> D,
	mut node: impl FnMut(D, D) -> D,
) -> D {
	assert!(!indices.is_empty(), "precondition: a multiproof opens at least one leaf");
	assert!(
		indices.windows(2).all(|pair| pair[0] < pair[1]),
		"precondition: leaf indices must be strictly increasing"
	);
	assert!(
		indices.last().is_some_and(|&last| last >> depth == 0),
		"precondition: leaf indices must be below 2^depth"
	);

	let mut leaves = leaves.into_iter();
	// Entries (level, digest) of subtrees climbed by earlier leaves, deepest on top.
	let mut stack: Vec<(usize, D)> = Vec::with_capacity(depth);
	for (k, &leaf) in indices.iter().enumerate() {
		let mut cur = leaves
			.next()
			.expect("precondition: one leaf digest per index");
		// A leaf climbs to the level where its path meets the next leaf's, or to the root.
		let top = indices
			.get(k + 1)
			.map_or(depth, |&next| (usize::BITS - (leaf ^ next).leading_zeros()) as usize - 1);
		let mut index = leaf;
		for level in 0..top {
			cur = if index & 1 == 1 && stack.last().is_some_and(|(at, _)| *at == level) {
				let (_, left) = stack.pop().expect("the stack top was just inspected");
				node(left, cur)
			} else if index & 1 == 0 {
				node(cur, sibling(level, index ^ 1))
			} else {
				node(sibling(level, index ^ 1), cur)
			};
			index >>= 1;
		}
		if k + 1 == indices.len() {
			debug_assert!(stack.is_empty(), "the last leaf consumes every climbed subtree");
			return cur;
		}
		stack.push((top, cur));
	}
	unreachable!("the loop returns at the last leaf")
}

/// The walk with a cap of `2^log_cap` nodes at level `depth − log_cap`: the
/// leaves under one cap node are consecutive in `indices` and climb to that node alone, so each
/// group is a cap-0 walk of depth `depth − log_cap`. Returns `(cap index, node)` per group, in
/// order; `sibling(level, index)` gets the global index at that level, called in stream order.
///
/// ## Preconditions
///
/// * As [`multiproof_root`], and `log_cap <= depth`.
pub fn multiproof_cap<D>(
	indices: &[usize],
	depth: usize,
	log_cap: usize,
	leaves: impl IntoIterator<Item = D>,
	mut sibling: impl FnMut(usize, usize) -> D,
	mut node: impl FnMut(D, D) -> D,
) -> Vec<(usize, D)> {
	assert!(log_cap <= depth, "precondition: the cap is a level of the tree");
	let sub_depth = depth - log_cap;
	let mut leaves = leaves.into_iter();
	let mut out = Vec::new();
	for group in indices.chunk_by(|a, b| a >> sub_depth == b >> sub_depth) {
		let cap_index = group[0] >> sub_depth;
		let local = group
			.iter()
			.map(|&leaf| leaf & ((1 << sub_depth) - 1))
			.collect::<Vec<_>>();
		let root = multiproof_root(
			&local,
			sub_depth,
			leaves.by_ref().take(group.len()),
			|level, index| sibling(level, (cap_index << (sub_depth - level)) | index),
			&mut node,
		);
		out.push((cap_index, root));
	}
	out
}

/// The number of siblings the multiproof of `indices` in a depth-`depth` tree stores.
pub fn multiproof_len(indices: &[usize], depth: usize) -> usize {
	let mut n_siblings = 0;
	multiproof_root(
		indices,
		depth,
		indices.iter().map(|_| ()),
		|_, _| n_siblings += 1,
		|(), ()| (),
	);
	n_siblings
}

/// The number of siblings the capped multiproof of [`multiproof_cap`] stores.
pub fn multiproof_cap_len(indices: &[usize], depth: usize, log_cap: usize) -> usize {
	let mut n_siblings = 0;
	multiproof_cap(
		indices,
		depth,
		log_cap,
		indices.iter().map(|_| ()),
		|_, _| n_siblings += 1,
		|(), ()| (),
	);
	n_siblings
}
