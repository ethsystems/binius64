// Copyright 2026 The Binius Developers

//! Reserved positions of a committed ZK sub-block.
//!
//! A sub-block of `2^n` entries carries its uniform fill at the hypercube positions whose local
//! novel index is `0..n_fill`: position `rev_n(j)` for fill element `j`. Everything else the
//! sub-block holds is placed at the remaining positions, in order.

/// The fill positions of a sub-block of `2^log_len` entries, in fill-element order.
///
/// # Panics
///
/// Panics if `n_fill > 2^log_len`.
pub fn fill_positions(log_len: usize, n_fill: usize) -> Vec<usize> {
	assert!(n_fill <= 1 << log_len, "the fill must fit in the sub-block");
	(0..n_fill)
		.map(|j| j.reverse_bits().unbounded_shr(usize::BITS - log_len as u32))
		.collect()
}

/// The `n`-th position (zero-based) not in `reserved`, counting up from 0.
///
/// ## Preconditions
///
/// * `reserved` is sorted ascending with no repeats.
pub const fn nth_free(reserved: &[usize], n: usize) -> usize {
	// `reserved[i] - i` is non-decreasing; the answer skips exactly the entries with
	// `reserved[i] - i <= n`.
	let (mut lo, mut hi) = (0, reserved.len());
	while lo < hi {
		let mid = lo + (hi - lo) / 2;
		if reserved[mid] - mid <= n {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	n + lo
}
