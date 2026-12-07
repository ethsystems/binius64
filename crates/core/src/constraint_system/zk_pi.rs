// Copyright 2026 The Binius Developers

//! Placement of the hidden words in the committed trace π, and π's ZK fill.
//! The layout is chosen by [`prepare`].
//!
//! π has `2^ℓπ` elements of two words each. Its fill sits at the elements `rev_ℓπ(j)`,
//! `j <= q` (`q` FRI queries), and the OTP key of the trace target at one more element `u*`.
//!
//! - **Layout-H** (`ℓπ = ℓsw - 1`): element `p` packs words `2p, 2p + 1`. [`prepare`] relabels the
//!   private words so that no constraint names a word of a reserved element, and makes every one of
//!   the `2^ℓsw` word slots a private value; `u* = 2^ℓπ - 1`.
//! - **Layout-I** (`ℓπ = ℓsw`): element `2p + 1` packs words `2p, 2p + 1`; the even elements hold
//!   the fill (every fill element is even) and zeros elsewhere; `u* = 2^ℓπ - 2`.

use binius_utils::zk_fill::{fill_positions, nth_free};

use super::{ConstraintSystem, InoutSegment, ValueIndex, ValueSegment, ValueVec};
use crate::{error::ConstraintSystemError, word::Word};

/// How the hidden words are placed in the committed trace π.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiLayout {
	/// Layout-H: element `p` packs words `2p, 2p + 1`; the fill takes relabelled-around word slots.
	H,
	/// Layout-I: element `2p + 1` packs words `2p, 2p + 1`; the fill takes even elements.
	I,
}

impl PiLayout {
	/// The variables π has beyond `log_segment_words - 1`: the parity bit of Layout-I.
	pub const fn parity_vars(self) -> usize {
		match self {
			Self::H => 0,
			Self::I => 1,
		}
	}
}

/// The smallest `log_segment_words` at which both layouts are defined for `n_queries` queries.
///
/// Layout-I needs `q + 2` even elements and `u*` outside the fill, so `q + 2 <= 2^(ℓsw - 1)`.
/// It is at least 6, which is exact for `q <= 15`.
pub const fn min_log_segment_words(n_queries: usize) -> usize {
	let need = (n_queries + 2).next_power_of_two().ilog2() as usize + 1;
	if need > 6 { need } else { 6 }
}

/// π's fill: where it sits for a prepared constraint system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PiFill {
	layout: PiLayout,
	log_pi: usize,
	n_fill: usize,
}

impl PiFill {
	/// The fill of a prepared constraint system's π for `n_queries` queries.
	pub const fn new(cs: &ConstraintSystem, layout: PiLayout, n_queries: usize) -> Self {
		Self {
			layout,
			log_pi: cs.log_segment_words(InoutSegment::Public) - 1 + layout.parity_vars(),
			n_fill: n_queries + 1,
		}
	}

	pub const fn layout(&self) -> PiLayout {
		self.layout
	}

	/// `ℓπ`, the number of variables of π.
	pub const fn log_pi(&self) -> usize {
		self.log_pi
	}

	/// The fill elements `rev_ℓπ(j)`, `j = 0..=q`, in `j` order.
	pub fn fill_elements(&self) -> Vec<usize> {
		fill_positions(self.log_pi, self.n_fill)
	}

	/// `u*`, the element holding the OTP key of the trace target.
	pub const fn key_element(&self) -> usize {
		match self.layout {
			PiLayout::H => (1 << self.log_pi) - 1,
			PiLayout::I => (1 << self.log_pi) - 2,
		}
	}

	/// The word slots of the reserved elements, sorted: in Layout-H, the slots no constraint may
	/// name; empty in Layout-I, whose reserved elements hold no word.
	fn reserved_words(&self) -> Vec<usize> {
		if self.layout == PiLayout::I {
			return Vec::new();
		}
		let mut elements = self.fill_elements();
		elements.push(self.key_element());
		elements.sort_unstable();
		elements.iter().flat_map(|&e| [2 * e, 2 * e + 1]).collect()
	}
}

/// Maps a constraint system's witness onto the system [`prepare`] returned for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZkTrace {
	fill: PiFill,
	n_private_in: usize,
	n_private_out: usize,
}

/// Pads and relabels a constraint system for the hiding trace π, choosing its layout.
///
/// 1. Padding first: if `ℓsw` is below [`min_log_segment_words`], unreferenced zero words
///    are appended to the private segment until it is reached.
/// 2. Layout-H if `ceil(n_w / 2) + q + 2 <= 2^(ℓsw - 1)` (`n_w` private words after padding): every
///    private word index moves to the next slot not of a reserved element, in order, and the
///    private segment becomes all `2^ℓsw` slots. Otherwise Layout-I, with no relabel.
///
/// `ℓsw` and the wiring of every constraint are unchanged except for the index renaming.
pub fn prepare(cs: ConstraintSystem, n_queries: usize) -> (ConstraintSystem, ZkTrace) {
	let n_private_in = cs.n_private;
	let mut out = cs;
	let min_lsw = min_log_segment_words(n_queries);
	if out.log_segment_words(InoutSegment::Public) < min_lsw {
		out.n_private = (1 << (min_lsw - 1)) + 1;
	}
	let log_segment_words = out.log_segment_words(InoutSegment::Public);
	let fits_h = out.n_private.div_ceil(2) + n_queries + 2 <= 1 << (log_segment_words - 1);
	let layout = if fits_h { PiLayout::H } else { PiLayout::I };
	let fill = PiFill::new(&out, layout, n_queries);

	if layout == PiLayout::H {
		let reserved = fill.reserved_words();
		let operands = out
			.zero_constraints
			.iter_mut()
			.flat_map(|c| c.0.iter_mut())
			.chain(out.and_constraints.iter_mut().flat_map(|c| c.0.iter_mut()))
			.chain(out.imul_constraints.iter_mut().flat_map(|c| c.0.iter_mut()))
			.chain(out.bmul_constraints.iter_mut().flat_map(|c| c.0.iter_mut()));
		for term in operands.flatten() {
			if term.value_index.segment() == ValueSegment::Private {
				let slot = nth_free(&reserved, term.value_index.index() as usize);
				term.value_index = ValueIndex::private(slot as u32);
			}
		}
		out.n_private = 1 << log_segment_words;
	}

	let trace = ZkTrace {
		fill,
		n_private_in,
		n_private_out: out.n_private,
	};
	(out, trace)
}

/// Checks that a constraint system is laid out for `layout` at `n_queries` queries: `ℓsw` is at
/// least [`min_log_segment_words`], and in Layout-H the private segment spans all `2^ℓsw` slots and
/// no constraint names a word of a reserved element.
pub fn check(
	cs: &ConstraintSystem,
	layout: PiLayout,
	n_queries: usize,
) -> Result<(), ConstraintSystemError> {
	let log_segment_words = cs.log_segment_words(InoutSegment::Public);
	if log_segment_words < min_log_segment_words(n_queries) {
		return Err(ConstraintSystemError::ZkLayout("the hidden segment is not padded"));
	}
	if layout == PiLayout::H {
		if cs.n_private != 1 << log_segment_words {
			return Err(ConstraintSystemError::ZkLayout(
				"a Layout-H private segment must span every word slot",
			));
		}
		let reserved = PiFill::new(cs, layout, n_queries).reserved_words();
		let names_reserved = cs
			.zero_constraints
			.iter()
			.flat_map(|c| c.0.iter())
			.chain(cs.and_constraints.iter().flat_map(|c| c.0.iter()))
			.chain(cs.imul_constraints.iter().flat_map(|c| c.0.iter()))
			.chain(cs.bmul_constraints.iter().flat_map(|c| c.0.iter()))
			.flatten()
			.any(|term| {
				term.value_index.segment() == ValueSegment::Private
					&& reserved
						.binary_search(&(term.value_index.index() as usize))
						.is_ok()
			});
		if names_reserved {
			return Err(ConstraintSystemError::ZkLayout(
				"a constraint names a word of a reserved π element",
			));
		}
	}
	Ok(())
}

impl ZkTrace {
	/// The trace of a system that [`prepare`] returned for an input system of `n_private_in`
	/// private values: the parts a serialized verifier stores.
	///
	/// # Errors
	///
	/// Returns [`ConstraintSystemError::ZkLayout`] when `prepared` fails [`check`] (which also
	/// bounds `ℓsw` below, before any arithmetic on it), or when `n_private_in` input words do not
	/// fit in the prepared private segment outside π's reserved word slots.
	pub fn from_prepared(
		prepared: &ConstraintSystem,
		layout: PiLayout,
		n_queries: usize,
		n_private_in: usize,
	) -> Result<Self, ConstraintSystemError> {
		check(prepared, layout, n_queries)?;
		let fill = PiFill::new(prepared, layout, n_queries);
		let free_slots = prepared
			.n_private
			.checked_sub(fill.reserved_words().len())
			.ok_or(ConstraintSystemError::ZkLayout(
				"π's reserved slots exceed the private segment",
			))?;
		if n_private_in > free_slots {
			return Err(ConstraintSystemError::ZkLayout(
				"the input private words exceed the free slots of the prepared segment",
			));
		}
		Ok(Self {
			fill,
			n_private_in,
			n_private_out: prepared.n_private,
		})
	}

	/// The number of private values of the input system.
	pub const fn n_private_in(&self) -> usize {
		self.n_private_in
	}

	pub const fn fill(&self) -> &PiFill {
		&self.fill
	}

	pub const fn layout(&self) -> PiLayout {
		self.fill.layout
	}

	/// Moves a witness of the input constraint system to the prepared one. The reserved and padding
	/// slots are zero; the prover writes π's fill.
	///
	/// # Panics
	///
	/// Panics if `values` does not hold the input system's private values.
	pub fn map_value_vec(&self, values: &ValueVec) -> ValueVec {
		let private = values.non_public();
		assert_eq!(private.len(), self.n_private_in, "the witness must match the input system");
		let mut out = vec![Word::ZERO; self.n_private_out];
		let reserved = self.fill.reserved_words();
		let mut reserved = reserved.iter().peekable();
		let mut slot = 0;
		for &word in private {
			while reserved.next_if_eq(&&slot).is_some() {
				slot += 1;
			}
			out[slot] = word;
			slot += 1;
		}
		let n_const = values.public().len() - values.inout().len();
		ValueVec::new_from_data(n_const, values.public(), &out)
	}
}
