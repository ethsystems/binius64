// Copyright 2026 The Binius Developers

//! The holography hooks of the opening, prover side: the public
//! summand in Phase A, the deferred values, the outer GKR (streamed by `binius_holo_prover`), the
//! setup oracles in A′ and in the combined word, and the setup leaves at the query positions.

use std::{cell::RefCell, rc::Rc};

use binius_field::Ghash128b as B128;
use binius_iop::pcs::holo::OuterParams;

use super::encode::StreamedWord;

/// The setup of a VK as the prover holds it: the `m` row messages in
/// setup order `[inner m_in | outer m_out | constants 1]`, the `2^R` coset subtree roots of the
/// setup tree (level `D0 − 1`), and the outer term addresses of the outer GKR.
pub struct SetupOracle<'a, D> {
	pub rows: &'a [StreamedWord],
	pub coset_roots: &'a [D],
	pub m_in: usize,
	pub m_out: usize,
	pub outer_addresses: &'a [u64],
	pub outer: OuterParams,
}

/// What the wrapper's proof hands the opening: the inner setup claim and the outer instance
/// with the dense transparents of the deferred relations and the public summand.
#[derive(Debug, Default)]
pub struct HoloProverState {
	/// `S_in`: `P̃_in(point) = eval`.
	pub inner: Option<(Vec<B128>, B128)>,
	pub outer: Option<OuterProverInstance>,
}

/// The outer IronSpartan values the opening reads.
#[derive(Debug, Clone)]
pub struct OuterProverInstance {
	pub r_x: Vec<B128>,
	pub o: [B128; 2],
	pub k_c: B128,
	pub p: B128,
	/// The public vector `z_dyn` and the transparent `u_dyn`, both `2^ℓdyn` (zero-padded).
	pub z_dyn: Vec<B128>,
	pub u_dyn: Vec<B128>,
	/// The deferred transparents of z_pre and z_wit, `2^ℓpre` and `2^ℓpriv`.
	pub u_pre: Vec<B128>,
	pub u_priv: Vec<B128>,
}

/// The shared handle the wrapper and the opening hold.
pub type SharedHoloProverState = Rc<RefCell<HoloProverState>>;
