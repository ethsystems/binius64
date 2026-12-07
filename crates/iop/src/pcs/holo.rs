// Copyright 2026 The Binius Developers

//! The holography hooks of the opening,
//! verifier side: deferred transparents, the public summand in Phase A, the outer GKR between
//! Phase A and A′, and the three setup oracles `S_in`, `S_out`, `S_const` in A′, in the
//! `r′` tensor and at the query positions.

use std::{cell::RefCell, rc::Rc};

use binius_field::{Field, Ghash128b as B128};
use binius_ip::{
	MultilinearEvalClaim,
	channel::{Error as ChannelError, IPVerifierChannel},
	prodcheck,
	sumcheck::{self, SumcheckOutput},
};
use binius_math::multilinear::eq::{eq_ind, eq_ind_partial_eval_scalars};

/// Slots of an outer address: the product tree has depth 6.
pub const LOG_SLOTS: usize = 6;

/// The outer term table's VK constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OuterParams {
	/// `ℓM`: rows of the outer R1CS.
	pub log_rows: usize,
	/// `ℓpre`, `ℓpriv`, `ℓdyn`: the segments' column variables.
	pub log_pre: usize,
	pub log_priv: usize,
	pub log_dyn: usize,
	/// `ℓcol = max(ℓpre, ℓpriv, ℓdyn)`.
	pub log_col: usize,
	/// `n_out = ℓM + ℓcol + 5`.
	pub n_vars: usize,
	/// `τ_out`.
	pub log_terms: usize,
}

/// The VK constants of the setup oracles: the cap, the row counts and the outer table.
#[derive(Debug, Clone)]
pub struct SetupVk<D> {
	pub cap: Vec<D>,
	/// `m_in`, `m_out`; the constants row is the last of `m = m_in + m_out + 1`.
	pub m_in: usize,
	pub m_out: usize,
	pub outer: OuterParams,
}

impl<D> SetupVk<D> {
	/// `m = m_in + m_out + 1`.
	pub const fn n_rows(&self) -> usize {
		self.m_in + self.m_out + 1
	}
}

/// What the wrapper's verification hands the opening, filled while the proof is read: the inner
/// setup claim, the outer instance and, after Phase A, the deferred values.
#[derive(Debug, Default)]
pub struct HoloState {
	/// `S_in`: `P̃_in(point) = eval`, `point` of `τ − 1` coordinates.
	pub inner: Option<(Vec<B128>, B128)>,
	/// The outer IronSpartan instance the outer GKR and `S_const` read.
	pub outer: Option<OuterInstance>,
	/// `v_pre`, `v_priv`, `v_dyn`, read after α.
	pub deferred: Option<[B128; 3]>,
}

/// The outer IronSpartan values that the opening reads.
#[derive(Debug, Clone)]
pub struct OuterInstance {
	/// The MLE-check point `r_x`, `ℓM` coordinates.
	pub r_x: Vec<B128>,
	/// The operand batching point `o = (o_0, o_1)`.
	pub o: [B128; 2],
	/// `k_c = K̃(r_x, o)`.
	pub k_c: B128,
	/// The public summand's claim `p = ⟨z_dyn, u_dyn⟩` and its public vector `z_dyn`.
	pub p: B128,
	pub z_dyn: Vec<B128>,
}

/// The shared handle the wrapper and the opening hold.
pub type SharedHoloState = Rc<RefCell<HoloState>>;

/// The deferred value `k` (0 = `v_pre`, 1 = `v_priv`) as a transparent: the opening evaluates
/// transparents only at the Phase A point, where the deferred value is the transparent's value
/// itself.
pub fn deferred_transparent(
	state: &SharedHoloState,
	k: usize,
) -> crate::channel::TransparentEvalFn<B128> {
	let state = Rc::clone(state);
	Box::new(move |_point: &[B128]| {
		state
			.borrow()
			.deferred
			.expect("the deferred values are read after Phase A")[k]
	})
}

/// A setup claim `Σ_k κ_k·R̃_k(z) = eval` on the rows of one setup oracle, `z` of `D0`
/// coordinates.
#[derive(Debug, Clone)]
pub struct SetupClaim {
	pub z: Vec<B128>,
	pub kappa: Vec<B128>,
	pub eval: B128,
}

impl SetupClaim {
	/// A claim on the multilinear of `m` rows of `2^D0` (row `k` the high index): its first `D0`
	/// coordinates are `z` (zero-padded when shorter), the rest select the row
	/// (`κ_k = eq(rest, k)`, `k < m`).
	pub fn from_point(point: &[B128], d0: usize, m: usize, eval: B128) -> Self {
		let split = point.len().min(d0);
		let mut z = point[..split].to_vec();
		z.resize(d0, B128::ZERO);
		let kappa = eq_ind_partial_eval_scalars(&point[split..])
			.into_iter()
			.chain(std::iter::repeat(B128::ZERO))
			.take(m)
			.collect();
		Self { z, kappa, eval }
	}
}

/// A channel adapter that records failing `assert_zero` calls instead of returning them, so the
/// replay continues and the failure is reported at its place in check order
/// (check 4b.i, `i` the index of the assertion).
pub(crate) struct DeferredAsserts<'a, C> {
	pub(crate) channel: &'a mut C,
	pub(crate) n_asserts: usize,
	pub(crate) first_failure: Option<usize>,
}

impl<F: Field, C: IPVerifierChannel<F>> IPVerifierChannel<F> for DeferredAsserts<'_, C> {
	type Elem = C::Elem;

	fn recv_one(&mut self) -> Result<Self::Elem, ChannelError> {
		self.channel.recv_one()
	}

	fn sample(&mut self) -> Self::Elem {
		self.channel.sample()
	}

	fn observe_one(&mut self, val: F) -> Self::Elem {
		self.channel.observe_one(val)
	}

	fn assert_zero(&mut self, val: Self::Elem) -> Result<(), ChannelError> {
		let index = self.n_asserts;
		self.n_asserts += 1;
		if self.channel.assert_zero(val).is_err() && self.first_failure.is_none() {
			self.first_failure = Some(index);
		}
		Ok(())
	}
}

/// The outer GKR on the deferred values `v` at the Phase A point `a`.
///
/// Returns the `S_out` claim and the layer of the first failing product check (4b.i), if any.
pub(crate) fn verify_outer_gkr<C: IPVerifierChannel<B128, Elem = B128>>(
	params: &OuterParams,
	instance: &OuterInstance,
	a: &[B128],
	v: [B128; 3],
	d0: usize,
	m_out: usize,
	channel: &mut C,
) -> Result<(SetupClaim, Option<usize>), ChannelError> {
	// Segment batching, pre = 0, priv = 1, dyn = 2 (two bits, little-endian).
	let sigma = [channel.sample(), channel.sample()];
	let seg_weights = eq_ind_partial_eval_scalars(&sigma);
	let pad = |log_seg: usize| -> B128 {
		a[log_seg..params.log_col]
			.iter()
			.map(|&a_b| B128::ONE + a_b)
			.product()
	};
	let target = seg_weights[0] * pad(params.log_pre) * v[0]
		+ seg_weights[1] * pad(params.log_priv) * v[1]
		+ seg_weights[2] * pad(params.log_dyn) * v[2];

	// The sum over the 2^τ_out terms, then the product tree.
	let mut deferred = DeferredAsserts {
		channel,
		n_asserts: 0,
		first_failure: None,
	};
	let SumcheckOutput {
		eval,
		mut challenges,
	} = sumcheck::verify(params.log_terms, 1, target, &mut deferred)
		.map_err(|_| ChannelError::ProofEmpty)?;
	challenges.reverse();
	let MultilinearEvalClaim { eval, point } = prodcheck::verify(
		LOG_SLOTS,
		MultilinearEvalClaim {
			eval,
			point: challenges,
		},
		&mut deferred,
	)
	// With the assertions deferred, a short proof is the only error left.
	.map_err(|_| ChannelError::ProofEmpty)?;
	let failure = deferred.first_failure;

	let slots = outer_slots(params, &instance.r_x, &instance.o, a, sigma);
	let d_out = address_bits_eval(eval, &point, params.log_terms, &slots);
	Ok((SetupClaim::from_point(&point, d0, m_out, d_out), failure))
}

/// The outer GKR's slot point `p^out = (r_x, a[..ℓcol], σ, o)` in the address order of
/// the setup (the flag slot and the slots above it are 0).
pub fn outer_slots(
	params: &OuterParams,
	r_x: &[B128],
	o: &[B128; 2],
	a: &[B128],
	sigma: [B128; 2],
) -> Vec<B128> {
	r_x.iter()
		.chain(&a[..params.log_col])
		.chain(&sigma)
		.chain(o)
		.copied()
		.collect()
}

/// The claim on the address bits a product GKR leaves: `f̃(t*, β*) = eval` with
/// `f = 1 + p_β + a_β(t)` gives `D̃(t*, β*) = eval + 1 + Σ_β eq(β*, β)·p_β`.
pub fn address_bits_eval(eval: B128, point: &[B128], log_terms: usize, slots: &[B128]) -> B128 {
	let beta_weights = eq_ind_partial_eval_scalars(&point[log_terms..]);
	let slot_sum = beta_weights
		.iter()
		.zip(slots)
		.map(|(&weight, &p)| weight * p)
		.sum::<B128>();
	eval + B128::ONE + slot_sum
}

/// `S_const`'s claim: `K̃(r_x, o) = k_c` on the one constants row, `z = (r_x, o, 0…)`.
pub fn const_claim(instance: &OuterInstance, d0: usize) -> SetupClaim {
	const_claim_at(&instance.r_x, &instance.o, d0, instance.k_c)
}

/// [`const_claim`] from its parts.
pub fn const_claim_at(r_x: &[B128], o: &[B128; 2], d0: usize, k_c: B128) -> SetupClaim {
	let point = r_x.iter().chain(o).copied().collect::<Vec<_>>();
	SetupClaim::from_point(&point, d0, 1, k_c)
}

/// `z̃_dyn(a[..ℓdyn])·eq(a[ℓdyn..], 0)`: the public vector's part of the summand's final value.
pub(crate) fn public_summand_weight(z_dyn: &[B128], log_dyn: usize, a: &[B128]) -> B128 {
	let weights = eq_ind_partial_eval_scalars(&a[..log_dyn]);
	let zero = a[log_dyn..]
		.iter()
		.map(|&a_b| B128::ONE + a_b)
		.product::<B128>();
	zero * z_dyn
		.iter()
		.zip(&weights)
		.map(|(&z, &w)| z * w)
		.sum::<B128>()
}

/// `eq(z, a′)` for a setup claim's A′ term.
pub(crate) fn setup_weight(claim: &SetupClaim, a_prime: &[B128]) -> B128 {
	eq_ind(&claim.z, a_prime)
}
