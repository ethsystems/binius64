// Copyright 2026 The Binius Developers

//! The inner holography sub-argument.
//!
//! It replaces the native check of the wiring claim `w = W(r)`. The wiring terms form the sorted
//! address table `U` of the setup (padded to `2^τ` terms with `par` copies of
//! address 0 left over), so `w + par·eq(r, 0) = Σ_t Π_{β < 64} (1 + p_β + a_β(t))` with
//! `p = r` on the `n_I` address slots. The sum is reduced by a degree-1 sumcheck and a
//! depth-6 product GKR to a claim on the address bits `D_in`, which is packed by its low 7
//! variables into the setup polynomial `P_in` and reduced by a ring switch and the explicit
//! sumcheck of DP24 Construction 3.1 step 6 to the claim `P_in(q′) = e`. The PCS
//! opens that claim on the setup rows.
//!
//! It runs inside the ZK wrapper, after the inner verifier returns the wiring claim and before the
//! private outer oracle is received, so every message and challenge is an inout wire and every
//! check an outer R1CS row. The messages are public: they go through
//! [`PublicMessages`], which receives them in the clear.

use binius_field::{FieldOps, Ghash128b as B128};
use binius_ip::{
	MultilinearEvalClaim,
	channel::{Error as ChannelError, IPVerifierChannel},
	prodcheck,
	sumcheck::{self, SumcheckOutput},
};
use binius_math::multilinear::eq::eq_ind_partial_eval_scalars;

use crate::ring_switch;

/// Slots of an address: the product tree has depth 6.
pub const LOG_SLOTS: usize = 6;

/// Variables packed into one element of `P_in`.
pub const LOG_PACKING: usize = 7;

/// A channel adapter whose `recv_one` receives in the clear (`recv_public_claim`): the inner
/// holography messages are functions of the VK and the public transcript.
pub struct PublicMessages<'a, C>(pub &'a mut C);

impl<F, C> IPVerifierChannel<F> for PublicMessages<'_, C>
where
	F: binius_field::Field,
	C: IPVerifierChannel<F>,
{
	type Elem = C::Elem;

	fn recv_one(&mut self) -> Result<Self::Elem, ChannelError> {
		self.0.recv_public_claim()
	}

	fn recv_public_claim(&mut self) -> Result<Self::Elem, ChannelError> {
		self.0.recv_public_claim()
	}

	fn sample(&mut self) -> Self::Elem {
		self.0.sample()
	}

	fn observe_one(&mut self, val: F) -> Self::Elem {
		self.0.observe_one(val)
	}

	fn assert_zero(&mut self, val: Self::Elem) -> Result<(), ChannelError> {
		self.0.assert_zero(val)
	}
}

/// The VK constants of the inner sub-argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InnerParams {
	/// `τ = max(7, ⌈log2 T⌉)`.
	pub log_terms: usize,
	/// `par = (2^τ − T) mod 2`.
	pub parity: bool,
	/// `n_I`: the address width, `1 + log_len` of the hidden wiring segment.
	pub n_vars: usize,
}

/// The claim handed to the setup oracle `S_in`: `P̃_in(point) = eval`, `point` with `τ − 1`
/// coordinates in point order.
#[derive(Debug, Clone)]
pub struct SetupClaim<E> {
	pub point: Vec<E>,
	pub eval: E,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
	#[error("sumcheck: {0}")]
	Sumcheck(#[from] sumcheck::Error),
	#[error("product check: {0}")]
	Prodcheck(#[from] prodcheck::Error),
	#[error("ring switch: {0}")]
	RingSwitch(#[from] ring_switch::Error),
	#[error("channel: {0}")]
	Channel(#[from] ChannelError),
}

/// Verifies the inner sub-argument for the wiring claim `W(inputs) = claimed` and returns the
/// claim on `P_in`.
///
/// `inputs` is the wiring point `(r_seg, point_hid)` of `n_I` coordinates, address bit `b` paired
/// with `inputs[b]`.
///
/// ## Preconditions
///
/// * `inputs.len() == params.n_vars <= 64` and `params.log_terms >= 7`
pub fn verify_inner<C>(
	params: &InnerParams,
	inputs: &[C::Elem],
	claimed: C::Elem,
	channel: &mut C,
) -> Result<SetupClaim<C::Elem>, Error>
where
	C: IPVerifierChannel<B128>,
	C::Elem: FieldOps<Scalar = B128> + From<B128>,
{
	assert_eq!(inputs.len(), params.n_vars, "precondition: the point has n_I coordinates");
	assert!(params.n_vars <= 1 << LOG_SLOTS && params.log_terms >= LOG_PACKING);
	let mut channel = PublicMessages(channel);

	// The padded sum.
	let target = if params.parity {
		claimed
			+ inputs
				.iter()
				.map(|r| C::Elem::one() + r.clone())
				.product::<C::Elem>()
	} else {
		claimed
	};

	// The sum over terms, then the product tree over the 64 slots.
	let SumcheckOutput {
		eval,
		mut challenges,
	} = sumcheck::verify(params.log_terms, 1, target, &mut channel)?;
	challenges.reverse();
	let MultilinearEvalClaim { eval, point } = prodcheck::verify(
		LOG_SLOTS,
		MultilinearEvalClaim {
			eval,
			point: challenges,
		},
		&mut channel,
	)?;

	// The claim on D_in: c_6 = 1 + P̃(β*) + D̃_in(t*, β*).
	let beta_weights = eq_ind_partial_eval_scalars(&point[params.log_terms..]);
	let slot_sum = beta_weights
		.iter()
		.zip(inputs)
		.map(|(weight, r)| weight.clone() * r.clone())
		.sum::<C::Elem>();
	let d_in = eval + C::Elem::one() + slot_sum;

	// The ring switch on P_in, packed by t_0..t_6.
	let ring_switch::RingSwitchVerifyOutput {
		eq_r_double_prime,
		sumcheck_claim,
	} = ring_switch::verify(d_in, &point, &mut channel)?;

	// DP24 Cons. 3.1 step 6, Σ_y P_in(y)·A(y) over τ − 1 variables.
	let SumcheckOutput {
		eval: final_eval,
		challenges: mut q_prime,
	} = sumcheck::verify(params.log_terms - 1, 2, sumcheck_claim, &mut channel)?;
	q_prime.reverse();

	// e = P̃_in(q′), and f = e·A(q′) with A in its closed form.
	let e = channel.recv_one()?;
	let a_q = ring_switch::eval_rs_eq_closed(&point[LOG_PACKING..], &q_prime, &eq_r_double_prime);
	channel.assert_zero(final_eval - e.clone() * a_q)?;

	// The claim the setup oracle S_in opens.
	Ok(SetupClaim {
		point: q_prime,
		eval: e,
	})
}
