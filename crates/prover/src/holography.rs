// Copyright 2026 The Binius Developers

//! The prover of the inner holography sub-argument,
//! the counterpart of `binius_verifier::holography::verify_inner`. Its messages go in the
//! clear (`binius_holo_prover::PublicSends`).

use binius_compute::Allocator;
use binius_field::PackedField;
use binius_ip_prover::{
	channel::IPProverChannel,
	sumcheck::{ProveSingleOutput, bivariate_product_prover, prove_single},
};
use binius_math::{FieldBuffer, multilinear::evaluate::evaluate};
use binius_verifier::config::B128;
use binius_holo_prover::PublicSends;

use crate::ring_switch;

/// Proves the inner sub-argument for the wiring claim at `point` (`n_I` coordinates, address bit
/// `b` paired with `point[b]`) over the setup's term `addresses` (`2^τ`) and its packed address
/// bits `p_in` (`2^(τ−1)` elements). Returns the claim `P̃_in(q′) = e` the setup oracle `S_in`
/// opens.
///
/// ## Preconditions
///
/// * `addresses` and `p_in` are the setup of the system whose wiring claim this is
pub fn prove_inner<P, A, C>(
	alloc: &A,
	point: &[B128],
	addresses: &[u64],
	p_in: &[B128],
	channel: &mut C,
) -> (Vec<B128>, B128)
where
	P: PackedField<Scalar = B128>,
	A: Allocator,
	C: IPProverChannel<B128>,
{
	let mut channel = PublicSends(channel);

	// The sum over terms and the product tree, streamed from the addresses.
	let gkr = binius_holo_prover::prove(addresses, point, &mut channel);

	// The ring switch on P_in at (t*, β*), packed by its low 7 variables.
	let p_in = FieldBuffer::<P>::from_values(p_in);
	let ring_switch::RingSwitchOutput {
		rs_eq_ind,
		sumcheck_claim,
	} = ring_switch::prove(alloc, p_in.as_view(), &gkr.point, &mut channel);

	// Σ_y P_in(y)·A(y), then e = P̃_in(q′).
	let p_in_copy = FieldBuffer::from_view_in(alloc, p_in.as_view());
	let ProveSingleOutput {
		challenges: mut q_prime,
		..
	} = prove_single(
		bivariate_product_prover(alloc, [p_in_copy, rs_eq_ind], sumcheck_claim),
		&mut channel,
	);
	q_prime.reverse();
	let e = evaluate(&p_in, &q_prime);
	channel.send_one(e);
	(q_prime, e)
}
