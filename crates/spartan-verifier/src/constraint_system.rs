// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use binius_field::Field;
use binius_ip::mlecheck::mask_buffer_dimensions;
pub use binius_spartan_frontend::constraint_system::BlindingInfo;
use binius_spartan_frontend::constraint_system::{
	ConstraintSystem, MulConstraint, Operand, SegmentLayout, Witness, WitnessIndex, WitnessSegment,
};
use binius_utils::checked_arithmetics::{checked_log_2, log2_ceil_usize};

/// A constraint system with blinding and power-of-two padding.
///
/// Wraps a [`ConstraintSystem`], adds dummy constraints for blinding, and pads the total
/// number of constraints to a power of two (required by the prover's multilinear extension
/// protocol).
#[derive(Debug, Clone)]
pub struct ConstraintSystemPadded<F: Field> {
	inner: ConstraintSystem<F>,
	precommit_len: usize,
	private_len: usize,
	precommit_layout: SegmentLayout,
	private_layout: SegmentLayout,
	blinding_info: BlindingInfo,
	mul_constraints: Vec<MulConstraint<WitnessIndex>>,
	/// Mask buffer dimensions (m_n, m_d) for the ZK mulcheck mask polynomial.
	mask_dims: (usize, usize),
}

impl<F: Field> ConstraintSystemPadded<F> {
	/// Create a new padded constraint system with blinding.
	///
	/// This:
	/// 1. Adds dummy multiplication constraints for blinding (3 wires each: A * B = C)
	/// 2. Pads the total constraint count to a power of two with `one * one = one` constraints
	/// 3. Calculates the log_size based on witness requirements
	/// 4. Computes mask buffer dimensions for the ZK mulcheck mask polynomial
	pub fn new(cs: ConstraintSystem<F>, blinding_info: BlindingInfo) -> Self {
		let precommit_layout = blinding_info.segment_layout(cs.n_precommit() as usize);
		let private_layout = blinding_info.segment_layout(cs.n_private() as usize);

		// The compiled system names committed wires by logical index; move each to its position
		// outside the segment's fill.
		let place = |index: &WitnessIndex| match index.segment {
			WitnessSegment::Public => *index,
			WitnessSegment::Precommit => {
				WitnessIndex::precommit(precommit_layout.position(index.index))
			}
			WitnessSegment::Private => WitnessIndex::private(private_layout.position(index.index)),
		};
		let place_operand = |operand: &Operand<WitnessIndex>| {
			Operand::new(operand.wires().iter().map(place).collect())
		};
		let mut mul_constraints = cs
			.mul_constraints()
			.iter()
			.map(|MulConstraint { a, b, c }| MulConstraint {
				a: place_operand(a),
				b: place_operand(b),
				c: place_operand(c),
			})
			.collect::<Vec<_>>();

		// Both committed segments have evaluations revealed in the clear, so both need dummy
		// constraints to carry randomness into the wiring relation that masks them (Z5).
		for (layout, make_index) in [
			(&precommit_layout, WitnessIndex::precommit as fn(u32) -> WitnessIndex),
			(&private_layout, WitnessIndex::private),
		] {
			for k in 0..blinding_info.n_dummy_constraints {
				let [a, b, c] = [0, 1, 2].map(|wire| make_index(layout.dummy_position(k, wire)));
				mul_constraints.push(MulConstraint {
					a: Operand::from(a),
					b: Operand::from(b),
					c: Operand::from(c),
				});
			}
		}
		let precommit_len = 1 << precommit_layout.log_len();
		let private_len = 1 << private_layout.log_len();

		// Pad to next power of two with `one * one = one` constraints
		let one_operand = Operand::from(cs.one_wire());
		let current_len = mul_constraints.len();
		mul_constraints.resize(
			current_len.next_power_of_two(),
			MulConstraint {
				a: one_operand.clone(),
				b: one_operand.clone(),
				c: one_operand,
			},
		);

		// Calculate mask buffer dimensions
		let log_mul_constraints = checked_log_2(mul_constraints.len());
		let mask_degree = 2; // quadratic composition
		let mask_dims =
			mask_buffer_dimensions(log_mul_constraints, mask_degree, blinding_info.n_dummy_wires);

		Self {
			inner: cs,
			precommit_len,
			private_len,
			precommit_layout,
			private_layout,
			blinding_info,
			mul_constraints,
			mask_dims,
		}
	}

	pub fn constants(&self) -> &[F] {
		self.inner.constants()
	}

	pub const fn n_inout(&self) -> u32 {
		self.inner.n_inout()
	}

	pub const fn n_precommit(&self) -> u32 {
		self.inner.n_precommit()
	}

	pub const fn n_private(&self) -> u32 {
		self.inner.n_private()
	}

	pub const fn log_public(&self) -> u32 {
		self.inner.log_public()
	}

	pub const fn n_public(&self) -> u32 {
		self.inner.n_public()
	}

	pub const fn one_wire(&self) -> WitnessIndex {
		self.inner.one_wire()
	}

	/// The precommit segment's length with blinding: the whole segment, since the fill reaches its
	/// top positions.
	pub const fn precommit_len(&self) -> usize {
		self.precommit_len
	}

	pub const fn log_precommit(&self) -> u32 {
		log2_ceil_usize(self.precommit_len) as u32
	}

	pub const fn precommit_size(&self) -> usize {
		1 << self.log_precommit() as usize
	}

	/// The private segment's length with blinding: the whole segment, since the fill reaches its
	/// top positions.
	pub const fn private_len(&self) -> usize {
		self.private_len
	}

	pub const fn log_private(&self) -> u32 {
		log2_ceil_usize(self.private_len) as u32
	}

	pub const fn private_size(&self) -> usize {
		1 << self.log_private() as usize
	}

	pub const fn blinding_info(&self) -> &BlindingInfo {
		&self.blinding_info
	}

	/// Where the precommit segment's wires and blinding sit.
	pub const fn precommit_layout(&self) -> &SegmentLayout {
		&self.precommit_layout
	}

	/// Where the private segment's wires and blinding sit.
	pub const fn private_layout(&self) -> &SegmentLayout {
		&self.private_layout
	}

	pub fn mul_constraints(&self) -> &[MulConstraint<WitnessIndex>] {
		&self.mul_constraints
	}

	/// Returns the mask buffer dimensions (m_n, m_d) for the ZK mulcheck mask polynomial.
	pub const fn mask_dims(&self) -> (usize, usize) {
		self.mask_dims
	}

	pub fn validate(&self, witness: &Witness<F>) {
		assert_eq!(witness.public().len(), 1 << self.log_public() as usize);
		assert_eq!(witness.private().len(), self.private_size());

		let operand_val = |operand: &Operand<WitnessIndex>| {
			operand.wires().iter().map(|&idx| witness[idx]).sum::<F>()
		};

		for MulConstraint { a, b, c } in &self.mul_constraints {
			assert_eq!(operand_val(a) * operand_val(b), operand_val(c));
		}
	}
}

#[cfg(test)]
mod tests {
	use std::collections::BTreeSet;

	use binius_field::Ghash128b as B128;
	use binius_spartan_frontend::{
		circuit_builder::{CircuitBuilder, ConstraintBuilder},
		compiler::compile,
		constraint_system::WitnessSegment,
	};

	use super::*;

	// Adapted from upstream (4428e75) to the blinded segment layout: the fill sits at `rev_n(j)` and the
	// logical wires (circuit wires, then the dummy-constraint wires) at the other positions.
	#[test]
	fn every_committed_segment_reserves_one_wire_beyond_the_fri_queries() {
		// Each FRI query opens one Merkle leaf, revealing one codeword symbol of the segment.
		const N_TEST_QUERIES: usize = 32;

		let mut builder = ConstraintBuilder::<B128>::new();
		let x = builder.alloc_inout();
		let y = builder.alloc_inout();
		builder.assert_eq(x, y);
		let (cs, _layout) = compile(builder);

		let n_precommit = cs.n_precommit() as usize;
		let n_private = cs.n_private() as usize;

		let info = BlindingInfo::for_fri_queries(N_TEST_QUERIES);
		let padded = ConstraintSystemPadded::new(cs, info);

		// Invariant: the fill elements outnumber the queries, so the unopened leaves keep
		// randomness of their own.
		assert!(info.n_dummy_wires > N_TEST_QUERIES);
		for layout in [padded.precommit_layout(), padded.private_layout()] {
			assert_eq!(layout.fill_positions().len(), info.n_dummy_wires);
		}

		// Each segment covers every real wire plus the whole blinding allowance.
		let blinding = info.n_dummy_wires + 3 * info.n_dummy_constraints;
		assert!(padded.precommit_size() >= n_precommit + blinding);
		assert!(padded.private_size() >= n_private + blinding);
	}

	#[test]
	fn every_committed_segment_masks_its_revealed_evaluations() {
		// A revealed evaluation weights each wire by its coefficient in the wiring relation, which
		// only sums over wires in a multiplication constraint:
		//
		//     fill positions     in no constraint -> mask the codeword symbols FRI opens (Z2)
		//     dummy constraints  in a constraint  -> mask the evaluations sent in the clear (Z5)
		const N_TEST_QUERIES: usize = 8;

		let mut builder = ConstraintBuilder::<B128>::new();
		let x = builder.alloc_inout();
		let y = builder.alloc_inout();
		builder.assert_eq(x, y);
		let (cs, _layout) = compile(builder);

		let info = BlindingInfo::for_fri_queries(N_TEST_QUERIES);
		let padded = ConstraintSystemPadded::new(cs, info);

		let mut in_support = [BTreeSet::new(), BTreeSet::new()];
		for constraint in padded.mul_constraints() {
			for operand in [&constraint.a, &constraint.b, &constraint.c] {
				for wire in operand.wires() {
					let slot = match wire.segment {
						WitnessSegment::Precommit => 0,
						WitnessSegment::Private => 1,
						WitnessSegment::Public => continue,
					};
					in_support[slot].insert(wire.index as usize);
				}
			}
		}

		for (segment, layout) in in_support
			.iter()
			.zip([padded.precommit_layout(), padded.private_layout()])
		{
			for &position in layout.fill_positions() {
				assert!(
					!segment.contains(&position),
					"a fill position reached the wiring relation"
				);
			}
			for k in 0..info.n_dummy_constraints {
				for wire in 0..3 {
					assert!(
						segment.contains(&(layout.dummy_position(k, wire) as usize)),
						"a dummy constraint wire never reached the wiring relation"
					);
				}
			}
		}
	}
}
