// Copyright 2026 The Binius Developers

//! Prover randomness.
//!
//! Every random value of a proof comes from one 32-byte seed: output `o(label, i)` is
//! `K256(0x07 ‖ seed ‖ label ‖ u64_le(i))`. Random 16-byte value `j` of a label is bytes
//! `[16·(j mod 2), 16·(j mod 2) + 16)` of `o(label, ⌊j/2⌋)`; an element is its `u128` LE (every
//! 16-byte string is a canonical element), a salt is the 16 bytes themselves.

use std::fmt;

use sha3::{Digest, Keccak256};
use zeroize::{Zeroize, Zeroizing};

/// The domain tag of prover randomness, disjoint from every verifier hash input.
const TAG: u8 = 0x07;

/// The labels.
pub mod label {
	/// Salts of the T0 leaves, by leaf index.
	pub const T0_SALT: u8 = 0x00;
	/// Salts of the T1 leaves, by leaf index.
	pub const T1_SALT: u8 = 0x01;
	/// π fill `F_π` (`j = 0..=q`) and the trace-target key `k* = π(u*)` (`j = q + 1`).
	pub const PI_FILL: u8 = 0x02;
	/// OTP keys `k_i` in `z_pre`, in channel order.
	pub const OTP_KEY: u8 = 0x03;
	/// `z_pre` fill `F_pre`.
	pub const PRE_FILL: u8 = 0x04;
	/// `z_wit` fill `F_wit`.
	pub const WIT_FILL: u8 = 0x05;
	/// `g'` fill `F_g'`.
	pub const MASK_FILL: u8 = 0x06;
	/// The Libra mask buffer of the outer MLE-check, by buffer index.
	pub const LIBRA_MASK: u8 = 0x07;
	/// Dummy-constraint inputs: index `4·s + 2·k + b`, segment `s` (pre 0, wit 1), constraint `k`
	/// (zero-based), `b = 0` for `y^a` and `1` for `y^b`.
	pub const DUMMY_INPUT: u8 = 0x08;
	/// The T0 mask row `ω_T0`, by position.
	pub const T0_MASK: u8 = 0x09;
	/// The T1 mask row `ω_T1`, by position.
	pub const T1_MASK: u8 = 0x0A;
	/// The seed of proof attempt `a >= 1` after a proof-of-work restart.
	pub const RESEED: u8 = 0xFF;
}

/// The prover's randomness source for one proof attempt. It zeroizes the seed on drop.
pub struct ProverRand {
	seed: [u8; 32],
}

impl ProverRand {
	/// Takes a given seed: a published KAT seed.
	pub const fn new(seed: [u8; 32]) -> Self {
		Self { seed }
	}

	/// Reads the per-proof seed from the OS, as production does.
	///
	/// # Errors
	///
	/// Returns the OS error when no randomness is available.
	pub fn from_os() -> Result<Self, getrandom::Error> {
		let mut rand = Self { seed: [0; 32] };
		getrandom::fill(&mut rand.seed)?;
		Ok(rand)
	}

	/// Writes `o(label, i)` to `out`. The hasher absorbed the seed; sha3's `zeroize` feature wipes
	/// its state on drop, and the digest goes straight to `out` with no temporary.
	fn output(&self, label: u8, i: u64, out: &mut [u8; 32]) {
		let mut hasher = Keccak256::new();
		hasher.update([TAG]);
		hasher.update(self.seed.as_slice());
		hasher.update([label]);
		hasher.update(i.to_le_bytes());
		hasher.finalize_into(out.into());
	}

	/// Random 16-byte values `2k` and `2k + 1` of `label`, in that order: `o(label, k)`. One hash
	/// gives the salts of two leaves; the block is wiped on drop.
	pub fn byte_pair(&self, label: u8, k: u64) -> Zeroizing<[u8; 32]> {
		let mut block = Zeroizing::new([0; 32]);
		self.output(label, k, &mut block);
		block
	}

	/// Random 16-byte value `j` of `label`. A salt is such a value.
	pub fn bytes(&self, label: u8, j: u64) -> [u8; 16] {
		let block = self.byte_pair(label, j / 2);
		let half = 16 * (j % 2) as usize;
		let mut bytes = [0; 16];
		bytes.copy_from_slice(&block[half..half + 16]);
		bytes
	}

	/// Random element `j` of `label`.
	pub fn element<F: From<u128>>(&self, label: u8, j: u64) -> F {
		let mut bytes = self.bytes(label, j);
		let value = u128::from_le_bytes(bytes);
		bytes.zeroize();
		F::from(value)
	}

	/// Mask entry `position` of committed ZK oracle `oracle`: `ω_T0` (label 0x09) for oracle 0,
	/// `ω_T1` (label 0x0A) for oracle 1.
	///
	/// ## Preconditions
	///
	/// * `oracle < 2`: the opening commits two ZK oracles, T0 and T1.
	pub fn pcs_mask<F: From<u128>>(&self, oracle: usize, position: u64) -> F {
		let labels = [label::T0_MASK, label::T1_MASK];
		assert!(oracle < labels.len(), "precondition: the ZK oracles are T0 and T1");
		self.element(labels[oracle], position)
	}

	/// The randomness of proof attempt `attempt >= 1` after a proof-of-work restart:
	/// `seed_a = o(0xFF, a)`, called on the attempt-0 randomness.
	///
	/// ## Preconditions
	///
	/// * `attempt >= 1`
	pub fn reseed(&self, attempt: u64) -> Self {
		assert!(attempt >= 1, "precondition: attempt 0 uses the original seed");
		let mut rand = Self { seed: [0; 32] };
		self.output(label::RESEED, attempt, &mut rand.seed);
		rand
	}
}

impl Drop for ProverRand {
	fn drop(&mut self) {
		self.seed.zeroize();
	}
}

impl fmt::Debug for ProverRand {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("ProverRand { .. }")
	}
}
