// Copyright 2026 The Binius Developers

//! The polynomial commitment, prover side.
//!
//! Mirrors `binius_iop::pcs`: the same transcript order and the same
//! advice layout. Codewords are encoded and committed one NTT coset at a time
//! ([`encode`]), and the F-trees are encodings of the folded message, never folds of a codeword.

mod channel;
pub mod encode;
pub mod holo;
mod prove;

pub use channel::{PcsOracle, PcsProverChannel};
#[cfg(feature = "test-grinds")]
pub use prove::KatMutation;
pub use prove::ProveError;
