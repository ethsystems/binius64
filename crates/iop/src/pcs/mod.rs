// Copyright 2026 The Binius Developers

//! The polynomial commitment, verifier side.
//!
//! BaseFold over GF(2^128) at rate `2^-10` for two zero-knowledge oracles, T0 and T1, with:
//!
//! - grinds before γ, r′, the folds `r_1, …, r_{D0−7}` and the queries, widths from the VK;
//! - the A′ sumcheck between Phase A and r′, so Phase B runs at the merged point a′;
//! - an oracle index of three bits in r′ (T0, T1 and the three setup oracles of holography);
//! - T0 leaves holding the coset `{2p, 2p+1}`, so the first fold reads T0 and T1 directly and the
//!   combined word is never committed at full length;
//! - F-trees per the VK fold schedule, then a `2^7` terminal message in the clear checked by one
//!   batched sumcheck over every query;
//! - salted T0 and T1 leaves, and a deduplicated multiproof per tree;
//! - fold hints and `e0inv` in the advice, checked before use.
//!
//! The proof is one upstream transcript tape: the messages in order,
//! then the advice (hints; per tree its opened leaves, salts first, and its
//! siblings in walk order). F-tree leaves leave out every value the verifier folds itself.

mod channel;
mod error;
pub mod holo;
pub mod merkle;
pub mod params;
pub mod query;
mod verify;

pub use channel::{PcsOracle, PcsVerifierChannel};
pub use error::{Error, GrindSite, Tree};
