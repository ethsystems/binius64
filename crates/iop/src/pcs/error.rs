// Copyright 2026 The Binius Developers

use std::fmt;

/// A committed tree of the opening, in the order the multiproofs are checked
/// (check `7.t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tree {
	T0,
	T1,
	/// F_k, `k` from 1.
	F(usize),
	/// The setup tree, against its cap.
	S,
}

impl fmt::Display for Tree {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::T0 => write!(f, "T0"),
			Self::T1 => write!(f, "T1"),
			Self::F(k) => write!(f, "F{k}"),
			Self::S => write!(f, "S"),
		}
	}
}

/// A proof-of-work site (check `2.s`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrindSite {
	/// Before γ.
	Gamma,
	/// Before r′.
	RPrime,
	/// Before r_j of Phase B round `j`, `1 <= j <= D0 − 7`.
	Fold(usize),
	/// Before the query indices.
	Queries,
}

impl fmt::Display for GrindSite {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Gamma => write!(f, "γ"),
			Self::RPrime => write!(f, "r′"),
			Self::Fold(j) => write!(f, "r_{j}"),
			Self::Queries => write!(f, "q"),
		}
	}
}

/// Why the opening rejects. [`Error::check_id`] names the check that rejects.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	/// The proof ends before a field the procedure reads (check `1a`).
	#[error("proof truncated: {0}")]
	Truncated(#[from] binius_transcript::Error),
	/// A nonce does not fit the 5 bytes calldata carries it in (decode, check `1a`).
	#[error("the nonce {nonce} before {site} needs more than 40 bits")]
	NonceOverflow { site: GrindSite, nonce: u64 },
	/// A proof of work does not meet its width (check `2.s`).
	#[error("proof of work before {site} rejected: {source}")]
	Grind {
		site: GrindSite,
		#[source]
		source: binius_transcript::Error,
	},
	/// The Phase A sumcheck does not reduce to the claimed evaluations (check `4a`).
	#[error("Phase A final check failed")]
	PhaseA,
	/// A product check of the outer GKR fails at layer `layer` (check `4b.i`).
	#[error("outer GKR layer {layer} rejected")]
	OuterGkr { layer: usize },
	/// The A′ sumcheck does not reduce to the claimed evaluations (check `5a`).
	#[error("A′ final check failed")]
	APrime,
	/// A fold hint is not `r_j / (1 + r_j)` (check `5b`).
	#[error("fold hint of round {round} rejected")]
	FoldHint { round: usize },
	/// `e0inv` is not the inverse of `e0` (check `5b`).
	#[error("e0 hint rejected")]
	E0Hint,
	/// A multiproof does not reach its committed root (check `7.t`).
	#[error("multiproof of {0} rejected")]
	Multiproof(Tree),
	/// The batched terminal check fails (check `8a`).
	#[error("batched terminal check failed")]
	Terminal,
}

impl Error {
	/// The check that rejects, as its ID: `1a`, `2.γ`, `4a`, `5b`, `7.T0`, …
	pub fn check_id(&self) -> String {
		match self {
			Self::Truncated(_) | Self::NonceOverflow { .. } => "1a".to_string(),
			Self::Grind { site, .. } => format!("2.{site}"),
			Self::PhaseA => "4a".to_string(),
			Self::OuterGkr { layer } => format!("4b.{layer}"),
			Self::APrime => "5a".to_string(),
			Self::FoldHint { .. } | Self::E0Hint => "5b".to_string(),
			Self::Multiproof(tree) => format!("7.{tree}"),
			Self::Terminal => "8a".to_string(),
		}
	}

	/// The error of a channel read or a sumcheck over the transcript. The opening calls no
	/// `assert_zero` through them, so a short proof is their only failure.
	pub(crate) const fn short_read() -> Self {
		Self::Truncated(binius_transcript::Error::NotEnoughBytes)
	}
}
