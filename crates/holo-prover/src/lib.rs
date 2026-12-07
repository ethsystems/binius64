//! The product-tree GKR prover of the holography sub-argument,
//! streamed from the term addresses.
//!
//! The claim is `Y = Σ_{t < 2^τ} Π_{β < 64} f(t, β)` with `f(t, β) = 1 + p_β + a_β(t)`, where
//! `a_β(t)` is bit `β` of term `t`'s address and `p_β` the point's slot coordinate (`p_β = 0` above
//! the address width). The prover runs upstream's protocol, so `binius_ip::sumcheck::verify(τ, 1,
//! Y)` followed by `binius_ip::prodcheck::verify(6, ·)` checks it:
//!
//! - a degree-1 sumcheck over `p_0(t) = Π_β f(t, β)`, binding the top variable first;
//! - six layers; layer `i` proves the claim on `p_i` (over `t` and `β_0..β_{i−1}`) by an
//!   MLE-check over `A = p_{i+1}(·, β_i = 0)` and `B = p_{i+1}(·, β_i = 1)`, then sends
//!   `(A(r), B(r))` and samples the line coordinate.
//!
//! `p_{i+1}(t, w)`, `w < 2^(i+1)`, is the product of the `2^(5−i)` factors `f(t, β)` with
//! `β ≡ w mod 2^(i+1)`; for fixed `w` it depends on those bits of `t`'s address only. For
//! `i + 1 ≥ 2` it is read from a table indexed by that chunk (at most 2^16 entries), so the
//! `2^(τ+6)` input layer is never materialized; `p_1` and `p_0` (`2^(τ+1)`, `2^τ`) are. Each
//! layer's MLE-check binds the slot variables first, from the tables, then materializes the two
//! `2^τ` halves at the bound slots and binds `t`. Its messages are the unique round polynomials,
//! so they equal those of upstream's materializing `ProdcheckProver`.

use binius_field::{Field, Ghash128b as B128};
use binius_ip_prover::channel::IPProverChannel;
use binius_math::{line::extrapolate_line, multilinear::eq::eq_ind_partial_eval_scalars};
use binius_utils::rayon::prelude::*;

/// Slots of an address: the product tree has depth 6.
pub const LOG_SLOTS: usize = 6;
const N_SLOTS: usize = 1 << LOG_SLOTS;

/// A channel adapter that sends every element in the clear (`send_public_claim`): the inner
/// holography messages are functions of the VK and the public transcript, so inside the ZK
/// wrapper they take no one-time pad.
pub struct PublicSends<'a, C>(pub &'a mut C);

impl<C: IPProverChannel<B128>> IPProverChannel<B128> for PublicSends<'_, C> {
    fn send_one(&mut self, elem: B128) {
        self.0.send_public_claim(elem);
    }

    fn send_public_claim(&mut self, elem: B128) {
        self.0.send_public_claim(elem);
    }

    fn observe_one(&mut self, val: B128) {
        self.0.observe_one(val);
    }

    fn sample(&mut self) -> B128 {
        self.0.sample()
    }
}

/// The final claim: `f̃(point) = eval`, `point = (t*, β*)` with `τ + 6` coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GkrOutput {
    pub point: Vec<B128>,
    pub eval: B128,
}

/// Proves `Σ_t Π_β f(t, β)` for the `2^τ` `addresses` and the slot coordinates `slot_point`
/// (`p_β`; slots past its length are 0). Returns the claim on `f`.
///
/// ## Preconditions
///
/// * `addresses.len()` is a power of two
/// * `slot_point.len() <= 64` and every address is below `2^slot_point.len()`
pub fn prove<C: IPProverChannel<B128>>(
    addresses: &[u64],
    slot_point: &[B128],
    channel: &mut C,
) -> GkrOutput {
    assert!(
        addresses.len().is_power_of_two(),
        "precondition: 2^τ addresses"
    );
    assert!(
        slot_point.len() <= N_SLOTS,
        "precondition: at most 64 slots"
    );
    let log_terms = addresses.len().ilog2() as usize;
    let mut p = [B128::ZERO; N_SLOTS];
    p[..slot_point.len()].copy_from_slice(slot_point);

    // p_2(t, w) for w < 4 from 16-bit chunks, then p_1 and p_0.
    let tables_2 = layer_tables(&p, 2);
    let p1 = addresses
        .par_iter()
        .flat_map_iter(|&address| {
            let p2 = |w: usize| tables_2[w][chunk(address, 2, w)];
            [p2(0) * p2(2), p2(1) * p2(3)]
        })
        .collect::<Vec<_>>();
    // p1 is t-major here; reorder to index t + 2^τ·β_0.
    let (p1_even, p1_odd): (Vec<B128>, Vec<B128>) =
        p1.as_chunks::<2>().0.iter().map(|&[e, o]| (e, o)).unzip();
    let p0 = p1_even
        .par_iter()
        .zip(&p1_odd)
        .map(|(&e, &o)| e * o)
        .collect::<Vec<_>>();

    // The degree-1 sumcheck over p_0, top variable first.
    let mut table = p0;
    let mut challenges = Vec::with_capacity(log_terms);
    for _ in 0..log_terms {
        let half = table.len() / 2;
        let a0 = table[..half].par_iter().copied().sum::<B128>();
        channel.send_many(&[a0]);
        let challenge = channel.sample();
        table = fold_top(&table, challenge);
        challenges.push(challenge);
    }
    let point = challenges.into_iter().rev().collect::<Vec<_>>();

    // Layer 0: A = p_1(·, 0), B = p_1(·, 1), both materialized.
    let (a, b, r) = mlecheck_dense(p1_even, p1_odd, &point, channel);
    let (mut point, mut eval) = next_claim(a, b, r, channel);

    // Layers 1..5 from the tables of p_{i+1}.
    for layer in 1..LOG_SLOTS {
        let tables = layer_tables(&p, layer + 1);
        let (a, b, r) = mlecheck_layer(addresses, &tables, layer, &point, channel);
        (point, eval) = next_claim(a, b, r, channel);
    }
    GkrOutput { point, eval }
}

/// Sends `(A(r), B(r))`, samples `μ` and returns the next claim `(r ‖ μ, A + μ(B − A))`, with `r`
/// the MLE-check's challenges in point order.
fn next_claim<C: IPProverChannel<B128>>(
    a: B128,
    b: B128,
    r: Vec<B128>,
    channel: &mut C,
) -> (Vec<B128>, B128) {
    channel.send_many(&[a, b]);
    let mu = channel.sample();
    let mut point = r;
    point.push(mu);
    (point, extrapolate_line(a, b, mu))
}

/// Bit `w + k·2^level` of `address` at bit `k` of the result, `k < 2^(6 − level)`.
fn chunk(address: u64, level: usize, w: usize) -> usize {
    (0..1usize << (LOG_SLOTS - level))
        .map(|k| (((address >> (w + (k << level))) & 1) as usize) << k)
        .sum()
}

/// `Tab[w][c] = Π_k (1 + p_{w + k·2^level} + c_k)` for `w < 2^level`: the factors of
/// `p_level(t, w)` given the chunk `c` of `t`'s address.
fn layer_tables(p: &[B128; N_SLOTS], level: usize) -> Vec<Vec<B128>> {
    let width = 1usize << (LOG_SLOTS - level);
    (0..1usize << level)
        .map(|w| {
            let factors = (0..width)
                .map(|k| B128::ONE + p[w + (k << level)])
                .collect::<Vec<_>>();
            // Products over the subsets: entry c takes factor k plus 1 where bit k of c is set.
            let mut table = vec![B128::ONE; 1 << width];
            for (k, &factor) in factors.iter().enumerate() {
                for (c, entry) in table.iter_mut().enumerate() {
                    *entry *= if (c >> k) & 1 == 1 {
                        factor + B128::ONE
                    } else {
                        factor
                    };
                }
            }
            table
        })
        .collect()
}

/// Binds the top variable: `m′ = m_lo + r·(m_hi + m_lo)`.
fn fold_top(table: &[B128], challenge: B128) -> Vec<B128> {
    let (lo, hi) = table.split_at(table.len() / 2);
    lo.par_iter()
        .zip(hi)
        .map(|(&lo, &hi)| lo + challenge * (hi + lo))
        .collect()
}

/// One MLE-check round over `Σ_x eq(z, x)·A(x)·B(x)` with `A`, `B` linear in the bound variable:
/// given `(eq, A0, A1, B0, B1)` summands, the truncated coefficients `(a_1, a_2)` of
/// `R(X) = Σ eq·A(X)·B(X)`.
fn round_coeffs(terms: impl ParallelIterator<Item = (B128, B128, B128, B128, B128)>) -> [B128; 2] {
    let (a1, a2) = terms
        .map(|(eq, a0, a1, b0, b1)| {
            let (da, db) = (a1 + a0, b1 + b0);
            (eq * (a0 * db + da * b0), eq * da * db)
        })
        .reduce(|| (B128::ZERO, B128::ZERO), |x, y| (x.0 + y.0, x.1 + y.1));
    [a1, a2]
}

/// The MLE-check of `Σ_x eq(point, x)·A(x)·B(x)` over materialized `A`, `B`, top variable first.
/// Returns `A(r)`, `B(r)` and `r` in point order.
fn mlecheck_dense<C: IPProverChannel<B128>>(
    mut a: Vec<B128>,
    mut b: Vec<B128>,
    point: &[B128],
    channel: &mut C,
) -> (B128, B128, Vec<B128>) {
    let n = point.len();
    let mut challenges = Vec::with_capacity(n);
    for round in 0..n {
        let v = n - 1 - round;
        let eq = eq_ind_partial_eval_scalars(&point[..v]);
        let half = a.len() / 2;
        let coeffs = round_coeffs(
            (0..half)
                .into_par_iter()
                .map(|x| (eq[x], a[x], a[half + x], b[x], b[half + x])),
        );
        channel.send_many(&coeffs);
        let challenge = channel.sample();
        a = fold_top(&a, challenge);
        b = fold_top(&b, challenge);
        challenges.push(challenge);
    }
    (a[0], b[0], challenges.into_iter().rev().collect())
}

/// The MLE-check of layer `layer` (`1..=5`): the claim on `p_layer` at `point` (`τ + layer`
/// coordinates: `t`, then `β_0..β_{layer−1}`), with `A(t, w) = p_{layer+1}(t, w)` and
/// `B(t, w) = p_{layer+1}(t, w + 2^layer)` read from `tables` (`Tab[w][chunk]` of
/// `p_{layer+1}`). The slot variables bind first, from the tables; then the two `2^τ` halves are
/// materialized at the bound slots and `t` binds as in [`mlecheck_dense`].
fn mlecheck_layer<C: IPProverChannel<B128>>(
    addresses: &[u64],
    tables: &[Vec<B128>],
    layer: usize,
    point: &[B128],
    channel: &mut C,
) -> (B128, B128, Vec<B128>) {
    let log_terms = addresses.len().ilog2() as usize;
    let level = layer + 1;
    let lookup = |address: u64, w: usize| tables[w][chunk(address, level, w)];
    let eq_t = eq_ind_partial_eval_scalars(&point[..log_terms]);
    let eq_t = &eq_t;

    // Slot rounds: round j binds β_{layer−1−j}; `bound` holds the challenges, top bit first.
    let mut bound: Vec<B128> = Vec::with_capacity(layer);
    for j in 0..layer {
        let low = layer - 1 - j;
        let eq_beta = eq_ind_partial_eval_scalars(&point[log_terms..log_terms + low]);
        // Weights of the bound top bits u, u's bit k at slot `low + 1 + k` from the top down.
        let eq_u = bound_weights(&bound);
        let coeffs = round_coeffs(addresses.par_iter().enumerate().flat_map_iter(
            |(t, &address)| {
                let eq_u = &eq_u;
                let eq_beta = &eq_beta;
                (0..1usize << low).map(move |beta_low| {
                    let half = |x: usize, top: usize| {
                        eq_u.iter()
                            .enumerate()
                            .map(|(u, &weight)| {
                                weight * lookup(address, beta_low | x << low | u << (low + 1) | top)
                            })
                            .sum::<B128>()
                    };
                    (
                        eq_t[t] * eq_beta[beta_low],
                        half(0, 0),
                        half(1, 0),
                        half(0, 1 << layer),
                        half(1, 1 << layer),
                    )
                })
            },
        ));
        channel.send_many(&coeffs);
        bound.push(channel.sample());
    }

    // The halves at the bound slots, then the t rounds.
    let eq_u = bound_weights(&bound);
    let materialize = |top: usize| {
        addresses
            .par_iter()
            .map(|&address| {
                eq_u.iter()
                    .enumerate()
                    .map(|(u, &weight)| weight * lookup(address, u | top))
                    .sum::<B128>()
            })
            .collect::<Vec<_>>()
    };
    let (a, b, r_t) = mlecheck_dense(
        materialize(0),
        materialize(1 << layer),
        &point[..log_terms],
        channel,
    );
    // Point order: t coordinates, then β_0..β_{layer−1}; the slot challenges bound top first.
    let mut r = r_t;
    r.extend(bound.into_iter().rev());
    (a, b, r)
}

/// `eq(c, u)` for `u < 2^j`, where `c = bound` lists the challenges of the top bits from the top
/// down: bit `j − 1 − k` of `u` pairs with `bound[k]`.
fn bound_weights(bound: &[B128]) -> Vec<B128> {
    let point = bound.iter().rev().copied().collect::<Vec<_>>();
    eq_ind_partial_eval_scalars(&point)
}

/// `Σ_t Π_β f(t, β)`: the sum the protocol proves.
pub fn product_sum(addresses: &[u64], slot_point: &[B128]) -> B128 {
    let mut p = [B128::ZERO; N_SLOTS];
    p[..slot_point.len()].copy_from_slice(slot_point);
    addresses
        .par_iter()
        .map(|&address| {
            (0..N_SLOTS)
                .map(|beta| B128::ONE + p[beta] + B128::new(((address >> beta) & 1) as u128))
                .product::<B128>()
        })
        .sum()
}
