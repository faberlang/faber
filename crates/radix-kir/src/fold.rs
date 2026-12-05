//! Folds: reductions whose order is data.
//!
//! A [`Fold`] reduces the elements of a [`Domain`] (`count` elements, each an
//! expression over a bound index variable, so the IR sees the striding) with
//! an operation, a realization [`FoldScope`] (the widest cooperation allowed)
//! and a [`FoldOrder`].
//!
//! # Order is data
//!
//! * [`FoldOrder::Defined`]: element `i` goes to partial `i mod P`; each
//!   partial folds its elements in ascending order starting from the
//!   operation's identity; the partials then combine in a halving tree,
//!   `part[p] = part[p] op part[p + step]` for `step = P/2 .. 1`. A printer
//!   may re-partition across subgroup widths without changing the bits, because
//!   the order is defined by the node, not by the launch. An optional
//!   [`GridStage`] adds a second, grid-level stage whose partial count changes
//!   the bits and is therefore order data too (next section).
//! * [`FoldOrder::Target`]: the hardware order (`simd_sum`, warp intrinsics,
//!   atomics). Allowed at every tier, and the order of the hardware-ordered
//!   parts of matrix tiles and `Dot`.
//!
//! Policy: both orders are allowed at every tier. The choice of order is an
//! algorithm choice (ruling 2026-11-05): a new order is accepted when greedy
//! outputs are unchanged, the error against an f64 or exact oracle at real
//! shapes is within `sqrt(n) * 2^-24 * sum(|x|)` (for `f32`), and the previous
//! order is not treated as the reference. `Defined` gives launch-independent
//! bits on one target; a program that promises that
//! ([`Determinism::Deterministic`](crate::program::Determinism)) must use it
//! for float `Sum`, `Product` and `Mean`, and the validator refuses a `Target`
//! one by name. Integer folds and `ArgMax`/`ArgMin` are bitwise exact at every
//! tier. Float `Max`/`Min` are exact under deterministic execution; bounded
//! execution may choose either signed zero and any NaN payload. `d64` sums use `Defined` too: the decimal sum is exact, but
//! whether an intermediate overflows the carrier (setting `bad`) depends on
//! the order.
//!
//! # The grid stage
//!
//! A [`GridStage`] with `W` slots turns the order into the whole-grid order
//! of [`defined_grid_fold`]: element `i` goes to slot `(i / P) mod W` and
//! partial `i mod P`; every slot folds like a plain `Defined` fold of `P`
//! partials over its own elements (ascending, then the halving tree); the `W`
//! slot values then combine as a `Defined` fold of `P` partials over the
//! slots ([`SlotOrder::Halving`]) or left to right ([`SlotOrder::Ascending`]).
//! A grid fold is written as stages sharing a partials scratch, never as one
//! statement: the **lower stage** is a workgroup-scope fold that carries the
//! grid-stage data (`Defined { partials: P, grid: Some(..) }`) and whose
//! domain is the slot's own elements (`j` in slot `s` is element
//! `(j / P) * P * W + s * P + j mod P`); each slot's value lands in scratch
//! slot `s`; the program's next stage is a plain `Defined(P)` fold over the
//! `W` scratch slots. The data states the order the stages realize, so a
//! printer prints the lower stage as the workgroup fold it is.
//!
//! Row classes use a grid stage as a refinement, not a change: slot `w` of a
//! row of `Defined(128)` takes the partials `p` with `p mod W = w`, and the
//! slot values combine in the tail of the same halving tree, so a wide row's
//! bits equal the plain fold's (see `radix-kir-lower`'s `row_wide`).
//!
//! # Empty partials
//!
//! A partial with no elements holds the operation's identity (`Sum`,
//! `Mean`: zero; `Product`: one; `All`: true; `Any`: false; `Count`: zero) or,
//! for exact ordered operations, *unseen* ([`FoldOp::empty_partial`]).
//! Bounded non-Arg float extrema may represent an empty partial by NaN.
//!
//! # The ordered combine law
//!
//! Ordered operations (`Max`, `Min`, `ArgMax`, `ArgMin`) fold
//! [`Ordered`] values, `{value, coordinates, seen}`:
//!
//! * values compare descending (for `Min`, ascending), then coordinates
//!   ascending, so ties go to the first index;
//! * a number beats NaN, and NaN beats unseen.
//!
//! [`combine_ordered`] implements it. It is a total order, so the tree shape
//! cannot change the result. `ArgMax`/`ArgMin` and deterministic float
//! `Max`/`Min` require this law. At every tier bounded non-Arg float extrema
//! may use native extrema with a NaN identity: a number still beats NaN and
//! all-NaN inputs yield NaN, but signed-zero ties and NaN payloads may differ.
//!
//! The reference functions here ([`defined_fold`], [`defined_ordered`],
//! [`combine_ordered`]) are the definition the oracle reuses.

use crate::ir::{Expr, VarId};
use crate::size::Size;
use crate::types::ScalarType;
use std::fmt;
use std::ops::{Add, Mul};

/// A reduction operation.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum FoldOp {
    Sum,
    Product,
    Max,
    Min,
    ArgMax,
    ArgMin,
    All,
    Any,
    Count,
    /// `Sum / Count`.
    Mean,
}

/// The identity a partial with no elements holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identity {
    Zero,
    One,
    True,
    False,
}

/// What a partial with no elements holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyPartial {
    Identity(Identity),
    /// An ordered operation's "seen nothing" record.
    Unseen,
}

impl FoldOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Product => "product",
            Self::Max => "max",
            Self::Min => "min",
            Self::ArgMax => "argmax",
            Self::ArgMin => "argmin",
            Self::All => "all",
            Self::Any => "any",
            Self::Count => "count",
            Self::Mean => "mean",
        }
    }

    /// Whether the operation folds `{value, coordinates, seen}` records under
    /// the ordered combine law.
    pub const fn is_ordered(self) -> bool {
        matches!(self, Self::Max | Self::Min | Self::ArgMax | Self::ArgMin)
    }

    /// Whether the result of a floating-point fold depends on the combine
    /// order (`Sum`, `Product`, `Mean`).
    pub const fn is_float_order_sensitive(self) -> bool {
        matches!(self, Self::Sum | Self::Product | Self::Mean)
    }

    /// What a partial with no elements holds.
    pub const fn empty_partial(self) -> EmptyPartial {
        match self {
            Self::Sum | Self::Mean | Self::Count => EmptyPartial::Identity(Identity::Zero),
            Self::Product => EmptyPartial::Identity(Identity::One),
            Self::All => EmptyPartial::Identity(Identity::True),
            Self::Any => EmptyPartial::Identity(Identity::False),
            Self::Max | Self::Min | Self::ArgMax | Self::ArgMin => EmptyPartial::Unseen,
        }
    }
}

/// The widest cooperation a fold may be realized with.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum FoldScope {
    /// One thread folds alone.
    Serial,
    /// The lanes of one subgroup cooperate (needs subgroup-uniform control).
    Subgroup,
    /// The threads of one workgroup cooperate (needs workgroup-uniform
    /// control, like a barrier).
    Workgroup,
    /// Several workgroups cooperate through scratch stages.
    Grid,
}

impl FoldScope {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Subgroup => "subgroup",
            Self::Workgroup => "workgroup",
            Self::Grid => "grid",
        }
    }
}

/// The elements a fold or scan runs over: `count` elements, element `i` being
/// `elem` with the variable `index` bound to `i`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Domain {
    pub count: Size,
    pub index: VarId,
    pub elem: Box<Expr>,
}

/// The order in which a fold's grid-level slots combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SlotOrder {
    /// Slot 0, then 1, then 2, ... left to right.
    Ascending,
    /// A halving tree over the slots.
    Halving,
}

impl SlotOrder {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ascending => "ascending",
            Self::Halving => "halving",
        }
    }
}

/// The halving combine tree over a fold's partials:
/// `part[p] = part[p] op part[p + step]`, `step = P/2 .. 1`. `P` must be a
/// power of two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct HalvingTree;

/// A grid-level stage over a fold: its partial count and slot order are part
/// of the order, because they change the bits (for example `p =
/// min(ceil(n / 256), 1024)`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GridStage {
    pub partials: Size,
    pub combine: SlotOrder,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FoldOrder {
    Defined {
        partials: u32,
        tree: HalvingTree,
        grid: Option<GridStage>,
    },
    /// The hardware's order.
    Target,
}

impl FoldOrder {
    /// A defined order with `partials` partials, a halving tree and no grid
    /// stage.
    pub const fn defined(partials: u32) -> Self {
        Self::Defined {
            partials,
            tree: HalvingTree,
            grid: None,
        }
    }
}

/// A reduction statement.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Fold {
    pub op: FoldOp,
    /// The type of the result (and of the elements, for `Sum`, `Product`,
    /// `Max`, `Min` and `Mean`).
    pub ty: ScalarType,
    pub domain: Domain,
    pub scope: FoldScope,
    pub order: FoldOrder,
    /// The immutable local the result binds.
    pub result: VarId,
}

// ---------------------------------------------------------------------------
// Reference semantics
// ---------------------------------------------------------------------------

/// A float type the reference functions run on.
pub trait FoldElement: Copy + PartialOrd + Add<Output = Self> + Mul<Output = Self> {
    const ZERO: Self;
    const ONE: Self;
    fn is_nan(self) -> bool;
}

impl FoldElement for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

impl FoldElement for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

/// Which end of the order wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extremum {
    Max,
    Min,
}

impl Extremum {
    /// The extremum an ordered operation selects; `None` for the others.
    pub const fn of(op: FoldOp) -> Option<Self> {
        match op {
            FoldOp::Max | FoldOp::ArgMax => Some(Self::Max),
            FoldOp::Min | FoldOp::ArgMin => Some(Self::Min),
            _ => None,
        }
    }
}

/// An ordered-fold record: `{value, coordinates, seen}`.
#[derive(Debug, Clone, PartialEq)]
pub struct Ordered<T> {
    pub value: T,
    pub coordinates: Vec<u32>,
    pub seen: bool,
}

impl<T: FoldElement> Ordered<T> {
    /// The record of a partial that has seen nothing.
    pub fn unseen() -> Self {
        Self {
            value: T::ZERO,
            coordinates: Vec::new(),
            seen: false,
        }
    }

    /// The record of one element.
    pub fn seen(value: T, coordinates: Vec<u32>) -> Self {
        Self {
            value,
            coordinates,
            seen: true,
        }
    }

    fn class(&self) -> u8 {
        if !self.seen {
            0
        } else if self.value.is_nan() {
            1
        } else {
            2
        }
    }
}

/// Whether `a` strictly outranks `b` under the ordered combine law.
pub fn outranks<T: FoldElement>(extremum: Extremum, a: &Ordered<T>, b: &Ordered<T>) -> bool {
    let (class_a, class_b) = (a.class(), b.class());
    if class_a != class_b {
        return class_a > class_b;
    }
    match class_a {
        // Both unseen: nothing to rank.
        0 => false,
        // Both NaN: ties go to the first coordinates.
        1 => a.coordinates < b.coordinates,
        _ => {
            let better = match extremum {
                Extremum::Max => a.value > b.value,
                Extremum::Min => a.value < b.value,
            };
            let worse = match extremum {
                Extremum::Max => a.value < b.value,
                Extremum::Min => a.value > b.value,
            };
            better || (!worse && a.coordinates < b.coordinates)
        }
    }
}

/// Combine two ordered records under the combine law: the one that outranks
/// wins, and `a` wins a complete tie.
pub fn combine_ordered<T: FoldElement>(
    extremum: Extremum,
    a: Ordered<T>,
    b: Ordered<T>,
) -> Ordered<T> {
    if outranks(extremum, &b, &a) { b } else { a }
}

/// Why a reference fold could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoldError {
    /// `partials` is zero or not a power of two.
    PartialsNotPowerOfTwo(u32),
    /// A grid order with no slots.
    NoSlots,
    /// An ordered fold over no elements.
    Empty(FoldOp),
    /// The operation is not `Sum` or `Product`.
    NotAlgebraic(FoldOp),
    /// The operation is not an ordered one.
    NotOrdered(FoldOp),
    /// The operation is not one of `Sum`, `Product`, `Max` and `Min`, the four
    /// a whole-grid fold runs.
    NotGridFold(FoldOp),
}

impl fmt::Display for FoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PartialsNotPowerOfTwo(p) => write!(f, "partial count {p} is not a power of two"),
            Self::NotAlgebraic(op) => write!(f, "`{}` is not a sum or product", op.name()),
            Self::NotOrdered(op) => write!(f, "`{}` is not an ordered operation", op.name()),
            Self::NotGridFold(op) => write!(
                f,
                "`{}` is not a sum, product, max or min, the grid fold operations",
                op.name()
            ),
            Self::NoSlots => f.write_str("a grid order needs at least one slot"),
            Self::Empty(op) => write!(f, "`{}` over no elements has no value", op.name()),
        }
    }
}

impl std::error::Error for FoldError {}

fn check_partials(partials: u32) -> Result<usize, FoldError> {
    if partials == 0 || !partials.is_power_of_two() {
        return Err(FoldError::PartialsNotPowerOfTwo(partials));
    }
    Ok(partials as usize)
}

/// The `Defined` order, as a reference: element `i` joins partial `i mod P`;
/// each partial accumulates ascending from the identity; the partials combine
/// in the halving tree. Runs `Sum` and `Product`.
///
/// A partial starts at the identity and *combines* each element, so a sum of
/// only `-0.0` is `+0.0`; that is part of the definition.
///
/// # Errors
///
/// `partials` not a power of two, or `op` not `Sum`/`Product`.
pub fn defined_fold<T: FoldElement>(
    op: FoldOp,
    values: &[T],
    partials: u32,
) -> Result<T, FoldError> {
    let (identity, combine): (T, fn(T, T) -> T) = match op {
        FoldOp::Sum => (T::ZERO, |a, b| a + b),
        FoldOp::Product => (T::ONE, |a, b| a * b),
        other => return Err(FoldError::NotAlgebraic(other)),
    };
    let count = check_partials(partials)?;
    let mut part = vec![identity; count];
    for (i, &value) in values.iter().enumerate() {
        let slot = i % count;
        part[slot] = combine(part[slot], value);
    }
    let mut step = count / 2;
    while step >= 1 {
        for p in 0..step {
            part[p] = combine(part[p], part[p + step]);
        }
        step /= 2;
    }
    Ok(part[0])
}

/// The `Defined` order for an ordered operation: each partial starts unseen
/// and combines its elements ascending (element `i` carries the single
/// coordinate `i`); the halving tree then combines partials under the combine
/// law. Because the law is a total order, the result equals any other order.
///
/// # Errors
///
/// `partials` not a power of two, or `op` not an ordered operation.
pub fn defined_ordered<T: FoldElement>(
    op: FoldOp,
    values: &[T],
    partials: u32,
) -> Result<Ordered<T>, FoldError> {
    let extremum = Extremum::of(op).ok_or(FoldError::NotOrdered(op))?;
    let count = check_partials(partials)?;
    let mut part: Vec<Ordered<T>> = (0..count).map(|_| Ordered::unseen()).collect();
    for (i, &value) in values.iter().enumerate() {
        let slot = i % count;
        let element = Ordered::seen(value, vec![u32::try_from(i).unwrap_or(u32::MAX)]);
        let current = std::mem::replace(&mut part[slot], Ordered::unseen());
        part[slot] = combine_ordered(extremum, current, element);
    }
    let mut step = count / 2;
    while step >= 1 {
        for p in 0..step {
            let high = std::mem::replace(&mut part[p + step], Ordered::unseen());
            let low = std::mem::replace(&mut part[p], Ordered::unseen());
            part[p] = combine_ordered(extremum, low, high);
        }
        step /= 2;
    }
    Ok(part.swap_remove(0))
}

/// The whole-grid `Defined` order, as a reference: element `i` goes to slot
/// `(i / P) mod W`; each slot folds its elements in a `Defined` order of `P`
/// partials; the `W` slot values then fold in a `Defined` order of `P`
/// partials (slot `s` is element `s` of that fold). Runs `Sum`, `Product`,
/// `Max` and `Min`. Slots that receive no elements are skipped by the ordered
/// operations (unseen) and hold the identity for the algebraic ones.
///
/// An ordered result is the value only: its coordinate is a slot index, not a
/// global element, so equal values of different bits (`+0.0` and `-0.0`) may
/// resolve differently from a sequential scan.
///
/// # Errors
///
/// `partials` not a power of two, `slots` zero, `op` not one of the four, or
/// an ordered fold over no elements.
pub fn defined_grid_fold<T: FoldElement>(
    op: FoldOp,
    values: &[T],
    partials: u32,
    slots: u32,
) -> Result<T, FoldError> {
    if !matches!(
        op,
        FoldOp::Sum | FoldOp::Product | FoldOp::Max | FoldOp::Min
    ) {
        return Err(FoldError::NotGridFold(op));
    }
    if slots == 0 {
        return Err(FoldError::NoSlots);
    }
    check_partials(partials)?;
    let block = partials as usize;
    let slots = slots as usize;
    let mut slot_values: Vec<Vec<T>> = vec![Vec::new(); slots];
    for (i, &value) in values.iter().enumerate() {
        slot_values[(i / block) % slots].push(value);
    }
    let ordered = Extremum::of(op).is_some();
    let mut folded: Vec<T> = Vec::new();
    for slot in &slot_values {
        if ordered {
            if slot.is_empty() {
                continue;
            }
            folded.push(defined_ordered(op, slot, partials)?.value);
        } else {
            folded.push(defined_fold(op, slot, partials)?);
        }
    }
    if ordered {
        if folded.is_empty() {
            return Err(FoldError::Empty(op));
        }
        Ok(defined_ordered(op, &folded, partials)?.value)
    } else {
        defined_fold(op, &folded, partials)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f32 = f32::NAN;

    fn seen(value: f32, at: u32) -> Ordered<f32> {
        Ordered::seen(value, vec![at])
    }

    /// Equality that treats NaN as equal to NaN (bit-for-bit would be too
    /// strict: the law ignores NaN payloads).
    fn same(a: &Ordered<f32>, b: &Ordered<f32>) -> bool {
        a.seen == b.seen
            && a.coordinates == b.coordinates
            && (a.value.to_bits() == b.value.to_bits() || (a.value.is_nan() && b.value.is_nan()))
    }

    #[test]
    fn number_beats_nan_and_nan_beats_unseen() {
        let number = seen(-1.0e30, 5);
        let nan = seen(NAN, 0);
        let unseen = Ordered::<f32>::unseen();
        for extremum in [Extremum::Max, Extremum::Min] {
            assert!(outranks(extremum, &number, &nan));
            assert!(!outranks(extremum, &nan, &number));
            assert!(outranks(extremum, &nan, &unseen));
            assert!(outranks(extremum, &number, &unseen));
            assert!(!outranks(extremum, &unseen, &nan));
            assert!(same(
                &combine_ordered(extremum, nan.clone(), number.clone()),
                &number
            ));
            assert!(same(
                &combine_ordered(extremum, unseen.clone(), nan.clone()),
                &nan
            ));
        }
    }

    #[test]
    fn values_order_by_extremum_then_coordinates_ascending() {
        let (low, high) = (seen(1.0, 9), seen(2.0, 3));
        assert_eq!(
            combine_ordered(Extremum::Max, low.clone(), high.clone()),
            high
        );
        assert_eq!(
            combine_ordered(Extremum::Min, low.clone(), high.clone()),
            low
        );
        // Ties go to the first index, whichever side it arrives on.
        let (early, late) = (seen(2.0, 1), seen(2.0, 7));
        for extremum in [Extremum::Max, Extremum::Min] {
            assert_eq!(
                combine_ordered(extremum, early.clone(), late.clone()),
                early
            );
            assert_eq!(
                combine_ordered(extremum, late.clone(), early.clone()),
                early
            );
        }
        // NaN ties also go to the first coordinates.
        assert_eq!(
            combine_ordered(Extremum::Max, seen(NAN, 4), seen(NAN, 2)).coordinates,
            vec![2]
        );
        // Two unseen records stay unseen.
        assert!(!combine_ordered(Extremum::Max, Ordered::<f32>::unseen(), Ordered::unseen()).seen);
    }

    #[test]
    fn multi_axis_coordinates_compare_lexicographically() {
        let a = Ordered::seen(1.0f32, vec![1, 9]);
        let b = Ordered::seen(1.0f32, vec![2, 0]);
        assert_eq!(combine_ordered(Extremum::Max, b.clone(), a.clone()), a);
    }

    #[test]
    fn combine_is_commutative_and_associative_over_a_nasty_set() {
        let set = vec![
            Ordered::unseen(),
            seen(NAN, 0),
            seen(NAN, 3),
            seen(1.0, 2),
            seen(1.0, 5),
            seen(-0.0, 4),
            seen(0.0, 1),
            seen(f32::INFINITY, 6),
            seen(f32::NEG_INFINITY, 7),
        ];
        for extremum in [Extremum::Max, Extremum::Min] {
            for a in &set {
                for b in &set {
                    assert!(
                        same(
                            &combine_ordered(extremum, a.clone(), b.clone()),
                            &combine_ordered(extremum, b.clone(), a.clone())
                        ),
                        "commutes {a:?} {b:?}"
                    );
                    for c in &set {
                        let left = combine_ordered(
                            extremum,
                            combine_ordered(extremum, a.clone(), b.clone()),
                            c.clone(),
                        );
                        let right = combine_ordered(
                            extremum,
                            a.clone(),
                            combine_ordered(extremum, b.clone(), c.clone()),
                        );
                        assert!(same(&left, &right), "associates {a:?} {b:?} {c:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn empty_partials_hold_identity_or_unseen() {
        assert_eq!(
            FoldOp::Sum.empty_partial(),
            EmptyPartial::Identity(Identity::Zero)
        );
        assert_eq!(
            FoldOp::Product.empty_partial(),
            EmptyPartial::Identity(Identity::One)
        );
        assert_eq!(
            FoldOp::All.empty_partial(),
            EmptyPartial::Identity(Identity::True)
        );
        assert_eq!(
            FoldOp::Any.empty_partial(),
            EmptyPartial::Identity(Identity::False)
        );
        assert_eq!(
            FoldOp::Count.empty_partial(),
            EmptyPartial::Identity(Identity::Zero)
        );
        for op in [FoldOp::Max, FoldOp::Min, FoldOp::ArgMax, FoldOp::ArgMin] {
            assert_eq!(op.empty_partial(), EmptyPartial::Unseen);
            assert!(op.is_ordered());
        }
    }

    #[test]
    fn defined_sum_equals_the_stated_order_bit_for_bit() {
        let a: Vec<f32> = vec![1.0e8, 1.0, -1.0e8, 1.0, 0.1, 0.2, 0.3, 1.0e-3];
        // P = 4: partials {0,4} {1,5} {2,6} {3,7}; tree ((p0 + p2) + (p1 + p3)).
        let p0 = 0.0f32 + a[0] + a[4];
        let p1 = 0.0f32 + a[1] + a[5];
        let p2 = 0.0f32 + a[2] + a[6];
        let p3 = 0.0f32 + a[3] + a[7];
        let expected = (p0 + p2) + (p1 + p3);
        let got = defined_fold(FoldOp::Sum, &a, 4).unwrap();
        assert_eq!(got.to_bits(), expected.to_bits());
    }

    #[test]
    fn defined_sum_differs_from_naive_left_to_right() {
        // 1e8 + 1 is not representable in f32, so the naive order loses a 1;
        // two partials keep it.
        let a: Vec<f32> = vec![1.0e8, 1.0, -1.0e8, 1.0];
        let naive = a.iter().fold(0.0f32, |acc, &x| acc + x);
        let defined = defined_fold(FoldOp::Sum, &a, 2).unwrap();
        assert_eq!(naive, 1.0);
        assert_eq!(defined, 2.0);
    }

    #[test]
    fn defined_fold_is_launch_independent_by_construction() {
        // The same partial count gives the same bits however the elements are
        // later "assigned" to threads: the reference has no thread count.
        let a: Vec<f64> = (0..1000).map(|i| f64::from(i).sin() * 1.0e6).collect();
        let first = defined_fold(FoldOp::Sum, &a, 128).unwrap();
        let again = defined_fold(FoldOp::Sum, &a, 128).unwrap();
        assert_eq!(first.to_bits(), again.to_bits());
        let other = defined_fold(FoldOp::Sum, &a, 32).unwrap();
        assert_ne!(
            first.to_bits(),
            other.to_bits(),
            "a different P is a different order"
        );
    }

    #[test]
    fn defined_product_and_edge_cases() {
        assert_eq!(
            defined_fold(FoldOp::Product, &[2.0f32, 3.0, 4.0], 2).unwrap(),
            24.0
        );
        assert_eq!(defined_fold::<f32>(FoldOp::Sum, &[], 8).unwrap(), 0.0);
        assert_eq!(defined_fold::<f32>(FoldOp::Product, &[], 8).unwrap(), 1.0);
        // Fewer elements than partials: empty partials hold the identity.
        assert_eq!(defined_fold(FoldOp::Sum, &[5.0f32], 128).unwrap(), 5.0);
        assert_eq!(
            defined_fold(FoldOp::Sum, &[1.0f32], 3),
            Err(FoldError::PartialsNotPowerOfTwo(3))
        );
        assert_eq!(
            defined_fold(FoldOp::Sum, &[1.0f32], 0),
            Err(FoldError::PartialsNotPowerOfTwo(0))
        );
        assert_eq!(
            defined_fold(FoldOp::Max, &[1.0f32], 2),
            Err(FoldError::NotAlgebraic(FoldOp::Max))
        );
        // The identity is combined, not skipped: a sum of only -0.0 is +0.0.
        assert!(
            defined_fold(FoldOp::Sum, &[-0.0f32], 1)
                .unwrap()
                .is_sign_positive()
        );
    }

    #[test]
    fn a_grid_fold_refuses_the_arg_operations_instead_of_returning_a_value() {
        for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
            assert_eq!(
                defined_grid_fold(op, &[1.0f32, 3.0, 2.0], 2, 2),
                Err(FoldError::NotGridFold(op))
            );
        }
    }

    #[test]
    fn defined_ordered_is_order_independent() {
        let values: Vec<f32> = vec![3.0, NAN, 9.0, 9.0, -1.0, 9.0, f32::NEG_INFINITY, 2.0];
        for partials in [1u32, 2, 4, 8, 16] {
            let max = defined_ordered(FoldOp::ArgMax, &values, partials).unwrap();
            assert_eq!(
                (max.value, max.coordinates.clone(), max.seen),
                (9.0, vec![2], true),
                "P={partials}"
            );
            let min = defined_ordered(FoldOp::ArgMin, &values, partials).unwrap();
            assert_eq!(
                (min.value, min.coordinates.clone()),
                (f32::NEG_INFINITY, vec![6]),
                "P={partials}"
            );
        }
        let empty = defined_ordered::<f32>(FoldOp::Max, &[], 4).unwrap();
        assert!(!empty.seen);
        let all_nan = defined_ordered(FoldOp::Max, &[NAN, NAN], 2).unwrap();
        assert!(all_nan.seen && all_nan.value.is_nan() && all_nan.coordinates == vec![0]);
        assert_eq!(
            defined_ordered(FoldOp::Sum, &[1.0f32], 2),
            Err(FoldError::NotOrdered(FoldOp::Sum))
        );
    }
}
