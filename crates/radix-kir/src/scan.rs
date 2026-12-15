//! Scans: prefix operations whose order is data.
//!
//! `Scan { op, total, domain, order, output }` writes the running total of its
//! domain to `output` (element `i` goes to the place whose index expression
//! may use the domain's index variable). The scan's order is data, as for
//! folds: it is `Blocked`, a block size and the order in which the block
//! carries combine, or `TwoLevel`, which additionally folds the block carries
//! within groups before folding the group totals. Metal's scan is three
//! ordered stages with a summary record; the CPU follows the MIR runner's
//! two-pass 1,024-lane order.
//!
//! A scan is cooperative at workgroup scope: the validator requires
//! workgroup-uniform control around it, as for a barrier.
//!
//! The operation set starts narrow: today Metal admits only `f32` sum and
//! product scans and refuses exclusive extrema. Serial laws (such as the
//! streaming softmax's running-max-and-rescale) are not scans or folds: they
//! are written with `Var`, `For` and `Math`.

use crate::fold::{Domain, SlotOrder};
use crate::ir::Place;
use crate::size::Size;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ScanOp {
    Sum,
    Product,
    Max,
    Min,
}

impl ScanOp {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Product => "product",
            Self::Max => "max",
            Self::Min => "min",
        }
    }
}

/// Whether element `i`'s output includes element `i`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ScanTotal {
    Inclusive,
    Exclusive,
}

impl ScanTotal {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Inclusive => "inclusive",
            Self::Exclusive => "exclusive",
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ScanOrder {
    /// Scan each block of `block` elements, then combine block carries in
    /// `carry_order`.
    Blocked { block: Size, carry_order: SlotOrder },
    /// Scan each block of `block` elements, then fold the block carries in two
    /// levels: groups of `group` consecutive blocks, then the group totals.
    ///
    /// The association is fixed: block `b` carries
    /// `group_totals[..b / group] op blocks[(b / group) * group..b]`, where
    /// both sides fold in `carry_order` (left to right for
    /// [`SlotOrder::Ascending`], the halving tree over the next power of two
    /// for [`SlotOrder::Halving`], the identity standing in for missing
    /// slots). The left side is the group carry and folds whole group totals,
    /// each itself the fold of its blocks in `carry_order`; the right side is
    /// the in-group carry of the blocks before `b` in `b`'s own group, so
    /// block 0 of a group carries the group carry alone. A sum or product
    /// starts every block, group total and carry from its identity; an
    /// extremum starts each from its first element (its carry is nothing), so
    /// both levels carry `nothing op value = value` and the fold is the
    /// sequential one (the extremum is associative). An exclusive scan still
    /// excludes the element itself, and exclusive extrema are refused as for
    /// [`ScanOrder::Blocked`].
    ///
    /// The bits of a float scan depend on this association, so the oracle's
    /// evaluation of it is the definition.
    TwoLevel {
        block: Size,
        group: Size,
        carry_order: SlotOrder,
    },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Scan {
    pub op: ScanOp,
    pub total: ScanTotal,
    pub domain: Domain,
    pub order: ScanOrder,
    /// Where element `i`'s prefix goes.
    pub output: Place,
}
