//! Symbolic integer intervals and their control-flow lifetime during HIR typechecking.
//!
//! `flow_range_produce` derives facts from typed expressions, guards, and loop binders;
//! `control` determines which normal edges reach a merge and when mutations invalidate facts.
//! This module owns the interval algebra, binding-keyed snapshots, undo records, and live-length
//! mutation identities. `flow_range_index` and `flow_range_access` consume these facts; runtime
//! check removal and handler admission do not happen here. Type refinements share `FactValue`
//! with intervals, but their application and field-path handling remain in `control`.
//!
//! All IDs and symbols belong to one checker's resolver, type table, and interner. Producers
//! must admit only integer subjects. Each side stores at most one endpoint: conjunction may
//! choose either valid incomparable bound, while a join drops an incomparable side. A missing
//! endpoint means no bound, not an empty interval; contradictions are not an unreachable-edge
//! representation. Only literal values or identical symbolic keys are comparable. Integer
//! strictness normalization is explicit: callers normalize when adjacent literal endpoints
//! should compare as equivalent. Neither construction nor lookup validates the subject's type.
//!
//! Live list/text lengths include a source binding and mutation version. Callers classify
//! mutable bindings and aliased sources for invalidation: an immutable list binding may still
//! name mutable contents, whereas text contents are not changed in place. Snapshots restore
//! edge state, never the fresh-version counter, so separately mutated edges cannot accidentally
//! share a newly minted length identity. Joins strip endpoints whose versions no longer match.
//!
//! Operations mutate only in-memory facts and, for `axis_bound`, index canonicalization state
//! and the type table. Unknown bounds lose precision rather than produce a proof; no diagnostics,
//! files, or processes are produced here. The version counter is a `u32` with unchecked increment,
//! so freshness assumes it does not overflow during a checker run.

// Some interval constructors and queries are also exercised directly by focused flow tests.
#![cfg_attr(not(test), allow(dead_code))]

use std::cmp::Ordering;

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol;

use crate::tensor_type_directed::CountTerm;
use crate::{IndexExpr, IndexId, IndexInferState, RuntimeExtentId, TypeId, TypeTable};

/// Structural identity of a non-literal tensor-axis extent.
///
/// Index IDs are not hash-consed, so equality follows resolved terms rather than numeric IDs
/// or rendered text. This recognizes identical parameter/runtime identities and identically
/// shaped affine/divide terms, not all algebraically equivalent expressions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum AxisIdentity {
    /// A size parameter's interned name in the current checker context.
    Param(Symbol),
    /// An extent with the runtime identity supplied by index inference.
    Runtime(RuntimeExtentId),
    /// A symbolic extent shifted by a constant; no algebraic reassociation is performed here.
    Affine {
        /// The unshifted structural term.
        base: Box<AxisIdentity>,
        /// Signed offset in extent units, not bytes.
        offset: i128,
    },
    /// A symbolic exact-division term whose validity is owned by index construction/inference.
    Divide {
        /// The structural term before division.
        numerator: Box<AxisIdentity>,
        /// Divisor retained as part of identity; it is not validated in this representation.
        divisor: u64,
    },
}

/// The value named by an interval endpoint, independent of lower/upper direction.
/// A binding or source ID is local to this checker run, not a persistent source identity.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum BoundKey {
    /// A compile-time integer.
    Const(i128),
    /// A non-literal tensor-axis extent.
    Axis(AxisIdentity),
    /// The live length of a list/text source shifted by a constant `offset`
    /// (`len + offset`). `source` identifies the binding and `version` identifies
    /// its length at a particular mutation state. Once that dependency is
    /// invalidated, later length reads cannot match a surviving stale endpoint.
    LiveLength {
        source: DefId,
        version: u32,
        offset: i128,
    },
    /// The value of an immutable binding (a captured loop endpoint or `let`).
    /// Producers must not use this for mutable bindings: the key has no mutation version.
    /// Binding equality is definition identity, not equality of initializers or source spelling.
    Binding(DefId),
}

impl BoundKey {
    /// Order two bounds when both are literals, identical symbolic keys, or
    /// live-length keys on the same `(source, version)`; `None` otherwise.
    fn compare(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Some(a.cmp(b)),
            (
                Self::LiveLength {
                    source: s1,
                    version: v1,
                    offset: o1,
                },
                Self::LiveLength {
                    source: s2,
                    version: v2,
                    offset: o2,
                },
            ) if s1 == s2 && v1 == v2 => Some(o1.cmp(o2)),
            _ if self == other => Some(Ordering::Equal),
            _ => None,
        }
    }

    /// Extract the source and mutation version only for `LiveLength`; other keys yield `None`.
    pub(super) fn live_length_source(&self) -> Option<(DefId, u32)> {
        match self {
            Self::LiveLength {
                source, version, ..
            } => Some((*source, *version)),
            _ => None,
        }
    }
}

/// One interval endpoint: `value ≽ key` (or `value > key` when strict) for a
/// lower endpoint, `value ≼ key` (or `<`) for an upper one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Endpoint {
    /// Literal or symbolic value against which the subject is compared.
    pub(super) key: BoundKey,
    /// Exclude the key itself (`>` for a lower bound, `<` for an upper bound).
    pub(super) strict: bool,
}

impl Endpoint {
    /// Construct an endpoint without normalizing integer strictness or checking consistency.
    pub(super) fn new(key: BoundKey, strict: bool) -> Self {
        Self { key, strict }
    }

    /// Shift this endpoint by a constant integer `delta` using checked `i128`
    /// arithmetic. Zero shift preserves every endpoint kind unchanged; non-zero
    /// shifts apply to `Const` and `LiveLength` keys and decline on overflow or
    /// other symbolic keys.
    pub(super) fn shift(&self, delta: i128) -> Option<Self> {
        if delta == 0 {
            return Some(self.clone());
        }
        match &self.key {
            BoundKey::Const(value) => value
                .checked_add(delta)
                .map(|sum| Self::new(BoundKey::Const(sum), self.strict)),
            BoundKey::LiveLength {
                source,
                version,
                offset,
            } => offset.checked_add(delta).map(|new_offset| {
                Self::new(
                    BoundKey::LiveLength {
                        source: *source,
                        version: *version,
                        offset: new_offset,
                    },
                    self.strict,
                )
            }),
            BoundKey::Axis(_) | BoundKey::Binding(_) => None,
        }
    }

    /// Effective inclusive integer offset when this endpoint names a `LiveLength`
    /// key: `step` is `+1` for lower bounds (`> L + o` ↔ `≥ L + o + 1`) and `-1`
    /// for upper bounds (`< L + o` ↔ `≤ L + o - 1`). Returns `None` on overflow
    /// or non-`LiveLength` keys.
    fn live_length_inclusive(&self, step: i128) -> Option<(DefId, u32, i128)> {
        let BoundKey::LiveLength {
            source,
            version,
            offset,
        } = self.key
        else {
            return None;
        };
        let eff = if self.strict {
            offset.checked_add(step)?
        } else {
            offset
        };
        Some((source, version, eff))
    }

    /// A strict literal endpoint moved `step` to the adjacent integer and made
    /// non-strict; anything else unchanged. Callers supply `1` for a lower side and `-1` for
    /// an upper side. Overflow retains the original strict bound rather than wrapping it.
    fn normalized(self, step: i128) -> Self {
        match (&self.key, self.strict) {
            (BoundKey::Const(value), true) => match value.checked_add(step) {
                Some(adjacent) => Self::new(BoundKey::Const(adjacent), false),
                None => self,
            },
            _ => self,
        }
    }
}

/// How many incomparable symbolic ceilings one interval may retain.
/// A tighter comparable ceiling still replaces a weaker one. Past this limit,
/// further ceilings are dropped; a dropped ceiling is not a proof.
pub(super) const MAX_CEILINGS: usize = 4;

/// An integer interval with one lower endpoint and a bounded set of ceilings.
///
/// An absent endpoint is unbounded on that side; the default has no useful constraints.
/// `hi` is the first retained ceiling. `extra_hi` holds further ceilings that are
/// not ordered against it (two live lengths, for example). Construction does not
/// verify that the sides admit any common value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct IntRange {
    /// Lower constraint, or `None` when no lower bound is known.
    pub(super) lo: Option<Endpoint>,
    /// First upper constraint, or `None` when no upper bound is known.
    pub(super) hi: Option<Endpoint>,
    /// Further incomparable ceilings, after `hi`. Empty when `hi` is absent.
    pub(super) extra_hi: Vec<Endpoint>,
}

impl IntRange {
    /// Construct a lower-bounded interval with no upper constraint.
    pub(super) fn from_lo(key: BoundKey, strict: bool) -> Self {
        Self {
            lo: Some(Endpoint::new(key, strict)),
            hi: None,
            extra_hi: Vec::new(),
        }
    }

    /// Construct an upper-bounded interval with no lower constraint.
    pub(super) fn from_hi(key: BoundKey, strict: bool) -> Self {
        Self {
            lo: None,
            hi: Some(Endpoint::new(key, strict)),
            extra_hi: Vec::new(),
        }
    }

    /// The interval holding exactly the value `key` names.
    pub(super) fn exact(key: BoundKey) -> Self {
        Self {
            lo: Some(Endpoint::new(key.clone(), false)),
            hi: Some(Endpoint::new(key, false)),
            extra_hi: Vec::new(),
        }
    }

    /// Integer strictness normalised: a strict literal endpoint becomes the
    /// adjacent non-strict integer (`> 5` is `≽ 6`, `< 5` is `≼ 4`). Only
    /// sound for integer subjects, which is all the producers admit. A strict
    /// symbolic endpoint stays strict: it has no adjacent literal.
    pub(super) fn normalized(self) -> Self {
        let mut range = Self {
            lo: self.lo.map(|lo| lo.normalized(1)),
            hi: None,
            extra_hi: Vec::new(),
        };
        range.set_ceilings(
            self.hi
                .into_iter()
                .chain(self.extra_hi)
                .map(|hi| hi.normalized(-1))
                .collect(),
        );
        range
    }

    /// Every retained ceiling, primary first.
    pub(super) fn ceilings(&self) -> impl Iterator<Item = &Endpoint> {
        self.hi.iter().chain(self.extra_hi.iter())
    }

    /// Install ceilings, keeping at most [`MAX_CEILINGS`].
    /// The first entry becomes `hi`. An empty list clears the upper side.
    pub(super) fn set_ceilings(&mut self, ceilings: Vec<Endpoint>) {
        let mut ceilings = ceilings;
        if ceilings.len() > MAX_CEILINGS {
            let mut ranked: Vec<(usize, u8, Endpoint)> = ceilings
                .into_iter()
                .enumerate()
                .map(|(index, endpoint)| (index, usefulness(&endpoint.key, false), endpoint))
                .collect();
            ranked.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
            ranked.truncate(MAX_CEILINGS);
            ranked.sort_by_key(|entry| entry.0);
            ceilings = ranked.into_iter().map(|entry| entry.2).collect();
        }
        let mut ceilings = ceilings.into_iter();
        self.hi = ceilings.next();
        self.extra_hi = ceilings.collect();
    }

    /// A conservative range of `max(a, b)`: either operand can supply a lower bound,
    /// but both must supply comparable upper bounds to retain an upper side. Incomparable
    /// lower bounds use the same precision heuristic as conjunction, not an ordering proof.
    pub(super) fn max_of(&self, other: &Self) -> Self {
        let mut range = Self {
            lo: meet_side(self.lo.as_ref(), other.lo.as_ref(), Ordering::Greater),
            hi: None,
            extra_hi: Vec::new(),
        };
        range.set_ceilings(hull_ceilings(self, other));
        range
    }

    /// A conservative range of `min(a, b)`: either operand can supply an upper bound,
    /// but both must supply comparable lower bounds to retain a lower side. Incomparable
    /// upper bounds are all retained, up to [`MAX_CEILINGS`].
    pub(super) fn min_of(&self, other: &Self) -> Self {
        let mut range = Self {
            lo: hull_side(self.lo.as_ref(), other.lo.as_ref(), Ordering::Less),
            hi: None,
            extra_hi: Vec::new(),
        };
        range.set_ceilings(meet_ceilings(self, other));
        range
    }

    /// Whether neither side carries a constraint; this does not test for an empty value set.
    pub(super) fn is_unbounded(&self) -> bool {
        self.lo.is_none() && self.hi.is_none() && self.extra_hi.is_empty()
    }

    /// Conjoin two facts, keeping the stronger comparable endpoint on each side.
    /// Incomparable ceilings are both kept, up to [`MAX_CEILINGS`]; past that, the
    /// least useful later ceilings are dropped. This operation does not detect
    /// contradictions.
    pub(super) fn meet(&self, other: &Self) -> Self {
        let mut range = Self {
            lo: meet_side(self.lo.as_ref(), other.lo.as_ref(), Ordering::Greater),
            hi: None,
            extra_hi: Vec::new(),
        };
        range.set_ceilings(meet_ceilings(self, other));
        range
    }

    /// The conservative hull across two normal edges: per side keep the weaker
    /// endpoint; a ceiling survives only when both edges prove a comparable one.
    /// `None` when nothing useful remains.
    pub(super) fn hull(&self, other: &Self) -> Option<Self> {
        let mut joined = Self {
            lo: hull_side(self.lo.as_ref(), other.lo.as_ref(), Ordering::Less),
            hi: None,
            extra_hi: Vec::new(),
        };
        joined.set_ceilings(hull_ceilings(self, other));
        (!joined.is_unbounded()).then_some(joined)
    }

    /// Whether the lower endpoint proves `value ≽ key` (`>` when `strict`).
    /// Missing or incomparable endpoints return `false`; normalize integer strictness first
    /// when adjacent literal values should compare as equivalent constraints.
    pub(super) fn proves_at_least(&self, key: &BoundKey, strict: bool) -> bool {
        let Some(lo) = &self.lo else { return false };
        if let (
            Some((s1, v1, lo_eff)),
            BoundKey::LiveLength {
                source: s2,
                version: v2,
                offset: o2,
            },
        ) = (lo.live_length_inclusive(1), key)
            && s1 == *s2
            && v1 == *v2
            && let Some(req_eff) = if strict { o2.checked_add(1) } else { Some(*o2) }
        {
            return lo_eff >= req_eff;
        }
        match lo.key.compare(key) {
            Some(Ordering::Greater) => true,
            Some(Ordering::Equal) => lo.strict || !strict,
            _ => false,
        }
    }

    /// Whether any ceiling proves `value ≼ key` (`<` when `strict`).
    /// Missing or incomparable endpoints return `false`; the opposite side is not consulted.
    pub(super) fn proves_at_most(&self, key: &BoundKey, strict: bool) -> bool {
        self.ceilings()
            .any(|hi| endpoint_proves_at_most(hi, key, strict))
    }

    /// Visit present endpoints lower-first; one exact range can yield the same key twice.
    fn endpoints(&self) -> impl Iterator<Item = &Endpoint> {
        self.lo.iter().chain(self.ceilings())
    }

    /// Every `(source, version)` live-length identity an endpoint mentions.
    fn live_length_sources(&self) -> impl Iterator<Item = (DefId, u32)> + '_ {
        self.endpoints()
            .filter_map(|endpoint| endpoint.key.live_length_source())
    }
}

/// How useful an endpoint key is to a consumer, to choose between two valid but
/// incomparable ones. A lower side wants an absolute floor first. An upper side
/// wants a relation to a length or extent first, then a literal ceiling; a bare
/// binding bound is the weakest, since it only restates the value's own name.
fn usefulness(key: &BoundKey, lower: bool) -> u8 {
    match (key, lower) {
        (BoundKey::Const(_), true) | (BoundKey::Axis(_) | BoundKey::LiveLength { .. }, false) => 3,
        (BoundKey::Axis(_) | BoundKey::LiveLength { .. }, true) | (BoundKey::Const(_), false) => 2,
        (BoundKey::Binding(_), _) => 1,
    }
}

/// Deterministic tie-breaker for two integer-equivalent `LiveLength` endpoints
/// so `meet` and `hull` remain commutative and prefer zero-offset canonical forms
/// like `(len + 0, strict: true)` over `(len - 1, strict: false)`.
fn canonical_live_length_endpoint(a: &Endpoint, b: &Endpoint) -> Endpoint {
    let key = |ep: &Endpoint| match ep.key {
        BoundKey::LiveLength { offset, .. } => (offset.unsigned_abs(), offset, ep.strict),
        _ => (u128::MAX, 0, ep.strict),
    };
    if key(a) <= key(b) {
        a.clone()
    } else {
        b.clone()
    }
}

/// Whether one ceiling proves `value ≼ key` (`<` when `strict`).
fn endpoint_proves_at_most(hi: &Endpoint, key: &BoundKey, strict: bool) -> bool {
    if let (
        Some((s1, v1, hi_eff)),
        BoundKey::LiveLength {
            source: s2,
            version: v2,
            offset: o2,
        },
    ) = (hi.live_length_inclusive(-1), key)
        && s1 == *s2
        && v1 == *v2
        && let Some(req_eff) = if strict { o2.checked_sub(1) } else { Some(*o2) }
    {
        return hi_eff <= req_eff;
    }
    match hi.key.compare(key) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => hi.strict || !strict,
        _ => false,
    }
}

/// How two upper endpoints compare. `Tighter` means `left` is the stronger ceiling.
enum UpperOrder {
    Tighter,
    Looser,
    Equal(Endpoint),
    Incomparable,
}

fn upper_order(left: &Endpoint, right: &Endpoint) -> UpperOrder {
    if let (Some((s1, v1, left_eff)), Some((s2, v2, right_eff))) = (
        left.live_length_inclusive(-1),
        right.live_length_inclusive(-1),
    ) && s1 == s2
        && v1 == v2
    {
        return match left_eff.cmp(&right_eff) {
            Ordering::Equal => UpperOrder::Equal(canonical_live_length_endpoint(left, right)),
            Ordering::Less => UpperOrder::Tighter,
            Ordering::Greater => UpperOrder::Looser,
        };
    }
    match left.key.compare(&right.key) {
        Some(Ordering::Equal) => {
            UpperOrder::Equal(Endpoint::new(left.key.clone(), left.strict || right.strict))
        }
        Some(Ordering::Less) => UpperOrder::Tighter,
        Some(Ordering::Greater) => UpperOrder::Looser,
        None => UpperOrder::Incomparable,
    }
}

/// Conjunction of ceilings: keep the tighter of a comparable pair and every
/// incomparable survivor, in encounter order.
fn meet_ceilings(left: &IntRange, right: &IntRange) -> Vec<Endpoint> {
    let mut kept: Vec<Endpoint> = Vec::new();
    for endpoint in left.ceilings().chain(right.ceilings()) {
        absorb_tighter(&mut kept, endpoint.clone());
    }
    // A strictly more useful incomparable ceiling still wins, as a single
    // endpoint did. Equal usefulness (two live lengths, two axes) keeps each.
    drop_less_useful(&mut kept);
    kept
}

fn absorb_tighter(kept: &mut Vec<Endpoint>, endpoint: Endpoint) {
    let mut index = 0;
    while index < kept.len() {
        match upper_order(&kept[index], &endpoint) {
            UpperOrder::Tighter => return,
            UpperOrder::Equal(merged) => {
                kept[index] = merged;
                return;
            }
            UpperOrder::Looser => {
                kept.remove(index);
            }
            UpperOrder::Incomparable => index += 1,
        }
    }
    kept.push(endpoint);
}

/// Join of ceilings: a result ceiling is the weaker end of a comparable pair,
/// so a bound that only one edge knows does not survive.
fn hull_ceilings(left: &IntRange, right: &IntRange) -> Vec<Endpoint> {
    let mut kept: Vec<Endpoint> = Vec::new();
    for left_hi in left.ceilings() {
        for right_hi in right.ceilings() {
            let Some(weaker) = hull_side(Some(left_hi), Some(right_hi), Ordering::Greater) else {
                continue;
            };
            absorb_weaker(&mut kept, weaker);
        }
    }
    drop_less_useful(&mut kept);
    kept
}

fn drop_less_useful(kept: &mut Vec<Endpoint>) {
    let Some(best) = kept
        .iter()
        .map(|endpoint| usefulness(&endpoint.key, false))
        .max()
    else {
        return;
    };
    kept.retain(|endpoint| usefulness(&endpoint.key, false) == best);
}

fn absorb_weaker(kept: &mut Vec<Endpoint>, endpoint: Endpoint) {
    let mut index = 0;
    while index < kept.len() {
        match upper_order(&kept[index], &endpoint) {
            UpperOrder::Looser => return,
            UpperOrder::Equal(merged) => {
                // A join keeps strictness only when both sides are strict.
                kept[index] = Endpoint::new(merged.key, kept[index].strict && endpoint.strict);
                return;
            }
            UpperOrder::Tighter => {
                kept.remove(index);
            }
            UpperOrder::Incomparable => index += 1,
        }
    }
    kept.push(endpoint);
}

/// `want` is `Greater` when the stronger endpoint is the larger one (lower
/// bounds) and `Less` when it is the smaller one (upper bounds).
fn meet_side(a: Option<&Endpoint>, b: Option<&Endpoint>, want: Ordering) -> Option<Endpoint> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let step = if want == Ordering::Greater { 1 } else { -1 };
            if let (Some((s1, v1, a_eff)), Some((s2, v2, b_eff))) =
                (a.live_length_inclusive(step), b.live_length_inclusive(step))
                && s1 == s2
                && v1 == v2
            {
                return Some(match a_eff.cmp(&b_eff) {
                    Ordering::Equal => canonical_live_length_endpoint(a, b),
                    order if order == want => a.clone(),
                    _ => b.clone(),
                });
            }
            Some(match a.key.compare(&b.key) {
                Some(Ordering::Equal) => Endpoint::new(a.key.clone(), a.strict || b.strict),
                Some(order) if order == want => a.clone(),
                Some(_) => b.clone(),
                // Two valid but incomparable endpoints: keep one. A lower side
                // keeps an absolute floor (consumers need `0 ≼ i`); an upper side
                // keeps a relation (consumers need `i < len`).
                None => {
                    let lower = want == Ordering::Greater;
                    if usefulness(&b.key, lower) > usefulness(&a.key, lower) {
                        b.clone()
                    } else {
                        a.clone()
                    }
                }
            })
        }
        (Some(only), None) | (None, Some(only)) => Some(only.clone()),
        (None, None) => None,
    }
}

/// `weaker` is `Less` for lower bounds (the smaller is weaker) and `Greater`
/// for upper bounds.
fn hull_side(a: Option<&Endpoint>, b: Option<&Endpoint>, weaker: Ordering) -> Option<Endpoint> {
    let (a, b) = (a?, b?);
    let step = if weaker == Ordering::Less { 1 } else { -1 };
    if let (Some((s1, v1, a_eff)), Some((s2, v2, b_eff))) =
        (a.live_length_inclusive(step), b.live_length_inclusive(step))
        && s1 == s2
        && v1 == v2
    {
        return Some(match a_eff.cmp(&b_eff) {
            Ordering::Equal => canonical_live_length_endpoint(a, b),
            order if order == weaker => a.clone(),
            _ => b.clone(),
        });
    }
    match a.key.compare(&b.key)? {
        Ordering::Equal => Some(Endpoint::new(a.key.clone(), a.strict && b.strict)),
        order if order == weaker => Some(a.clone()),
        _ => Some(b.clone()),
    }
}

/// What a condition (or other fact producer) establishes about one subject: a
/// narrowed type, an integer interval, or both.
#[derive(Clone, Debug, Default)]
pub(super) struct FactValue {
    /// Narrowed semantic type in the current arena; `None` means no type refinement.
    pub(super) ty: Option<TypeId>,
    /// Integer constraint; `None` means no interval refinement. Applied only to binding keys.
    pub(super) range: Option<IntRange>,
}

impl FactValue {
    /// Construct a type-only refinement without an integer constraint.
    pub(super) fn ty(ty: TypeId) -> Self {
        Self {
            ty: Some(ty),
            range: None,
        }
    }

    /// Construct an interval-only refinement, leaving the subject's type unchanged.
    #[allow(dead_code)]
    pub(super) fn range(range: IntRange) -> Self {
        Self {
            ty: None,
            range: Some(range),
        }
    }
}

/// Provenance of a binding initialized from `haystack.find(needle[, off])`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FindOrigin {
    pub(super) haystack: DefId,
    pub(super) haystack_version: u32,
    pub(super) needle_min_len: i128,
    pub(super) needle_source: Option<(DefId, u32)>,
    pub(super) min_offset: i128,
}

/// Owned interval and version state for one control-flow edge.
/// Restore only into the originating flow engine; the fresh-version allocator is not captured.
/// A default snapshot has no facts and implicit version zero for every source. It carries no
/// reachability flag: the control-flow caller decides whether this edge reaches a merge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RangeSnapshot {
    /// Constraints on binding values; a missing entry conveys no flow interval.
    facts: FxHashMap<DefId, IntRange>,
    /// Current length identity per source; absent sources implicitly have version zero.
    versions: FxHashMap<DefId, u32>,
    /// Pairwise equalities between live collection lengths at these source versions.
    equal_lengths: FxHashSet<((DefId, u32), (DefId, u32))>,
    /// Directional length inequalities `(source, floor)` meaning `source.length() ≽ floor.length()`.
    length_at_least: FxHashSet<((DefId, u32), (DefId, u32))>,
    /// Proven constant lower bounds on live collection lengths at these source versions (`len ≽ bound`).
    min_lengths: FxHashMap<(DefId, u32), i128>,
    /// Proven constant upper bounds on live collection lengths at these source versions (`len ≼ bound`).
    max_lengths: FxHashMap<(DefId, u32), i128>,
    /// Bindings initialized from `haystack.find(...)` at a live version of `haystack`.
    find_origins: FxHashMap<DefId, FindOrigin>,
    /// Equal products of immutable size parameters, in canonical orientation.
    equal_counts: FxHashSet<(CountTerm, CountTerm)>,
}

impl RangeSnapshot {
    /// Borrow a binding's interval recorded in this snapshot, if any.
    pub(super) fn fact(&self, subject: DefId) -> Option<&IntRange> {
        self.facts.get(&subject)
    }

    /// Strip endpoints whose live-length version differs from their source's current version,
    /// then drop facts left with no endpoints. Versions are identities, not numeric orderings.
    fn prune_stale(&mut self) {
        let versions = &self.versions;
        let current = |key: &BoundKey| match key {
            BoundKey::LiveLength {
                source, version, ..
            } => versions.get(source).copied().unwrap_or(0) == *version,
            _ => true,
        };
        for range in self.facts.values_mut() {
            range.lo = range.lo.take().filter(|lo| current(&lo.key));
            let kept = range
                .ceilings()
                .filter(|hi| current(&hi.key))
                .cloned()
                .collect();
            range.set_ceilings(kept);
        }
        self.facts.retain(|_, range| !range.is_unbounded());
        self.equal_lengths.retain(|pair| {
            pair.0.1 == versions.get(&pair.0.0).copied().unwrap_or(0)
                && pair.1.1 == versions.get(&pair.1.0).copied().unwrap_or(0)
        });
        self.length_at_least.retain(|pair| {
            pair.0.1 == versions.get(&pair.0.0).copied().unwrap_or(0)
                && pair.1.1 == versions.get(&pair.1.0).copied().unwrap_or(0)
        });
        self.min_lengths
            .retain(|(source, version), _| *version == versions.get(source).copied().unwrap_or(0));
        self.max_lengths
            .retain(|(source, version), _| *version == versions.get(source).copied().unwrap_or(0));
        self.find_origins.retain(|_, origin| {
            origin.haystack_version == versions.get(&origin.haystack).copied().unwrap_or(0)
        });
    }

    fn min_length_for(&self, source: DefId, version: u32) -> i128 {
        if self.versions.get(&source).copied().unwrap_or(0) != version {
            return 0;
        }
        self.min_lengths
            .get(&(source, version))
            .copied()
            .unwrap_or(0)
    }

    fn binding_known_lo(
        &self,
        def_id: DefId,
        binding_lo: &impl Fn(DefId) -> Option<i128>,
    ) -> Option<i128> {
        let fact_lo = self
            .facts
            .get(&def_id)
            .and_then(|range| range.lo.as_ref())
            .and_then(|ep| match ep.key {
                BoundKey::Const(value) => {
                    if ep.strict {
                        value.checked_add(1)
                    } else {
                        Some(value)
                    }
                }
                _ => None,
            });
        match (fact_lo, binding_lo(def_id)) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    fn lower_const_inclusive(
        &self,
        range: &IntRange,
        binding_lo: &impl Fn(DefId) -> Option<i128>,
    ) -> Option<i128> {
        let lo = range.lo.as_ref()?;
        let base = match &lo.key {
            BoundKey::Const(value) => *value,
            BoundKey::Axis(axis) => axis_min_offset(axis)?,
            BoundKey::LiveLength {
                source,
                version,
                offset,
            } => {
                if self.versions.get(source).copied().unwrap_or(0) != *version {
                    return None;
                }
                self.min_length_for(*source, *version)
                    .checked_add(*offset)?
            }
            BoundKey::Binding(def_id) => self.binding_known_lo(*def_id, binding_lo)?,
        };
        if lo.strict {
            base.checked_add(1)
        } else {
            Some(base)
        }
    }

    fn proves_ceiling_from_edge(
        &self,
        range: &IntRange,
        key: &BoundKey,
        strict: bool,
        binding_lo: &impl Fn(DefId) -> Option<i128>,
    ) -> bool {
        if range.proves_at_most(key, strict) {
            return true;
        }
        range.ceilings().any(|ep| {
            let BoundKey::Const(c_val) = ep.key else {
                return false;
            };
            let Some(v_eff) = (if ep.strict {
                c_val.checked_sub(1)
            } else {
                Some(c_val)
            }) else {
                return false;
            };
            match key {
                BoundKey::Const(k) => {
                    if strict {
                        v_eff < *k
                    } else {
                        v_eff <= *k
                    }
                }
                BoundKey::Axis(axis) => axis_min_offset(axis)
                    .is_some_and(|min| if strict { v_eff < min } else { v_eff <= min }),
                BoundKey::LiveLength {
                    source,
                    version,
                    offset,
                } => {
                    self.versions.get(source).copied().unwrap_or(0) == *version
                        && self
                            .min_length_for(*source, *version)
                            .checked_add(*offset)
                            .is_some_and(|bound| {
                                if strict {
                                    v_eff < bound
                                } else {
                                    v_eff <= bound
                                }
                            })
                }
                BoundKey::Binding(def_id) => self
                    .binding_known_lo(*def_id, binding_lo)
                    .is_some_and(|b_lo| if strict { v_eff < b_lo } else { v_eff <= b_lo }),
            }
        })
    }

    /// Join `IntRange`s across edges while consulting each edge's `RangeSnapshot`
    /// so constant clamps (e.g. `n ← 0`) keep symbolic ceilings known `>= 0` on that edge.
    pub(super) fn hull_with_edges(
        edges: &[(&IntRange, &Self)],
        binding_lo: &impl Fn(DefId) -> Option<i128>,
    ) -> Option<IntRange> {
        let (first, rest) = edges.split_first()?;
        if rest.is_empty() {
            let normalized = first.0.clone().normalized();
            return (!normalized.is_unbounded()).then_some(normalized);
        }
        let mut lo = first.0.lo.clone();
        for (edge_range, _) in rest {
            lo = hull_side(lo.as_ref(), edge_range.lo.as_ref(), Ordering::Less);
            if lo.is_none() {
                break;
            }
        }
        if lo.is_none() {
            let fallback_lo = edges
                .iter()
                .map(|(edge_range, snap)| snap.lower_const_inclusive(edge_range, binding_lo))
                .try_fold(None::<i128>, |acc, item| {
                    let val = item?;
                    Some(Some(acc.map_or(val, |cur| cur.min(val))))
                })
                .flatten();
            lo = fallback_lo.map(|val| Endpoint::new(BoundKey::Const(val), false));
        }

        let mut kept: Vec<Endpoint> = first.0.ceilings().cloned().collect();
        for (edge_range, _) in rest {
            let mut next = Vec::new();
            for left_hi in &kept {
                for right_hi in edge_range.ceilings() {
                    if let Some(weaker) =
                        hull_side(Some(left_hi), Some(right_hi), Ordering::Greater)
                    {
                        absorb_weaker(&mut next, weaker);
                    }
                }
            }
            kept = next;
        }
        // WHY: a branch assigning `0` carries ceiling `Const(0)`, which `BoundKey::compare`
        // considers incomparable to `Axis(C)`, `LiveLength(c)`, or `Binding(c_len)`. When the
        // branch edge proves `0 <= ceiling`, retaining that ceiling preserves clamp invariants.
        for (edge_range, _) in edges {
            for candidate in edge_range.ceilings() {
                if edges.iter().all(|(r, snap)| {
                    snap.proves_ceiling_from_edge(r, &candidate.key, candidate.strict, binding_lo)
                }) {
                    absorb_weaker(&mut kept, candidate.clone());
                }
            }
        }
        drop_less_useful(&mut kept);

        let mut joined = IntRange {
            lo,
            hi: None,
            extra_hi: Vec::new(),
        };
        joined.set_ceilings(kept);
        (!joined.is_unbounded()).then_some(joined)
    }
}

fn axis_min_offset(axis: &AxisIdentity) -> Option<i128> {
    match axis {
        AxisIdentity::Param(_) | AxisIdentity::Runtime(_) => Some(0),
        AxisIdentity::Affine { base, offset } => axis_min_offset(base)?.checked_add(*offset),
        AxisIdentity::Divide { numerator, divisor } => {
            let min = axis_min_offset(numerator)?;
            (min >= 0 && *divisor > 0).then(|| min / i128::from(*divisor))
        }
    }
}

/// Undo record for one `RangeFlow::assume` on the same subject and engine.
/// Retract nested assumptions in reverse order; this is not a whole-edge snapshot.
/// The applied-value comparison detects a changed interval, not the history of every mutation.
pub(super) struct RangeUndo {
    /// Previous interval; `None` means the subject originally had no entry.
    prior: Option<IntRange>,
    /// Interval installed by the assumption, used to detect intervening changes.
    applied: IntRange,
}

/// Undo record for one `RangeFlow::assume_min_length` on the same versioned source.
/// Retract nested assumptions in reverse order; equality guards prevent resurrecting
/// bounds killed by intervening mutations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MinLengthUndo {
    key: (DefId, u32),
    prior: Option<i128>,
    applied: i128,
}

impl MinLengthUndo {
    /// The collection binding whose live length this undo record constrains.
    pub(super) fn source(&self) -> DefId {
        self.key.0
    }
}

/// The live interval facts, owned by the checker next to the type facts.
#[derive(Debug, Default)]
pub(super) struct RangeFlow {
    /// Facts and source versions at the checker's current evaluation point.
    now: RangeSnapshot,
    /// Source of fresh mutation versions. Deliberately outside the snapshot: a restore never
    /// rewinds it, so a version minted on one edge is never reused on another before overflow.
    next_version: u32,
}

impl RangeFlow {
    /// Clone current edge state for a later restore or join; does not advance versions.
    pub(super) fn snapshot(&self) -> RangeSnapshot {
        self.now.clone()
    }

    /// Replace current facts and versions from an earlier edge of this engine.
    /// The caller owns branch ordering; the fresh-version counter deliberately stays advanced.
    pub(super) fn restore(&mut self, snapshot: &RangeSnapshot) {
        self.now.clone_from(snapshot);
    }

    /// Borrow the current binding constraint; `None` means no recorded flow interval.
    pub(super) fn get(&self, subject: DefId) -> Option<&IntRange> {
        self.now.facts.get(&subject)
    }

    /// Unmodified sources use the implicit initial version zero.
    pub(super) fn version_of(&self, source: DefId) -> u32 {
        self.now.versions.get(&source).copied().unwrap_or(0)
    }

    /// Canonical live-length identity of `source` right now. Does not validate the type or
    /// register a dependency; that happens when an interval endpoint stores the key.
    pub(super) fn live_length(&self, source: DefId) -> BoundKey {
        BoundKey::LiveLength {
            source,
            version: self.version_of(source),
            offset: 0,
        }
    }

    /// Record that two current collection lengths are equal on this control-flow edge.
    /// Returns the canonical versioned pair if it was newly inserted.
    pub(super) fn assume_equal_length(
        &mut self,
        left: DefId,
        right: DefId,
    ) -> Option<((DefId, u32), (DefId, u32))> {
        let left = (left, self.version_of(left));
        let right = (right, self.version_of(right));
        if left == right {
            return None;
        }
        let pair = if (left.0.0, left.1) <= (right.0.0, right.1) {
            (left, right)
        } else {
            (right, left)
        };
        self.now.equal_lengths.insert(pair).then_some(pair)
    }

    /// Take back a prior `assume_equal_length` insertion using the exact versioned pair.
    pub(super) fn retract_equal_length(&mut self, pair: ((DefId, u32), (DefId, u32))) {
        self.now.equal_lengths.remove(&pair);
    }

    /// Record that `source.length() ≽ floor.length()` at their current versions.
    /// Returns the versioned pair if newly inserted.
    pub(super) fn assume_length_at_least(
        &mut self,
        source: DefId,
        floor: DefId,
    ) -> Option<((DefId, u32), (DefId, u32))> {
        if source == floor {
            return None;
        }
        let pair = (
            (source, self.version_of(source)),
            (floor, self.version_of(floor)),
        );
        self.now.length_at_least.insert(pair).then_some(pair)
    }

    /// Take back a prior `assume_length_at_least` insertion using the exact versioned pair.
    pub(super) fn retract_length_at_least(&mut self, pair: ((DefId, u32), (DefId, u32))) {
        self.now.length_at_least.remove(&pair);
    }

    /// Whether this edge proves `source.length() ≽ floor.length()` at current versions.
    pub(super) fn proves_length_at_least(&self, source: DefId, floor: DefId) -> bool {
        if source == floor || self.proves_equal_length(source, floor) {
            return true;
        }
        if self.now.length_at_least.is_empty() {
            return false;
        }
        let source_v = (source, self.version_of(source));
        let floor_v = (floor, self.version_of(floor));
        if self.now.length_at_least.contains(&(source_v, floor_v)) {
            return true;
        }
        let mut visited: FxHashSet<(DefId, u32)> = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        visited.insert(source_v);
        queue.push_back(source_v);
        while let Some(cur) = queue.pop_front() {
            for &(src, flr) in &self.now.length_at_least {
                if src != cur || flr.1 != self.version_of(flr.0) {
                    continue;
                }
                if flr == floor_v {
                    return true;
                }
                if visited.insert(flr) {
                    queue.push_back(flr);
                }
            }
            for &(a, b) in &self.now.equal_lengths {
                let next = if a == cur {
                    b
                } else if b == cur {
                    a
                } else {
                    continue;
                };
                if next.1 != self.version_of(next.0) {
                    continue;
                }
                if next == floor_v {
                    return true;
                }
                if visited.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        false
    }

    /// Whether this edge carries an equality proof for the two current source lengths.
    pub(super) fn proves_equal_length(&self, left: DefId, right: DefId) -> bool {
        if left == right {
            return true;
        }
        let left_v = (left, self.version_of(left));
        let right_v = (right, self.version_of(right));
        let pair = if (left_v.0.0, left_v.1) <= (right_v.0.0, right_v.1) {
            (left_v, right_v)
        } else {
            (right_v, left_v)
        };
        if self.now.equal_lengths.contains(&pair) {
            return true;
        }
        if self.now.equal_lengths.len() <= 1 {
            return false;
        }
        // Transitive reachability across current-version equal-length pairs.
        let mut visited: FxHashSet<(DefId, u32)> = FxHashSet::default();
        let mut queue = std::collections::VecDeque::new();
        visited.insert(left_v);
        queue.push_back(left_v);
        while let Some(cur) = queue.pop_front() {
            for &(a, b) in &self.now.equal_lengths {
                let next = if a == cur {
                    b
                } else if b == cur {
                    a
                } else {
                    continue;
                };
                if next.1 != self.version_of(next.0) {
                    continue;
                }
                if next == right_v {
                    return true;
                }
                if visited.insert(next) {
                    queue.push_back(next);
                }
            }
        }
        false
    }

    /// Whether two bound keys denote the same value at this flow point, either
    /// structurally or via a recorded equal-length fact at their current versions.
    pub(super) fn bound_keys_equal(&self, left: &BoundKey, right: &BoundKey) -> bool {
        if left == right {
            return true;
        }
        let (
            BoundKey::LiveLength {
                source: left_src,
                version: left_ver,
                offset: left_off,
            },
            BoundKey::LiveLength {
                source: right_src,
                version: right_ver,
                offset: right_off,
            },
        ) = (left, right)
        else {
            return false;
        };
        left_off == right_off
            && self.version_of(*left_src) == *left_ver
            && self.version_of(*right_src) == *right_ver
            && self.proves_equal_length(*left_src, *right_src)
    }

    /// Whether `range` proves `value ≼ key` (`<` when `strict`), consulting
    /// direct endpoint comparisons, recorded equal-length facts (including
    /// constant offsets), and proven live-length lower bounds.
    pub(super) fn proves_at_most(&self, range: &IntRange, key: &BoundKey, strict: bool) -> bool {
        if range.proves_at_most(key, strict) {
            return true;
        }
        range
            .ceilings()
            .any(|hi| self.ceiling_proves_at_most(hi, key, strict))
    }

    fn ceiling_proves_at_most(&self, hi: &Endpoint, key: &BoundKey, strict: bool) -> bool {
        if let BoundKey::LiveLength {
            source: req_src,
            version: req_ver,
            offset: req_off,
        } = key
        {
            if self.version_of(*req_src) != *req_ver {
                return false;
            }
            match &hi.key {
                BoundKey::LiveLength {
                    source: hi_src,
                    version: hi_ver,
                    offset: hi_off,
                } if self.version_of(*hi_src) == *hi_ver
                    && self.proves_length_at_least(*req_src, *hi_src) =>
                {
                    if let (Some((_, _, hi_eff)), Some(req_eff)) = (
                        hi.live_length_inclusive(-1),
                        if strict {
                            req_off.checked_sub(1)
                        } else {
                            Some(*req_off)
                        },
                    ) {
                        return hi_eff <= req_eff;
                    }
                    return (hi.strict || !strict) && hi_off == req_off;
                }
                BoundKey::Const(hi_val) => {
                    let min_len = self.min_length_for(*req_src, *req_ver);
                    let Some(hi_eff) = (if hi.strict {
                        hi_val.checked_sub(1)
                    } else {
                        Some(*hi_val)
                    }) else {
                        return false;
                    };
                    let Some(bound_min) = min_len.checked_add(*req_off) else {
                        return false;
                    };
                    let Some(req_eff) = (if strict {
                        bound_min.checked_sub(1)
                    } else {
                        Some(bound_min)
                    }) else {
                        return false;
                    };
                    return hi_eff <= req_eff;
                }
                _ => {}
            }
        }
        (hi.strict || !strict) && self.bound_keys_equal(&hi.key, key)
    }

    /// Record a positive constant lower bound (`source.length() ≽ min_len`) on this edge.
    /// Non-positive bounds and bounds weaker than the current one are no-ops.
    pub(super) fn assume_min_length(
        &mut self,
        source: DefId,
        min_len: i128,
    ) -> Option<MinLengthUndo> {
        if min_len <= 0 {
            return None;
        }
        let key = (source, self.version_of(source));
        let prior = self.now.min_lengths.get(&key).copied();
        if prior.is_some_and(|existing| existing >= min_len) {
            return None;
        }
        self.now.min_lengths.insert(key, min_len);
        Some(MinLengthUndo {
            key,
            prior,
            applied: min_len,
        })
    }

    /// Take back a prior `assume_min_length` if no intervening update or kill replaced it.
    pub(super) fn retract_min_length(&mut self, undo: MinLengthUndo) {
        if self.now.min_lengths.get(&undo.key) != Some(&undo.applied) {
            return;
        }
        match undo.prior {
            Some(prior) => {
                self.now.min_lengths.insert(undo.key, prior);
            }
            None => {
                self.now.min_lengths.remove(&undo.key);
            }
        }
    }

    /// Current proven lower bound on `source`'s live length (always at least `0`).
    pub(super) fn min_length(&self, source: DefId) -> i128 {
        self.min_length_for(source, self.version_of(source))
    }

    /// Proven lower bound (`≽ 0`) on `(source, version)` when `version` is still current.
    fn min_length_for(&self, source: DefId, version: u32) -> i128 {
        if self.version_of(source) != version {
            return 0;
        }
        self.now
            .min_lengths
            .get(&(source, version))
            .copied()
            .unwrap_or(0)
    }

    /// Record a non-negative constant upper bound (`source.length() ≼ max_len`) on this edge.
    pub(super) fn assume_max_length(&mut self, source: DefId, max_len: i128) {
        if max_len < 0 {
            return;
        }
        let key = (source, self.version_of(source));
        match self.now.max_lengths.get_mut(&key) {
            Some(existing) if *existing <= max_len => {}
            Some(existing) => *existing = max_len,
            None => {
                self.now.max_lengths.insert(key, max_len);
            }
        }
    }

    /// Current proven upper bound on `source`'s live length, if any.
    pub(super) fn max_length(&self, source: DefId) -> Option<i128> {
        let version = self.version_of(source);
        self.now.max_lengths.get(&(source, version)).copied()
    }

    /// Exact proven length of `source` when both lower and upper bounds coincide.
    pub(super) fn exact_length(&self, source: DefId) -> Option<i128> {
        let max_len = self.max_length(source)?;
        (self.min_length(source) == max_len).then_some(max_len)
    }

    /// Record `FindOrigin` metadata for a binding initialized from `haystack.find(...)`.
    pub(super) fn set_find_origin(&mut self, subject: DefId, origin: FindOrigin) {
        if self.version_of(origin.haystack) == origin.haystack_version {
            self.now.find_origins.insert(subject, origin);
        }
    }

    /// Lookup `FindOrigin` for `subject` if `haystack` is still at its recorded version.
    pub(super) fn find_origin(&self, subject: DefId) -> Option<&FindOrigin> {
        let origin = self.now.find_origins.get(&subject)?;
        (self.version_of(origin.haystack) == origin.haystack_version).then_some(origin)
    }

    /// Record a nonzero normalized count equality; return an undo token only for a new fact.
    pub(super) fn assume_equal_counts(
        &mut self,
        left: CountTerm,
        right: CountTerm,
    ) -> Option<(CountTerm, CountTerm)> {
        if left.coefficient == 0
            || right.coefficient == 0
            || left == right
            || (left.factors.is_empty() && right.factors.is_empty())
        {
            return None;
        }
        let pair = canonical_counts(left, right);
        self.now.equal_counts.insert(pair.clone()).then_some(pair)
    }

    /// Retract exactly one newly inserted count equality.
    pub(super) fn retract_equal_counts(&mut self, pair: &(CountTerm, CountTerm)) {
        self.now.equal_counts.remove(pair);
    }

    /// Query whether recorded count equalities prove `left == right`.
    ///
    /// Supports symmetry, transitivity, positive-integer scaling/cancellation
    /// (`a * X == b * Y` with `a, b > 0` implies `(k * a) * X == (k * b) * Y`
    /// and `(a / g) * X == (b / g) * Y` for `g = gcd(a, b)`), and multiplying
    /// a proven equality by shared symbolic factors (`X == Y` implies
    /// `B * X == B * Y`). Never cancels symbolic factors (which could be zero)
    /// and never proves zero-coefficient terms.
    pub(super) fn proves_equal_counts(&self, left: &CountTerm, right: &CountTerm) -> bool {
        if left.coefficient == 0 || right.coefficient == 0 || self.now.equal_counts.is_empty() {
            return false;
        }
        if self
            .now
            .equal_counts
            .contains(&canonical_counts(left.clone(), right.clone()))
        {
            return true;
        }
        if self.proves_scaled_count_equality(
            left.coefficient,
            &left.factors,
            right.coefficient,
            &right.factors,
        ) {
            return true;
        }
        // Sound multiplication by shared symbolic factors: proving `L' == R'`
        // implies `C * L' == C * R'` for any shared non-negative factors `C`.
        // Strip the full common intersection first; if that misses because a
        // recorded equality or a transitive chain carries shared endpoint
        // factors (`B*H == QD` and `QD == B*Z` proving `C*B*H == C*B*Z`),
        // retry while preserving each pair of recorded endpoint intersections
        // so the search lands on graph nodes.
        if self.proves_multiplied_count_equality(
            left.coefficient,
            &left.factors,
            right.coefficient,
            &right.factors,
            &[],
        ) {
            return true;
        }
        let endpoints: Vec<&[radix_lexer::Symbol]> = self
            .now
            .equal_counts
            .iter()
            .flat_map(|(a, b)| [a.factors.as_slice(), b.factors.as_slice()])
            .collect();
        let mut tried: FxHashSet<Vec<radix_lexer::Symbol>> = FxHashSet::default();
        for (i, left_end) in endpoints.iter().enumerate() {
            for right_end in endpoints.iter().skip(i + 1) {
                let preserved = common_factors(left_end, right_end);
                if preserved.is_empty() || !tried.insert(preserved.clone()) {
                    continue;
                }
                if self.proves_multiplied_count_equality(
                    left.coefficient,
                    &left.factors,
                    right.coefficient,
                    &right.factors,
                    &preserved,
                ) {
                    return true;
                }
            }
        }
        false
    }

    /// After removing shared query factors (optionally keeping `preserve`),
    /// search for a scaled proof of the remainders.
    fn proves_multiplied_count_equality(
        &self,
        left_coeff: u64,
        left_factors: &[radix_lexer::Symbol],
        right_coeff: u64,
        right_factors: &[radix_lexer::Symbol],
        preserve: &[radix_lexer::Symbol],
    ) -> bool {
        let (left_rem, right_rem) =
            strip_common_factors_preserving(left_factors, right_factors, preserve);
        left_rem.len() < left_factors.len()
            && (!left_rem.is_empty() || !right_rem.is_empty())
            && self.proves_scaled_count_equality(left_coeff, &left_rem, right_coeff, &right_rem)
    }

    /// Search `equal_counts` for a chain proving `left_coeff * left_factors == right_coeff * right_factors`.
    ///
    /// Every visited `(factors, num, den)` carries reduced positive `num, den`
    /// satisfying `num * left_factors == den * factors`. Because every recorded
    /// coefficient is positive, multiplying and dividing by positive integers
    /// is sound over all non-negative `size` values (including zero).
    ///
    /// The reduced ratio is part of the visit key so two edges that reach the
    /// same factors with different ratios (e.g. `2*H == M` and `3*H == M`) are
    /// both explored. Cyclic monodromy can invent unboundedly many ratios;
    /// `checked_mul` drops overflowing steps, and a finite state budget stops
    /// the search once enough distinct triples have been recorded.
    fn proves_scaled_count_equality(
        &self,
        left_coeff: u64,
        left_factors: &[radix_lexer::Symbol],
        right_coeff: u64,
        right_factors: &[radix_lexer::Symbol],
    ) -> bool {
        let g = gcd_u128(u128::from(left_coeff), u128::from(right_coeff));
        let target_num = u128::from(left_coeff) / g;
        let target_den = u128::from(right_coeff) / g;
        if left_factors == right_factors && target_num == target_den {
            return true;
        }

        let edge_count = self.now.equal_counts.len();
        // Enough room for alternate ratios per factor multiset without letting
        // cyclic coefficient products run away: O(|E|²) distinct triples.
        let state_budget = edge_count
            .saturating_mul(edge_count.saturating_add(1))
            .saturating_mul(4)
            .saturating_add(4);

        let mut visited: FxHashSet<(&[radix_lexer::Symbol], u128, u128)> = FxHashSet::default();
        visited.insert((left_factors, 1, 1));
        let mut queue: std::collections::VecDeque<(&[radix_lexer::Symbol], u128, u128)> =
            std::collections::VecDeque::new();
        queue.push_back((left_factors, 1, 1));

        while let Some((current, num, den)) = queue.pop_front() {
            for (a, b) in &self.now.equal_counts {
                for (src, dst) in [(a, b), (b, a)] {
                    if src.factors.as_slice() != current {
                        continue;
                    }
                    // Edge says `src.coefficient * current == dst.coefficient * dst.factors`.
                    // Combined with `num * left == den * current`:
                    // `(num * src.coefficient) * left == (den * dst.coefficient) * dst.factors`.
                    let (Some(raw_num), Some(raw_den)) = (
                        num.checked_mul(u128::from(src.coefficient)),
                        den.checked_mul(u128::from(dst.coefficient)),
                    ) else {
                        continue;
                    };
                    let step_g = gcd_u128(raw_num, raw_den);
                    let next_num = raw_num / step_g;
                    let next_den = raw_den / step_g;
                    let next = dst.factors.as_slice();
                    if next == right_factors && next_num == target_num && next_den == target_den {
                        return true;
                    }
                    if visited.len() >= state_budget {
                        continue;
                    }
                    if visited.insert((next, next_num, next_den)) {
                        queue.push_back((next, next_num, next_den));
                    }
                }
            }
        }
        false
    }

    /// Conjoin an integer constraint and return its undo record for this same subject.
    /// No type, emptiness, normalization, or source-version check is made: producers must supply
    /// a valid integer fact whose live-length dependencies are current in this engine.
    /// Even an unbounded input can create a stored entry; ordinary binder producers skip it.
    pub(super) fn assume(&mut self, subject: DefId, range: &IntRange) -> RangeUndo {
        let prior = self.now.facts.get(&subject).cloned();
        let applied = prior
            .as_ref()
            .map_or_else(|| range.clone(), |prior| prior.meet(range));
        self.now.facts.insert(subject, applied.clone());
        RangeUndo { prior, applied }
    }

    /// Take back an `assume` on this subject and engine, in reverse assumption order.
    /// If the current interval differs from the one that assumption installed, leave it alone:
    /// restoring the prior value could resurrect a fact invalidated by a store or kill.
    /// This is an equality guard, not a mutation-version check or a general rollback operation.
    pub(super) fn retract(&mut self, subject: DefId, undo: RangeUndo) {
        if self.now.facts.get(&subject) != Some(&undo.applied) {
            return;
        }
        match undo.prior {
            Some(prior) => self.now.facts.insert(subject, prior),
            None => self.now.facts.remove(&subject),
        };
    }

    /// Advance the non-restored version allocator. Assumes fewer than `u32::MAX` advances;
    /// overflow panics with overflow checks enabled and wraps otherwise.
    fn fresh_version(&mut self) -> u32 {
        self.next_version += 1;
        self.next_version
    }

    /// Forget a stored or out-of-scope binding's interval and dependent live-length bounds.
    ///
    /// Advance its source version only if a remaining fact mentions that live length. Pruning
    /// removes stale endpoints individually, retaining an independent bound on the other side.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if advancing the `u32` version allocator overflows.
    pub(super) fn drop_subject(&mut self, subject: DefId) {
        self.now.facts.remove(&subject);
        self.now
            .equal_lengths
            .retain(|pair| pair.0.0 != subject && pair.1.0 != subject);
        self.now
            .length_at_least
            .retain(|pair| pair.0.0 != subject && pair.1.0 != subject);
        let had_min_length = self
            .now
            .min_lengths
            .keys()
            .any(|(source, _)| *source == subject);
        self.now
            .min_lengths
            .retain(|(source, _), _| *source != subject);
        let had_max_length = self
            .now
            .max_lengths
            .keys()
            .any(|(source, _)| *source == subject);
        self.now
            .max_lengths
            .retain(|(source, _), _| *source != subject);
        self.now.find_origins.remove(&subject);
        let had_find_origin = self
            .now
            .find_origins
            .values()
            .any(|origin| origin.haystack == subject);
        self.now
            .find_origins
            .retain(|_, origin| origin.haystack != subject);
        if had_min_length
            || had_max_length
            || had_find_origin
            || self.now.facts.values().any(|range| {
                range
                    .live_length_sources()
                    .any(|(source, _)| source == subject)
            })
        {
            let version = self.fresh_version();
            self.now.versions.insert(subject, version);
            self.prune_stale();
        }
    }

    /// Return the distinct live-length sources in current facts, sorted by numeric `DefId`.
    /// An empty vector means no recorded interval depends on a live length.
    pub(super) fn live_length_sources(&self) -> Vec<DefId> {
        let mut sources: Vec<DefId> = self
            .now
            .facts
            .values()
            .flat_map(IntRange::live_length_sources)
            .map(|(source, _)| source)
            .chain(
                self.now
                    .equal_lengths
                    .iter()
                    .flat_map(|pair| [pair.0.0, pair.1.0]),
            )
            .chain(
                self.now
                    .length_at_least
                    .iter()
                    .flat_map(|pair| [pair.0.0, pair.1.0]),
            )
            .chain(self.now.min_lengths.keys().map(|(source, _)| *source))
            .chain(self.now.max_lengths.keys().map(|(source, _)| *source))
            .chain(self.now.find_origins.values().map(|origin| origin.haystack))
            .collect();
        sources.sort_by_key(|def| def.0);
        sources.dedup();
        sources
    }

    /// Conservatively invalidate facts after an operation that may mutate reachable state:
    /// facts whose subject is mutable, and the endpoints bounded by the live
    /// length of a source another name may write (the rest of such a fact
    /// stays). Every killed source gets a fresh version.
    ///
    /// `is_mutable` is whether a binding can itself be stored to. `is_aliased`
    /// is whether a source's contents can change through some other name: a
    /// `let` list can alias a `mut` one, so a live length is bounded by a
    /// binding that no store through it can write yet a call can. Callers must classify unknown
    /// bindings conservatively; this engine does not inspect types or prove absence of aliases.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if advancing the `u32` version allocator overflows.
    pub(super) fn kill_mutable_sources(
        &mut self,
        is_mutable: impl Fn(DefId) -> bool,
        is_aliased: impl Fn(DefId) -> bool,
    ) {
        let mut moved: Vec<DefId> = Vec::new();
        self.now.equal_lengths.retain(|pair| {
            let left_changes = is_mutable(pair.0.0) || is_aliased(pair.0.0);
            let right_changes = is_mutable(pair.1.0) || is_aliased(pair.1.0);
            if left_changes {
                moved.push(pair.0.0);
            }
            if right_changes {
                moved.push(pair.1.0);
            }
            !left_changes && !right_changes
        });
        self.now.length_at_least.retain(|pair| {
            let left_changes = is_mutable(pair.0.0) || is_aliased(pair.0.0);
            let right_changes = is_mutable(pair.1.0) || is_aliased(pair.1.0);
            if left_changes {
                moved.push(pair.0.0);
            }
            if right_changes {
                moved.push(pair.1.0);
            }
            !left_changes && !right_changes
        });
        self.now.min_lengths.retain(|(source, _), _| {
            let changes = is_mutable(*source) || is_aliased(*source);
            if changes {
                moved.push(*source);
            }
            !changes
        });
        self.now.max_lengths.retain(|(source, _), _| {
            let changes = is_mutable(*source) || is_aliased(*source);
            if changes {
                moved.push(*source);
            }
            !changes
        });
        self.now.find_origins.retain(|subject, origin| {
            if is_mutable(*subject) {
                moved.push(*subject);
                return false;
            }
            if is_mutable(origin.haystack) || is_aliased(origin.haystack) {
                moved.push(origin.haystack);
                return false;
            }
            true
        });
        self.now.facts.retain(|subject, range| {
            if is_mutable(*subject) {
                moved.push(*subject);
                moved.extend(range.live_length_sources().map(|(source, _)| source));
                return false;
            }
            let mut strip = |endpoint: &mut Option<Endpoint>| {
                let on_mutable = endpoint
                    .as_ref()
                    .and_then(|endpoint| endpoint.key.live_length_source())
                    .filter(|(source, _)| is_mutable(*source) || is_aliased(*source));
                if let Some((source, _)) = on_mutable {
                    moved.push(source);
                    *endpoint = None;
                }
            };
            strip(&mut range.lo);
            let kept = range
                .ceilings()
                .filter(|endpoint| {
                    let on_mutable = endpoint
                        .key
                        .live_length_source()
                        .filter(|(source, _)| is_mutable(*source) || is_aliased(*source));
                    if let Some((source, _)) = on_mutable {
                        moved.push(source);
                        false
                    } else {
                        true
                    }
                })
                .cloned()
                .collect();
            range.set_ceilings(kept);
            !range.is_unbounded()
        });
        moved.sort_by_key(|def| def.0);
        moved.dedup();
        for source in moved {
            let version = self.fresh_version();
            self.now.versions.insert(source, version);
        }
        self.prune_stale();
    }

    /// Reconcile endpoint versions after invalidation; keep independent non-stale sides.
    fn prune_stale(&mut self) {
        self.now.prune_stale();
    }

    /// The join over the normal edges that reach a merge point.
    ///
    /// A fact survives only when every edge carries it; its endpoints take the
    /// conservative hull and an incomparable side is dropped. A source whose
    /// version differs between edges gets a fresh one, which prunes every fact
    /// bounded by its old live length. No edge at all joins to `incoming`.
    ///
    /// Supply only reachable normal edges from this engine; diverging edges are excluded by
    /// `control`. Allocates fresh versions as needed but returns the result without installing
    /// it as current state. One edge returns its facts after stale-endpoint pruning.
    /// `incoming` is used only for the zero-edge case; it is not an implicit additional edge
    /// when any normal continuation exists. The caller installs the returned state explicitly.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if advancing the `u32` version allocator overflows.
    pub(super) fn join(
        &mut self,
        incoming: &RangeSnapshot,
        edges: &[&RangeSnapshot],
    ) -> RangeSnapshot {
        self.join_with_binding_floor(incoming, edges, |_| None)
    }

    /// Join `edges` while consulting each edge's snapshot and `binding_lo` so constant
    /// clamps (such as `n ← 0`) preserve symbolic ceilings provably `>= 0` on that edge.
    pub(super) fn join_with_binding_floor(
        &mut self,
        incoming: &RangeSnapshot,
        edges: &[&RangeSnapshot],
        binding_lo: impl Fn(DefId) -> Option<i128>,
    ) -> RangeSnapshot {
        let Some((first, rest)) = edges.split_first() else {
            return incoming.clone();
        };
        let mut sources: Vec<DefId> = edges
            .iter()
            .flat_map(|edge| edge.versions.keys().copied())
            .collect();
        sources.sort_by_key(|def| def.0);
        sources.dedup();
        let mut versions = FxHashMap::default();
        for source in sources {
            let version = first.versions.get(&source).copied().unwrap_or(0);
            let agree = rest
                .iter()
                .all(|edge| edge.versions.get(&source).copied().unwrap_or(0) == version);
            versions.insert(source, if agree { version } else { self.fresh_version() });
        }
        let mut facts = FxHashMap::default();
        for subject in first.facts.keys() {
            let subject_edges: Option<Vec<(&IntRange, &RangeSnapshot)>> = edges
                .iter()
                .map(|edge| edge.facts.get(subject).map(|range| (range, *edge)))
                .collect();
            if let Some(subject_edges) = subject_edges
                && let Some(joined) = RangeSnapshot::hull_with_edges(&subject_edges, &binding_lo)
            {
                facts.insert(*subject, joined);
            }
        }
        let mut min_lengths = FxHashMap::default();
        for (key, &bound) in &first.min_lengths {
            let joined_min = rest.iter().try_fold(bound, |acc, edge| {
                edge.min_lengths.get(key).map(|&other| acc.min(other))
            });
            if let Some(joined_min) = joined_min.filter(|&value| value > 0) {
                min_lengths.insert(*key, joined_min);
            }
        }
        let mut max_lengths = FxHashMap::default();
        for (key, &bound) in &first.max_lengths {
            let joined_max = rest.iter().try_fold(bound, |acc, edge| {
                edge.max_lengths.get(key).map(|&other| acc.max(other))
            });
            if let Some(joined_max) = joined_max.filter(|&value| value >= 0) {
                max_lengths.insert(*key, joined_max);
            }
        }
        let mut find_origins = FxHashMap::default();
        for (subject, origin) in &first.find_origins {
            if rest
                .iter()
                .all(|edge| edge.find_origins.get(subject) == Some(origin))
            {
                find_origins.insert(*subject, origin.clone());
            }
        }
        let mut joined = RangeSnapshot {
            facts,
            versions,
            equal_lengths: first.equal_lengths.clone(),
            length_at_least: first.length_at_least.clone(),
            min_lengths,
            max_lengths,
            find_origins,
            equal_counts: first.equal_counts.clone(),
        };
        joined
            .equal_lengths
            .retain(|pair| rest.iter().all(|edge| edge.equal_lengths.contains(pair)));
        joined
            .length_at_least
            .retain(|pair| rest.iter().all(|edge| edge.length_at_least.contains(pair)));
        joined
            .equal_counts
            .retain(|pair| rest.iter().all(|edge| edge.equal_counts.contains(pair)));
        joined.prune_stale();
        joined
    }
}

/// Dominating size-parameter product equalities prove group divisibility: a
/// recorded `k == g * quotient` yields `quotient` (see `scaled_contraction`).
impl crate::scaled_contraction::GroupFacts for RangeFlow {
    fn proves_multiple_of(&self, k: &CountTerm, g: &CountTerm) -> Option<CountTerm> {
        self.now.equal_counts.iter().find_map(|(left, right)| {
            if left == k {
                crate::scaled_contraction::quotient_of(right, g)
            } else if right == k {
                crate::scaled_contraction::quotient_of(left, g)
            } else {
                None
            }
        })
    }
}

/// Keep symmetric count facts in a stable orientation without relying on symbol ordering traits.
fn canonical_counts(left: CountTerm, right: CountTerm) -> (CountTerm, CountTerm) {
    let order = left.coefficient.cmp(&right.coefficient).then_with(|| {
        left.factors
            .iter()
            .map(|symbol| symbol.0)
            .cmp(right.factors.iter().map(|symbol| symbol.0))
    });
    if order.is_gt() {
        (right, left)
    } else {
        (left, right)
    }
}

/// Multiset intersection of two `Symbol.0`-sorted factor slices.
fn common_factors(
    left: &[radix_lexer::Symbol],
    right: &[radix_lexer::Symbol],
) -> Vec<radix_lexer::Symbol> {
    let mut shared = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Equal => {
                shared.push(left[i]);
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    shared
}

/// Remove the multiset intersection of two `Symbol.0`-sorted factor slices,
/// keeping copies listed in `preserve` (also `Symbol.0`-sorted) on both sides.
fn strip_common_factors_preserving(
    left: &[radix_lexer::Symbol],
    right: &[radix_lexer::Symbol],
    preserve: &[radix_lexer::Symbol],
) -> (Vec<radix_lexer::Symbol>, Vec<radix_lexer::Symbol>) {
    let mut left_rem = Vec::with_capacity(left.len());
    let mut right_rem = Vec::with_capacity(right.len());
    let (mut i, mut j, mut p) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        match left[i].0.cmp(&right[j].0) {
            std::cmp::Ordering::Equal => {
                // Keep this shared factor when `preserve` still budgets a copy.
                while p < preserve.len() && preserve[p].0 < left[i].0 {
                    p += 1;
                }
                if p < preserve.len() && preserve[p].0 == left[i].0 {
                    left_rem.push(left[i]);
                    right_rem.push(right[j]);
                    p += 1;
                }
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                left_rem.push(left[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                right_rem.push(right[j]);
                j += 1;
            }
        }
    }
    left_rem.extend_from_slice(&left[i..]);
    right_rem.extend_from_slice(&right[j..]);
    (left_rem, right_rem)
}

/// Greatest common divisor of two positive integers.
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Canonicalize a tensor-axis term to a literal bound or structural `AxisIdentity`.
///
/// `None` means an unresolved/unspecified term, a tuple rather than one axis, or a failed
/// literal fold. Mutates index inference and may intern terms, but emits no diagnostic.
/// IDs must belong to `types` and `infer`; division terms must have a nonzero divisor.
///
/// # Panics
///
/// A zero-divisor term with a literal numerator can panic: the quotient passed to `then_some`
/// is evaluated even when the validity predicate is false.
pub(super) fn axis_bound(
    types: &mut TypeTable,
    infer: &mut IndexInferState,
    index: IndexId,
) -> Option<BoundKey> {
    let canonical = infer.canonicalize(types, index);
    match axis_term(types, canonical)? {
        AxisTerm::Const(value) => Some(BoundKey::Const(value)),
        AxisTerm::Symbolic(identity) => Some(BoundKey::Axis(identity)),
    }
}

/// Convert one inclusive end of a witness-ended range to an interval endpoint.
///
/// A half-open `lo ‥ A` end is stored as the inclusive `A - 1`; a high side
/// therefore becomes the strict relation `value < A` when the base is symbolic.
/// A fully literal end keeps its sign: unlike a receiver extent, a cell's low end
/// may be negative, and the containment reader must see that value. Every other
/// end stays the inclusive `value ≼ term` (or `value ≽ term` for a low end). This
/// is a read-only view: it does not canonicalize or intern.
pub(super) fn witness_endpoint(types: &TypeTable, index: IndexId, high: bool) -> Option<Endpoint> {
    if high
        && let IndexExpr::Affine { base, offset } = types.get_index(index)
        && *offset == -1
        && let AxisTerm::Symbolic(base) = axis_term(types, *base)?
    {
        return Some(Endpoint::new(BoundKey::Axis(base), true));
    }
    if let Some(value) = signed_literal_term(types, index) {
        return Some(Endpoint::new(BoundKey::Const(value), false));
    }
    let key = match axis_term(types, index)? {
        AxisTerm::Const(value) => BoundKey::Const(value),
        AxisTerm::Symbolic(identity) => BoundKey::Axis(identity),
    };
    Some(Endpoint::new(key, false))
}

/// Fold a literal term or a constant shift of one, keeping a negative result.
///
/// `axis_term` rejects a negative constant because a receiver extent cannot be
/// negative; a witness-ended cell's end can, so endpoint reading uses this instead.
fn signed_literal_term(types: &TypeTable, index: IndexId) -> Option<i128> {
    match types.get_index(index) {
        IndexExpr::Literal(value) => Some(i128::from(*value)),
        IndexExpr::Affine { base, offset } => {
            signed_literal_term(types, *base)?.checked_add(*offset)
        }
        _ => None,
    }
}

/// Intermediate axis result, separating foldable literals from structural symbolic identity.
enum AxisTerm {
    /// A non-negative extent folded with checked arithmetic.
    Const(i128),
    /// A term that must be compared by identity rather than numeric order.
    Symbolic(AxisIdentity),
}

/// Convert an already-canonical index term. Overflow, negative affine literals, and inexact
/// literal division yield `None`; malformed zero divisors are outside the input contract.
/// Symbolic arithmetic is retained structurally, without proving nonnegativity or divisibility;
/// those validity obligations belong to index inference rather than this identity extractor.
fn axis_term(types: &TypeTable, id: IndexId) -> Option<AxisTerm> {
    match types.get_index(id) {
        IndexExpr::Literal(value) => Some(AxisTerm::Const(i128::from(*value))),
        IndexExpr::Param(name) => Some(AxisTerm::Symbolic(AxisIdentity::Param(*name))),
        IndexExpr::Runtime(origin) => {
            Some(AxisTerm::Symbolic(AxisIdentity::Runtime(origin.clone())))
        }
        IndexExpr::Affine { base, offset } => match axis_term(types, *base)? {
            AxisTerm::Const(value) => {
                let sum = value.checked_add(*offset)?;
                (sum >= 0).then_some(AxisTerm::Const(sum))
            }
            AxisTerm::Symbolic(base) => Some(AxisTerm::Symbolic(AxisIdentity::Affine {
                base: Box::new(base),
                offset: *offset,
            })),
        },
        IndexExpr::Divide { numerator, divisor } => match axis_term(types, *numerator)? {
            AxisTerm::Const(value) => {
                let divisor = i128::from(*divisor);
                if divisor == 0 || value % divisor != 0 {
                    None
                } else {
                    Some(AxisTerm::Const(value / divisor))
                }
            }
            AxisTerm::Symbolic(numerator) => Some(AxisTerm::Symbolic(AxisIdentity::Divide {
                numerator: Box::new(numerator),
                divisor: *divisor,
            })),
        },
        IndexExpr::Add { .. } | IndexExpr::Subtract { .. } | IndexExpr::Scale { .. } => {
            radix_types::evaluate_index_dimension(id, types)
                .ok()?
                .map(|value| AxisTerm::Const(i128::from(value)))
        }
        IndexExpr::LengthRange { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}
