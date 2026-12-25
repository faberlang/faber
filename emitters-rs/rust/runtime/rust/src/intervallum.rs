//! Faber `intervallum<T>` runtime — numeric interval with glyph-encoded inclusivity.

use crate::{Magnus, Tensor};
use core::fmt;

/// Endpoint inclusion policy declared at construction (`‥` vs `…` / `usque`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervallumKind {
    /// Half-open `[initium, finis)`.
    Exclusive,
    /// Closed `[initium, finis]`.
    Inclusive,
}

/// Bindable numeric interval: two bounds of `T`, an inclusivity tag, and the
/// positive stride between successive members (`‥ … per n`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Intervallum<T> {
    pub initium: T,
    pub finis: T,
    pub kind: IntervallumKind,
    /// Positive stride; a step-1 range stores `T::one()`.
    pub gradus: T,
}

impl<T> fmt::Display for Intervallum<T>
where
    T: fmt::Display + IntervallumNumeric,
{
    /// The glyph form every target prints for a range value: `2‥5`
    /// exclusive, `2…5` inclusive, a non-unit stride appended as `per n`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let glyph = match self.kind {
            IntervallumKind::Exclusive => "‥",
            IntervallumKind::Inclusive => "…",
        };
        write!(f, "{}{glyph}{}", self.initium, self.finis)?;
        if self.gradus != T::one() {
            write!(f, " per {}", self.gradus)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal trait: abstracts over sized-integer operations for the walk impls
// ---------------------------------------------------------------------------

/// Sealed — sized-integer numeric helpers for `Intervallum` methods.
pub trait IntervallumNumeric: PartialOrd + Clone + Sized {
    const MAX: Option<Self>;
    const MIN: Option<Self>;
    fn one() -> Self;
    fn zero() -> Self;
    fn saturating_add(&self, rhs: &Self) -> Self;
    fn saturating_sub(&self, rhs: &Self) -> Self;
    fn walk_ascend(&self) -> Self;
    fn walk_descend(&self) -> Self;
    fn to_i64(&self) -> i64;
    fn to_i128(&self) -> i128;
    fn rem_euclid(&self, rhs: &Self) -> Self;
    fn to_magnus(&self) -> Magnus;
}

macro_rules! impl_intervallum_numeric {
    ($($ty:ty),+ $(,)?) => { $(impl IntervallumNumeric for $ty {
        const MAX: Option<Self> = Some(<$ty>::MAX);
        const MIN: Option<Self> = Some(<$ty>::MIN);
        fn one() -> Self { 1 }
        fn zero() -> Self { 0 }
        fn saturating_add(&self, rhs: &Self) -> Self { <$ty>::saturating_add(*self, *rhs) }
        fn saturating_sub(&self, rhs: &Self) -> Self { <$ty>::saturating_sub(*self, *rhs) }
        fn walk_ascend(&self) -> Self { self.wrapping_add(1) }
        fn walk_descend(&self) -> Self { self.wrapping_sub(1) }
        fn to_i64(&self) -> i64 { i64::try_from(*self).unwrap_or(if (*self as i128) < 0 { i64::MIN } else { i64::MAX }) }
        fn to_i128(&self) -> i128 { i128::from(*self) }
        fn rem_euclid(&self, rhs: &Self) -> Self { <$ty>::rem_euclid(*self, *rhs) }
        fn to_magnus(&self) -> Magnus { Magnus::from_i128(i128::from(*self)) }
    })+ }
}
impl_intervallum_numeric!(i8, i16, i32, i64, i128, u8, u16, u32, u64);

impl IntervallumNumeric for Magnus {
    const MAX: Option<Self> = None;
    const MIN: Option<Self> = None;
    fn one() -> Self {
        Magnus::from_i64(1)
    }
    fn zero() -> Self {
        Magnus::from_i64(0)
    }
    // Magnus is unbounded, so these operations are exact rather than saturating.
    fn saturating_add(&self, rhs: &Self) -> Self {
        self + rhs
    }
    fn saturating_sub(&self, rhs: &Self) -> Self {
        self - rhs
    }
    fn walk_ascend(&self) -> Self {
        self + &Self::one()
    }
    fn walk_descend(&self) -> Self {
        self - &Self::one()
    }
    fn to_i64(&self) -> i64 {
        Magnus::to_i64(self).unwrap_or(if self < &Self::zero() {
            i64::MIN
        } else {
            i64::MAX
        })
    }
    fn to_i128(&self) -> i128 {
        Magnus::to_i128(self).unwrap_or(if self < &Self::zero() {
            i128::MIN
        } else {
            i128::MAX
        })
    }
    fn rem_euclid(&self, rhs: &Self) -> Self {
        self.mod_floor(rhs).expect("positive interval stride")
    }
    fn to_magnus(&self) -> Magnus {
        self.clone()
    }
}

// ---------------------------------------------------------------------------
// Generic struct-level constructors
// ---------------------------------------------------------------------------

impl<T: IntervallumNumeric> Intervallum<T> {
    /// Step-1 half-open `[initium, finis)` interval.
    pub fn exclusive(initium: T, finis: T) -> Self {
        Self::exclusive_per(initium, finis, T::one())
    }

    /// Step-1 closed `[initium, finis]` interval.
    pub fn inclusive(initium: T, finis: T) -> Self {
        Self::inclusive_per(initium, finis, T::one())
    }

    /// Half-open `[initium, finis)` interval stepped by `gradus`.
    #[must_use]
    pub fn exclusive_per(initium: T, finis: T, gradus: T) -> Self {
        Self {
            initium,
            finis,
            kind: IntervallumKind::Exclusive,
            gradus,
        }
    }

    /// Closed `[initium, finis]` interval stepped by `gradus`.
    #[must_use]
    pub fn inclusive_per(initium: T, finis: T, gradus: T) -> Self {
        Self {
            initium,
            finis,
            kind: IntervallumKind::Inclusive,
            gradus,
        }
    }

    /// Point containment (`intra`): honors the interval's declared inclusivity
    /// and its stride.
    ///
    /// For a directed span, `initium` is always included and `finis` is excluded
    /// in half-open mode regardless of whether the span is ascending or descending.
    /// A point is a member when it lies between initium and finis under those
    /// per-endpoint inclusivity rules and is congruent to initium modulo the
    /// stride.
    pub fn continet(&self, value: &T) -> bool {
        if !self.within_bounds(value) {
            return false;
        }
        if self.gradus <= T::one() {
            return true;
        }
        value.rem_euclid(&self.gradus) == self.initium.rem_euclid(&self.gradus)
    }

    /// Whether `value` lies between the bounds under the declared inclusivity,
    /// ignoring the stride (the step-1 point set of the same endpoints).
    fn within_bounds(&self, value: &T) -> bool {
        let ascending = self.initium <= self.finis;
        match self.kind {
            IntervallumKind::Exclusive => {
                if ascending {
                    value >= &self.initium && value < &self.finis
                } else {
                    value <= &self.initium && value > &self.finis
                }
            }
            IntervallumKind::Inclusive => {
                if ascending {
                    value >= &self.initium && value <= &self.finis
                } else {
                    value <= &self.initium && value >= &self.finis
                }
            }
        }
    }

    /// Whether `cursor` has moved past the last member of this interval.
    fn praeter(&self, cursor: &T) -> bool {
        let ascending = self.initium <= self.finis;
        match (ascending, self.kind) {
            (true, IntervallumKind::Exclusive) => cursor >= &self.finis,
            (true, IntervallumKind::Inclusive) => cursor > &self.finis,
            (false, IntervallumKind::Exclusive) => cursor <= &self.finis,
            (false, IntervallumKind::Inclusive) => cursor < &self.finis,
        }
    }
}

fn max_bound<T: PartialOrd + Clone>(a: &T, b: &T) -> T {
    if a >= b { a.clone() } else { b.clone() }
}

fn min_bound<T: PartialOrd + Clone>(a: &T, b: &T) -> T {
    if a <= b { a.clone() } else { b.clone() }
}

// ---------------------------------------------------------------------------
// Sized-integer directed walk + set operations (no Default bound needed)
// ---------------------------------------------------------------------------

impl<T: IntervallumNumeric> Intervallum<T> {
    /// Clamp `value` into this interval (refinement-target conversio).
    ///
    /// For descending spans, the valid range runs from `initium` (high) down to
    /// `finis` (low); clamp maps out-of-range values to the nearest valid endpoint.
    #[must_use]
    pub fn coercere(&self, value: T) -> T {
        if self.kind == IntervallumKind::Exclusive && self.initium == self.finis {
            return value;
        }
        if self.continet(&value) {
            return value;
        }
        let ascending = self.initium <= self.finis;
        let lo = min_bound(&self.initium, &self.finis);
        let hi = max_bound(&self.initium, &self.finis);

        // When the excluded `finis` is the outward bound of the valid range,
        // the nearest valid point is one step inside from it.
        let lo_valid = match self.kind {
            IntervallumKind::Exclusive if !ascending => lo.saturating_add(&T::one()),
            _ => lo,
        };
        let hi_valid = match self.kind {
            IntervallumKind::Exclusive if ascending => hi.saturating_sub(&T::one()),
            _ => hi,
        };

        if value < lo_valid {
            lo_valid
        } else if value > hi_valid {
            hi_valid
        } else {
            value
        }
    }

    /// Range-to-range clamp: intersection of `self` and `target` preserving
    /// `self`'s direction and `target.kind` when representable; traps with
    /// `IntervalClampEmpty` when the intersection is empty.
    #[must_use]
    pub fn coercere_intervallum(&self, target: &Self) -> Self {
        let a_empty = matches!(self.kind, IntervallumKind::Exclusive) && self.initium == self.finis;
        let b_empty =
            matches!(target.kind, IntervallumKind::Exclusive) && target.initium == target.finis;
        if a_empty || b_empty {
            crate::trap::fail("interval clamp produced an empty interval");
        }

        let a_asc = self.initium <= self.finis;
        let a_raw_lo = min_bound(&self.initium, &self.finis);
        let a_raw_hi = max_bound(&self.initium, &self.finis);
        let a_lo = match self.kind {
            IntervallumKind::Exclusive if !a_asc => a_raw_lo.saturating_add(&T::one()),
            _ => a_raw_lo,
        };
        let a_hi = match self.kind {
            IntervallumKind::Exclusive if a_asc => a_raw_hi.saturating_sub(&T::one()),
            _ => a_raw_hi,
        };

        let b_asc = target.initium <= target.finis;
        let b_raw_lo = min_bound(&target.initium, &target.finis);
        let b_raw_hi = max_bound(&target.initium, &target.finis);
        let b_lo = match target.kind {
            IntervallumKind::Exclusive if !b_asc => b_raw_lo.saturating_add(&T::one()),
            _ => b_raw_lo,
        };
        let b_hi = match target.kind {
            IntervallumKind::Exclusive if b_asc => b_raw_hi.saturating_sub(&T::one()),
            _ => b_raw_hi,
        };

        let lo = max_bound(&a_lo, &b_lo);
        let hi = min_bound(&a_hi, &b_hi);
        if lo > hi {
            crate::trap::fail("interval clamp produced an empty interval");
        }

        let (initium, finis, kind) = if a_asc {
            match target.kind {
                IntervallumKind::Exclusive if T::MAX.as_ref().is_none_or(|max| &hi < max) => {
                    (lo, hi.saturating_add(&T::one()), IntervallumKind::Exclusive)
                }
                _ => (lo, hi, IntervallumKind::Inclusive),
            }
        } else {
            match target.kind {
                IntervallumKind::Exclusive if T::MIN.as_ref().is_none_or(|min| &lo > min) => {
                    (hi, lo.saturating_sub(&T::one()), IntervallumKind::Exclusive)
                }
                _ => (hi, lo, IntervallumKind::Inclusive),
            }
        };

        Self {
            initium,
            finis,
            kind,
            gradus: target.gradus.clone(),
        }
    }

    /// Overflow-safe closed `[lo, hi]` bounds of a unit-step discrete interval,
    /// or `None` when empty (`Exclusive` with `initium == finis`).
    #[must_use]
    pub fn closed_bounds(&self) -> Option<(T, T)> {
        if self.kind == IntervallumKind::Exclusive && self.initium == self.finis {
            return None;
        }
        if self.initium <= self.finis {
            let hi = match self.kind {
                IntervallumKind::Exclusive => self.finis.saturating_sub(&T::one()),
                IntervallumKind::Inclusive => self.finis.clone(),
            };
            Some((self.initium.clone(), hi))
        } else {
            let lo = match self.kind {
                IntervallumKind::Exclusive => self.finis.saturating_add(&T::one()),
                IntervallumKind::Inclusive => self.finis.clone(),
            };
            Some((lo, self.initium.clone()))
        }
    }

    /// Point-set sub-interval or equal (`⊆`).
    #[must_use]
    pub fn subseteq(&self, other: &Self) -> bool {
        Self::closed_included(self.closed_bounds(), other.closed_bounds(), false)
    }

    /// Point-set strict sub-interval (`⊂`).
    #[must_use]
    pub fn subset(&self, other: &Self) -> bool {
        Self::closed_included(self.closed_bounds(), other.closed_bounds(), true)
    }

    /// Point-set super-interval or equal (`⊇`).
    #[must_use]
    pub fn supseteq(&self, other: &Self) -> bool {
        other.subseteq(self)
    }

    /// Point-set strict super-interval (`⊃`).
    #[must_use]
    pub fn supset(&self, other: &Self) -> bool {
        other.subset(self)
    }

    fn closed_included(inner: Option<(T, T)>, outer: Option<(T, T)>, strict: bool) -> bool {
        match (inner, outer) {
            (None, None) => !strict,
            (None, Some(_)) => true,
            (Some(_), None) => false,
            (Some((i_lo, i_hi)), Some((o_lo, o_hi))) => {
                o_lo <= i_lo && i_hi <= o_hi && (!strict || o_lo < i_lo || i_hi < o_hi)
            }
        }
    }

    /// Materialize interval values into an eager list (honors declared inclusivity
    /// and stride).
    #[must_use]
    pub fn ad_lista(&self) -> Vec<T> {
        self.ambula().collect()
    }

    /// Lazy interval walk — returns an iterator over the values in this interval.
    ///
    /// Honors the declared inclusivity and direction.  Use instead of `ad_lista`
    /// when you do not need the full materialized `Vec`.
    #[must_use]
    pub fn ambula(&self) -> IntervallumWalk<T> {
        IntervallumWalk {
            interval: self.clone(),
            cursor: self.initium.clone(),
            exhausted: false,
        }
    }

    /// Discrete span count (same cardinality as `ad_lista()`).
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        let span = (&self.finis.to_magnus() - &self.initium.to_magnus()).abs();
        let gradus = if self.gradus <= T::one() {
            Magnus::from_i64(1)
        } else {
            self.gradus.to_magnus()
        };
        let steps = span.div_floor(&gradus).expect("positive interval stride");
        let remainder = span.mod_floor(&gradus).expect("positive interval stride");
        let extra = self.kind == IntervallumKind::Inclusive || remainder != Magnus::from_i64(0);
        let count = &steps + &Magnus::from_i64(if extra { 1 } else { 0 });
        Magnus::to_i64(&count).unwrap_or(i64::MAX)
    }

    /// Interval intersection; `None` when disjoint (distinct from range clamp).
    ///
    /// Operates on point sets: the result is the intersection of the two point
    /// sets, returned as an inclusive interval in the direction of the left operand.
    #[must_use]
    pub fn inter(self, other: Self) -> Option<Self> {
        let lo_a = min_bound(&self.initium, &self.finis);
        let hi_a = max_bound(&self.initium, &self.finis);
        let lo_b = min_bound(&other.initium, &other.finis);
        let hi_b = max_bound(&other.initium, &other.finis);

        let lo = max_bound(&lo_a, &lo_b);
        let hi = min_bound(&hi_a, &hi_b);

        if lo > hi {
            return None;
        }

        // Find first point in the overlapping region that belongs to both intervals.
        let mut new_lo = lo;
        loop {
            if self.continet(&new_lo) && other.continet(&new_lo) {
                break;
            }
            if new_lo >= hi {
                return None;
            }
            new_lo = new_lo.saturating_add(&T::one());
        }

        // Find last point in the overlapping region that belongs to both intervals.
        let mut new_hi = hi;
        loop {
            if self.continet(&new_hi) && other.continet(&new_hi) {
                break;
            }
            if new_hi <= new_lo {
                return None;
            }
            new_hi = new_hi.saturating_sub(&T::one());
        }

        // Result direction follows left operand.
        let left_descending = self.initium > self.finis;
        let (initium, finis) = if left_descending {
            (new_hi, new_lo)
        } else {
            (new_lo, new_hi)
        };

        Some(Self {
            initium,
            finis,
            kind: IntervallumKind::Inclusive,
            gradus: T::one(),
        })
    }

    /// Interval union when overlap or adjacent; `None` when a gap separates them.
    ///
    /// Operates on point sets: the result is the union of the two point sets,
    /// returned as an inclusive interval in the direction of the left operand.
    #[must_use]
    pub fn union(self, other: Self) -> Option<Self> {
        if self.clone().inter(other.clone()).is_none() && !self.clone().touches(other.clone()) {
            return None;
        }

        let lo_a = min_bound(&self.initium, &self.finis);
        let hi_a = max_bound(&self.initium, &self.finis);
        let lo_b = min_bound(&other.initium, &other.finis);
        let hi_b = max_bound(&other.initium, &other.finis);

        let lo = min_bound(&lo_a, &lo_b);
        let hi = max_bound(&hi_a, &hi_b);

        // Find first point from the union that is in at least one interval.
        let mut new_lo = lo;
        loop {
            if self.continet(&new_lo) || other.continet(&new_lo) {
                break;
            }
            new_lo = new_lo.saturating_add(&T::one());
        }

        // Find last point from the union that is in at least one interval.
        let mut new_hi = hi;
        loop {
            if self.continet(&new_hi) || other.continet(&new_hi) {
                break;
            }
            new_hi = new_hi.saturating_sub(&T::one());
        }

        let left_descending = self.initium > self.finis;
        let (initium, finis) = if left_descending {
            (new_hi, new_lo)
        } else {
            (new_lo, new_hi)
        };

        Some(Self {
            initium,
            finis,
            kind: IntervallumKind::Inclusive,
            gradus: T::one(),
        })
    }

    /// Whether two intervals touch (adjacent without gap), so their union is contiguous.
    fn touches(self, other: Self) -> bool {
        // Same-direction endpoint equality (e.g. self.finis meets other.initium).
        if self.finis == other.initium
            && (self.continet(&other.initium) || other.continet(&self.finis))
        {
            return true;
        }
        if other.finis == self.initium
            && (other.continet(&self.initium) || self.continet(&other.finis))
        {
            return true;
        }

        // Diagonal adjacency: a descending span's high end may be consecutive
        // with an ascending span's low end, or vice versa.
        //
        // Compute the actual valid bounds (the outermost point each interval
        // includes) before checking whether they're adjacent.
        let lo_a = min_bound(&self.initium, &self.finis);
        let hi_a = max_bound(&self.initium, &self.finis);
        let lo_b = min_bound(&other.initium, &other.finis);
        let hi_b = max_bound(&other.initium, &other.finis);

        let actual_hi_a = if self.continet(&hi_a) {
            hi_a
        } else {
            // hi_a is the excluded finis endpoint.
            hi_a.saturating_sub(&T::one())
        };
        let actual_lo_b = if other.continet(&lo_b) {
            lo_b
        } else {
            lo_b.saturating_add(&T::one())
        };
        if actual_hi_a.saturating_add(&T::one()) == actual_lo_b {
            return true;
        }

        let actual_hi_b = if other.continet(&hi_b) {
            hi_b
        } else {
            hi_b.saturating_sub(&T::one())
        };
        let actual_lo_a = if self.continet(&lo_a) {
            lo_a
        } else {
            lo_a.saturating_add(&T::one())
        };
        if actual_hi_b.saturating_add(&T::one()) == actual_lo_a {
            return true;
        }

        false
    }
}

// ---------------------------------------------------------------------------
// Methods requiring Default (Tensor::linea needs T: Default)
// ---------------------------------------------------------------------------

impl<T: IntervallumNumeric + Default> Intervallum<T> {
    /// Materialize interval values into a 1-d tensor (honors declared inclusivity).
    #[must_use]
    pub fn ad_tensor(&self) -> Tensor<T> {
        Tensor::linea(self.ad_lista())
    }
}

// ---------------------------------------------------------------------------
// Expand helpers: lazy iterator walk over interval values
// ---------------------------------------------------------------------------

/// Iterator returned by [`Intervallum::ambula`].
///
/// Yields each discrete value in the interval, honoring direction and inclusivity.
#[derive(Debug, Clone)]
pub struct IntervallumWalk<T> {
    interval: Intervallum<T>,
    cursor: T,
    /// Set after the last value is yielded. Required when the endpoint is
    /// `T::MAX`/`T::MIN` so inclusive walks cannot compare "past" the bound.
    exhausted: bool,
}

impl<T: IntervallumNumeric> Iterator for IntervallumWalk<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.exhausted {
            return None;
        }

        let ascending = self.interval.initium <= self.interval.finis;
        if self.interval.praeter(&self.cursor) {
            self.exhausted = true;
            return None;
        }

        let current = self.cursor.clone();
        let next = if ascending {
            current.saturating_add(&self.interval.gradus)
        } else {
            current.saturating_sub(&self.interval.gradus)
        };
        if next == current
            || ((T::MAX.as_ref() == Some(&next) || T::MIN.as_ref() == Some(&next))
                && !self.interval.continet(&next))
        {
            // No representable successor: the stride saturated at the extreme
            // (or a non-positive stride cannot advance), so this was the last.
            self.exhausted = true;
        } else {
            self.cursor = next;
        }
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // Approximate: at most what longitudo reports.
        let len: i64 = self.interval.longitudo();
        if len <= 0_i64 {
            return (0, Some(0));
        }
        // A saturated cardinality is a lower cap, not an upper bound.
        if len == i64::MAX {
            return (0, None);
        }
        match usize::try_from(len) {
            Ok(len) => (0, Some(len)),
            Err(_) => (0, None),
        }
    }
}
