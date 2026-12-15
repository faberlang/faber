//! `Size`: the integer expressions that launches, array lengths, strides and
//! fold counts are written in.
//!
//! A `Size` is a literal, a named logical extent (`Extent { buffer, axis }`),
//! or arithmetic over those: `Add`, `Sub`, `Mul`, `DivCeil`, `RoundDown(x,
//! multiple)`, `Min`, `Max`. `Sub` and `RoundDown` exist to express the
//! current recipes' `m - 1u` and `K & ~3u`.
//!
//! Rules:
//! * A `Size` folds to a literal when every part is literal ([`Size::fold`]).
//! * Arithmetic is checked. Overflow, a subtraction below zero, a division by
//!   zero and a `RoundDown` by zero are errors, never wraps and never
//!   saturations. The same checked arithmetic evaluates a `Size` against bound
//!   extents ([`Size::eval`]).
//! * A `Size` is well-formed ([`Size::check_well_formed`]) when its literal
//!   subtrees fold without error. A zero divisor that is only known at run time
//!   is the dispatcher's check at bind time.

use std::collections::BTreeMap;
use std::fmt;

/// A size expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Size {
    Literal(u64),
    /// The logical extent of axis `axis` of the tensor bound to buffer
    /// parameter `buffer`.
    Extent {
        buffer: String,
        axis: u8,
    },
    Add(Box<Size>, Box<Size>),
    Sub(Box<Size>, Box<Size>),
    Mul(Box<Size>, Box<Size>),
    /// `ceil(a / b)`.
    DivCeil(Box<Size>, Box<Size>),
    /// The largest multiple of `multiple` that is at most `value`.
    RoundDown {
        value: Box<Size>,
        multiple: Box<Size>,
    },
    Min(Box<Size>, Box<Size>),
    Max(Box<Size>, Box<Size>),
}

/// Why a `Size` could not be folded or evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SizeError {
    /// A checked addition, multiplication or round-up overflowed `u64`.
    Overflow(String),
    /// A subtraction went below zero.
    Underflow(String),
    /// A `DivCeil` by zero.
    DivideByZero(String),
    /// A `RoundDown` to a multiple of zero.
    RoundDownByZero(String),
    /// An extent with no bound value.
    UnboundExtent { buffer: String, axis: u8 },
}

impl fmt::Display for SizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow(at) => write!(f, "size overflows u64 in `{at}`"),
            Self::Underflow(at) => write!(f, "size subtraction below zero in `{at}`"),
            Self::DivideByZero(at) => write!(f, "size division by zero in `{at}`"),
            Self::RoundDownByZero(at) => {
                write!(f, "size round-down to a multiple of zero in `{at}`")
            }
            Self::UnboundExtent { buffer, axis } => {
                write!(f, "extent {buffer}.{axis} has no bound value")
            }
        }
    }
}

impl std::error::Error for SizeError {}

/// Extents bound at a launch, keyed by buffer parameter name and axis.
///
/// This is the name-keyed form, for cold paths: the oracle, the validators
/// and tests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NamedExtents {
    /// Per buffer name, by axis. Two levels so a lookup borrows the name
    /// and allocates nothing.
    values: BTreeMap<String, BTreeMap<u8, u64>>,
}

impl NamedExtents {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind (or rebind) one extent.
    #[must_use]
    pub fn with(mut self, buffer: &str, axis: u8, value: u64) -> Self {
        match self.values.get_mut(buffer) {
            Some(axes) => {
                axes.insert(axis, value);
            }
            None => {
                self.values
                    .insert(buffer.to_owned(), BTreeMap::from([(axis, value)]));
            }
        }
        self
    }

    pub fn get(&self, buffer: &str, axis: u8) -> Option<u64> {
        self.values.get(buffer)?.get(&axis).copied()
    }
}

/// Extents bound at a launch, keyed by the binding slot of the buffer they
/// belong to and by axis.
///
/// This is the slot-keyed form, for the dispatch hot path: the values live in
/// one flat vector and one `(start, len)` range per slot, so setting a shape
/// allocates no `String` and no map, and [`ExtentBindings::clear`] keeps the
/// capacity for the next launch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtentBindings {
    /// Every slot's axis values, end to end.
    values: Vec<u64>,
    /// Per binding slot, the `(start, len)` range of `values` its axes occupy.
    slots: Vec<(usize, usize)>,
}

impl ExtentBindings {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop every binding, keeping the allocation.
    pub fn clear(&mut self) {
        self.values.clear();
        self.slots.clear();
    }

    /// Bind the extents of the buffer at `slot`, replacing any it had. The
    /// slot's range is overwritten and later slots keep their values.
    pub fn set_slot(&mut self, slot: u32, extents: &[u64]) {
        let index = slot as usize;
        if self.slots.len() <= index {
            let end = self.values.len();
            self.slots.resize(index + 1, (end, 0));
        }
        let (start, len) = self.slots[index];
        if len == extents.len() {
            self.values[start..start + len].copy_from_slice(extents);
        } else {
            self.values
                .splice(start..start + len, extents.iter().copied());
            self.slots[index] = (start, extents.len());
            let mut cursor = 0;
            for (start, len) in &mut self.slots {
                *start = cursor;
                cursor += *len;
            }
        }
    }

    /// The bound extent of `axis` for the buffer at `slot`, or `None` when the
    /// slot or the axis is not bound.
    pub fn get(&self, slot: u32, axis: u8) -> Option<u64> {
        let (start, len) = *self.slots.get(slot as usize)?;
        if usize::from(axis) >= len {
            return None;
        }
        self.values.get(start + usize::from(axis)).copied()
    }
}

/// A [`Size`] whose extents name a binding slot instead of a buffer name.
///
/// [`Size::resolve`] produces it and [`SlotSize::eval`] evaluates it against
/// [`ExtentBindings`]. A name that resolves to no slot keeps its name, so an
/// unbound extent still reports what it named.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SlotSize {
    Literal(u64),
    /// The logical extent of axis `axis` of the buffer bound at `slot`.
    Extent {
        slot: Option<u32>,
        axis: u8,
        buffer: String,
    },
    Add(Box<SlotSize>, Box<SlotSize>),
    Sub(Box<SlotSize>, Box<SlotSize>),
    Mul(Box<SlotSize>, Box<SlotSize>),
    /// `ceil(a / b)`.
    DivCeil(Box<SlotSize>, Box<SlotSize>),
    /// The largest multiple of `multiple` that is at most `value`.
    RoundDown {
        value: Box<SlotSize>,
        multiple: Box<SlotSize>,
    },
    Min(Box<SlotSize>, Box<SlotSize>),
    Max(Box<SlotSize>, Box<SlotSize>),
}

impl SlotSize {
    /// Evaluate against bound extents with the checked arithmetic of
    /// [`Size::eval`].
    ///
    /// # Errors
    ///
    /// An unbound extent, overflow, underflow, division by zero or round-down
    /// to a multiple of zero.
    pub fn eval(&self, extents: &ExtentBindings) -> Result<u64, SizeError> {
        let here = || self.to_string();
        Ok(match self {
            Self::Literal(value) => *value,
            Self::Extent {
                slot: Some(slot),
                axis,
                buffer,
            } => extents
                .get(*slot, *axis)
                .ok_or_else(|| SizeError::UnboundExtent {
                    buffer: buffer.clone(),
                    axis: *axis,
                })?,
            Self::Extent {
                slot: None,
                axis,
                buffer,
            } => {
                return Err(SizeError::UnboundExtent {
                    buffer: buffer.clone(),
                    axis: *axis,
                });
            }
            Self::Add(a, b) => a
                .eval(extents)?
                .checked_add(b.eval(extents)?)
                .ok_or_else(|| SizeError::Overflow(here()))?,
            Self::Sub(a, b) => a
                .eval(extents)?
                .checked_sub(b.eval(extents)?)
                .ok_or_else(|| SizeError::Underflow(here()))?,
            Self::Mul(a, b) => a
                .eval(extents)?
                .checked_mul(b.eval(extents)?)
                .ok_or_else(|| SizeError::Overflow(here()))?,
            Self::Min(a, b) => a.eval(extents)?.min(b.eval(extents)?),
            Self::Max(a, b) => a.eval(extents)?.max(b.eval(extents)?),
            Self::DivCeil(a, b) => {
                let (x, y) = (a.eval(extents)?, b.eval(extents)?);
                if y == 0 {
                    return Err(SizeError::DivideByZero(here()));
                }
                x.div_ceil(y)
            }
            Self::RoundDown { value, multiple } => {
                let (x, m) = (value.eval(extents)?, multiple.eval(extents)?);
                if m == 0 {
                    return Err(SizeError::RoundDownByZero(here()));
                }
                x - x % m
            }
        })
    }
}

impl fmt::Display for SlotSize {
    /// Byte for byte the rendering of [`Size`], so an error string is the same
    /// whichever form produced it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Literal(value) => write!(f, "{value}"),
            Self::Extent { buffer, axis, .. } => write!(f, "{buffer}.{axis}"),
            Self::Add(a, b) => write!(f, "({a} + {b})"),
            Self::Sub(a, b) => write!(f, "({a} - {b})"),
            Self::Mul(a, b) => write!(f, "({a} * {b})"),
            Self::DivCeil(a, b) => write!(f, "ceil({a} / {b})"),
            Self::RoundDown { value, multiple } => write!(f, "round_down({value}, {multiple})"),
            Self::Min(a, b) => write!(f, "min({a}, {b})"),
            Self::Max(a, b) => write!(f, "max({a}, {b})"),
        }
    }
}

impl Size {
    pub fn lit(value: u64) -> Self {
        Self::Literal(value)
    }

    pub fn extent(buffer: &str, axis: u8) -> Self {
        Self::Extent {
            buffer: buffer.to_owned(),
            axis,
        }
    }

    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        Self::Add(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn minus(self, other: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn times(self, other: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn div_ceil(self, other: Self) -> Self {
        Self::DivCeil(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn round_down(self, multiple: Self) -> Self {
        Self::RoundDown {
            value: Box::new(self),
            multiple: Box::new(multiple),
        }
    }

    #[must_use]
    pub fn min_of(self, other: Self) -> Self {
        Self::Min(Box::new(self), Box::new(other))
    }

    #[must_use]
    pub fn max_of(self, other: Self) -> Self {
        Self::Max(Box::new(self), Box::new(other))
    }

    /// Fold every all-literal subtree to a literal, with checked arithmetic.
    ///
    /// The result is a `Literal` when the whole expression is literal, and
    /// otherwise the same expression with its literal subtrees folded.
    ///
    /// # Errors
    ///
    /// A literal subtree that overflows, underflows, divides by zero or rounds
    /// down to a multiple of zero.
    pub fn fold(&self) -> Result<Self, SizeError> {
        match self {
            Self::Literal(_) | Self::Extent { .. } => Ok(self.clone()),
            Self::Add(a, b) => {
                self.fold_pair(a, b, Self::Add, u64::checked_add, SizeError::Overflow)
            }
            Self::Sub(a, b) => {
                self.fold_pair(a, b, Self::Sub, u64::checked_sub, SizeError::Underflow)
            }
            Self::Mul(a, b) => {
                self.fold_pair(a, b, Self::Mul, u64::checked_mul, SizeError::Overflow)
            }
            Self::Min(a, b) => {
                self.fold_pair(a, b, Self::Min, |x, y| Some(x.min(y)), SizeError::Overflow)
            }
            Self::Max(a, b) => {
                self.fold_pair(a, b, Self::Max, |x, y| Some(x.max(y)), SizeError::Overflow)
            }
            Self::DivCeil(a, b) => {
                let (a, b) = (a.fold()?, b.fold()?);
                if matches!(b, Self::Literal(0)) {
                    return Err(SizeError::DivideByZero(self.to_string()));
                }
                match (&a, &b) {
                    (Self::Literal(x), Self::Literal(y)) => Ok(Self::Literal(x.div_ceil(*y))),
                    _ => Ok(Self::DivCeil(Box::new(a), Box::new(b))),
                }
            }
            Self::RoundDown { value, multiple } => {
                let (value, multiple) = (value.fold()?, multiple.fold()?);
                if matches!(multiple, Self::Literal(0)) {
                    return Err(SizeError::RoundDownByZero(self.to_string()));
                }
                match (&value, &multiple) {
                    (Self::Literal(x), Self::Literal(m)) => Ok(Self::Literal(x - x % m)),
                    _ => Ok(Self::RoundDown {
                        value: Box::new(value),
                        multiple: Box::new(multiple),
                    }),
                }
            }
        }
    }

    fn fold_pair(
        &self,
        a: &Self,
        b: &Self,
        rebuild: fn(Box<Self>, Box<Self>) -> Self,
        op: fn(u64, u64) -> Option<u64>,
        error: fn(String) -> SizeError,
    ) -> Result<Self, SizeError> {
        let (a, b) = (a.fold()?, b.fold()?);
        match (&a, &b) {
            (Self::Literal(x), Self::Literal(y)) => op(*x, *y)
                .map(Self::Literal)
                .ok_or_else(|| error(self.to_string())),
            _ => Ok(rebuild(Box::new(a), Box::new(b))),
        }
    }

    /// The literal value when the whole expression folds to one.
    ///
    /// # Errors
    ///
    /// As [`Size::fold`].
    pub fn literal(&self) -> Result<Option<u64>, SizeError> {
        Ok(match self.fold()? {
            Self::Literal(value) => Some(value),
            _ => None,
        })
    }

    /// Check that the expression is well-formed: no literal subtree overflows,
    /// underflows, divides by zero or rounds down to a multiple of zero.
    ///
    /// # Errors
    ///
    /// The first such subtree.
    pub fn check_well_formed(&self) -> Result<(), SizeError> {
        self.fold().map(|_| ())
    }

    /// Evaluate against bound extents with checked arithmetic.
    ///
    /// # Errors
    ///
    /// An unbound extent, overflow, underflow, division by zero or round-down
    /// to a multiple of zero.
    pub fn eval(&self, extents: &NamedExtents) -> Result<u64, SizeError> {
        let here = || self.to_string();
        Ok(match self {
            Self::Literal(value) => *value,
            Self::Extent { buffer, axis } => {
                extents
                    .get(buffer, *axis)
                    .ok_or_else(|| SizeError::UnboundExtent {
                        buffer: buffer.clone(),
                        axis: *axis,
                    })?
            }
            Self::Add(a, b) => a
                .eval(extents)?
                .checked_add(b.eval(extents)?)
                .ok_or_else(|| SizeError::Overflow(here()))?,
            Self::Sub(a, b) => a
                .eval(extents)?
                .checked_sub(b.eval(extents)?)
                .ok_or_else(|| SizeError::Underflow(here()))?,
            Self::Mul(a, b) => a
                .eval(extents)?
                .checked_mul(b.eval(extents)?)
                .ok_or_else(|| SizeError::Overflow(here()))?,
            Self::Min(a, b) => a.eval(extents)?.min(b.eval(extents)?),
            Self::Max(a, b) => a.eval(extents)?.max(b.eval(extents)?),
            Self::DivCeil(a, b) => {
                let (x, y) = (a.eval(extents)?, b.eval(extents)?);
                if y == 0 {
                    return Err(SizeError::DivideByZero(here()));
                }
                x.div_ceil(y)
            }
            Self::RoundDown { value, multiple } => {
                let (x, m) = (value.eval(extents)?, multiple.eval(extents)?);
                if m == 0 {
                    return Err(SizeError::RoundDownByZero(here()));
                }
                x - x % m
            }
        })
    }

    /// Resolve every extent name to the binding slot `slot_of` gives it.
    ///
    /// A name that resolves to no slot becomes an [`SlotSize::Extent`] with
    /// `slot: None`, which fails only when evaluated.
    pub fn resolve(&self, slot_of: &mut impl FnMut(&str) -> Option<u32>) -> SlotSize {
        match self {
            Self::Literal(value) => SlotSize::Literal(*value),
            Self::Extent { buffer, axis } => SlotSize::Extent {
                slot: slot_of(buffer),
                axis: *axis,
                buffer: buffer.clone(),
            },
            Self::Add(a, b) => {
                SlotSize::Add(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
            Self::Sub(a, b) => {
                SlotSize::Sub(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
            Self::Mul(a, b) => {
                SlotSize::Mul(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
            Self::DivCeil(a, b) => {
                SlotSize::DivCeil(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
            Self::RoundDown { value, multiple } => SlotSize::RoundDown {
                value: Box::new(value.resolve(slot_of)),
                multiple: Box::new(multiple.resolve(slot_of)),
            },
            Self::Min(a, b) => {
                SlotSize::Min(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
            Self::Max(a, b) => {
                SlotSize::Max(Box::new(a.resolve(slot_of)), Box::new(b.resolve(slot_of)))
            }
        }
    }

    /// Every `(buffer, axis)` extent the expression mentions, in order of
    /// appearance (with repeats).
    pub fn extents(&self) -> Vec<(&str, u8)> {
        let mut out = Vec::new();
        self.collect_extents(&mut out);
        out
    }

    fn collect_extents<'a>(&'a self, out: &mut Vec<(&'a str, u8)>) {
        match self {
            Self::Literal(_) => {}
            Self::Extent { buffer, axis } => out.push((buffer, *axis)),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::DivCeil(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b) => {
                a.collect_extents(out);
                b.collect_extents(out);
            }
            Self::RoundDown { value, multiple } => {
                value.collect_extents(out);
                multiple.collect_extents(out);
            }
        }
    }
}

impl From<u64> for Size {
    fn from(value: u64) -> Self {
        Self::Literal(value)
    }
}

impl fmt::Display for Size {
    /// The dump's rendering: `8`, `in.1`, `(a + b)`, `(a - b)`, `(a * b)`,
    /// `ceil(a / b)`, `round_down(a, m)`, `min(a, b)`, `max(a, b)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Literal(value) => write!(f, "{value}"),
            Self::Extent { buffer, axis } => write!(f, "{buffer}.{axis}"),
            Self::Add(a, b) => write!(f, "({a} + {b})"),
            Self::Sub(a, b) => write!(f, "({a} - {b})"),
            Self::Mul(a, b) => write!(f, "({a} * {b})"),
            Self::DivCeil(a, b) => write!(f, "ceil({a} / {b})"),
            Self::RoundDown { value, multiple } => write!(f, "round_down({value}, {multiple})"),
            Self::Min(a, b) => write!(f, "min({a}, {b})"),
            Self::Max(a, b) => write!(f, "max({a}, {b})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(v: u64) -> Size {
        Size::lit(v)
    }

    #[test]
    fn all_literal_expressions_fold() {
        let size = lit(10).plus(lit(5)).times(lit(2)).minus(lit(1));
        assert_eq!(size.fold(), Ok(lit(29)));
        assert_eq!(size.literal(), Ok(Some(29)));
        assert_eq!(lit(10).div_ceil(lit(4)).fold(), Ok(lit(3)));
        assert_eq!(lit(1023).round_down(lit(4)).fold(), Ok(lit(1020)));
        assert_eq!(lit(3).min_of(lit(9)).max_of(lit(2)).fold(), Ok(lit(3)));
    }

    #[test]
    fn mixed_expressions_fold_their_literal_parts_only() {
        let size = Size::extent("a", 0).plus(lit(2).times(lit(3)));
        assert_eq!(size.fold(), Ok(Size::extent("a", 0).plus(lit(6))));
        assert_eq!(size.literal(), Ok(None));
    }

    #[test]
    fn current_recipe_expressions_are_expressible() {
        // `K & ~3u` and `m - 1u` over bound extents.
        let k = Size::extent("w", 0).round_down(lit(4));
        let m = Size::extent("x", 0).minus(lit(1));
        let bound = NamedExtents::new().with("w", 0, 4099).with("x", 0, 8);
        assert_eq!(k.eval(&bound), Ok(4096));
        assert_eq!(m.eval(&bound), Ok(7));
    }

    #[test]
    fn evaluation_uses_checked_arithmetic() {
        let bound = NamedExtents::new().with("a", 0, u64::MAX).with("z", 0, 0);
        assert!(matches!(
            Size::extent("a", 0).plus(lit(1)).eval(&bound),
            Err(SizeError::Overflow(_))
        ));
        assert!(matches!(
            Size::extent("a", 0).times(lit(2)).eval(&bound),
            Err(SizeError::Overflow(_))
        ));
        assert!(matches!(
            lit(1).minus(lit(2)).eval(&bound),
            Err(SizeError::Underflow(_))
        ));
        assert!(matches!(
            lit(1).div_ceil(Size::extent("z", 0)).eval(&bound),
            Err(SizeError::DivideByZero(_))
        ));
        assert!(matches!(
            lit(1).round_down(Size::extent("z", 0)).eval(&bound),
            Err(SizeError::RoundDownByZero(_))
        ));
        assert_eq!(
            Size::extent("missing", 1).eval(&bound),
            Err(SizeError::UnboundExtent {
                buffer: "missing".into(),
                axis: 1
            })
        );
    }

    #[test]
    fn literal_overflow_is_a_fold_error_not_a_wrap() {
        assert!(matches!(
            lit(u64::MAX).plus(lit(1)).fold(),
            Err(SizeError::Overflow(_))
        ));
        assert!(matches!(
            lit(u64::MAX).times(lit(2)).check_well_formed(),
            Err(SizeError::Overflow(_))
        ));
        assert_eq!(lit(u64::MAX).min_of(lit(1)).fold(), Ok(lit(1)));
    }

    #[test]
    fn well_formedness_rejects_literal_zero_divisors() {
        assert!(matches!(
            Size::extent("a", 0).div_ceil(lit(0)).check_well_formed(),
            Err(SizeError::DivideByZero(_))
        ));
        assert!(matches!(
            Size::extent("a", 0)
                .round_down(lit(1).minus(lit(1)))
                .check_well_formed(),
            Err(SizeError::RoundDownByZero(_))
        ));
        assert!(
            Size::extent("a", 0)
                .div_ceil(Size::extent("b", 0))
                .check_well_formed()
                .is_ok()
        );
    }

    #[test]
    fn extents_are_listed_in_order() {
        let size = Size::extent("a", 1)
            .plus(Size::extent("b", 0))
            .div_ceil(Size::extent("a", 1));
        assert_eq!(size.extents(), vec![("a", 1), ("b", 0), ("a", 1)]);
    }

    #[test]
    fn display_is_stable() {
        let size = Size::extent("n", 0).div_ceil(lit(256)).min_of(lit(1024));
        assert_eq!(size.to_string(), "min(ceil(n.0 / 256), 1024)");
    }

    #[test]
    fn slot_bindings_hold_a_shape_per_slot() {
        let mut bindings = ExtentBindings::new();
        bindings.set_slot(2, &[30, 40]);
        bindings.set_slot(0, &[10, 20]);
        assert_eq!(bindings.get(0, 0), Some(10));
        assert_eq!(bindings.get(0, 1), Some(20));
        assert_eq!(bindings.get(0, 2), None);
        assert_eq!(bindings.get(1, 0), None);
        assert_eq!(bindings.get(2, 1), Some(40));
        // Replacing a slot overwrites its range and leaves later slots alone.
        bindings.set_slot(0, &[11, 21, 31]);
        assert_eq!(bindings.get(0, 2), Some(31));
        assert_eq!(bindings.get(2, 0), Some(30));
        bindings.set_slot(2, &[41]);
        assert_eq!(bindings.get(2, 0), Some(41));
        assert_eq!(bindings.get(2, 1), None);
        assert_eq!(bindings.get(0, 2), Some(31));
        bindings.clear();
        assert_eq!(bindings.get(0, 0), None);
        assert_eq!(bindings, ExtentBindings::new());
    }

    #[test]
    fn resolved_sizes_evaluate_like_named_sizes() {
        let named = NamedExtents::new()
            .with("a", 0, 1000)
            .with("a", 1, 7)
            .with("b", 0, 4099)
            .with("z", 0, 0)
            .with("max", 0, u64::MAX);
        let mut bindings = ExtentBindings::new();
        bindings.set_slot(0, &[1000, 7]);
        bindings.set_slot(1, &[4099]);
        bindings.set_slot(2, &[0]);
        bindings.set_slot(3, &[u64::MAX]);
        let mut slot_of = |name: &str| match name {
            "a" => Some(0),
            "b" => Some(1),
            "z" => Some(2),
            "max" => Some(3),
            _ => None,
        };
        let cases = vec![
            lit(42),
            Size::extent("a", 0),
            Size::extent("a", 1),
            Size::extent("a", 0).plus(Size::extent("b", 0)),
            Size::extent("b", 0).minus(Size::extent("a", 0)),
            Size::extent("a", 1).times(Size::extent("b", 0)),
            Size::extent("b", 0).div_ceil(Size::extent("a", 0)),
            Size::extent("b", 0).round_down(Size::extent("a", 0)),
            Size::extent("a", 0).min_of(Size::extent("b", 0)),
            Size::extent("a", 0).max_of(Size::extent("b", 0)),
            // Overflow, underflow and both zero divisors.
            Size::extent("max", 0).plus(lit(1)),
            Size::extent("max", 0).times(Size::extent("a", 0)),
            lit(1).minus(Size::extent("b", 0)),
            Size::extent("a", 0).div_ceil(Size::extent("z", 0)),
            Size::extent("a", 0).round_down(Size::extent("z", 0)),
            // A name the slot map does not know fails only when evaluated.
            Size::extent("missing", 1),
            Size::extent("missing", 1).plus(lit(1)),
        ];
        for size in cases {
            let resolved = size.resolve(&mut slot_of);
            assert_eq!(resolved.to_string(), size.to_string());
            assert_eq!(resolved.eval(&bindings), size.eval(&named));
        }
        assert_eq!(
            Size::extent("missing", 1)
                .resolve(&mut slot_of)
                .eval(&bindings),
            Err(SizeError::UnboundExtent {
                buffer: "missing".into(),
                axis: 1
            })
        );
    }
}
