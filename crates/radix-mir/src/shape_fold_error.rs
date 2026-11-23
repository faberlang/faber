//! Refusal vocabulary for static-shape rewriting and its admission failures.
//!
//! The category is separate from the explanatory message and does not itself emit a diagnostic;
//! callers convert a [`ShapeFoldError`] into their own user-facing issue. These are plain data
//! types with no I/O, no MIR mutation, and no process or device effects. Owners of the rewrite
//! passes ([`crate::static_shape_fold`], [`crate::tensor_expansion`],
//! [`crate::kernel_shift_view`]) construct them when a candidate cannot be folded or admitted.

use std::fmt;
/// Machine-matchable category of a static-shape rewrite or subsequent admission failure.
/// The category is separate from the explanatory message and does not itself emit a diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeFoldKind {
    /// A `TensorShape` receiver is absent, has no resolvable local type, or lacks concrete dims.
    UnfoldableMagnitudines,
    /// A create/from-flat lacks a traced local, direct static tensor result, or required scalar;
    /// also used when extracting a tensor element type or dimension count fails.
    NonStaticShapeDestination,
    /// Expansion/shift rewriting, kernel signature/plan derivation, or whole-program
    /// revalidation refused the candidate body.
    NotDeviceMaterializable,
}

impl ShapeFoldKind {
    /// Fixed English category label used by `ShapeFoldError`'s `Display` implementation.
    /// This is not a localized message or the detailed cause of a particular failure.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::UnfoldableMagnitudines => "unfoldable magnitudines",
            Self::NonStaticShapeDestination => "non-static shape destination",
            Self::NotDeviceMaterializable => "not device materializable",
        }
    }
}

/// Owned refusal returned by shape rewriting, validation, or device-plan admission.
///
/// `Display` combines the category label and detail. Returning this value leaves the borrowed
/// input untouched; callers decide how to convert it into a user-facing diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeFoldError {
    /// Stable failure category.
    pub kind: ShapeFoldKind,
    /// Human-readable cause, possibly including a downstream validation/ABI/plan message.
    /// Not a structured issue code or source span.
    pub message: String,
}

impl ShapeFoldError {
    /// Pair a category with owned detail; diagnostic presentation remains the caller's job.
    pub(crate) fn new(kind: ShapeFoldKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for ShapeFoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.spelling(), self.message)
    }
}

impl std::error::Error for ShapeFoldError {}
