//! Structured MIR validation failures and callable contracts.
//!
//! The validator accumulates `MirValidationError` values for its caller; this module neither
//! renders localized diagnostics nor emits them. Most issue strings are derived from message
//! text, while explicit issues preserve a chosen identity independently of wording. Spans are
//! supplied by checks and may identify generated MIR rather than an exact source construct.
//!
//! Signature records bridge calls to semantic metadata in `MirValidationContext::functions` or
//! signatures derived from MIR functions. Their types use the accompanying context's arena;
//! construction alone establishes no arity or type correctness. Checks live in `value`, `stmt`,
//! and `intrinsic`, and the result/token boundary lives in `validator`. No I/O occurs here.

use crate::MirType;
use radix_lexer::Span;

/// Explicit issue identifying an unexpanded [`crate::MirIntrinsic::VectorOp`].
///
/// Executable MIR must have expanded this deferred operation before validation. Intrinsic
/// validation uses this identity rather than deriving an issue from diagnostic wording.
pub const DEFERRED_VECTOR_OP_SURVIVED: &str = "deferred_vector_op_survived";

/// One accumulated structural or type-contract failure in MIR validation.
///
/// This is diagnostic data, not a rendered user diagnostic or an implementation of
/// `std::error::Error`. Independent failures may share a span. Message-derived issues can
/// include offending IDs or counts, so callers should not assume every issue is a fixed
/// category independent of input; explicit issues such as [`DEFERRED_VECTOR_OP_SURVIVED`] are
/// independent of message wording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirValidationError {
    /// Human-readable explanation from the check, not localized presentation text.
    pub message: String,
    /// Machine-readable identity, either explicit or normalized from `message`.
    /// Constructors do not enforce nonempty or globally unique explicit identities.
    pub issue: String,
    /// Location supplied by the check, usually the offending node's source span.
    /// A default span can represent generated or otherwise unavailable source location.
    pub span: Span,
}

impl MirValidationError {
    /// Build a failure whose issue is derived from the complete message, including any values.
    /// The caller chooses the span; no source lookup or diagnostic emission occurs.
    pub(crate) fn new(span: Span, message: impl Into<String>) -> Self {
        let message = message.into();
        let issue = validation_issue(&message);
        Self {
            message,
            issue,
            span,
        }
    }

    /// Build a failure with a caller-selected issue, preserving it verbatim.
    /// Use this when diagnostic wording must not determine the machine-readable identity;
    /// empty issues are not rejected here.
    pub(crate) fn with_issue(
        span: Span,
        issue: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            message: message.into(),
            issue: issue.into(),
            span,
        }
    }
}

/// Prefix `mir_validation` and normalize the message into an ASCII issue suffix.
///
/// ASCII letters/digits survive in lowercase; other characters become collapsed separators,
/// and trailing underscores are removed. Non-ASCII letters are separators too, so this is
/// neither a Unicode identifier transform nor a collision-free diagnostic catalog. Empty or
/// separator-only messages produce just the prefix. Numeric details remain part of the issue.
fn validation_issue(message: &str) -> String {
    let mut issue = String::from("mir_validation");
    let mut separated = false;
    for ch in message.chars() {
        if ch.is_ascii_alphanumeric() {
            if !separated {
                issue.push('_');
            }
            issue.push(ch.to_ascii_lowercase());
            separated = true;
        } else if !issue.ends_with('_') {
            issue.push('_');
            separated = true;
        }
    }
    issue.trim_end_matches('_').to_string()
}

/// One positional parameter in a callable contract used by MIR validation.
///
/// The type refers to the caller's validation arena. This record retains omission policy,
/// not a default value or parameter name; argument binding still follows vector position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirParamSignature {
    /// Expected argument type before any generic substitutions established by the call.
    pub ty: MirType,
    /// Whether this slot contributes no required argument to the minimum arity.
    ///
    /// Validation also accepts a literal `Nil` in an optional slot without a type check.
    /// The flag does not itself make `ty` nullable or synthesize an omitted argument.
    pub optional: bool,
}

/// Known callable contract for argument checking and normal/alternate-exit destinations.
///
/// Direct MIR functions derive required parameters and result types from their declarations,
/// excluding the implicit lane parameter. Definition-based callees can use signatures supplied
/// in `MirValidationContext::functions`, which may retain semantic optional-parameter flags.
/// This is validation metadata, not a complete target ABI or a proof that a body exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirFunctionSignature {
    /// Slots in call-argument order; an empty vector requires no explicit arguments.
    /// Argument count is checked against the number of required slots and total slots;
    /// provided arguments still match by index rather than skipping optional slots.
    pub params: Vec<MirParamSignature>,
    /// Normal result type. A vacuum or never result does not require a destination.
    pub return_ty: MirType,
    /// Alternate-exit payload type, or `None` when the contract has no failable exit.
    /// A present type requires the failable-call path rather than an ordinary call.
    pub error_ty: Option<MirType>,
}
