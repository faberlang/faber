//! Structured MIR validation failures and callable contracts.
//!
//! The validator accumulates `MirValidationError` values for its caller; this module neither
//! renders localized diagnostics nor emits them. Most issue strings are derived from message
//! text, while explicit issues preserve a chosen identity independently of wording. Spans are
//! supplied by checks and may identify generated MIR rather than an exact source construct.
//! Errors retain owned text for transport to the lowering/product diagnostic boundary; creating
//! or cloning one does not reject a program on its own. The validator decides failure from its
//! collected error list, and no I/O or process effects occur here.
//!
//! Signature records bridge calls to semantic metadata in `MirValidationContext::functions` or
//! signatures derived from MIR functions. Their types use the accompanying context's arena;
//! construction alone establishes no arity or type correctness, and public fields can be filled
//! without any consistency checks. Argument checks live in `value`, call/exit checks in `stmt`,
//! runtime-operation contracts in `intrinsic`, and the result/token boundary in `validator`.

use crate::MirType;
use radix_lexer::Span;

/// Explicit issue identifying an unexpanded [`crate::MirIntrinsic::VectorOp`].
///
/// Executable MIR must have expanded this deferred operation before validation. Intrinsic
/// validation uses this identity rather than deriving an issue from diagnostic wording. The
/// survivor is rejected even if its arity and result category are otherwise valid; validation
/// does not expand it or substitute an executable operation.
pub const DEFERRED_VECTOR_OP_SURVIVED: &str = "deferred_vector_op_survived";

/// Explicit issue identifying an unconsumed [`crate::MirIntrinsic::TensorPermute`] staging
/// carrier.
///
/// The carrier has no producer or executor yet: templates may stage it, and
/// specialization preserves it, but executable MIR must never retain one.
/// Intrinsic validation uses this identity rather than deriving an issue from
/// diagnostic wording; the survivor is rejected even if its arity and operand
/// types are otherwise valid.
pub const UNCONSUMED_PERMUTE_STAGING: &str = "unconsumed_permute_staging";

/// Explicit issue identifying a [`crate::MirIntrinsic::TensorPermute`] whose result shape or
/// element type disagrees with the mapped source extents.
///
/// A permute view keeps the source's extents, reordered by its axis map, and its element type;
/// validation compares the literal dims and elements of receiver and result and uses this
/// identity rather than deriving an issue from diagnostic wording.
pub const TENSOR_PERMUTE_MISMATCH: &str = "tensor_permute_mismatch";

/// An applied struct projection has a different argument count from its declaration metadata.
/// This identity is retained across the package diagnostic boundary.
pub const APPLIED_STRUCT_FIELD_ARGUMENT_COUNT_MISMATCH: &str =
    "mir_validation_applied_struct_field_projection_type_argument_count_mismatch";

/// Explicit issue identifying a named aggregate missing one or more required fields.
///
/// The message names the struct or variant and each missing field; keeping this constant
/// preserves the machine-readable identity independently of those names.
pub const NAMED_AGGREGATE_MISSING_REQUIRED_FIELD: &str =
    "mir_validation_named_aggregate_is_missing_required_field";

/// Explicit issue identifying an `arena` modifier on an async, generator, or kernel MIR function.
pub const ARENA_FUNCTION_MODIFIER_INVALID: &str = "arena_function_modifier_invalid";

/// One accumulated structural or type-contract failure in MIR validation.
///
/// This is diagnostic data, not a rendered user diagnostic or an implementation of
/// `std::error::Error`. Independent failures may share a span. Message-derived issues can
/// include offending IDs or counts, so callers should not assume every issue is a fixed
/// category independent of input; explicit issues such as [`DEFERRED_VECTOR_OP_SURVIVED`] are
/// independent of message wording. The three fields are independent when constructed directly:
/// callers must not rely on a public struct literal having a normalized or nonempty `issue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirValidationError {
    /// Human-readable explanation from the check, not localized presentation text.
    pub message: String,
    /// Machine-readable identity, either explicit or normalized from `message`.
    /// Constructors do not enforce nonempty or globally unique explicit identities.
    pub issue: String,
    /// Location supplied by the check, usually the offending node's source byte range.
    /// A default span can represent generated or otherwise unavailable source location; this
    /// record does not carry a source-file identity or perform source-position adjustment.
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
/// For example, `Bad temp %12!` becomes `mir_validation_bad_temp_12`; changes in punctuation
/// may collide, while a different numeric ID produces a different issue. Callers requiring a
/// wording-independent identity must use `with_issue` instead of relying on this transform.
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
/// Producers must lower defaults or omission placeholders before execution: this metadata
/// neither evaluates a default nor reorders arguments to skip an optional position.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MirParamSignature {
    /// Expected argument type before any generic substitutions established by the call.
    pub ty: MirType,
    /// Whether this slot contributes no required argument to the minimum arity.
    ///
    /// Validation also accepts a literal `Nil` in an optional slot without comparing its type
    /// to `ty` or binding generic witnesses from it. Operand validity is still checked first.
    /// The flag does not itself make `ty` nullable or synthesize an omitted argument.
    pub optional: bool,
}

/// Known callable contract for argument checking and normal/alternate-exit destinations.
///
/// Direct MIR functions derive required parameters and result types from their declarations,
/// excluding the implicit lane parameter. Definition-based callees can use signatures supplied
/// in `MirValidationContext::functions`, which may retain semantic optional-parameter flags.
/// Callee resolution can strip semantic parameter reference wrappers before argument matching;
/// the record itself does not encode access modes, captures, calling convention, or linkage.
/// This is validation metadata, not a complete target ABI or a proof that a body exists.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MirFunctionSignature {
    /// Slots in call-argument order; an empty vector requires no explicit arguments.
    /// Argument count is checked against the number of required slots and total slots;
    /// provided arguments still match by index rather than skipping optional slots. An omitted
    /// trailing slot is not represented by an extra operand; a skipped interior slot needs its
    /// positional placeholder to keep later operands aligned with the signature.
    pub params: Vec<MirParamSignature>,
    /// Normal result type, possibly containing parameters inferred from arguments/destination.
    /// Destination omission accepts only canonical vacuum/never semantic IDs. This differs
    /// from the broader no-value-return rules for function bodies; a nullable result alone
    /// does not permit dropping the destination.
    pub return_ty: MirType,
    /// Alternate-exit payload type, or `None` when the contract has no failable exit.
    /// A present type requires the failable-call path rather than an ordinary call.
    pub error_ty: Option<MirType>,
}
