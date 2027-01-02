//! Expression diagnostic labels and text literal emission.

use crate::Emitter;
use crate::error::not_yet;
use radix_codegen_shared::CodegenError;
use radix_hir::{HirBinOp, HirExpressionKind, HirStoreKind};
use std::fmt::Write as _;

/// Unnamed runtime label for a store kind, including sites with no source slot symbol.
pub(super) fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

impl Emitter<'_> {
    /// A text literal as a value: interned into a static that carries the
    /// text header (`FABER_TEXT_LITERAL`), so the operand is a `.s`
    /// reference whose counts are already in place and `length` never walks.
    /// One static per distinct content: a repeated literal reuses the index.
    /// The caller supplies decoded UTF-8, not Faber source escapes. Byte and Unicode
    /// scalar counts are recorded for `lib.rs` to emit the static later; no file is written.
    /// The empty string is a normal pooled literal with both counts zero. This function
    /// returns a counted-text reference, unlike `c_string`'s bare C literal, and does not
    /// itself request runtime support; the enclosing text consumer must do that.
    ///
    /// # Errors
    /// Rejects embedded NUL through `c_string` before updating the literal pool.
    pub(crate) fn text_literal(&mut self, decoded: &str) -> Result<String, CodegenError> {
        let source = crate::expr::c_string(decoded)?;
        if let Some(&index) = self.text_literal_index.get(&source) {
            return Ok(format!("faber_L{index}.s"));
        }
        // The runtime text header stores signed counts; use the same bit representation
        // for the byte and scalar counts rather than a fallible integer conversion.
        let bytes = (decoded.len() as u64).cast_signed();
        let cps = (decoded.chars().count() as u64).cast_signed();
        let index = self.text_literals.len();
        self.text_literals.push((source.clone(), bytes, cps));
        self.text_literal_index.insert(source, index);
        Ok(format!("faber_L{index}.s"))
    }
}

/// A C string literal holding the UTF-8 bytes of `text`.
///
/// Printable ASCII is verbatim and the common escapes go by name. `?` is
/// escaped so no `??x` trigraph forms under `-std=c11`. Every other byte is a
/// three-digit octal escape: a `\x` escape would swallow a following hex
/// digit (`"\xe9" "abc"` is not `"\xe9abc"`), an octal escape stops at three.
/// A NUL is rejected because the string is NUL-terminated and printed with
/// `%s`, which would stop there. The returned source includes both double quotes;
/// UTF-8 is preserved byte-for-byte rather than re-encoded as C character escapes.
/// Empty input produces two double quotes. Unlike `text_literal`, this is a bare
/// NUL-terminated C literal with no counted-text header; it must not be used where runtime
/// text operations expect that header. This function updates no emitter state.
///
/// # Errors
/// Returns a named rejection for an embedded NUL, without returning partial source.
pub(crate) fn c_string(text: &str) -> Result<String, CodegenError> {
    let mut out = String::from("\"");
    for byte in text.bytes() {
        match byte {
            0 => return Err(not_yet("text containing a NUL character")),
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'?' => out.push_str("\\?"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b' '..=b'~' => out.push(char::from(byte)),
            other => {
                write!(out, "\\{other:03o}").ok();
            }
        }
    }
    out.push('"');
    Ok(out)
}

/// Stable construct label for an operator rejected by a more specific emission path.
/// Similar operators share labels; this is diagnostic identity, not source spelling.
pub(super) fn binary_name(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "addition",
        HirBinOp::Sub => "subtraction",
        HirBinOp::Mul => "multiplication",
        HirBinOp::Div => "division",
        HirBinOp::Mod => "remainder",
        HirBinOp::TrueDiv => "true division",
        HirBinOp::Dot
        | HirBinOp::Cross
        | HirBinOp::TensorProduct
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv => "tensor product operator",
        HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => "equality",
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq => {
            "approximate equality"
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => "comparison",
        HirBinOp::And | HirBinOp::Or => "logical operator",
        HirBinOp::Coalesce => "null coalescing",
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => "bitwise operator",
        HirBinOp::Shl | HirBinOp::Shr => "shift operator",
        HirBinOp::Is | HirBinOp::IsNot => "type test",
        HirBinOp::InRange | HirBinOp::NotInRange | HirBinOp::Between | HirBinOp::NotBetween => {
            "range membership"
        }
        HirBinOp::Contains | HirBinOp::NotContains => "reverse membership",
    }
}

/// Diagnostic construct label for an expression kind rejected in the current context.
/// A label does not imply that every instance of that kind is unsupported: dispatch
/// can admit a restricted shape before falling back to this exhaustive naming table.
pub(crate) fn construct_name(kind: &HirExpressionKind) -> &'static str {
    match kind {
        HirExpressionKind::PointConstruct { .. } => "space point",
        HirExpressionKind::SpaceSpecialize { .. } => "space specialization",
        HirExpressionKind::Path(_) => "path",
        HirExpressionKind::Literal(_) => "literal",
        HirExpressionKind::Empty => "empty collection (vacua)",
        HirExpressionKind::Binary(..) => "binary expression",
        HirExpressionKind::Unary(..) => "unary expression",
        HirExpressionKind::Call(..) => "call",
        HirExpressionKind::Gradient { .. } => "gradient selection",
        HirExpressionKind::MethodCall(..) => "method call",
        HirExpressionKind::Field(..) => "field access",
        HirExpressionKind::Index(..) => "index access",
        HirExpressionKind::OptionalChain(..) => "optional chaining",
        HirExpressionKind::NonNull(..) => "non-null assertion",
        HirExpressionKind::Block(_) => "block expression",
        HirExpressionKind::If { .. } => "conditional",
        HirExpressionKind::Match { .. } => "discerne or switch",
        HirExpressionKind::PolicyDispatch { .. } => "compile-time policy dispatch",
        HirExpressionKind::PolicyTest { .. } => "compile-time policy predicate",
        HirExpressionKind::For { .. } => "iteration loop",
        HirExpressionKind::ForLockstep {
            thread: Some(_), ..
        } => "thread lane on a lockstep walk",
        HirExpressionKind::ForLockstep { .. } => "lockstep iteration loop",
        HirExpressionKind::ForFields { .. } => "concrete field walk iteration loop",
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => "space map expression",
        HirExpressionKind::MapFields { .. } => "concrete field map expression",
        HirExpressionKind::ForRange { .. } => "range-product iteration loop",
        HirExpressionKind::Reduction { .. } => "reduction",
        HirExpressionKind::CarriedReduction { .. } => "carried_reduce",
        HirExpressionKind::CarriedReduce { .. } => "carried_reduce",
        HirExpressionKind::Scan { .. } => "scan",
        HirExpressionKind::Sort { .. } => "sort expression",
        HirExpressionKind::SortKeys { .. } => "triangle_sort_keys_not_lowered",
        HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_) => {
            "shaped_conversion_target_unsupported"
        }
        HirExpressionKind::ShapedCompare(_) => "shaped_compare_target_unsupported",
        HirExpressionKind::Range { .. } => "range value",
        HirExpressionKind::Assign(..) => "assignment",
        HirExpressionKind::ConversionAssign { .. } => "conversion assignment",
        HirExpressionKind::Array(_) => "list literal",
        HirExpressionKind::Struct(..) => "genus literal",
        HirExpressionKind::Tuple(..) => "tuple",
        HirExpressionKind::FormatCall(..) => "formatted text",
        HirExpressionKind::ReadLine => "input read",
        HirExpressionKind::Comptime(_) => "compile-time evaluation",
        HirExpressionKind::Embed(_) => "file embed",
        HirExpressionKind::Assert(..) => "assertion",
        HirExpressionKind::Panic(_) => "panic",
        HirExpressionKind::Throw(_) => "error channel throw",
        HirExpressionKind::Handled { .. } => "error channel handler",
        HirExpressionKind::Trap(_) => "error channel capture",
        HirExpressionKind::CallDefault { .. } => "error channel call default",
        HirExpressionKind::Closure(..) => "closure",
        HirExpressionKind::LegacySuspend(_)
        | HirExpressionKind::ReturnAwait(_)
        | HirExpressionKind::Await(_) => "await",
        HirExpressionKind::Yield(_) => "yield",
        HirExpressionKind::Ascribe { .. } => "type ascription",
        HirExpressionKind::Conversion { .. } => "value conversion",
        HirExpressionKind::Widen { .. } => "integer widening",
        HirExpressionKind::Route { .. } => "stream route",
        HirExpressionKind::Ref(..) | HirExpressionKind::Deref(_) => "reference",
        HirExpressionKind::TypeCheck { .. } => "type test",
        HirExpressionKind::CopyInto { .. } => "copy-into statement",
        HirExpressionKind::SinkInto { .. } => "sink-into statement",
        HirExpressionKind::Format { .. } => "format operator",
        HirExpressionKind::Marked { .. } => "value-side copy or own marker",
        HirExpressionKind::Error => "error placeholder",
    }
}
