//! Control-expression lowering for Go.
//!
//! Faber permits several control forms in expression position. Go does not, so
//! this file emits immediately invoked function expressions to create a value
//! boundary around blocks, branches, loops, assertions, and panic recovery.
//! The wrappers are target compromises: they preserve expression placement and
//! local control flow, while keeping unsupported structured handler forms in
//! the dispatcher fail-closed path.
//!
//! TARGET COMPROMISES
//! ==================
//! - Branches and blocks return through generated helper functions when the HIR
//!   carries a value type.
//! - Faber range values still lower to compact `[]any` descriptors, while
//!   `itera ab` expands inline to counted Go loops.

use std::fmt::Write as _;

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    INF_ADD, INF_CMP, INF_DIV, INF_FROM_KEY, INF_I, INF_MUL, INF_NEG, INF_SIGN, INF_SUB,
    INTERVALLUM_VALUE, TUPLE_PARTS,
};
use radix_hir::HirForMode;

pub(super) fn generate_block_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(result_ty) = expr.ty {
        return generate_block_expr_for_go_type(codegen, block, result_ty, writer);
    }
    // Blocks in expression position need a synthetic function so statement
    // emission can stay shared with top-level block lowering.
    writer.write("func() any ");
    crate::stmt::generate_block(codegen, block, writer, |_| {})?;
    writer.write("()");
    Ok(())
}

pub(super) fn generate_block_expr_for_go_type(
    codegen: &GoCodegen<'_>,
    block: &radix_hir::HirBlock,
    result_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Blocks in expression position need a synthetic function so statement
    // emission can stay shared with top-level block lowering.
    writer.write("func() ");
    writer.write(&types::type_to_go(codegen, result_ty)?);
    writer.write(" ");
    crate::stmt::write_value_block(codegen, block, result_ty, writer)?;
    writer.write("()");
    Ok(())
}

pub(super) fn generate_if_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    cond: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: Option<&radix_hir::HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: Go's if is a statement, not an expression. Wrap it so callers still
    // receive one Go expression.
    if let (Some(result_ty), Some(else_block)) = (expr.ty, else_block)
        && value_block_returns(then_block)
    {
        return write_returning_then_if(
            codegen, expr, cond, then_block, else_block, result_ty, writer,
        );
    }
    writer.write("func() ");
    writer.write(&expr_return_type(expr, codegen)?);
    writer.write(" { if ");
    generate_narrowed_use_expr(codegen, cond, writer)?;
    writer.write(" ");
    write_if_arm_block(codegen, then_block, expr.ty, writer)?;
    if let Some(else_block) = else_block {
        writer.write(" else ");
        write_if_arm_block(codegen, else_block, expr.ty, writer)?;
    } else {
        write_missing_else_return(codegen, expr, writer)?;
    }
    writer.write(" }()");
    Ok(())
}

/// One arm block of a value-`if`: a value block returning the `if`'s result
/// type when the expression carries one, a plain statement block otherwise.
fn write_if_arm_block(
    codegen: &GoCodegen<'_>,
    block: &radix_hir::HirBlock,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(result_ty) = result_ty {
        crate::stmt::write_value_block(codegen, block, result_ty, writer)
    } else {
        crate::stmt::generate_block(codegen, block, writer, |_| {})
    }
}

/// Whether a value block's Go emission ends in a `return`.
///
/// A tail expression is written as a synthesized `return <expr>`, which is not
/// a `Redde` in HIR, so the shared predicate alone would miss it; without a
/// tail the block returns only when its last statement terminates.
fn value_block_returns(block: &radix_hir::HirBlock) -> bool {
    block.expr.is_some() || radix_codegen_shared::terminates::block_always_terminates(block)
}

/// Emit a value-position `if` whose then arm returns, with no `else` nesting:
/// `if c { return a }` followed by the else arm's statements.
///
/// WHY: the else statements run exactly when the condition is false, and the
/// wrapper function holds nothing else, so an else-local declaration cannot
/// leak into any enclosing scope.
fn write_returning_then_if(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    cond: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: &radix_hir::HirBlock,
    result_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() ");
    writer.write(&expr_return_type(expr, codegen)?);
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        writer.write("if ");
        result = generate_narrowed_use_expr(codegen, cond, writer);
        if result.is_err() {
            return;
        }
        writer.write(" ");
        result = crate::stmt::write_value_block(codegen, then_block, result_ty, writer);
        if result.is_err() {
            return;
        }
        writer.newline();
        result = crate::stmt::write_block_body(codegen, else_block, writer, Some(result_ty));
    });
    result?;
    writer.write("}()");
    Ok(())
}

fn write_missing_else_return(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(result_ty) = expr.ty else {
        writer.write(" else { return nil }");
        return Ok(());
    };

    match normalize_receiver_type(codegen.types.get(result_ty), codegen.types) {
        Type::Field { .. } => {
            return Err(CodegenError::not_yet(
                "domain-indexed field has no target lowering",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "field_target_unsupported",
                )],
            ));
        }
        Type::Space(_) | Type::Point(_) => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirGo,
            ));
        }
        Type::TensorEdgePolicy(_) => return Err(tensor_edge_policy_error()),
        Type::SymbolicFloat { .. } | Type::SymbolicDecimal { .. } => {
            writer.write(" else { return 0 }")
        }
        Type::SymbolicSigned { .. } | Type::SymbolicUnsigned { .. } => {
            return Err(CodegenError::not_yet(
                "parameterized integer type is not supported on the Go target".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "param_int_width_target_unsupported",
                )],
            ));
        }
        Type::SymbolicBits { .. } => {
            return Err(CodegenError::not_yet(
                "parameterized raw-bits type `bits[W]` is not supported on the Go target"
                    .to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "non_byte_bits_target_unsupported_not_yet",
                )],
            ));
        }
        Type::Bits(width) => return Err(bits_type_unsupported_error(*width)),
        Type::Pages { .. } => {
            return Err(CodegenError::not_yet(
                "pages type is not supported on the Go target".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "pages_type_unsupported_on_target",
                )],
            ));
        }
        Type::Rational => {
            return Err(CodegenError::not_yet(
                "rational type is not supported on the Go target".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rational_type_target_unsupported",
                )],
            ));
        }
        Type::Complex(_) => {
            return Err(CodegenError::not_yet(
                "complex type is not supported on the Go target".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "complex_type_target_unsupported",
                )],
            ));
        }
        Type::Primitive(Primitive::Void) => writer.write(" else { return }"),
        Type::Primitive(
            Primitive::None
            | Primitive::Never
            | Primitive::Unknown
            | Primitive::Json
            | Primitive::Value
            | Primitive::Instant,
        )
        | Type::Option(_)
        | Type::Tuple(_)
        | Type::Array(_)
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::Heap { .. }
        | Type::AsyncCursor(_, _)
        | Type::Cursor(_)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Range(..)
        | Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Func(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Union(_)
        | Type::Intersection(_)
        | Type::Error
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. } => {
            // Nil-compatible and zero-value carriers return the carrier's Go
            // zero value (`nil`, `0`, `time.Time{}`, `rt.TensorTensor[T]{}`, …).
            // A bare `return nil` is not Go-valid for non-nilable carriers such
            // as `instans`, sized numerics, and tensors.
            let zero = types::zero_value_to_go(codegen, result_ty)?;
            writer.write(" else { return ");
            writer.write(&zero);
            writer.write(" }");
        }
        Type::Primitive(
            Primitive::Ascii
            | Primitive::String
            | Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Decimal
            | Primitive::Float
            | Primitive::Bool
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match,
        )
        | Type::Record(_)
        | Type::Struct(_)
        | Type::Param(_)
        | Type::Applied(_, _) => {
            return Err(CodegenError::not_yet(
                "Go codegen cannot emit a value-typed if expression without an else branch",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_value_typed_if_without_else_unsupported",
                )],
            ));
        }
        Type::Ref(_, _) | Type::Alias(_, _) => {
            return Err(CodegenError {
                message: "Go if-expression receiver type was not normalized".to_owned(),
                args: Vec::new(),
            });
        }
    }

    Ok(())
}

/// The fail-closed error for a tensor edge-policy marker in a value-position
/// `if` without an `else`: the marker has no Go runtime value type.
fn tensor_edge_policy_error() -> CodegenError {
    CodegenError {
        message: "tensor edge-policy markers have no Go runtime value type".to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "tensor_edge_policy_marker_not_runtime_value",
        )],
    }
}

/// The fail-closed error for a raw-bits type in a value-position `if` without
/// an `else`: the Go target has no runtime carrier for `bN`.
fn bits_type_unsupported_error(width: radix_types::BitsWidth) -> CodegenError {
    CodegenError::not_yet(
        format!("{} is not supported on the Go target", width.faber_marker()),
        vec![
            radix_diagnostics::DiagnosticArg::new("issue", "bits_type_unsupported_on_target"),
            radix_diagnostics::DiagnosticArg::new("target", "go"),
            radix_diagnostics::DiagnosticArg::new("type", width.faber_marker()),
        ],
    )
}

/// `itera ex … apud` over an indexed iterable (D3.1): a slice binds its
/// position, a map its key — or, for a composite `iuncta` key, one name per
/// key part read back from `rt.TupleParts` (D3.3). Writes the
/// `for k, v := range src ` header and returns the in-body prelude, or
/// `None` (writing nothing) for sources that keep the ordinary walk. Go
/// rejects unused locals, so each name is also blank-assigned.
pub(crate) fn write_apud_range_header(
    codegen: &GoCodegen<'_>,
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    def_id: radix_hir::DefId,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<Option<String>, CodegenError> {
    if !coordinates.is_empty() && is_tensor_iterable(codegen, iter) {
        return write_tensor_apud_header(codegen, coordinates, def_id, iter, writer).map(Some);
    }
    let Some(key_parts) = apud_key_parts(codegen, coordinates, iter) else {
        return Ok(None);
    };
    let key_local = format!("__k{}", iter.id.0);
    // An `inf` map key is stored as its decimal string: range over the raw key
    // and rebuild the `*big.Int` binder in the loop prelude.
    let inf_key = matches!(key_parts, ApudKey::Single) && apud_map_key_is_inf(codegen, iter);
    writer.write("for ");
    match &key_parts {
        ApudKey::Composite(_) => writer.write(&key_local),
        ApudKey::Single if inf_key => writer.write(&key_local),
        ApudKey::Single => writer.write(codegen.resolve_def(coordinates[0].0)),
    }
    writer.write(", ");
    writer.write(live_range_binder(codegen, def_id));
    writer.write(" := range ");
    generate_expr(codegen, iter, writer)?;
    writer.write(" ");
    let mut prelude = String::new();
    if inf_key {
        write!(
            prelude,
            "{} := {}({key_local}); ",
            codegen.resolve_def(coordinates[0].0),
            codegen.rt_helper(&INF_FROM_KEY)?
        )
        .ok();
    }
    if let ApudKey::Composite(parts) = &key_parts {
        let parts_local = format!("__p{}", iter.id.0);
        write!(
            prelude,
            "{parts_local} := {}({key_local}); ",
            codegen.rt_helper(&TUPLE_PARTS)?
        )
        .ok();
        for (position, ((coordinate, _), part)) in coordinates.iter().zip(parts).enumerate() {
            let part_ty = crate::types::type_to_go(codegen, *part)?;
            write!(
                prelude,
                "{} := {parts_local}[{position}].({part_ty}); ",
                codegen.resolve_def(*coordinate)
            )
            .ok();
        }
    }
    for (coordinate, _) in coordinates {
        write!(prelude, "_ = {}; ", codegen.resolve_def(*coordinate)).ok();
    }
    Ok(Some(prelude.trim_end().trim_end_matches(';').to_owned()))
}

/// The loop binder's Go name, or the blank when nothing reads it: Go rejects a
/// declared-and-unused local.
pub(crate) fn live_range_binder<'a>(
    codegen: &'a GoCodegen<'_>,
    def_id: radix_hir::DefId,
) -> &'a str {
    if codegen.is_used(def_id) {
        codegen.resolve_def(def_id)
    } else {
        "_"
    }
}

/// The `names :=` of a `for … range` clause; with every name blank there is no
/// declaration, only the bare `range`.
pub(crate) fn write_range_binders(writer: &mut CodeWriter, names: &[&str]) {
    if names.iter().all(|name| *name == "_") {
        return;
    }
    writer.write(&names.join(", "));
    writer.write(" := ");
}

/// Whether `iter` is a tensor or matrix: its Go carrier is a struct, so a loop
/// walks the row-major element snapshot (`Planata`) instead of ranging the carrier.
fn is_tensor_iterable(codegen: &GoCodegen<'_>, iter: &HirExpression) -> bool {
    iter.ty.is_some_and(|ty| {
        matches!(
            super::normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Tensor(_, _) | Type::Matrix(_, _)
        )
    })
}

/// `itera ex t at [i, j, …] const cell` over a tensor or matrix: the
/// outer-first coordinates are rebuilt from the row-major flat index and the
/// source extents, last axis varying fastest. The source expression is read
/// twice (elements, then extents), so it must be a plain path.
fn write_tensor_apud_header(
    codegen: &GoCodegen<'_>,
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    def_id: radix_hir::DefId,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    if !matches!(iter.kind, HirExpressionKind::Path(_)) {
        return Err(CodegenError {
            message: "Go `apud` over a tensor or matrix needs the source to be a named binding"
                .to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_apud_tensor_requires_binding",
            )],
        });
    }
    let flat = format!("__ix{}", iter.id.0);
    let extents = format!("__sh{}", iter.id.0);
    let rest = format!("__rm{}", iter.id.0);
    writer.write(&format!(
        "for {flat}, {} := range ",
        live_range_binder(codegen, def_id)
    ));
    generate_expr(codegen, iter, writer)?;
    writer.write(".Planata() ");
    let mut prelude = format!("{extents} := ");
    let mut source = CodeWriter::new();
    generate_expr(codegen, iter, &mut source)?;
    let source = source.finish();
    let dimensions = if iter.ty.is_some_and(|ty| {
        matches!(
            super::normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Matrix(_, _)
        )
    }) {
        format!("[]int{{{source}.Rows, {source}.Cols}}")
    } else {
        format!("{source}.Magnitudines()")
    };
    write!(prelude, "{dimensions}; {rest} := {flat}; ").ok();
    for (axis, (coordinate, _)) in coordinates.iter().enumerate().rev() {
        let name = codegen.resolve_def(*coordinate);
        write!(
            prelude,
            "{name} := {rest} % {extents}[{axis}]; {rest} /= {extents}[{axis}]; _ = {name}; "
        )
        .ok();
    }
    Ok(prelude.trim_end().trim_end_matches(';').to_owned())
}

/// Whether `iter` is a `tabula` keyed by the unbounded integer `inf`.
fn apud_map_key_is_inf(codegen: &GoCodegen<'_>, iter: &HirExpression) -> bool {
    let Some(ty) = iter.ty else {
        return false;
    };
    matches!(
        super::normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Map(key, _) if super::inf::is_inf_type(codegen, *key)
    )
}

/// The key binding of an indexed `apud` iterable.
enum ApudKey {
    Single,
    Composite(Vec<radix_types::TypeId>),
}

/// A slice or single-key map uses one coordinate; a composite-key map uses
/// one per part. `None` means the source is not an indexed list/tabula.
fn apud_key_parts(
    codegen: &GoCodegen<'_>,
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    iter: &HirExpression,
) -> Option<ApudKey> {
    if coordinates.is_empty() {
        return None;
    }
    match super::normalize_receiver_type(codegen.types.get(iter.ty?), codegen.types) {
        Type::Array(_) | Type::BoundedArray { .. } => Some(ApudKey::Single),
        Type::Map(key, _) => {
            match super::normalize_receiver_type(codegen.types.get(*key), codegen.types) {
                Type::Tuple(parts) if coordinates.len() > 1 => {
                    Some(ApudKey::Composite(parts.clone()))
                }
                _ => Some(ApudKey::Single),
            }
        }
        _ => None,
    }
}

/// Expression-position `apud` loop (IIFE-wrapped like [`generate_for_expr`]).
pub(super) fn try_generate_apud_for_expr(
    codegen: &GoCodegen<'_>,
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    def_id: radix_hir::DefId,
    iter: &HirExpression,
    block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if apud_key_parts(codegen, coordinates, iter).is_none() {
        return Ok(false);
    }
    writer.write("func() { ");
    let prelude =
        write_apud_range_header(codegen, coordinates, def_id, iter, writer)?.unwrap_or_default();
    crate::stmt::generate_block(codegen, block, writer, |writer| writer.writeln(&prelude))?;
    writer.write(" }()");
    Ok(true)
}

pub(super) fn generate_for_expr(
    codegen: &GoCodegen<'_>,
    mode: HirForMode,
    def_id: radix_hir::DefId,
    iter: &HirExpression,
    block: &radix_hir::HirBlock,
    mutable: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if mode == HirForMode::Range
        && let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            implied_start,
            ..
        } = &iter.kind
    {
        writer.write("func() { ");
        let loop_spec = CountedRangeLoop {
            def_id,
            start,
            end,
            step: step.as_deref(),
            kind: *kind,
            implied_start: *implied_start,
            descending: *descending,
            cursor_name: None,
            mutable,
        };
        generate_counted_range_loop(codegen, loop_spec, writer, |writer| {
            crate::stmt::generate_block(codegen, block, writer, |_| {})?;
            Ok(())
        })?;
        writer.write(" }()");
        return Ok(());
    }
    if is_stored_intervallum_iter(codegen, mode, iter) {
        writer.write("func() { ");
        let prelude = write_intervallum_cursor_header(codegen, def_id, iter, mutable, writer)?;
        crate::stmt::generate_block(codegen, block, writer, |writer| {
            if !prelude.is_empty() {
                writer.writeln(&prelude);
            }
        })?;
        writer.write(" }()");
        return Ok(());
    }
    writer.write("func() { ");
    let size_guard = super::MapSizeGuard::detect(codegen, mode, iter, block);
    if let Some(guard) = &size_guard {
        guard.write_open(codegen, writer)?;
    }
    writer.write("for ");
    let iter_is_set = matches!(
        iter.ty
            .map(|ty| super::normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Set(_))
    );
    let binder = live_range_binder(codegen, def_id);
    match mode {
        // A set is a `map[T]struct{}`: the element is the key, so the range
        // binds the key alone.
        _ if iter_is_set => {
            write_range_binders(writer, &[binder]);
            writer.write("range ");
        }
        // Language law (EBNF + typecheck): `itera de` = keys/index, `itera ex` = values.
        // Go `for idx, elem := range` — index first, element second.
        // F-032 audit claim inverted this; corrected to match typecheck/expr.rs
        // (Array: De→number, Ex→elem; Map: De→key, Ex→value).
        HirForMode::Ref => {
            write_range_binders(writer, &[binder, "_"]);
            writer.write("range ");
        }
        HirForMode::From | HirForMode::Range => {
            write_range_binders(writer, &["_", binder]);
            writer.write("range ");
        }
    }
    generate_itera_source(codegen, mode, iter, writer)?;
    writer.write(" ");
    let mut head = Ok(());
    crate::stmt::generate_block(codegen, block, writer, |writer| {
        if let Some(guard) = &size_guard {
            head = guard.head_check(codegen, writer);
            writer.newline();
        }
    })?;
    head?;
    if let Some(guard) = &size_guard {
        guard.write_after_loop(codegen, writer)?;
    }
    writer.write(" }()");
    Ok(())
}

/// The `range` operand of a non-counted `itera`.
///
/// `itera ex` over text binds `littera` (D10.1), a Go `rune` per Unicode
/// scalar: the source is the `[]rune` snapshot (ranging a Go string directly
/// would bind byte offsets as the key and is not a snapshot).
pub(crate) fn generate_itera_source(
    codegen: &GoCodegen<'_>,
    mode: HirForMode,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Bounded stacks are stored bottom-first in Go slices, but `from` visits
    // the top first. Evaluate the source once and reverse a separate slice.
    if mode == HirForMode::From
        && let Some(Type::BoundedStack { element: elem, .. }) = iter
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        let elem_ty = crate::types::type_to_go(codegen, *elem)?;
        writer.write(&format!("func(s []{elem_ty}) []{elem_ty} {{ r := make([]{elem_ty}, len(s)); for i := range s {{ r[i] = s[len(s)-1-i] }}; return r }}("));
        super::generate_narrowed_use_expr(codegen, iter, writer)?;
        writer.write(")");
        return Ok(());
    }
    let is_text = mode == HirForMode::From
        && iter
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
            .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::String | Primitive::Ascii)));
    // `for from <Ordo> let <member>` walks the declared members. A bare ordo
    // type is not a value here — the target spells it as an interface plus one
    // struct per unit variant — so the loop source is the slice of those
    // structs in declaration order (E0423 parity with the rust backend).
    if mode == HirForMode::From
        && let Some(Type::Enum(def)) = iter
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        && matches!(iter.kind, HirExpressionKind::Path(path_def) if path_def == *def)
        && let Some(enum_item) = codegen.enum_item(*def)
        && enum_item.type_params.is_empty()
        && enum_item.commune_fields.is_empty()
        && !enum_item.variants.is_empty()
        && enum_item
            .variants
            .iter()
            .all(|variant| variant.fields.is_empty())
    {
        writer.write("[]");
        writer.write(&crate::decl::go_function_name(
            codegen.resolve_symbol(enum_item.name),
        ));
        writer.write("{");
        // `HirEnum.variants` keeps declaration order; `variant_info` sorts by
        // name and must not be used here.
        for (index, variant) in enum_item.variants.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            writer.write(&codegen.variant_type_name(variant.def_id, variant.name));
            writer.write("{}");
        }
        writer.write("}");
        return Ok(());
    }
    if mode == HirForMode::From && is_tensor_iterable(codegen, iter) {
        generate_expr(codegen, iter, writer)?;
        writer.write(".Planata()");
        return Ok(());
    }
    if !is_text {
        return super::generate_narrowed_use_expr(codegen, iter, writer);
    }
    writer.write("[]rune(");
    super::generate_narrowed_use_expr(codegen, iter, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether `iter` is a value of `Type::Intervallum` walked for its members.
pub(crate) fn is_stored_intervallum_iter(
    codegen: &GoCodegen<'_>,
    mode: HirForMode,
    iter: &HirExpression,
) -> bool {
    matches!(mode, HirForMode::Range | HirForMode::From)
        && iter
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
            .is_some_and(|ty| matches!(ty, Type::Range(..)))
}

/// Emit `for __c := (<iter>).Itera(); __c.Habet(); __c.Perge() ` and return
/// the per-iteration binder prelude for a stored `Intervallum` value, avoiding
/// `AdLista` / `Longitudo` overflow on extreme bounds.
pub(crate) fn write_intervallum_cursor_header(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    iter: &HirExpression,
    mutable: bool,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let cursor = codegen.temp_name('c', def_id.0);
    writer.write(&format!("for {cursor} := ("));
    super::generate_narrowed_use_expr(codegen, iter, writer)?;
    writer.write(&format!(").Itera(); {cursor}.Habet(); {cursor}.Perge() "));
    let binder = if mutable {
        codegen.resolve_def(def_id)
    } else {
        live_range_binder(codegen, def_id)
    };
    if binder == "_" {
        Ok(String::new())
    } else if mutable && !codegen.is_used(def_id) {
        Ok(format!("{binder} := {cursor}.Valor(); _ = {binder}"))
    } else {
        Ok(format!("{binder} := {cursor}.Valor()"))
    }
}

pub(crate) struct CountedRangeLoop<'a> {
    pub(crate) def_id: radix_hir::DefId,
    pub(crate) start: &'a HirExpression,
    pub(crate) end: &'a HirExpression,
    pub(crate) step: Option<&'a HirExpression>,
    pub(crate) kind: radix_hir::HirRangeKind,
    pub(crate) cursor_name: Option<&'a str>,
    /// The binder was declared `varia`: the body gets a per-iteration copy of
    /// the hidden counter, so a write to it never steers the walk.
    pub(crate) mutable: bool,
    /// The zero start was implied (`exclusive n` / `inclusive n`): the walk is
    /// strictly ascending from 0, so a negative end simply holds no members.
    /// Never inferred from the endpoints.
    pub(crate) implied_start: bool,
    pub(crate) descending: bool,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "loop_spec is destructured by value for body closure"
)]
pub(crate) fn generate_counted_range_loop<F>(
    codegen: &GoCodegen<'_>,
    loop_spec: CountedRangeLoop<'_>,
    writer: &mut CodeWriter,
    mut body: F,
) -> Result<(), CodegenError>
where
    F: FnMut(&mut CodeWriter) -> Result<(), CodegenError>,
{
    let CountedRangeLoop {
        def_id,
        start,
        end,
        step,
        kind,
        implied_start,
        descending,
        cursor_name,
        mutable,
    } = loop_spec;
    if let Some(direction) = radix_hir::unbounded_range_direction(end) {
        if cursor_name.is_none()
            && live_range_binder(codegen, def_id) == "_"
            && !mutable
            && implied_start
            && step.is_none()
        {
            writer.write("for { ");
            body(writer)?;
            writer.write(" }");
            return Ok(());
        }
        // Keep a private counter: writes to a mutable binder must not steer the walk.
        let cursor = codegen.temp_name('n', def_id.0);
        let stride = codegen.temp_name('d', def_id.0);
        let first = codegen.temp_name('s', def_id.0);
        let binding = if mutable {
            codegen.resolve_def(def_id)
        } else {
            cursor_name.unwrap_or_else(|| live_range_binder(codegen, def_id))
        };
        if codegen
            .binding_type(def_id)
            .is_some_and(|ty| super::inf::big_int_width(codegen, ty).is_some())
            || [Some(start), step]
                .into_iter()
                .flatten()
                .any(|expr| super::inf::uses_big_int(codegen, expr))
        {
            return Err(super::inf_not_yet("an unbounded range with an inf binder"));
        }
        writer.write(&format!("{{ {first} := int("));
        super::generate_narrowed_use_expr(codegen, start, writer)?;
        writer.write(&format!("); {stride} := "));
        if let Some(step) = step {
            writer.write("int(");
            super::generate_narrowed_use_expr(codegen, step, writer)?;
            let trap = crate::trap_form::fail(codegen, "range step must be positive");
            writer.write(&format!("); if {stride} <= 0 {{ {trap} }}"));
        } else {
            writer.write("1");
        }
        if binding == "_" {
            writer.write(&format!("; _ = {first}; _ = {stride}; for {{ "));
        } else {
            let (op, guard) = match direction {
                radix_hir::HirUnboundedRangeDirection::Ascending => {
                    ("+", format!("{cursor} > int(^uint(0) >> 1) - {stride}"))
                }
                radix_hir::HirUnboundedRangeDirection::Descending => (
                    "-",
                    format!("{cursor} < -int(^uint(0) >> 1) - 1 + {stride}"),
                ),
            };
            let trap = crate::trap_form::fail(codegen, "integer overflow");
            writer.write(&format!("; for {cursor} := {first}; ; func() {{ if {guard} {{ {trap} }}; {cursor} = {cursor} {op} {stride} }}() {{ "));
        }
        if binding != "_" {
            writer.write(&format!("{binding} := {cursor}; _ = {binding}; "));
        }
        body(writer)?;
        writer.write(" } }");
        return Ok(());
    }
    let first_value = codegen.temp_name('s', 0);
    let last_value = codegen.temp_name('e', 0);
    let stride = codegen.temp_name('d', 0);
    // The guard's loop-invariant parts, hoisted out of the loop: the
    // direction the bounds pick (`u`) and the carrier brink the stride may
    // not advance past (`b`).
    let ascending = codegen.temp_name('u', 0);
    let brink = codegen.temp_name('b', 0);
    // The guarded step and its `done` flag: the post statement hands both to
    // the next iteration, so `perge`/`continue` still takes the step.
    let step_fn = codegen.temp_name('x', 0);
    let done = codegen.temp_name('q', 0);
    let binding = if mutable {
        codegen.resolve_def(def_id)
    } else {
        cursor_name.unwrap_or_else(|| live_range_binder(codegen, def_id))
    };
    // A `varia` binder is a per-iteration copy of a hidden counter, including
    // when its only use is a store in the body.
    let copy = mutable && binding != "_";
    let cursor = if binding == "_" || copy {
        codegen.temp_name('n', def_id.0)
    } else {
        binding.to_owned()
    };
    let mut body = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        if copy {
            writer.write(&format!("{{ {binding} := {cursor}; _ = {binding}; "));
            body(writer)?;
            writer.write(" }");
            Ok(())
        } else {
            body(writer)
        }
    };
    let var_ty = codegen.binding_type(def_id);
    let var_inf = var_ty.is_some_and(|ty| super::inf::big_int_width(codegen, ty).is_some());
    // Synthetic reduction binders (and some loop binders) lack a useful
    // type; their range element must keep the endpoint's big-int carrier.
    let element_inf = (cursor_name.is_some() || var_ty.is_none())
        && end
            .ty
            .is_some_and(|ty| super::inf::big_int_width(codegen, ty).is_some());
    let bound_inf = [Some(start), Some(end), step]
        .into_iter()
        .flatten()
        .any(|bound| {
            super::inf::uses_big_int(codegen, bound) || super::inf::is_inf_expr(codegen, bound)
        });
    // A wide implied endpoint must not be narrowed to Go's machine int:
    // negative i64 endpoints remain empty on 32-bit hosts and u64 endpoints
    // can exceed maxInt even on 64-bit hosts. Walk exactly and project each
    // admitted cursor into the range element's own carrier.
    let wide_endpoint = implied_start
        && !var_inf
        && !element_inf
        && (bound_inf
            || end.ty.is_some_and(|ty| {
                types::type_to_go(codegen, ty)
                    .is_ok_and(|ty| matches!(ty.as_str(), "uint32" | "uint64" | "int64"))
            }));
    if wide_endpoint {
        let element = if cursor_name.is_some() {
            end.ty
        } else {
            var_ty.or(end.ty)
        };
        let go_type = element
            .map(|ty| types::type_to_go(codegen, ty))
            .transpose()?
            .unwrap_or_else(|| "int".to_owned());
        let projection = if go_type.starts_with("uint") {
            "Uint64"
        } else {
            "Int64"
        };
        let exact_cursor = codegen.temp_name('z', def_id.0);
        return write_big_range_loop(
            codegen,
            (start, end, step, kind, descending),
            (&first_value, &last_value, &stride, &exact_cursor),
            writer,
            &mut |writer| {
                writer.write(&format!(
                    "{{ {cursor} := {go_type}({exact_cursor}.{projection}()); _ = {cursor}; "
                ));
                body(writer)?;
                writer.write(" }");
                Ok(())
            },
        );
    }
    if !descending
        && !var_inf
        && !bound_inf
        && let Some((start, end)) = simple_ascending_range(start, end, step, kind, implied_start)
    {
        writer.write(&format!(
            "for {cursor} := int({start}); {cursor} < int({end}); {cursor}++ {{ "
        ));
        body(writer)?;
        writer.write(" }");
        return Ok(());
    }

    if var_inf || bound_inf {
        // An `inf` bound or cursor is a `*big.Int`: the cursor counts with
        // `rt.InfAdd` and every test goes through `rt.InfCmp`.
        if !(var_inf || element_inf || var_ty.is_none()) {
            return Err(super::inf_not_yet(
                "a counted range with an `inf` bound and a bounded loop variable",
            ));
        }
        return write_big_range_loop(
            codegen,
            (start, end, step, kind, descending),
            (&first_value, &last_value, &stride, &cursor),
            writer,
            &mut body,
        );
    }

    write_machine_range_loop(
        codegen,
        descending,
        (start, end, step, kind, implied_start),
        (
            &first_value,
            &last_value,
            &stride,
            &ascending,
            &brink,
            &cursor,
            &step_fn,
            &done,
        ),
        writer,
        &mut body,
    )
}

/// A literal, unit-stride, half-open ascending range can use Go's native
/// counted-loop form without a per-iteration step closure. Bounds are limited
/// to 32-bit positive integers so the emitted `int` loop is safe on every Go
/// target architecture.
fn simple_ascending_range(
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: radix_hir::HirRangeKind,
    implied_start: bool,
) -> Option<(u64, u64)> {
    if step.is_some() || kind != radix_hir::HirRangeKind::Exclusive {
        return None;
    }
    let HirExpressionKind::Literal(HirLiteral::Int(start_value)) = &start.kind else {
        return None;
    };
    let HirExpressionKind::Literal(HirLiteral::Int(end_value)) = &end.kind else {
        return None;
    };
    (*start_value <= *end_value
        && *end_value <= i32::MAX as u64
        && (!implied_start || *start_value == 0))
        .then_some((*start_value, *end_value))
}

/// The guarded machine-integer counted loop, including its bound, stride,
/// and hoisted guard setup.
fn write_machine_range_loop(
    codegen: &GoCodegen<'_>,
    descending: bool,
    (start, end, step, kind, implied_start): (
        &HirExpression,
        &HirExpression,
        Option<&HirExpression>,
        radix_hir::HirRangeKind,
        bool,
    ),
    (first_value, last_value, stride, ascending, brink, cursor, step_fn, done): (
        &str,
        &str,
        &str,
        &str,
        &str,
        &str,
        &str,
        &str,
    ),
    writer: &mut CodeWriter,
    body: &mut dyn FnMut(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    write_machine_range_extent_lets(
        codegen,
        (start, end, step, kind, implied_start),
        (first_value, last_value, stride, ascending),
        writer,
    )?;
    let kind = orient_range(
        (first_value, last_value, stride, ascending),
        kind,
        descending,
        writer,
    );
    writer.write("; ");
    write_machine_range_brink((ascending, stride, brink), writer);
    writer.write("; ");
    write_range_step(
        (step_fn, ascending, brink, stride, last_value),
        kind,
        writer,
    );
    writer.write("; ");
    write_machine_range_for_header(
        (first_value, last_value, ascending, kind, implied_start),
        (cursor, step_fn, done),
        writer,
    );
    body(writer)?;
    writer.write(" }");
    Ok(())
}

/// Evaluate bounds and positive magnitude in source order. Inverted
/// bounds never imply a change of direction.
fn write_machine_range_extent_lets(
    codegen: &GoCodegen<'_>,
    (start, end, step, kind, implied_start): (
        &HirExpression,
        &HirExpression,
        Option<&HirExpression>,
        radix_hir::HirRangeKind,
        bool,
    ),
    (s, e, d, u): (&str, &str, &str, &str),
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(s);
    writer.write(" := int(");
    super::generate_narrowed_use_expr(codegen, start, writer)?;
    writer.write("); ");
    writer.write(e);
    writer.write(" := int(");
    super::generate_narrowed_use_expr(codegen, end, writer)?;
    writer.write("); ");
    writer.write(d);
    writer.write(" := ");
    // An implied (`exclusive n` / `inclusive n`) walk never turns downward:
    // the direction is pinned ascending and an end below zero simply fails
    // the guard. The explicit step is still checked unconditionally.
    if let Some(step) = step {
        let wide_step = implied_start
            && step.ty.is_some_and(|ty| {
                types::type_to_go(codegen, ty)
                    .is_ok_and(|ty| ty.starts_with("uint") || ty == "int64")
            });
        let trap = crate::trap_form::fail(codegen, "range step must be positive");
        if wide_step {
            // A stride beyond maxInt can visit only zero on an implied walk.
            // Validate before narrowing and preserve the equivalent admission.
            let limit = if kind == radix_hir::HirRangeKind::Inclusive {
                0
            } else {
                1
            };
            writer.write("func() int { v := ");
            super::generate_narrowed_use_expr(codegen, step, writer)?;
            writer.write(&format!("; if v <= 0 {{ {trap} }}; max := int(^uint(0) >> 1); if uint64(v) > uint64(max) {{ if {e} > {limit} {{ {e} = {limit} }}; return max }}; return int(v) }}(); "));
        } else {
            writer.write("int(");
            super::generate_narrowed_use_expr(codegen, step, writer)?;
            writer.write(&format!("); if {d} <= 0 {{ {trap} }}; "));
        }
    } else {
        writer.write("1; ");
    }
    writer.write(&format!("{u} := true"));
    Ok(())
}

fn orient_range(
    (first_value, last_value, stride, ascending): (&str, &str, &str, &str),
    kind: radix_hir::HirRangeKind,
    descending: bool,
    writer: &mut CodeWriter,
) -> radix_hir::HirRangeKind {
    // Reverse heads retain the written bounds in HIR. Normalize the
    // half-open upper edge only for a nonempty interval, before swapping.
    if descending {
        if kind == radix_hir::HirRangeKind::Exclusive {
            writer.write(&format!("; if {first_value} < {last_value} {{ {last_value}-- }} else {{ {first_value}, {last_value} = 1, 0 }}"));
        }
        writer.write(&format!("; {first_value}, {last_value} = {last_value}, {first_value}; {stride} = -{stride}; {ascending} = false"));
        radix_hir::HirRangeKind::Inclusive
    } else {
        kind
    }
}

/// Emit the cardinality of already-held machine range extents as a uint and
/// a carry bit. A full-width inclusive range can contain 2^word elements,
/// which cannot be represented by uint alone. Subtraction in uint also avoids
/// overflowing int when the endpoints straddle its minimum and maximum.
/// Used by range-led lockstep walks; it does not evaluate
/// sources or validate strides.
fn write_machine_range_length(
    (s, e, d, u): (&str, &str, &str, &str),
    (length, carry, distance, stride): (&str, &str, &str, &str),
    kind: radix_hir::HirRangeKind,
    descending: bool,
    writer: &mut CodeWriter,
) {
    let kind = orient_range((s, e, d, u), kind, descending, writer);
    writer.write(&format!("; {length} := uint(0); {carry} := false; "));
    let nonempty = match kind {
        radix_hir::HirRangeKind::Exclusive => format!("{s} < {e}"),
        radix_hir::HirRangeKind::Inclusive => {
            format!("({u} && {s} <= {e}) || (!{u} && {s} >= {e})")
        }
    };
    writer.write(&format!("if {nonempty} {{ {distance} := uint({e}) - uint({s}); {stride} := uint({d}); if !{u} {{ {distance} = uint({s}) - uint({e}); {stride} = uint(-{d}) }}; {length} = {distance} / {stride}; "));
    match kind {
        radix_hir::HirRangeKind::Exclusive => {
            writer.write(&format!("if {distance} % {stride} != 0 {{ {length}++ }}"))
        }
        radix_hir::HirRangeKind::Inclusive => {
            writer.write(&format!("{length}++; {carry} = {length} == 0"))
        }
    }
    writer.write(" }");
}

/// The carrier brink of one machine range axis, hoisted out of the loop:
/// `{b} := maxInt; if !{u} {{ {b} = -{b} - 1 }}; {b} -= {d}` — the carrier
/// edge the settled stride advances toward, reduced by the stride once. The
/// guard on every back edge only reads it.
fn write_machine_range_brink((u, d, b): (&str, &str, &str), writer: &mut CodeWriter) {
    writer.write(&format!(
        "{b} := int(^uint(0) >> 1); if !{u} {{ {b} = -{b} - 1 }}; {b} -= {d}"
    ));
}

/// The counted `for` clause of one machine range axis over already-hoisted
/// extents: `for {cursor}, {done} := {s}, !(<admission>); !{done}; {cursor},
/// {done} = {step_fn}({cursor})` (the loop body follows). The admission and
/// the post statement read the hoisted direction `{u}`, never the stride's
/// sign.
fn write_machine_range_for_header(
    (s, e, u, kind, implied_start): (&str, &str, &str, radix_hir::HirRangeKind, bool),
    (cursor, step_fn, done): (&str, &str, &str),
    writer: &mut CodeWriter,
) {
    writer.write("for ");
    writer.write(cursor);
    writer.write(", ");
    writer.write(done);
    writer.write(" := ");
    writer.write(s);
    writer.write(", !");
    write_range_condition(s, e, u, kind, implied_start, writer);
    writer.write("; !");
    writer.write(done);
    writer.write("; ");
    writer.write(cursor);
    writer.write(", ");
    writer.write(done);
    writer.write(" = ");
    writer.write(step_fn);
    writer.write("(");
    writer.write(cursor);
    writer.write(") ");
}

/// Count with arbitrary-precision bounds and stride.
fn write_big_range_loop(
    codegen: &GoCodegen<'_>,
    (start, end, step, kind, descending): (
        &HirExpression,
        &HirExpression,
        Option<&HirExpression>,
        radix_hir::HirRangeKind,
        bool,
    ),
    (s, e, d, cursor): (&str, &str, &str, &str),
    writer: &mut CodeWriter,
    body: &mut dyn FnMut(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    for bound in [Some(start), Some(end), step].into_iter().flatten() {
        if !super::inf::is_liftable(codegen, bound) {
            return Err(super::inf_not_yet(
                "a counted range with a non-integer bound",
            ));
        }
    }
    let (int, cmp, sign, add, neg) = (
        codegen.rt_helper(&INF_I)?,
        codegen.rt_helper(&INF_CMP)?,
        codegen.rt_helper(&INF_SIGN)?,
        codegen.rt_helper(&INF_ADD)?,
        codegen.rt_helper(&INF_NEG)?,
    );
    writer.write(&format!("{{ {s} := "));
    super::inf::write_operand(codegen, start, writer)?;
    writer.write(&format!("; {e} := "));
    super::inf::write_operand(codegen, end, writer)?;
    writer.write(&format!("; {d} := "));
    // An implied walk never turns downward; the explicit step is still
    // checked unconditionally.
    if let Some(step) = step {
        super::inf::write_operand(codegen, step, writer)?;
        let trap = crate::trap_form::fail(codegen, "range step must be positive");
        writer.write(&format!("; if {sign}({d}) <= 0 {{ {trap} }}"));
    } else {
        writer.write(&format!("{int}(1)"));
    }
    if descending {
        if kind == radix_hir::HirRangeKind::Exclusive {
            writer.write(&format!("; {e} = {add}({e}, {int}(-1))"));
        }
        writer.write(&format!("; {s}, {e} = {e}, {s}; {d} = {neg}({d})"));
    }
    let up = !descending;
    let kind = if descending {
        radix_hir::HirRangeKind::Inclusive
    } else {
        kind
    };
    let (below, above) = match kind {
        radix_hir::HirRangeKind::Exclusive => ("< 0", "> 0"),
        radix_hir::HirRangeKind::Inclusive => ("<= 0", ">= 0"),
    };
    writer.write(&format!(
        "; for {cursor} := {s}; ({up} && {cmp}({cursor}, {e}) {below}) || (!{up} && {cmp}({cursor}, {e}) {above}); {cursor} = {add}({cursor}, {d}) "
    ));
    body(writer)?;
    writer.write(" }");
    Ok(())
}

/// The counted range's step, as a local function `step(cursor)` returning
/// the next cursor and whether the walk is over. It never adds past the last
/// value the range covers, and it refuses to add at all when the stride
/// would leave `int`, so a range ending at `int`'s cap stops at its endpoint
/// instead of wrapping the cursor back into range. The direction `{u}` and
/// the carrier brink `{b}` are loop-invariant and were computed once before
/// the loop; every call only reads them.
fn write_range_step(
    (step_fn, u, b, d, e): (&str, &str, &str, &str, &str),
    kind: radix_hir::HirRangeKind,
    writer: &mut CodeWriter,
) {
    let (covered, past) = match kind {
        radix_hir::HirRangeKind::Exclusive => (">=", "<="),
        radix_hir::HirRangeKind::Inclusive => (">", "<"),
    };
    writer.write(&format!(
        "{step_fn} := func(c int) (int, bool) {{ if {u} && c > {b} || !{u} && c < {b} {{ return c, true }}; next := c + {d}; if {u} && next {covered} {e} || !{u} && next {past} {e} {{ return c, true }}; return next, false }}"
    ));
}

fn write_range_condition(
    cursor: &str,
    end: &str,
    up: &str,
    kind: radix_hir::HirRangeKind,
    implied_start: bool,
    writer: &mut CodeWriter,
) {
    if implied_start {
        writer.write("(");
        writer.write(cursor);
        writer.write(match kind {
            radix_hir::HirRangeKind::Exclusive => " < ",
            radix_hir::HirRangeKind::Inclusive => " <= ",
        });
        writer.write(end);
        writer.write(")");
        return;
    }
    match kind {
        radix_hir::HirRangeKind::Exclusive => {
            writer.write("((");
            writer.write(up);
            writer.write(" && ");
            writer.write(cursor);
            writer.write(" < ");
            writer.write(end);
            writer.write(") || (!");
            writer.write(up);
            writer.write(" && ");
            writer.write(cursor);
            writer.write(" > ");
            writer.write(end);
            writer.write("))");
        }
        radix_hir::HirRangeKind::Inclusive => {
            writer.write("((");
            writer.write(up);
            writer.write(" && ");
            writer.write(cursor);
            writer.write(" <= ");
            writer.write(end);
            writer.write(") || (!");
            writer.write(up);
            writer.write(" && ");
            writer.write(cursor);
            writer.write(" >= ");
            writer.write(end);
            writer.write("))");
        }
    }
}

pub(super) fn generate_range_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: radix_hir::HirRangeKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_range_expr_with_end_override(codegen, expr, start, end, step, kind, None, None, writer)
}

/// [`generate_range_expr`] with the carrier's end read from an already
/// evaluated Go local (`end_override`), so a caller that also needs the end
/// value evaluates the end expression exactly once. The step override likewise
/// reuses a validated local. `None` spells the corresponding expression inline.
pub(super) fn generate_range_expr_with_end_override(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: radix_hir::HirRangeKind,
    end_override: Option<&str>,
    step_override: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: Go has no range literals. A typed interval value (`intervallum<T>`
    // expression) is a runtime carrier; everything else keeps the small loop
    // descriptor and does not expand to a generated sequence at expression
    // emission time.
    if let (Some(ty), Some(Type::Range(bound, _))) = (
        expr.ty,
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
    ) {
        let bound_go = types::type_to_go(codegen, *bound)?;
        // A written step must be checked in its original type, even for an
        // empty range. Locals also preserve operand evaluation order.
        let validate = step.is_some() && step_override.is_none();
        if let Some(step_expr) = step.filter(|_| step_override.is_none()) {
            let result_go = types::type_to_go(codegen, ty)?;
            writer.write(&format!("func() {result_go} {{ rangeStart := {bound_go}("));
            generate_expr(codegen, start, writer)?;
            writer.write(&format!("); rangeEnd := {bound_go}("));
            match end_override {
                Some(name) => writer.write(name),
                None => generate_expr(codegen, end, writer)?,
            }
            writer.write("); rangeStep := ");
            generate_expr(codegen, step_expr, writer)?;
            let trap = crate::trap_form::fail(codegen, "range step must be positive");
            writer.write(&format!("; if rangeStep <= 0 {{ {trap} }}; return "));
        }
        writer.write(&codegen.rt_helper(&INTERVALLUM_VALUE)?);
        writer.write("(");
        if validate {
            writer.write("rangeStart, rangeEnd");
        } else {
            let decimal_bound = matches!(
                normalize_receiver_type(codegen.types.get(*bound), codegen.types),
                Type::Primitive(Primitive::Decimal)
            );
            if decimal_bound {
                writer.write(&format!("{bound_go}("));
            }
            generate_expr(codegen, start, writer)?;
            if decimal_bound {
                writer.write(")");
            }
            writer.write(", ");
            if decimal_bound {
                writer.write(&format!("{bound_go}("));
            }
            match end_override {
                Some(end_name) => writer.write(end_name),
                None => generate_expr(codegen, end, writer)?,
            }
            if decimal_bound {
                writer.write(")");
            }
        }
        let tag = i32::from(matches!(kind, radix_hir::HirRangeKind::Inclusive)) + 2;
        writer.write(&format!(", {tag}"));
        if let Some(step) = step {
            writer.write(&format!(", {bound_go}("));
            if validate {
                writer.write("rangeStep");
            } else if let Some(name) = step_override {
                writer.write(name);
            } else {
                generate_expr(codegen, step, writer)?;
            }
            writer.write(")");
        }
        writer.write(")");
        if validate {
            writer.write(" }()");
        }
        return Ok(());
    }
    writer.write("[]any{");
    generate_expr(codegen, start, writer)?;
    writer.write(", ");
    match end_override {
        Some(name) => writer.write(name),
        None => generate_expr(codegen, end, writer)?,
    }
    if let Some(step) = step {
        writer.write(", ");
        match step_override {
            Some(name) => writer.write(name),
            None => generate_expr(codegen, step, writer)?,
        }
    }
    writer.write("}");
    Ok(())
}

pub(super) fn generate_assert_expr(
    codegen: &GoCodegen<'_>,
    cond: &HirExpression,
    message: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() { if !(");
    super::ops::generate_bare_operand(codegen, cond, writer)?;
    writer.write(") { ");
    // A failed `adfirma` is the explicit program abort (`abort: <message>`).
    if let Some(message) = message {
        // GC-001 U3: literal assertion messages panic directly.
        if let Some(lit) = string_literal_text(codegen, message) {
            writer.write(&crate::trap_form::abort_raw(codegen, &lit));
        } else {
            codegen.note_trap_family();
            writer.write("panic(rt.TrapAbort(fmt.Sprint(");
            generate_expr(codegen, message, writer)?;
            writer.write(")))");
        }
    } else {
        writer.write(&crate::trap_form::abort(codegen, "assertion failed"));
    }
    writer.write(" } }()");
    Ok(())
}

/// The lockstep `itera ex` walk over N >= 2 aligned lists: every source is
/// materialized exactly once, in source order, then each further length is
/// guarded against the first (fail-closed: the walk never truncates to the
/// shorter list), then one counted index walk binds one element per source
/// per pass, in binder order. The optional shared `apud [i]` coordinate
/// names the counter; without the clause it stays a synthetic one.
///
/// The walk opens and closes its own brace scope; `body` emits the loop
/// body's block (braces included) and receives the per-iteration element
/// binding prelude to open that block with. The final brace has no trailing
/// newline so expression callers can append `()` without Go inserting a semicolon.
pub(crate) fn generate_lockstep_walk<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    generate_lockstep_walk_inner(codegen, sources, coordinates, bindings, writer, None, body)
}

pub(crate) fn generate_statement_lockstep_walk<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    return_ty: Option<radix_types::TypeId>,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    generate_lockstep_walk_inner(
        codegen,
        sources,
        coordinates,
        bindings,
        writer,
        Some(return_ty),
        body,
    )
}

pub(crate) fn generate_lockstep_walk_inner<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    return_ty: Option<Option<radix_types::TypeId>>,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    if sources.len() != bindings.len() || sources.len() < 2 || coordinates.len() > 1 {
        return Err(CodegenError {
            message: "lockstep itera needs one binder per source over two or more sources and at most one coordinate"
                .to_owned(),
            args: Vec::new(),
        });
    }
    // Stored intervals are descriptors, not the slices consumed by this walk.
    for source in sources {
        if !matches!(source.kind, HirExpressionKind::Range { .. })
            && source.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Range(..)
                )
            })
        {
            return Err(CodegenError::not_yet(
                "lockstep itera cannot walk range sources".to_owned(),
                vec![DiagnosticArg::new("issue", "go_lockstep_range_source")],
            ));
        }
    }
    let has_big_range = sources.iter().any(|source| {
        source.ty.is_some_and(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Range(element, _) => super::inf::big_int_width(codegen, *element).is_some(),
                _ => false,
            }
        }) || matches!(&source.kind, HirExpressionKind::Range { end, step, implied_start: true, .. }
            if end.ty.is_some_and(|ty| types::type_to_go(codegen, ty).is_ok_and(|ty| matches!(ty.as_str(), "uint32" | "uint64" | "int64")))
                || step.as_deref().is_some_and(|step| super::inf::uses_big_int(codegen, step)))
    });
    // The shared machine walker uses Go int, which can be 32 bits. Keep
    // wider bounded operands fail-closed instead of narrowing their values.
    for source in sources {
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            implied_start,
            ..
        } = &source.kind
        {
            let too_wide = |ty| {
                !has_big_range
                    && matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::SizedNumeric(
                            _,
                            radix_types::NumericWidth::I64
                                | radix_types::NumericWidth::U32
                                | radix_types::NumericWidth::U64
                                | radix_types::NumericWidth::SignedBits(_)
                                | radix_types::NumericWidth::UnsignedBits(_)
                        )
                    )
            };
            let safe_wide_step = !has_big_range
                && *implied_start
                && step.as_ref().is_some_and(|step| {
                    step.ty.is_some_and(|ty| {
                        types::type_to_go(codegen, ty)
                            .is_ok_and(|ty| ty.starts_with("uint") || ty == "int64")
                    })
                });
            if [
                Some(start.as_ref()),
                Some(end.as_ref()),
                if safe_wide_step {
                    None
                } else {
                    step.as_deref()
                },
            ]
            .into_iter()
            .flatten()
            .any(|expr| expr.ty.is_some_and(too_wide))
                || source.ty.is_some_and(|ty| {
                    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                        Type::Range(element, _) => too_wide(*element),
                        _ => false,
                    }
                })
            {
                return Err(CodegenError::not_yet(
                    "lockstep range with nonportable machine-width values".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "go_lockstep_range_machine_width",
                    )],
                ));
            }
        }
    }
    // Rank-one carried heads share the same linear coordinate, so their
    // tensor snapshots can use the existing length-checked slice walker.
    let carried_rank_one_tensors = codegen.carried_step.borrow().is_some()
        && sources.iter().all(|source| {
            source.ty.is_some_and(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Tensor(_, shape) => match codegen.types.get_index(*shape) {
                        radix_types::IndexExpr::Tuple(dims) => dims.len() == 1,
                        radix_types::IndexExpr::Unspecified | radix_types::IndexExpr::Infer(_) => {
                            false
                        }
                        _ => true,
                    },
                    _ => false,
                }
            })
        });
    if !carried_rank_one_tensors
        && sources.iter().any(|source| {
            source.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Tensor(..)
                )
            })
        })
    {
        return Err(CodegenError::not_yet(
            "lockstep itera cannot walk tensor sources".to_owned(),
            vec![DiagnosticArg::new("issue", "go_lockstep_tensor_source")],
        ));
    }
    if has_big_range {
        return generate_big_lockstep_walk(
            codegen,
            sources,
            coordinates,
            bindings,
            writer,
            return_ty,
            body,
        );
    }
    if !has_big_range
        && sources
            .iter()
            .any(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
        && sources
            .iter()
            .any(|source| !matches!(source.kind, HirExpressionKind::Range { .. }))
    {
        return generate_mixed_machine_lockstep_walk(
            codegen,
            sources,
            coordinates,
            bindings,
            writer,
            return_ty,
            body,
        );
    }
    if matches!(sources[0].kind, HirExpressionKind::Range { .. })
        && !has_big_range
        && sources
            .iter()
            .all(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
    {
        return generate_range_lockstep_walk(
            codegen,
            sources,
            coordinates,
            bindings,
            writer,
            return_ty,
            body,
        );
    }
    if !matches!(sources[0].kind, HirExpressionKind::Range { .. })
        && sources
            .iter()
            .any(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
    {
        return Err(CodegenError::not_yet(
            "lockstep itera cannot walk range sources".to_owned(),
            vec![DiagnosticArg::new("issue", "go_lockstep_range_source")],
        ));
    }
    let lists: Vec<String> = bindings
        .iter()
        .map(|(def, _)| codegen.temp_name('w', def.0))
        .collect();
    let first = lists[0].as_str();
    let index = coordinates.first().map_or_else(
        || codegen.temp_name('q', bindings[0].0.0),
        |(def, _)| codegen.resolve_def(*def).to_owned(),
    );
    writer.writeln("{");
    let mut hoist = Ok(());
    writer.indented(|writer| {
        for (name, (source, (binding, _))) in lists.iter().zip(sources.iter().zip(bindings)) {
            hoist = (|| {
                if let Some(return_ty) = return_ty {
                    crate::failable_hoist::hoist_loop_sources(
                        codegen,
                        std::slice::from_ref(source),
                        writer,
                        return_ty,
                    )?;
                }
                if let HirExpressionKind::Range {
                    start,
                    end,
                    step,
                    kind,
                    descending,
                    implied_start,
                    ..
                } = &source.kind
                {
                    let source_ty = source.ty.ok_or_else(|| {
                        CodegenError::not_yet(
                            "lockstep range needs an element type".to_owned(),
                            vec![],
                        )
                    })?;
                    let Type::Range(element, _) =
                        normalize_receiver_type(codegen.types.get(source_ty), codegen.types)
                    else {
                        return Err(CodegenError::not_yet(
                            "lockstep range needs an element type".to_owned(),
                            vec![],
                        ));
                    };
                    if super::inf::is_inf_type(codegen, *element)
                        && codegen
                            .binding_type(*binding)
                            .is_some_and(|ty| !super::inf::is_inf_type(codegen, ty))
                    {
                        return Err(super::inf_not_yet("a lockstep range without an inf binder"));
                    }
                    let element_go = types::type_to_go(codegen, *element)?;
                    let cursor = codegen.temp_name('c', codegen.next_site_key());
                    writer.writeln(&format!("var {name} []{element_go}"));
                    generate_counted_range_loop(
                        codegen,
                        CountedRangeLoop {
                            def_id: *binding,
                            start,
                            end,
                            step: step.as_deref(),
                            kind: *kind,
                            cursor_name: Some(&cursor),
                            mutable: false,
                            implied_start: *implied_start,
                            descending: *descending,
                        },
                        writer,
                        |writer| {
                            let item = if super::inf::big_int_width(codegen, *element).is_some()
                                || element_go == "int"
                            {
                                cursor.clone()
                            } else {
                                format!("{element_go}({cursor})")
                            };
                            writer.write(&format!("{{ {name} = append({name}, {item}) }}"));
                            Ok(())
                        },
                    )?;
                } else {
                    writer.write(name);
                    writer.write(" := ");
                    generate_narrowed_use_expr(codegen, source, writer)?;
                    if carried_rank_one_tensors {
                        writer.write(".Planata()");
                    }
                }
                Ok(())
            })();
            if hoist.is_err() {
                return;
            }
            writer.newline();
        }
        for name in &lists[1..] {
            let trap = crate::trap_form::fail(codegen, "iteration sources must have equal length");
            writer.writeln(&format!("if len({name}) != len({first}) {{ {trap} }}"));
        }
        writer.write(&format!(
            "for {index} := 0; {index} < len({first}); {index}++ "
        ));
    });
    hoist?;
    // A write-only binder still needs storage: assignment targets do not count
    // as Go uses, so blank-assign unread binders instead of omitting them.
    let mut prelude = String::new();
    for ((binding, _), list) in bindings.iter().zip(lists.iter()) {
        let name = codegen.resolve_def(*binding);
        write!(prelude, "{name} := {list}[{index}]; ").ok();
        if !codegen.is_used(*binding) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    let prelude = prelude.trim_end().trim_end_matches(';').to_owned();
    let mut walk = Ok(());
    writer.indented(|writer| {
        walk = body(writer, &prelude);
    });
    walk?;
    writer.write("}");
    Ok(())
}

/// Walk written ranges without materializing their members.
fn generate_range_lockstep_walk<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    return_ty: Option<Option<radix_types::TypeId>>,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    let mut axes = Vec::new();
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "range-led lockstep requires written range companions".to_owned(),
                vec![DiagnosticArg::new("issue", "go_lockstep_range_companion")],
            ));
        };
        let Some(ty) = source.ty else {
            return Err(CodegenError::not_yet(
                "lockstep range needs an element type".to_owned(),
                vec![],
            ));
        };
        let Type::Range(element, _) = normalize_receiver_type(codegen.types.get(ty), codegen.types)
        else {
            return Err(CodegenError::not_yet(
                "lockstep range needs an element type".to_owned(),
                vec![],
            ));
        };
        if super::inf::is_inf_type(codegen, *element)
            || codegen
                .binding_type(*binding)
                .is_some_and(|ty| super::inf::is_inf_type(codegen, ty))
            || [Some(start.as_ref()), Some(end.as_ref()), step.as_deref()]
                .into_iter()
                .flatten()
                .any(|e| super::inf::is_inf_expr(codegen, e))
        {
            return Err(super::inf_not_yet("a range-led lockstep walk"));
        }
        let key = codegen.next_site_key();
        let names: Vec<_> = ['s', 'e', 'd', 'u', 'l', 'k', 'v', 'h']
            .into_iter()
            .map(|c| codegen.temp_name(c, key))
            .collect();
        axes.push((
            start,
            end,
            step,
            *kind,
            *implied_start,
            *binding,
            types::type_to_go(codegen, *element)?,
            names,
        ));
    }
    writer.writeln("{");
    for (source, (start, end, step, kind, implied, _, _, n)) in sources.iter().zip(&axes) {
        if let Some(return_ty) = return_ty {
            crate::failable_hoist::hoist_loop_sources(
                codegen,
                std::slice::from_ref(source),
                writer,
                return_ty,
            )?;
        }
        write_machine_range_extent_lets(
            codegen,
            (start, end, step.as_deref(), *kind, *implied),
            (&n[0], &n[1], &n[2], &n[3]),
            writer,
        )?;
        write_machine_range_length(
            (&n[0], &n[1], &n[2], &n[3]),
            (&n[4], &n[5], &n[6], &n[7]),
            *kind,
            matches!(
                source.kind,
                HirExpressionKind::Range {
                    descending: true,
                    ..
                }
            ),
            writer,
        );
        writer.writeln(";");
    }
    let first = &axes[0].7;
    for axis in &axes[1..] {
        let n = &axis.7;
        let trap = crate::trap_form::fail(codegen, "iteration sources must have equal length");
        writer.writeln(&format!(
            "if {} != {} || {} != {} {{ {trap} }}",
            n[5], first[5], n[4], first[4]
        ));
    }
    let index = codegen.temp_name('q', codegen.next_site_key());
    let done = codegen.temp_name('z', codegen.next_site_key());
    writer.write(&format!("for {index}, {done} := uint(0), false; !{done} && ({} || {index} < {}); {index}, {done} = {index}+1, {index} == ^uint(0) ", first[5], first[4]));
    let mut prelude = String::new();
    if let Some((def, _)) = coordinates.first() {
        let name = codegen.resolve_def(*def);
        write!(prelude, "{name} := int({index}); ").ok();
        if !codegen.is_used(*def) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    for (_, _, _, _, _, binding, element_go, n) in &axes {
        let name = codegen.resolve_def(*binding);
        write!(
            prelude,
            "{name} := {element_go}(uint({}) + {index} * uint({})); ",
            n[0], n[2]
        )
        .ok();
        if !codegen.is_used(*binding) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    body(writer, prelude.trim_end().trim_end_matches(';'))?;
    writer.write("}");
    Ok(())
}

/// Compare arbitrary-precision range cardinalities before starting any walk.
fn generate_big_lockstep_walk<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    return_ty: Option<Option<radix_types::TypeId>>,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    let (int, cmp, sign, add, sub, mul, div, neg) = (
        codegen.rt_helper(&INF_I)?,
        codegen.rt_helper(&INF_CMP)?,
        codegen.rt_helper(&INF_SIGN)?,
        codegen.rt_helper(&INF_ADD)?,
        codegen.rt_helper(&INF_SUB)?,
        codegen.rt_helper(&INF_MUL)?,
        codegen.rt_helper(&INF_DIV)?,
        codegen.rt_helper(&INF_NEG)?,
    );
    let mut axes = Vec::with_capacity(sources.len());
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let key = codegen.next_site_key();
        let names: Vec<_> = ['s', 'e', 'd', 'l', 'v']
            .into_iter()
            .map(|c| codegen.temp_name(c, key))
            .collect();
        let element = if let HirExpressionKind::Range {
            start, end, step, ..
        } = &source.kind
        {
            if [Some(start.as_ref()), Some(end.as_ref()), step.as_deref()]
                .into_iter()
                .flatten()
                .any(|e| !super::inf::is_liftable(codegen, e))
            {
                return Err(super::inf_not_yet(
                    "a lockstep range with a non-integer bound",
                ));
            }
            let Some(ty) = source.ty else {
                return Err(CodegenError::not_yet(
                    "lockstep range needs an element type".to_owned(),
                    vec![],
                ));
            };
            let Type::Range(element, _) =
                normalize_receiver_type(codegen.types.get(ty), codegen.types)
            else {
                return Err(CodegenError::not_yet(
                    "lockstep range needs an element type".to_owned(),
                    vec![],
                ));
            };
            if super::inf::is_inf_type(codegen, *element)
                && codegen
                    .binding_type(*binding)
                    .is_some_and(|ty| !super::inf::is_inf_type(codegen, ty))
            {
                return Err(super::inf_not_yet("a lockstep range without an inf binder"));
            }
            Some((
                types::type_to_go(codegen, *element)?,
                super::inf::big_int_width(codegen, *element).is_some(),
            ))
        } else {
            None
        };
        axes.push((names, element, *binding));
    }
    writer.writeln("{");
    for (source, (n, _, _)) in sources.iter().zip(&axes) {
        if let Some(return_ty) = return_ty {
            crate::failable_hoist::hoist_loop_sources(
                codegen,
                std::slice::from_ref(source),
                writer,
                return_ty,
            )?;
        }
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &source.kind
        {
            writer.write(&format!("{} := ", n[0]));
            super::inf::write_operand(codegen, start, writer)?;
            writer.write(&format!("; {} := ", n[1]));
            super::inf::write_operand(codegen, end, writer)?;
            writer.write(&format!("; {} := ", n[2]));
            if let Some(step) = step {
                super::inf::write_operand(codegen, step, writer)?;
                let trap = crate::trap_form::fail(codegen, "range step must be positive");
                writer.write(&format!("; if {sign}({}) <= 0 {{ {trap} }}", n[2]));
            } else {
                writer.write(&format!("{int}(1)"));
            }
            let comparison = format!("{cmp}({}, {})", n[0], n[1]);
            let nonempty = match kind {
                radix_hir::HirRangeKind::Exclusive => format!("{comparison} < 0"),
                radix_hir::HirRangeKind::Inclusive => format!("{comparison} <= 0"),
            };
            writer.write(&format!(
                "; {} := {int}(0); if {nonempty} {{ {} := {sub}({}, {}); ",
                n[3], n[4], n[1], n[0]
            ));
            let divisor = &n[2];
            match kind {
                radix_hir::HirRangeKind::Exclusive => writer.write(&format!(
                    "{} = {add}({div}({sub}({}, {int}(1)), {divisor}), {int}(1))",
                    n[3], n[4]
                )),
                radix_hir::HirRangeKind::Inclusive => writer.write(&format!(
                    "{} = {add}({div}({}, {divisor}), {int}(1))",
                    n[3], n[4]
                )),
            }
            if *descending {
                let first = match kind {
                    radix_hir::HirRangeKind::Exclusive => format!("{sub}({}, {int}(1))", n[1]),
                    radix_hir::HirRangeKind::Inclusive => n[1].clone(),
                };
                writer.write(&format!("; {} = {first}; {} = {neg}({})", n[0], n[2], n[2]));
            }
            writer.writeln(" }");
        } else {
            writer.write(&format!("{} := ", n[0]));
            generate_narrowed_use_expr(codegen, source, writer)?;
            writer.writeln(&format!("; {} := {int}(int64(len({})))", n[3], n[0]));
        }
    }
    let first = &axes[0].0[3];
    for (n, _, _) in &axes[1..] {
        let trap = crate::trap_form::fail(codegen, "iteration sources must have equal length");
        writer.writeln(&format!("if {cmp}({}, {first}) != 0 {{ {trap} }}", n[3]));
    }
    let index = codegen.temp_name('q', codegen.next_site_key());
    writer.write(&format!(
        "for {index} := {int}(0); {cmp}({index}, {first}) < 0; {index} = {add}({index}, {int}(1)) "
    ));
    let mut prelude = String::new();
    if let Some((def, _)) = coordinates.first() {
        let name = codegen.resolve_def(*def);
        write!(prelude, "{name} := int({index}.Int64()); ").ok();
        if !codegen.is_used(*def) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    for (n, element, binding) in &axes {
        let name = codegen.resolve_def(*binding);
        if let Some((element, big)) = element {
            let value = format!("{add}({}, {mul}({index}, {}))", n[0], n[2]);
            if *big {
                write!(prelude, "{name} := {value}; ").ok();
            } else {
                let method = if element.starts_with("uint") {
                    "Uint64"
                } else {
                    "Int64"
                };
                write!(prelude, "{name} := {element}({value}.{method}()); ").ok();
            }
        } else {
            write!(prelude, "{name} := {}[int({index}.Int64())]; ", n[0]).ok();
        }
        if !codegen.is_used(*binding) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    body(writer, prelude.trim_end().trim_end_matches(';'))?;
    writer.write("}");
    Ok(())
}

/// Walk machine ranges and collections without prewalking any range.
fn generate_mixed_machine_lockstep_walk<F>(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    return_ty: Option<Option<radix_types::TypeId>>,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter, &str) -> Result<(), CodegenError>,
{
    // Preflight types before writing any part of the walk.
    let mut axes = Vec::with_capacity(sources.len());
    for (source, (binding, _)) in sources.iter().zip(bindings) {
        let key = codegen.next_site_key();
        let names: Vec<_> = ['s', 'e', 'd', 'u', 'l', 'k', 'v', 'h']
            .into_iter()
            .map(|c| codegen.temp_name(c, key))
            .collect();
        let element = if matches!(source.kind, HirExpressionKind::Range { .. }) {
            let Some(ty) = source.ty else {
                return Err(CodegenError::not_yet(
                    "lockstep range needs an element type".to_owned(),
                    vec![],
                ));
            };
            let Type::Range(element, _) =
                normalize_receiver_type(codegen.types.get(ty), codegen.types)
            else {
                return Err(CodegenError::not_yet(
                    "lockstep range needs an element type".to_owned(),
                    vec![],
                ));
            };
            Some(types::type_to_go(codegen, *element)?)
        } else {
            None
        };
        axes.push((names, element, *binding));
    }
    writer.writeln("{");
    for (source, (n, element, _)) in sources.iter().zip(&axes) {
        if let Some(return_ty) = return_ty {
            crate::failable_hoist::hoist_loop_sources(
                codegen,
                std::slice::from_ref(source),
                writer,
                return_ty,
            )?;
        }
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } = &source.kind
        {
            write_machine_range_extent_lets(
                codegen,
                (start, end, step.as_deref(), *kind, *implied_start),
                (&n[0], &n[1], &n[2], &n[3]),
                writer,
            )?;
            write_machine_range_length(
                (&n[0], &n[1], &n[2], &n[3]),
                (&n[4], &n[5], &n[6], &n[7]),
                *kind,
                matches!(
                    source.kind,
                    HirExpressionKind::Range {
                        descending: true,
                        ..
                    }
                ),
                writer,
            );
            writer.writeln(";");
        } else {
            debug_assert!(element.is_none());
            writer.write(&format!("{} := ", n[0]));
            generate_narrowed_use_expr(codegen, source, writer)?;
            writer.writeln(&format!(
                "; {} := uint(len({})); {} := false",
                n[4], n[0], n[5]
            ));
        }
    }
    let first = &axes[0].0;
    for (n, _, _) in &axes[1..] {
        let trap = crate::trap_form::fail(codegen, "iteration sources must have equal length");
        writer.writeln(&format!(
            "if {} != {} || {} != {} {{ {trap} }}",
            n[5], first[5], n[4], first[4]
        ));
    }
    let index = codegen.temp_name('q', codegen.next_site_key());
    let done = codegen.temp_name('z', codegen.next_site_key());
    writer.write(&format!("for {index}, {done} := uint(0), false; !{done} && ({} || {index} < {}); {index}, {done} = {index}+1, {index} == ^uint(0) ", first[5], first[4]));
    let mut prelude = String::new();
    if let Some((def, _)) = coordinates.first() {
        let name = codegen.resolve_def(*def);
        write!(prelude, "{name} := int({index}); ").ok();
        if !codegen.is_used(*def) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    for (n, element, binding) in &axes {
        let name = codegen.resolve_def(*binding);
        if let Some(element) = element {
            write!(
                prelude,
                "{name} := {element}(uint({}) + {index} * uint({})); ",
                n[0], n[2]
            )
            .ok();
        } else {
            write!(prelude, "{name} := {}[{index}]; ", n[0]).ok();
        }
        if !codegen.is_used(*binding) {
            write!(prelude, "_ = {name}; ").ok();
        }
    }
    body(writer, prelude.trim_end().trim_end_matches(';'))?;
    writer.write("}");
    Ok(())
}

/// One axis of a Cartesian range product: its hoisted extent temps, guarded
/// step closure, `done` flag, and the binder's cursor spelling.
struct ProductAxis {
    s: String,
    e: String,
    d: String,
    /// The hoisted direction the bounds pick.
    u: String,
    /// The hoisted carrier brink the stride may not advance past.
    b: String,
    step_fn: String,
    done: String,
    cursor: String,
    binding: String,
    /// The binder was declared `varia`: the body sees a per-iteration copy of
    /// the hidden counter, so a write to it never steers the walk.
    copy: bool,
    kind: radix_hir::HirRangeKind,
    implied_start: bool,
}

/// The Cartesian `itera ab` range-product walk over N >= 2 declared domains.
/// Every axis's extents are evaluated exactly once, in source order, before
/// the walk (extents live outside the binder scope), then one counted machine
/// loop per axis nests first-range-outermost with the single-range `itera ab`
/// endpoint and stride semantics. `perge`/`rumpe` act on the innermost axis.
///
/// The walk opens and closes its own brace scope; `body` emits the innermost
/// axis's block (braces included). The final brace has no trailing newline so
/// expression callers can append `()` without Go inserting a semicolon.
pub(crate) fn generate_range_product_walk<F>(
    codegen: &GoCodegen<'_>,
    ranges: &[HirExpression],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    mutable: bool,
    writer: &mut CodeWriter,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    if ranges.len() != bindings.len() || ranges.is_empty() {
        return Err(CodegenError {
            message: "itera range product needs one binder per range".to_owned(),
            args: Vec::new(),
        });
    }
    // Only `Intervallum` members reach Go codegen (the mixed-source law
    // declines earlier at check); anything else fails closed, never a
    // guessed walk — mirroring the MIR decline.
    let mut members = Vec::with_capacity(ranges.len());
    for range in ranges {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } = &range.kind
        else {
            return Err(CodegenError {
                message: "itera range product members must be intervallum ranges".to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "go_range_product_member_not_intervallum",
                )],
            });
        };
        members.push((&**start, &**end, step.as_deref(), *kind, *implied_start));
    }
    // An `inf` extent or binder is a `*big.Int` walk the machine product does
    // not spell; fail closed by name rather than guessing a width.
    for ((start, end, step, _, _), (binding, _)) in members.iter().zip(bindings) {
        let inf_extent = [Some(*start), Some(*end), *step]
            .into_iter()
            .flatten()
            .any(|bound| super::inf::is_inf_expr(codegen, bound));
        let binder_inf = codegen
            .binding_type(*binding)
            .is_some_and(|ty| super::inf::is_inf_type(codegen, ty));
        if inf_extent || binder_inf {
            return Err(super::inf::not_yet(
                "a range-product range over `inf` bounds or binders",
            ));
        }
    }
    // Temp hygiene seeds from the binder DefIds (the lockstep emitter's
    // precedent), so nested products can never collide on extent names.
    let mut axes: Vec<ProductAxis> = bindings
        .iter()
        .zip(members.iter())
        .map(|((binding, _), &(_, _, _, kind, implied_start))| {
            let key = binding.0;
            let name = if mutable || codegen.is_used(*binding) {
                codegen.resolve_def(*binding).to_owned()
            } else {
                "_".to_owned()
            };
            let copy = mutable && name != "_";
            let cursor = if name == "_" || copy {
                codegen.temp_name('n', key)
            } else {
                name.clone()
            };
            ProductAxis {
                s: codegen.temp_name('s', key),
                e: codegen.temp_name('e', key),
                d: codegen.temp_name('d', key),
                u: codegen.temp_name('u', key),
                b: codegen.temp_name('b', key),
                step_fn: codegen.temp_name('x', key),
                done: codegen.temp_name('q', key),
                cursor,
                binding: name,
                copy,
                kind,
                implied_start,
            }
        })
        .collect();
    writer.writeln("{");
    writer.indent();
    for ((axis, &(start, end, step, kind, implied_start)), range) in
        axes.iter_mut().zip(members.iter()).zip(ranges)
    {
        write_machine_range_extent_lets(
            codegen,
            (start, end, step, kind, implied_start),
            (&axis.s, &axis.e, &axis.d, &axis.u),
            writer,
        )?;
        axis.kind = orient_range(
            (&axis.s, &axis.e, &axis.d, &axis.u),
            kind,
            matches!(
                range.kind,
                HirExpressionKind::Range {
                    descending: true,
                    ..
                }
            ),
            writer,
        );
        writer.write("; ");
        write_machine_range_brink((&axis.u, &axis.d, &axis.b), writer);
        writer.write("; ");
        write_range_step(
            (&axis.step_fn, &axis.u, &axis.b, &axis.d, &axis.e),
            axis.kind,
            writer,
        );
        writer.newline();
    }
    write_product_axes(&axes, 0, writer, body)?;
    writer.dedent();
    writer.write("}");
    Ok(())
}

/// The nested machine `for` clauses of the product: axis `level`'s clause,
/// its `varia` binder copy, then the next axis inward; the innermost axis's
/// block is the caller's `body`.
fn write_product_axes<F>(
    axes: &[ProductAxis],
    level: usize,
    writer: &mut CodeWriter,
    body: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    let Some(dimension) = axes.get(level) else {
        return body(writer);
    };
    write_machine_range_for_header(
        (
            &dimension.s,
            &dimension.e,
            &dimension.u,
            dimension.kind,
            dimension.implied_start,
        ),
        (&dimension.cursor, &dimension.step_fn, &dimension.done),
        writer,
    );
    writer.writeln("{");
    writer.indent();
    if dimension.copy {
        writer.writeln(&format!(
            "{} := {}; _ = {}",
            dimension.binding, dimension.cursor, dimension.binding
        ));
    }
    write_product_axes(axes, level + 1, writer, body)?;
    writer.dedent();
    writer.writeln("}");
    Ok(())
}
