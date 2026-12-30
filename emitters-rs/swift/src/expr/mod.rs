//! Swift expression emission.
//!
//! Owns HIR expression → Swift code dispatch. Sub-modules handle specific
//! expression kinds: access, call, collection, control, literal, ops,
//! option, and variants. Sibling modules consume `generate_expr` and
//! `generate_narrowed_use_expr`.

pub mod access;
pub(crate) mod async_call;
pub(crate) mod bounded_string;
pub mod call;
pub mod call_args;
pub mod collection;
pub mod control;
mod conversion_route;
mod decimal;
mod exact;
mod glyph_product;
pub(crate) mod inf;
mod intrinsic;
mod list_arithmetic;
mod lockstep;

pub(crate) mod lane_launch;
pub mod literal;
mod littera_conversion;
pub mod ops;
pub mod option;
pub(crate) mod product;
mod reduction;
mod sort;
pub(crate) mod tensor_lift;
mod typecheck;
pub mod variants;
mod vector;

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirLiteral, HirOptionalChainKind, HirStatement,
    HirStatementKind,
};
use radix_types::{Primitive, Type, TypeId};

/// Whether `ty` denotes a collection the collection emitters own, after
/// peeling aliases and one access-marker wrapper.
///
/// A `ref`/`mut`/`own`/`copy` access view of a list/tabula/set/bytes is
/// still that collection, and so is an alias of one: the receiver type must
/// be peeled before classification or the call falls to the struct-field
/// accessor emitter, which prints the Faber method name swiftc rejects.
fn is_collection_receiver(codegen: &super::SwiftCodegen<'_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| {
        let mut ty = codegen.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.types.get(ty) {
            ty = *inner;
        }
        matches!(
            codegen.types.get(ty),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::BoundedBytes { .. }
                | Type::Queue(_)
                | Type::BoundedQueue { .. }
                | Type::Stack(_)
                | Type::BoundedStack { .. }
                | Type::Map(_, _)
                | Type::Set(_)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::Primitive(Primitive::Bytes)
        )
    })
}

fn is_json_type(codegen: &super::SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Json) => return true,
            _ => return false,
        }
    }
}

/// Which receiver an `at` read (la `apud`) is over (need 65f5bb07).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AtReadKind {
    List,
    Map,
    Text,
    Ascii,
    /// A bytes receiver: refused by name.
    Unsupported,
}

/// A receiver kind of an `at` read this emitter does not lower is refused by
/// name instead of printing a call to a member no Swift type defines.
fn unsupported_at_read() -> CodegenError {
    CodegenError::not_yet(
        "the failable `at` read (la `apud`) on this receiver is not emitted by Swift codegen"
            .to_owned(),
        vec![DiagnosticArg::new("issue", "swift_at_read_unsupported")],
    )
}

/// The `at` read kind of `method` on `receiver`, when it is one.
pub(crate) fn at_read_kind(
    codegen: &super::SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
) -> Option<AtReadKind> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(method))
        != Some(radix_intrinsics::IntrinsicId::At)
    {
        return None;
    }
    let mut ty = receiver.ty?;
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.ty(ty) {
        ty = *inner;
    }
    match codegen.ty(ty) {
        Type::Array(_) | Type::BoundedArray { .. } => Some(AtReadKind::List),
        Type::Map(_, _) => Some(AtReadKind::Map),
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => Some(AtReadKind::Text),
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => Some(AtReadKind::Ascii),
        Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
            Some(AtReadKind::Unsupported)
        }
        _ => None,
    }
}

/// The trailing expression of a `call ⊥ default` trap body: its sole
/// expression, unwrapping one empty block wrapper.
fn call_default_tail(body: &radix_hir::HirBlock) -> Option<&HirExpression> {
    if !body.statements.is_empty() {
        return None;
    }
    let mut tail = body.expr.as_deref()?;
    if let HirExpressionKind::Block(inner) = &tail.kind
        && inner.statements.is_empty()
    {
        tail = inner.expr.as_deref()?;
    }
    Some(tail)
}

/// Emit `c.at(i)` as a call to the prologue's throwing `faberAt*` helper; the
/// thrown `FaberRuntimeError` carries the runner's report text, so a
/// `fac`/`cape` handler and a `⇥` channel take it like any failable call.
fn write_at_read(
    codegen: &super::SwiftCodegen<'_>,
    kind: AtReadKind,
    receiver: &HirExpression,
    index: &HirExpression,
    try_prefix: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let helper = match kind {
        AtReadKind::List => "faberAtList",
        AtReadKind::Map => "faberAtMap",
        AtReadKind::Text | AtReadKind::Ascii => "faberAtText",
        AtReadKind::Unsupported => return Err(unsupported_at_read()),
    };
    codegen.uses_at_helper.set(true);
    // An unhandled at read aborts with the thrown report text; Swift's `try!`
    // would trap with its own wording instead (the trap contract).
    let unhandled = try_prefix == "try! ";
    codegen.uses_try_bang.set(true);
    codegen.uses_trap_helpers.set(true);
    if unhandled {
        writer.write("faberTryBang { try ");
    } else {
        writer.write(try_prefix);
    }
    writer.write(helper);
    writer.write("(");
    if kind == AtReadKind::Ascii {
        writer.write("String(decoding: ");
        generate_expr(codegen, receiver, writer)?;
        writer.write(", as: UTF8.self)");
    } else {
        generate_expr(codegen, receiver, writer)?;
    }
    writer.write(", ");
    generate_expr(codegen, index, writer)?;
    writer.write(")");
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

pub(crate) use exact::{
    expr_uses_exact_helper, expr_uses_magnus_exact, generate_inc_dec, inc_dec_applies,
    promoted_wrapping_local_swift,
};
pub(crate) use intrinsic::is_text_escape;
pub(crate) use reduction::{is_exact_axis_sum, is_exact_kernel_sum};

/// Emit `expr`, wrapping it in parentheses when the Swift text begins with an
/// immediately invoked closure (`{ … }(…)`, optionally preceded by `try` /
/// `await` keywords).
///
/// In `for … in`, `if`, `while`, and `guard let`, a leading `{` would otherwise
/// be parsed as the statement body instead of the sequence or condition.
pub(crate) fn generate_expr_paren_if_closure(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut buffered = CodeWriter::new();
    generate_expr(codegen, expr, &mut buffered)?;
    let text = buffered.finish();
    if starts_with_inline_closure(&text) {
        writer.write("(");
        writer.write(&text);
        writer.write(")");
    } else {
        writer.write(&text);
    }
    Ok(())
}

fn starts_with_inline_closure(text: &str) -> bool {
    let mut rest = text.trim_start();
    loop {
        if let Some(after) = rest
            .strip_prefix("try? ")
            .or_else(|| rest.strip_prefix("try! "))
            .or_else(|| rest.strip_prefix("try "))
            .or_else(|| rest.strip_prefix("await "))
        {
            rest = after.trim_start();
        } else {
            break;
        }
    }
    rest.starts_with('{')
}

/// Emit a Faber expression as Swift code, safe in every expression position.
///
/// A value conditional (`c ✓ a ✗ b`) is wrapped in an immediately invoked
/// closure, because Swift accepts a bare `if` expression only as a statement,
/// a `return`/`throw` source, an assignment source or an initializer. Every
/// other expression is emitted by [`generate_slot_expr`].
///
/// # Errors
///
/// Returns `CodegenError` when the expression kind is not yet supported.
pub fn generate_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(name) = codegen.async_arg_overrides.borrow().get(&expr.id) {
        writer.write(name);
        return Ok(());
    }
    if bounded_string::is_bounded_expr(codegen, expr) {
        writer.write("FaberBoundedString.read(");
        generate_operand(codegen, expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_operand(codegen, expr, writer)
}

fn generate_operand(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(ty) = control::value_if_swift_type(codegen, expr) {
        return control::generate_value_if_closure(codegen, expr, &ty, writer);
    }
    generate_slot_expr(codegen, expr, writer)
}

/// The typed `Float` / `Double` spelling of a non-finite float literal.
fn non_finite_float_literal(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    lit: &radix_hir::HirLiteral,
) -> Option<String> {
    let swift_ty = literal::float_literal_swift_type(codegen, expr);
    match lit {
        radix_hir::HirLiteral::Infinity => Some(format!("{swift_ty}.infinity")),
        radix_hir::HirLiteral::NaN => Some(format!("{swift_ty}.nan")),
        radix_hir::HirLiteral::Float(v) | radix_hir::HirLiteral::FloatText { value: v, .. } => {
            literal::non_finite_spelling(*v, swift_ty)
        }
        _ => None,
    }
}

/// Emit a store target (assignment, `↤`, increment) as a Swift place.
///
/// WHY: an index place keeps the plain subscript. The read form of a map index
/// unwraps through a closure, which is not assignable.
pub(crate) fn generate_place_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(object, index) = &expr.kind {
        return collection::generate_index_place_expr(codegen, object, index, writer);
    }
    if bounded_string::is_bounded_expr(codegen, expr) {
        generate_slot_expr(codegen, expr, writer)
    } else {
        generate_expr(codegen, expr, writer)
    }
}

/// Whether `expr` is an `ascii` / `ascii<N>` value, carried as a `[UInt8]` on
/// the Swift surface.
///
/// A scalar index on a text whose node is already typed `text` is not
/// listed here: the index emitter produces the `String` itself.
pub(super) fn is_ascii_carrier(codegen: &super::SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    // A use-site path can carry the widened (`text`) type while the cell it
    // names is still the `[UInt8]` carrier: the declared type decides.
    let declared = match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id),
        _ => None,
    };
    declared
        .or(expr.ty)
        .is_some_and(|ty| is_ascii_type(codegen, ty))
}

/// Whether `ty` is the `ascii` / `ascii<N>` byte carrier (`[UInt8]` in Swift).
pub(super) fn is_ascii_type(codegen: &super::SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(ty),
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
    )
}

/// Whether a destination type is a Swift `String` cell (`text` or `text<N>`).
pub(super) fn is_text_dest(codegen: &super::SwiftCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        codegen.types.get(ty),
        Type::Primitive(Primitive::String) | Type::BoundedString { .. }
    )
}

/// Emit `expr` for a destination of type `dest`, widening an ascii value to a
/// Swift `String` when the destination is `text`.
///
/// WHY: a `string` cell is a Swift `String`, which does not accept the
/// `[UInt8]` byte carrier of `ascii` / `ascii<1>` values.
pub(crate) fn generate_expr_for_dest(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    dest: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A written integer constant that reaches a decimal slot without a decimal
    // type still joins by exact value: `let d64 e ← 5` stores the scale-eight
    // carrier, never a bare `5` that would print as 0.00000005.
    if let Some(width) =
        dest.and_then(|ty| radix_types::numeric_width::effective_width(codegen.types, ty))
        && width.is_decimal()
        && expr.span.start < expr.span.end
        && let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind
    {
        let carrier = literal::decimal_int_literal_carrier(*value, width)?;
        writer.write(&format!("Int64({carrier})"));
        return Ok(());
    }
    if dest.is_some_and(|ty| bounded_string::is_bounded(codegen, ty)) {
        return bounded_string::write_storage(codegen, expr, writer);
    }
    if dest.is_some_and(|ty| bounded_string::is_text(codegen, ty))
        && bounded_string::is_bounded_expr(codegen, expr)
    {
        return generate_expr(codegen, expr, writer);
    }
    if let Some(dest_ty) = dest
        && is_swift_class_type(codegen, dest_ty)
        && (matches!(expr.kind, HirExpressionKind::Empty) || is_nil_literal_expr(expr))
    {
        return Err(CodegenError::not_yet(
            "Swift does not yet lower an empty nominal construction".to_owned(),
            vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
        ));
    }
    if let Some(dest_ty) = dest
        && is_value_union_type(codegen, dest_ty)
        && let HirExpressionKind::Ascribe { source, .. } = &expr.kind
    {
        return generate_expr_for_dest(codegen, source, Some(dest_ty), writer);
    }
    if dest.is_some_and(|ty| is_value_union_type(codegen, ty))
        && matches!(expr.kind, HirExpressionKind::If { .. })
        && let Some(ty) = control::value_if_swift_type(codegen, expr)
    {
        return control::generate_value_if_closure(codegen, expr, &ty, writer);
    }
    if let Some(dest_ty) = dest
        && let Some((carrier, case_name)) = union_case_for_expression(codegen, dest_ty, expr)
    {
        writer.write(&carrier);
        writer.write(".");
        writer.write(&crate::ident::swift_ident(&case_name));
        writer.write("(");
        generate_slot_expr(codegen, expr, writer)?;
        writer.write(")");
    } else if dest.is_some_and(|ty| inf::is_inf_type(codegen, ty)) {
        inf::write_inf_destination(codegen, expr, writer)?;
    } else if dest.is_some_and(|ty| is_swift_optional_type(codegen, ty))
        && is_nil_literal_expr(expr)
    {
        // `nihil` is represented as Swift `Void` in its own right, but a nil
        // literal flowing into an optional destination is the absent value,
        // not the unit value `()`. A `Verte` ascription can carry the optional
        // destination while the source literal keeps its `Nihil` type, so
        // preserve that context before the generic emitter lowers it as `()`.
        writer.write("nil");
    } else if dest.is_some_and(|ty| is_text_dest(codegen, ty)) && is_ascii_carrier(codegen, expr) {
        writer.write("String(decoding: ");
        generate_slot_expr(codegen, expr, writer)?;
        writer.write(", as: UTF8.self)");
    } else {
        // A narrowed optional binding unwraps at the Path read itself.
        generate_slot_expr(codegen, expr, writer)?;
    }
    Ok(())
}

/// Whether `ty` uses the synthesized associated-value union carrier.
pub(crate) fn is_value_union_type(codegen: &super::SwiftCodegen<'_>, ty: TypeId) -> bool {
    codegen
        .union_members_for_type(ty)
        .is_some_and(|members| codegen.union_carrier_name_for(&members).is_some())
}

/// The union case selected by an expression's member type. Contextual typing
/// can annotate a literal with the destination union itself, so retain the
/// literal's primitive identity as a fallback.
pub(super) fn union_case_for_expression(
    codegen: &super::SwiftCodegen<'_>,
    destination: TypeId,
    expr: &HirExpression,
) -> Option<(String, String)> {
    let source_type = match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(expr.ty),
        _ => expr.ty,
    }
    // A nullable source (`int ∪ none`) forwards its payload to the case.
    .and_then(|ty| optional_payload(codegen, ty).or(Some(ty)));
    if let Some(source) = source_type
        && let Some(case) = codegen.union_case_for_types(destination, source)
    {
        return Some(case);
    }
    let members = codegen.union_members_for_type(destination)?;
    let nominal_def = match &expr.kind {
        HirExpressionKind::Struct(def_id, _) => Some(*def_id),
        HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
            HirExpressionKind::Path(def_id) => codegen.variant_parent(*def_id),
            _ => None,
        },
        _ => None,
    };
    if let Some(def_id) = nominal_def
        && let Some(member) = members.iter().find(|member| {
            matches!(codegen.types.get(**member), Type::Struct(found) | Type::Enum(found) if *found == def_id)
        })
    {
        let carrier = codegen.union_carrier_name_for(&members)?;
        let case = codegen.union_member_case_name(&members, *member)?;
        return Some((carrier, case));
    }
    let primitive = match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => Primitive::Int,
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => Primitive::Float,
        HirExpressionKind::Literal(HirLiteral::Bool(_)) => Primitive::Bool,
        HirExpressionKind::Literal(HirLiteral::String(_)) => Primitive::String,
        HirExpressionKind::Literal(HirLiteral::Ascii(_)) => Primitive::Ascii,
        HirExpressionKind::Literal(HirLiteral::Bytes(_)) => Primitive::Bytes,
        HirExpressionKind::Literal(HirLiteral::Regex(_, _)) => Primitive::Regex,
        _ => return None,
    };
    let member = members.iter().find(|member| {
        matches!(codegen.types.get(**member), Type::Primitive(found) if *found == primitive)
    })?;
    let carrier = codegen.union_carrier_name_for(&members)?;
    let case = codegen.union_member_case_name(&members, *member)?;
    Some((carrier, case))
}

fn is_swift_class_type(codegen: &super::SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Applied(base, _) => ty = *base,
            Type::Struct(def_id) => return codegen.is_struct_def(*def_id),
            _ => return false,
        }
    }
}

/// Whether `expr` is a nil literal, through transparent static type ascriptions.
pub(super) fn is_nil_literal_expr(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Nil) => true,
        HirExpressionKind::Ascribe { source, .. } => is_nil_literal_expr(source),
        _ => false,
    }
}

/// Whether a destination is represented by Swift's native optional carrier.
/// Aliases and access wrappers preserve the underlying optionality.
pub(crate) fn is_swift_optional_type(
    codegen: &super::SwiftCodegen<'_>,
    ty: radix_types::TypeId,
) -> bool {
    optional_payload(codegen, ty).is_some()
}

/// Peel transparent alias and reference wrappers down to the payload type.
pub(crate) fn peel_transparent_type(codegen: &super::SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

/// The non-`none` member of a nullable type (`T ∪ none`, Swift `T?`), looking
/// through aliases, references and `Option(T)`; `None` for any other type.
pub(crate) fn optional_payload(
    codegen: &super::SwiftCodegen<'_>,
    mut ty: TypeId,
) -> Option<TypeId> {
    loop {
        match codegen.types.get(ty) {
            Type::Option(inner) => return Some(*inner),
            Type::Union(members) => return union_none_payload(codegen, members),
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return None,
        }
    }
}

/// The non-`none` member of a two-member union whose other member is `none`
/// (`T ∪ none`, Swift `T?`); `None` for any other union.
fn union_none_payload(codegen: &super::SwiftCodegen<'_>, members: &[TypeId]) -> Option<TypeId> {
    let [a, b] = members else {
        return None;
    };
    let is_none = |member: &TypeId| {
        matches!(
            codegen.types.get(peel_transparent_type(codegen, *member)),
            Type::Primitive(Primitive::None)
        )
    };
    match (is_none(a), is_none(b)) {
        (true, false) => Some(*b),
        (false, true) => Some(*a),
        _ => None,
    }
}

/// The non-`none` member of a nullable (`T ∪ none`) expression: a `Path` reads
/// its declared binding type first (a narrowed use site may carry the payload
/// type), any other expression its use-site type.
pub(super) fn optional_payload_of_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<TypeId> {
    let ty = match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(expr.ty),
        _ => expr.ty,
    }?;
    optional_payload(codegen, ty)
}

/// The fail-closed error for an expression kind with no Swift emitter.
fn unsupported_expr(expr: &HirExpression) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "Swift expression lowering for {:?} is not yet implemented",
            expr.kind
        ),
        vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
    )
}

/// Emit a Faber expression where Swift itself accepts a bare `if` expression:
/// an expression statement, a `return` source, a local initializer, an
/// assignment source or a block tail. A value conditional is written as a plain
/// `if`/`else` here; operands of anything are emitted by [`generate_expr`].
///
/// # Errors
///
/// Returns `CodegenError` when the expression kind is not yet supported.
pub fn generate_slot_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A failable generator's carrier has no `Sequence` conformance and its
    // pull throws, so the only consumer shape emission covers is the direct
    // source of `itera ex`. Anything else (a binding, an argument, a list
    // element) would reach swiftc as a type error; refuse it by name instead.
    if !codegen.in_throwing_generator_walk()
        && call::failable_generator_call(codegen, expr).is_some()
    {
        return Err(call::unsupported_failable_generator_consumer());
    }
    match &expr.kind {
        HirExpressionKind::Literal(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::Path(_)
        | HirExpressionKind::Binary(..)
        | HirExpressionKind::Unary(..)
        | HirExpressionKind::Widen { .. } => generate_slot_expr_primary(codegen, expr, writer),
        HirExpressionKind::Assign(..) | HirExpressionKind::ConversionAssign { .. } => {
            generate_slot_expr_assign(codegen, expr, writer)
        }
        HirExpressionKind::Call(..)
        | HirExpressionKind::Array(..)
        | HirExpressionKind::Tuple(..)
        | HirExpressionKind::Index(..)
        | HirExpressionKind::Ascribe { .. }
        | HirExpressionKind::MethodCall(..)
        | HirExpressionKind::Field(..) => generate_slot_expr_calls(codegen, expr, writer),
        HirExpressionKind::Route { route, opener } => {
            crate::sermo::generate_route_expr(codegen, *route, opener.as_deref(), writer)
        }
        HirExpressionKind::Await(call) => {
            writer.write("_ = ");
            async_call::write_await(codegen, call, writer)
        }
        HirExpressionKind::ReturnAwait(call) => async_call::write_await(codegen, call, writer),
        HirExpressionKind::SinkInto { sink, item } => {
            if crate::console::write_sink(codegen, sink, item, writer)? {
                Ok(())
            } else {
                collection::generate_sink_into_expr(codegen, sink, item, writer)
            }
        }
        HirExpressionKind::CopyInto { target, value } => {
            collection::generate_tensor_copy_into(codegen, target, value, writer)
        }
        HirExpressionKind::If { .. }
        | HirExpressionKind::For { .. }
        | HirExpressionKind::ForLockstep { .. }
        | HirExpressionKind::ForFields { .. }
        | HirExpressionKind::MapFields { .. }
        | HirExpressionKind::Range { .. }
        | HirExpressionKind::Match { .. }
        | HirExpressionKind::Block(..)
        | HirExpressionKind::Struct(..)
        | HirExpressionKind::Throw(..) => generate_slot_expr_control(codegen, expr, writer),
        HirExpressionKind::CallDefault { .. }
        | HirExpressionKind::Handled { .. }
        | HirExpressionKind::Conversion { .. }
        | HirExpressionKind::OptionalChain(..)
        | HirExpressionKind::NonNull(..)
        | HirExpressionKind::Assert(..)
        | HirExpressionKind::FormatCall(..)
        | HirExpressionKind::Format { .. } => generate_slot_expr_late(codegen, expr, writer),
        HirExpressionKind::CarriedReduction { .. } => {
            Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"))
        }
        HirExpressionKind::CarriedReduce { .. } => {
            reduction::generate_carried(codegen, expr, writer)
        }
        HirExpressionKind::Reduction { .. } => reduction::generate(codegen, expr, writer),
        HirExpressionKind::Marked { .. }
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Panic(..)
        | HirExpressionKind::ForRange { .. }
        | HirExpressionKind::TypeCheck { .. }
        | HirExpressionKind::Error
        | HirExpressionKind::Closure(..)
        | HirExpressionKind::Sort { .. } => generate_slot_expr_last(codegen, expr, writer),
        _ => Err(unsupported_expr(expr)),
    }
}

/// Emit the primary expression constructs.
fn generate_slot_expr_primary(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Literal(lit) => {
            // decimal-widths D5: a decimal-typed literal emits the scaled
            // carrier constant.
            if let (HirLiteral::Int(value), true) = (lit, inf::is_inf_expr(codegen, expr)) {
                if let Ok(signed) = i64::try_from(*value) {
                    writer.write(&format!("Magnus(Int64({signed}))"));
                } else {
                    writer.write(&format!("Magnus(UInt64({value}))"));
                }
            } else if let (HirLiteral::BigInt(decimal), true) =
                (lit, inf::is_inf_expr(codegen, expr))
            {
                // Parenthesized: a `try!` may not stand to the right of an
                // operator, and a big literal is often an operand.
                writer.write(&format!("(try! Magnus.parse({:?}))", decimal.as_ref()));
            } else if let Some((text, width)) = literal::decimal_literal_payload(expr, codegen) {
                literal::generate_decimal_literal_swift(codegen, text, width, writer)?;
            } else if let Some(spelling) = non_finite_float_literal(codegen, expr, lit) {
                writer.write(&spelling);
            } else if let (HirLiteral::JsonValue(value), Some(ty)) = (lit, expr.ty)
                && is_json_type(codegen, ty)
            {
                literal::generate_json_document_literal(codegen, value, writer)?;
            } else if let (HirLiteral::JsonValue(value), Some(Type::Map(_, _))) =
                (lit, expr.ty.map(|ty| codegen.types.get(ty)))
            {
                literal::generate_json_map_literal(codegen, value, writer)?;
            } else if let Some(Type::Primitive(Primitive::None)) =
                expr.ty.map(|ty| codegen.types.get(ty))
            {
                writer.write("()");
            } else {
                literal::generate_literal(codegen, lit, writer)?;
            }
        }
        HirExpressionKind::Empty => {
            // Emit an appropriate empty value based on the type context established
            // by the typechecker. Bounded lists share the ordinary Swift array carrier;
            // an empty value is valid at every nonnegative capacity.
            if let Some(ty) = expr.ty {
                match codegen.types.get(ty) {
                    Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::BoundedBytes { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. } => writer.write("[]"),
                    Type::BoundedString { .. } => writer.write("FaberBoundedString(\"\")"),
                    Type::Map(_, _) | Type::Sparse(_, _) => writer.write("[:]"),
                    Type::Set(_) => writer.write("Set([])"),
                    Type::Tensor(element, shape) => {
                        collection::generate_tensor_empty(codegen, *element, *shape, writer)?;
                    }
                    Type::Vector(element, width) => {
                        collection::generate_vector_empty(codegen, *element, *width, writer)?;
                    }
                    Type::Matrix(element, shape) => {
                        collection::generate_matrix_empty(codegen, *element, *shape, writer)?;
                    }
                    _ => writer.write("nil"),
                }
            } else {
                writer.write("nil");
            }
        }
        HirExpressionKind::Path(def_id) => {
            if codegen
                .size_parameter_names
                .get(def_id)
                .is_some_and(|name| !codegen.current_function_has_size_witness(*name))
            {
                return Err(crate::nominal_size::unsupported(
                    "the size parameter has no runtime binding",
                ));
            }
            if crate::console::is_namespace(codegen, expr) {
                return Err(crate::console::unsupported());
            }
            if !codegen.return_only_size_params(*def_id).is_empty() {
                return Err(CodegenError::not_yet(
                    "a return-only size function cannot be used as a Swift function value"
                        .to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "swift_return_only_size_callee_unsupported",
                    )],
                ));
            }
            if let Some(binding) = codegen.selective_binding(*def_id) {
                match binding {
                    crate::SelectiveBinding::NamespaceMember { namespace, member } => {
                        writer.write(namespace);
                        writer.write(".");
                        writer.write(&crate::ident::swift_ident(member));
                    }
                    crate::SelectiveBinding::Console(_) => {
                        return Err(crate::console::unsupported());
                    }
                    crate::SelectiveBinding::Clock(_) => {
                        return Err(crate::clock::unsupported());
                    }
                    crate::SelectiveBinding::TypeMember => {
                        writer.write(&codegen.resolve_def(*def_id));
                    }
                }
            } else if codegen.is_variant_def(*def_id) {
                writer.write(&codegen.variant_qualified_name(*def_id));
            } else if codegen.is_struct_def(*def_id) {
                writer.write("self");
            } else {
                writer.write(&codegen.resolve_def(*def_id));
            }
            // A null-check-narrowed read of an optional binding unwraps at
            // the use: the storage is `T?`, the use-site type is plain `T`.
            // Assignment targets keep their optional use-site type, so this
            // never fires on a store's left side.
            if narrowed_use_requires_unwrap(codegen, expr) {
                writer.write("!");
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            if *op == radix_hir::HirBinOp::TrueDiv {
                // d11-6 rulings 15, 23: integer `÷` divides in the chosen
                // float width; float and decimal `÷` is `/`.
                if !exact::try_generate_true_division(codegen, expr, lhs, rhs, writer)? {
                    // An `inf` operand keeps true division as `÷` so the
                    // Magnus helper raises the division trap in `Double`.
                    let fallback =
                        if inf::is_inf_expr(codegen, lhs) || inf::is_inf_expr(codegen, rhs) {
                            radix_hir::HirBinOp::TrueDiv
                        } else {
                            radix_hir::HirBinOp::Div
                        };
                    ops::generate_binary_expr(codegen, expr, fallback, lhs, rhs, writer)?;
                }
            } else if matches!(op, radix_hir::HirBinOp::Div | radix_hir::HirBinOp::Mod)
                && codegen.word_route(expr.id).is_some()
            {
                // A word-operand division keeps the word's own semantics
                // and fault text (`modular division failed`), even where
                // the expression's ether type is the bare trapping
                // integer: the MIR lowering routes it the same way.
                ops::generate_binary_expr(codegen, expr, *op, lhs, rhs, writer)?;
            } else if exact::is_exact_binary(codegen, expr, *op, lhs, rhs) {
                exact::generate_exact_root(codegen, expr, writer)?;
            } else if !exact::try_generate_exact_compare(codegen, *op, lhs, rhs, writer)? {
                ops::generate_binary_expr(codegen, expr, *op, lhs, rhs, writer)?;
            }
        }
        HirExpressionKind::Unary(op, operand) => {
            if tensor_lift::try_generate_unary(codegen, expr, *op, operand, writer)? {
                return Ok(());
            }
            if exact::is_exact_unary(codegen, expr, *op, operand) {
                exact::generate_exact_root(codegen, expr, writer)?;
            } else {
                ops::generate_unary_expr(codegen, *op, operand, writer)?;
            }
        }
        HirExpressionKind::Widen { operand, .. } => {
            inf::write_inf_destination(codegen, operand, writer)?;
        }
        _ => return Err(unsupported_expr(expr)),
    }
    Ok(())
}

/// Emit an assignment RHS with its own target, restoring the enclosing target
/// even when emission fails.
fn with_promoted_assignment_target<T>(
    codegen: &super::SwiftCodegen<'_>,
    target: Option<radix_hir::DefId>,
    emit: impl FnOnce() -> Result<T, CodegenError>,
) -> Result<T, CodegenError> {
    let previous = codegen.promoted_assignment_target.replace(target);
    let result = emit();
    codegen.promoted_assignment_target.set(previous);
    result
}

/// Emit the assign expression constructs.
fn generate_slot_expr_assign(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Assign(lhs, rhs) => {
            if let HirExpressionKind::Index(object, index) = &lhs.kind
                && let Some(element) = collection::tensor_element_type(codegen, object.ty)
            {
                return collection::write_tensor_checked_store(
                    codegen,
                    object,
                    index,
                    element,
                    false,
                    |writer| {
                        with_promoted_assignment_target(codegen, None, || {
                            generate_expr_for_dest(codegen, rhs, lhs.ty, writer)
                        })
                    },
                    writer,
                );
            }
            if let HirExpressionKind::Path(def_id) = &lhs.kind
                && codegen.refused_place_rebind_locals.contains(def_id)
            {
                return Err(CodegenError::not_yet(
                    "rebinding a collection alias bound to a field or index place is not supported in Swift"
                        .to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_collection_place_alias_rebind_unsupported",
                    )],
                ));
            }
            if let HirExpressionKind::Path(def_id) = &lhs.kind
                && codegen.refused_inout_rebind_locals.contains(def_id)
            {
                return Err(CodegenError::not_yet(
                    "rebinding an aliased mut collection parameter is not supported in Swift"
                        .to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_collection_mut_param_rebind_unsupported",
                    )],
                ));
            }
            if let HirExpressionKind::Path(def_id) = &lhs.kind
                && codegen.boxed_collection_locals.contains(def_id)
            {
                let lhs_box =
                    crate::stmt::shared_collection_box_name(&codegen.resolve_def(*def_id));
                writer.write(&lhs_box);
                writer.write(" = ");
                with_promoted_assignment_target(codegen, Some(*def_id), || {
                    write_collection_box_expr(codegen, rhs, lhs.ty, writer)
                })?;
                return Ok(());
            }
            if let HirExpressionKind::Field(object, field_name) = &lhs.kind
                && let Some(struct_def) = codegen.struct_def_of_expr(object)
                && codegen.is_boxed_field(struct_def, *field_name)
            {
                let sponte = codegen
                    .struct_instance_fields(struct_def)
                    .is_some_and(|fields| {
                        fields
                            .iter()
                            .any(|(name, _, sponte)| name == field_name && *sponte)
                    });
                write_boxed_field_place(codegen, object, *field_name, writer)?;
                writer.write(" = ");
                with_promoted_assignment_target(codegen, None, || {
                    if sponte {
                        write_collection_box_expr_optional(codegen, rhs, lhs.ty, writer)
                    } else {
                        write_collection_box_expr(codegen, rhs, lhs.ty, writer)
                    }
                })?;
                return Ok(());
            }
            generate_place_expr(codegen, lhs, writer)?;
            writer.write(" = ");
            // A promoted wrapping-`u64` local (declared `UInt64` in
            // `stmt.rs`) must receive its assignments through the same
            // `UInt64` store shape; tell the implicit store which def is
            // being assigned (restored after, so nested assigns rebind).
            let target = match &lhs.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            };
            with_promoted_assignment_target(codegen, target, || {
                generate_expr_for_dest(codegen, rhs, lhs.ty, writer)
            })?;
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            params,
            ..
        } => {
            if let HirExpressionKind::Index(object, index) = &target.kind
                && let Some(element) = collection::tensor_element_type(codegen, object.ty)
            {
                return collection::write_tensor_checked_store(
                    codegen,
                    object,
                    index,
                    element,
                    false,
                    |writer| {
                        control::generate_conversio_expr(
                            codegen,
                            source,
                            &radix_hir::HirConversionTarget::Type(element),
                            params,
                            recovery.as_deref(),
                            writer,
                        )
                    },
                    writer,
                );
            }
            // `target ↤ source` — the right side rides the existing `↦`
            // conversion emission to the destination type (never a Swift cast
            // of the raw source). Emitted as an IIFE so the assignment is a
            // valid Swift *expression*: right-associated chains such as
            // `a ↤ b ↤ "42"` put a `↤` assignment in the outer source slot,
            // and a bare `target = ...` is not valid in expression position.
            let Some(target_ty) = expr.ty else {
                return Err(CodegenError {
                    message: "conversio-assign destination type unresolved".to_owned(),
                    args: Vec::new(),
                });
            };
            if let HirExpressionKind::Path(def_id) = &target.kind
                && codegen.refused_place_rebind_locals.contains(def_id)
            {
                return Err(CodegenError::not_yet(
                    "rebinding a collection alias bound to a field or index place is not supported in Swift"
                        .to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_collection_place_alias_rebind_unsupported",
                    )],
                ));
            }
            if let HirExpressionKind::Path(def_id) = &target.kind
                && codegen.refused_inout_rebind_locals.contains(def_id)
            {
                return Err(CodegenError::not_yet(
                    "rebinding an aliased mut collection parameter is not supported in Swift"
                        .to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "swift_collection_mut_param_rebind_unsupported",
                    )],
                ));
            }
            let mut body_writer = CodeWriter::new();
            if let HirExpressionKind::Path(def_id) = &target.kind
                && codegen.boxed_collection_locals.contains(def_id)
            {
                codegen.uses_ref_box.set(true);
                let name = codegen.resolve_def(*def_id);
                let box_name = crate::stmt::shared_collection_box_name(&name);
                body_writer.write(&box_name);
                body_writer.write(" = FaberRef(");
                control::generate_conversio_expr(
                    codegen,
                    source,
                    &radix_hir::HirConversionTarget::Type(target_ty),
                    params,
                    recovery.as_deref(),
                    &mut body_writer,
                )?;
                body_writer.write("); return ");
                body_writer.write(&name);
            } else {
                // Eval-once destination: the target was emitted twice — once for
                // the assignment and once for the IIFE return — so an effectful
                // destination index (`xs[idx()] ↤ "7"`) ran `idx()` twice. Bind
                // any effectful receiver/index components to temps (the same
                // `_fabrecv`/`_fabidx` convention as the nil-safe subscript in
                // `collection.rs`) so they are evaluated exactly once; the
                // assignment and the return both reference the bindings. Plain
                // binding destinations (`x ↤ v`) have no effectful components
                // and are emitted directly.
                let mut bound_receiver = false;
                let mut bound_index = false;
                match &target.kind {
                    HirExpressionKind::Index(object, index) => {
                        // A slice index is a range literal, not an effectful call,
                        // and a slice is not an assignable place — leave it
                        // unbound to preserve the existing slice emission.
                        if !matches!(index.kind, HirExpressionKind::Range { .. })
                            && is_effectful(index)
                        {
                            body_writer.write("let ");
                            body_writer.write(collection::NIL_SAFE_INDEX_TEMP);
                            body_writer.write(" = ");
                            exact::generate_index_operand(
                                codegen,
                                object,
                                index,
                                &mut body_writer,
                            )?;
                            body_writer.write("; ");
                            bound_index = true;
                        }
                        if is_effectful(object) {
                            body_writer.write("let ");
                            body_writer.write(collection::NIL_SAFE_RECEIVER_TEMP);
                            body_writer.write(" = ");
                            generate_expr(codegen, object, &mut body_writer)?;
                            body_writer.write("; ");
                            bound_receiver = true;
                        }
                    }
                    HirExpressionKind::Field(object, _) if is_effectful(object) => {
                        body_writer.write("let ");
                        body_writer.write(collection::NIL_SAFE_RECEIVER_TEMP);
                        body_writer.write(" = ");
                        generate_expr(codegen, object, &mut body_writer)?;
                        body_writer.write("; ");
                        bound_receiver = true;
                    }
                    _ => {}
                }
                write_conversio_assign_target(
                    codegen,
                    target,
                    bound_receiver,
                    bound_index,
                    &mut body_writer,
                )?;
                body_writer.write(" = ");
                control::generate_conversio_expr(
                    codegen,
                    source,
                    &radix_hir::HirConversionTarget::Type(target_ty),
                    params,
                    recovery.as_deref(),
                    &mut body_writer,
                )?;
                body_writer.write("; return ");
                write_conversio_assign_target(
                    codegen,
                    target,
                    bound_receiver,
                    bound_index,
                    &mut body_writer,
                )?;
            }
            option::write_effectful_iife(&body_writer.finish(), writer);
        }
        _ => return Err(unsupported_expr(expr)),
    }
    Ok(())
}

/// Write the assignable destination of a conversion-assignment IIFE.
fn write_conversio_assign_target(
    codegen: &super::SwiftCodegen<'_>,
    target: &HirExpression,
    bound_receiver: bool,
    bound_index: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if bound_receiver || bound_index {
        match &target.kind {
            HirExpressionKind::Index(object, index) => {
                if bound_receiver {
                    writer.write(collection::NIL_SAFE_RECEIVER_TEMP);
                } else {
                    generate_expr(codegen, object, writer)?;
                }
                writer.write("[");
                if collection::is_checked_array_object(codegen, object) {
                    codegen.uses_trap_helpers.set(true);
                    writer.write("faberChecked: ");
                }
                if bound_index {
                    writer.write(collection::NIL_SAFE_INDEX_TEMP);
                } else {
                    exact::generate_index_operand(codegen, object, index, writer)?;
                }
                writer.write("]");
            }
            HirExpressionKind::Field(object, field) => {
                if bound_receiver {
                    writer.write(collection::NIL_SAFE_RECEIVER_TEMP);
                } else {
                    generate_expr(codegen, object, writer)?;
                }
                writer.write(".");
                writer.write(&codegen.resolve_ident(*field));
            }
            _ => {
                return Err(CodegenError {
                    message: "conversio-assign target binding without bindable place".to_owned(),
                    args: Vec::new(),
                });
            }
        }
    } else {
        generate_place_expr(codegen, target, writer)?;
    }
    Ok(())
}

/// Emit a `FaberRef<T>` expression for a shared collection slot (local box,
/// boxed class field, boxed function parameter, or boxed-return call).
///
/// When `expr` already carries a shared `FaberRef<T>` box without a `copy`/`own`
/// marker, forward that box directly so both sides share one storage; otherwise
/// wrap the evaluated collection value in a fresh `FaberRef(...)`.
pub(crate) fn write_collection_box_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    expected_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_ref_box.set(true);
    let mut inner = expr;
    while let HirExpressionKind::Marked { marker, expr: next } = &inner.kind {
        if matches!(
            marker,
            radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own
        ) {
            writer.write("FaberRef(");
            if *marker == radix_hir::HirArgMarker::Copy
                && expected_ty
                    .or(next.ty)
                    .is_some_and(|ty| collection::type_holds_class_instance(codegen, ty, 0))
            {
                let mut inner_expr = (**next).clone();
                if inner_expr.ty.is_none() {
                    inner_expr.ty = expected_ty.or(inner.ty);
                }
                let copy_expr = HirExpression {
                    id: inner.id,
                    kind: HirExpressionKind::Marked {
                        marker: radix_hir::HirArgMarker::Copy,
                        expr: Box::new(inner_expr),
                    },
                    ty: inner.ty.or(next.ty).or(expected_ty),
                    span: inner.span,
                };
                crate::stmt::write_local_init(codegen, &copy_expr, expected_ty, writer)?;
            } else {
                crate::stmt::write_local_init(codegen, next, expected_ty, writer)?;
            }
            writer.write(")");
            return Ok(());
        }
        inner = next;
    }
    match &inner.kind {
        HirExpressionKind::Path(def_id)
            if codegen.boxed_collection_locals.contains(def_id)
                || codegen.boxed_value_params.contains(def_id) =>
        {
            writer.write(&crate::stmt::shared_collection_box_name(
                &codegen.resolve_def(*def_id),
            ));
            return Ok(());
        }
        HirExpressionKind::Field(object, field_name)
            if codegen
                .struct_def_of_expr(object)
                .is_some_and(|struct_def| codegen.is_boxed_field(struct_def, *field_name)) =>
        {
            write_boxed_field_place(codegen, object, *field_name, writer)?;
            return Ok(());
        }
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            if codegen.call_returns_boxed_collection(inner) =>
        {
            let prev = codegen.suppress_boxed_call_id.replace(Some(inner.id));
            let res = generate_expr(codegen, inner, writer);
            codegen.suppress_boxed_call_id.set(prev);
            return res;
        }
        _ => {}
    }
    writer.write("FaberRef(");
    crate::stmt::write_local_init(codegen, inner, expected_ty, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether `expr` already is a shared `FaberRef<T>` (or `FaberRef<T>?`) box.
/// `copy` and `own` rebuild storage, so they are not forwarded.
fn forwards_shared_collection_box(codegen: &super::SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let mut inner = expr;
    while let HirExpressionKind::Marked { marker, expr: next } = &inner.kind {
        if matches!(
            marker,
            radix_hir::HirArgMarker::Copy | radix_hir::HirArgMarker::Own
        ) {
            return false;
        }
        inner = next;
    }
    match &inner.kind {
        HirExpressionKind::Path(def_id)
            if codegen.boxed_collection_locals.contains(def_id)
                || codegen.boxed_value_params.contains(def_id) =>
        {
            true
        }
        HirExpressionKind::Field(object, field_name)
            if codegen
                .struct_def_of_expr(object)
                .is_some_and(|struct_def| codegen.is_boxed_field(struct_def, *field_name)) =>
        {
            true
        }
        HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            if codegen.call_returns_boxed_collection(inner) =>
        {
            true
        }
        _ => false,
    }
}

/// Emit a `FaberRef<T>?` expression for a `sponte` boxed class field.
///
/// Literal `none` is `nil`. A shared box is forwarded unchanged. An unboxed
/// optional collection (`[T]?`) is mapped once so absence stays `nil` and a
/// present value is boxed. A plain collection is wrapped in `FaberRef(...)`.
pub(crate) fn write_collection_box_expr_optional(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    expected_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_nil_literal_expr(expr) {
        writer.write("nil");
        return Ok(());
    }
    let unboxed_optional_collection = !forwards_shared_collection_box(codegen, expr)
        && expr_is_swift_optional(codegen, expr)
        && expr.ty.is_some_and(|ty| {
            optional_payload(codegen, ty)
                .is_some_and(|payload| crate::stmt::is_value_collection(codegen, payload))
        });
    if unboxed_optional_collection {
        codegen.uses_ref_box.set(true);
        writer.write("(");
        generate_expr(codegen, expr, writer)?;
        writer.write(").map { FaberRef($0) }");
        return Ok(());
    }
    write_collection_box_expr(codegen, expr, expected_ty, writer)
}

/// Emit the backing `FaberRef` place `<receiver>._fabbox_<field>` for a boxed
/// struct field.
pub(crate) fn write_boxed_field_place(
    codegen: &super::SwiftCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let field_name = codegen.resolve_ident(field);
    if let HirExpressionKind::Path(def_id) = &object.kind
        && codegen.is_struct_def(*def_id)
    {
        writer.write("self._fabbox_");
        writer.write(&field_name);
        return Ok(());
    }
    generate_narrowed_use_expr(codegen, object, writer)?;
    writer.write("._fabbox_");
    writer.write(&field_name);
    Ok(())
}

/// Emit the calls expression constructs.
fn generate_slot_expr_calls(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Call(callee, type_args, args, conversion) => {
            if conversion.is_some() {
                return Err(call::unsupported_error_conversion());
            }
            if let HirExpressionKind::Path(def_id) = &callee.kind
                && let Some(crate::SelectiveBinding::Clock(sleep)) =
                    codegen.selective_binding(*def_id)
            {
                return crate::clock::write_resolved(
                    codegen,
                    *sleep,
                    type_args,
                    args,
                    *conversion,
                    writer,
                );
            }
            if let HirExpressionKind::Path(def_id) = &callee.kind
                && let Some(crate::SelectiveBinding::Console(op)) =
                    codegen.selective_binding(*def_id)
            {
                if type_args.is_empty() {
                    match (op, args.as_slice()) {
                        (crate::ConsoleOperation::ReadLine, []) => {
                            codegen.uses_runtime_error.set(true);
                            writer.write("FaberConsole.readLine()");
                            return Ok(());
                        }
                        (crate::ConsoleOperation::Print, [arg])
                            if !arg.spread
                                && arg.marker.is_none()
                                && codegen.unhandled_call_aborts()
                                && !codegen.in_call_default.get() =>
                        {
                            return crate::console::write_checked(
                                codegen,
                                &arg.expr,
                                "writeOutChecked",
                                true,
                                writer,
                            );
                        }
                        _ => {}
                    }
                }
                return Err(crate::console::unsupported());
            }
            if let HirExpressionKind::Path(def_id) = &callee.kind
                && codegen.is_variant_def(*def_id)
            {
                variants::generate_variant_constructor(codegen, *def_id, args, writer)?;
                return Ok(());
            }
            let unbox_call = codegen.call_returns_boxed_collection(expr)
                && codegen.suppress_boxed_call_id.get() != Some(expr.id);
            call::generate_call_expr(codegen, expr.id, callee, args, expr.ty, writer)?;
            if unbox_call {
                writer.write(".value");
            }
        }
        HirExpressionKind::Array(elements) => {
            collection::generate_array_expr(codegen, elements, expr.ty, writer)?;
        }
        HirExpressionKind::Tuple(elements, _) => {
            collection::generate_tuple_expr(codegen, elements, expr.ty, writer)?;
        }
        HirExpressionKind::Index(object, index) => {
            collection::generate_index_expr(codegen, object, index, expr.ty, writer)?;
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            if bounded_string::is_bounded(codegen, *target) {
                generate_expr_for_dest(codegen, source, Some(*target), writer)?;
            } else {
                // The authored head may be bare (`Session { … }`). The
                // checked expression type carries its contextual size arguments.
                let target = match codegen.ty(*target) {
                    radix_types::Type::Struct(def)
                        if entries.is_some() && !codegen.nominal_size_fields(*def).is_empty() =>
                    {
                        expr.ty
                            .filter(|ty| {
                                crate::nominal_size::application(codegen.types, *ty)
                                    .is_some_and(|(actual, _)| actual == *def)
                            })
                            .unwrap_or(*target)
                    }
                    _ => *target,
                };
                collection::generate_verte_expr(
                    codegen,
                    source,
                    target,
                    entries.as_deref(),
                    writer,
                )?;
            }
        }
        HirExpressionKind::MethodCall(..) if inf::is_list_sum(codegen, expr) => {
            inf::generate_list_sum(codegen, expr, writer)?;
        }
        HirExpressionKind::MethodCall(..)
            if exact::exact_method_fn(codegen, expr).is_some()
                || exact::is_list_sum(codegen, expr) =>
        {
            exact::generate_exact_root(codegen, expr, writer)?;
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, conversion) => {
            if crate::console::is_namespace(codegen, receiver) {
                if type_args.is_empty() && conversion.is_none() {
                    match (
                        crate::console::operation(codegen, receiver, *method),
                        args.as_slice(),
                    ) {
                        (Some(crate::ConsoleOperation::ReadLine), []) => {
                            codegen.uses_runtime_error.set(true);
                            writer.write("FaberConsole.readLine()");
                            return Ok(());
                        }
                        (Some(crate::ConsoleOperation::Print), [arg])
                            if !arg.spread
                                && arg.marker.is_none()
                                && codegen.unhandled_call_aborts()
                                && !codegen.in_call_default.get() =>
                        {
                            // Only uncaught writes can use the sink trap path.
                            // Any observed IoFault needs its typed provider carrier.
                            return crate::console::write_checked(
                                codegen,
                                &arg.expr,
                                "writeOutChecked",
                                true,
                                writer,
                            );
                        }
                        _ => {}
                    }
                }
                return Err(crate::console::unsupported());
            }
            if crate::clock::write_sleep(
                codegen,
                receiver,
                *method,
                type_args,
                args,
                *conversion,
                writer,
            )? {
                return Ok(());
            }
            if conversion.is_some() {
                return Err(call::unsupported_error_conversion());
            }
            if !type_args.is_empty()
                && matches!(
                    radix_intrinsics::IntrinsicId::from_canonical_key(
                        codegen.resolve_symbol(*method)
                    ),
                    Some(
                        radix_intrinsics::IntrinsicId::Sort | radix_intrinsics::IntrinsicId::Sorted
                    )
                )
                && receiver.ty.is_some_and(|ty| {
                    matches!(
                        codegen.types.get(codegen.types.peel_access_marker(ty).1),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                    )
                })
            {
                return Err(CodegenError::not_yet(
                    "list sort direction policy is not supported on the Swift target yet",
                    Vec::new(),
                ));
            }
            if access::try_generate_tensor_extremum(codegen, expr, receiver, *method, args, writer)?
            {
                return Ok(());
            }
            if tensor_lift::try_generate_mask_method(
                codegen, expr, receiver, *method, args, writer,
            )? {
                return Ok(());
            }
            if glyph_product::try_generate_method(codegen, expr, receiver, *method, args, writer)? {
                return Ok(());
            }
            if let (Some(kind), [index]) =
                (at_read_kind(codegen, receiver, *method), args.as_slice())
            {
                return write_at_read(
                    codegen,
                    kind,
                    receiver,
                    &index.expr,
                    codegen.at_read_try(),
                    writer,
                );
            }
            if let HirExpressionKind::Path(def_id) = &receiver.kind
                && codegen.alias_namespace(*def_id).is_some()
            {
                access::generate_method_call_expr(codegen, receiver, *method, args, writer)?;
            } else {
                let is_collection = is_collection_receiver(codegen, receiver.ty);
                if collection::try_generate_set_map(
                    codegen, receiver, *method, args, expr.ty, writer,
                )? {
                    // A set map rebuilds its `Set`.
                } else if is_collection || receiver.ty.is_none() {
                    collection::generate_method_call_expr(
                        codegen, receiver, *method, args, writer,
                    )?;
                } else if codegen.failable_method_def(receiver, *method).is_some()
                    && (codegen.in_call_default.get() || codegen.unhandled_call_aborts())
                {
                    // D17.8: an unhandled failable method call directly in `main`;
                    // inside a `call ⊥ default` body the outer `((try? ` covers
                    // the call, so no inner `try?` or `faberTryBang` is emitted.
                    let unbox = codegen.call_returns_boxed_collection(expr)
                        && codegen.suppress_boxed_call_id.get() != Some(expr.id);
                    if codegen.in_call_default.get() {
                        access::generate_method_call_expr(
                            codegen, receiver, *method, args, writer,
                        )?;
                        if unbox {
                            writer.write(".value");
                        }
                    } else {
                        codegen.uses_try_bang.set(true);
                        codegen.uses_trap_helpers.set(true);
                        writer.write("faberTryBang { try ");
                        access::generate_method_call_expr(
                            codegen, receiver, *method, args, writer,
                        )?;
                        writer.write(" }");
                        if unbox {
                            writer.write(".value");
                        }
                    }
                } else if codegen.failable_method_def(receiver, *method).is_some() {
                    // A failable call in a failable frame propagates through the
                    // frame's channel; Swift spells that `try` in the `throws`
                    // function the failable frame emitted.
                    writer.write("try ");
                    access::generate_method_call_expr(codegen, receiver, *method, args, writer)?;
                    if codegen.call_returns_boxed_collection(expr)
                        && codegen.suppress_boxed_call_id.get() != Some(expr.id)
                    {
                        writer.write(".value");
                    }
                } else {
                    access::generate_method_call_expr(codegen, receiver, *method, args, writer)?;
                    if codegen.call_returns_boxed_collection(expr)
                        && codegen.suppress_boxed_call_id.get() != Some(expr.id)
                    {
                        writer.write(".value");
                    }
                }
            }
        }
        HirExpressionKind::Field(object, field) => {
            if let Some((elem, width)) = vector::vector_type_parts(codegen, object.ty) {
                return vector::write_vector_coordinates(
                    codegen,
                    object,
                    width,
                    codegen.resolve_symbol(*field),
                    elem,
                    writer,
                );
            }
            if crate::console::is_namespace(codegen, object) {
                return Err(crate::console::unsupported());
            }
            if let HirExpressionKind::Path(def_id) = &object.kind
                && codegen.alias_namespace(*def_id).is_some()
            {
                access::generate_field_expr(codegen, object, *field, writer)?;
            } else {
                let is_collection = is_collection_receiver(codegen, object.ty);
                if is_collection || object.ty.is_none() {
                    collection::generate_field_expr(codegen, object, *field, writer)?;
                } else {
                    access::generate_field_expr(codegen, object, *field, writer)?;
                }
            }
            if field_narrowed_use_requires_unwrap(codegen, expr, object, *field) {
                writer.write("!");
            }
        }
        _ => return Err(unsupported_expr(expr)),
    }
    Ok(())
}

/// Emit the control expression constructs.
fn generate_slot_expr_control(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } => {
            if !tensor_lift::try_generate_select(codegen, expr, writer)? {
                control::generate_if_expr(codegen, cond, then_block, else_block.as_ref(), writer)?;
            }
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: Some(cape),
            else_block,
        } => {
            control::generate_si_with_cape(
                codegen,
                cond,
                then_block,
                cape,
                else_block.as_ref(),
                writer,
            )?;
        }
        HirExpressionKind::For {
            mode,
            coordinates,
            filum,
            binding,
            binding_name,
            binding_ty,
            iter,
            guard_prelude_len,
            guard,
            filter,
            body: block,
            mutable,
            ..
        } => {
            let product_plan = product::plan_for_product(
                codegen,
                expr,
                *mode,
                coordinates,
                filum.is_some(),
                *binding,
                *binding_ty,
                iter,
                block,
            );
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                block,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let emit_for = |writer: &mut CodeWriter| {
                let prev_carried = codegen.enter_carried_loop(expr.id);
                let previous_lane = if filum.is_some() && codegen.current_kernel().is_none() {
                    codegen.lane_body.replace(Some((
                        materialized.as_ref() as *const _,
                        format!("_fab_lane_exit{}", expr.id.0),
                    )))
                } else {
                    None
                };
                let result = control::generate_for_expr(
                    codegen,
                    *mode,
                    coordinates,
                    filum.is_some(),
                    *binding,
                    *binding_name,
                    *binding_ty,
                    *mutable,
                    iter,
                    materialized.as_ref(),
                    writer,
                );
                if filum.is_some() && codegen.current_kernel().is_none() {
                    codegen.lane_body.replace(previous_lane);
                }
                codegen.leave_carried_loop(prev_carried);
                result
            };
            if let Some(plan) = product_plan {
                product::with_product_frame(codegen, expr.id.0, &plan, writer, emit_for)?;
            } else {
                emit_for(writer)?;
            }
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            mutable,
            thread,
        } => {
            if thread.is_some() {
                return Err(CodegenError::not_yet(
                    "Swift lockstep iteration cannot carry a thread lane",
                    vec![DiagnosticArg::new("issue", "swift_lockstep_thread_lane")],
                ));
            }
            let product_plan =
                product::plan_lockstep_product(codegen, expr, sources, coordinates, bindings, body);
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let emit_lockstep = |writer: &mut CodeWriter| {
                let prev_carried = codegen.enter_carried_loop(expr.id);
                let result = control::generate_lockstep_walk(
                    codegen,
                    sources,
                    coordinates,
                    bindings,
                    *mutable,
                    materialized.as_ref(),
                    writer,
                );
                codegen.leave_carried_loop(prev_carried);
                result
            };
            if let Some(plan) = product_plan {
                product::with_product_frame(codegen, expr.id.0, &plan, writer, emit_lockstep)?;
            } else {
                emit_lockstep(writer)?;
            }
        }
        HirExpressionKind::ForFields {
            source,
            name_binding,
            value_binding,
            steps,
            ..
        } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = control::generate_itera_campi_expr(
                codegen,
                expr.id,
                source,
                *name_binding,
                *value_binding,
                steps,
                writer,
            );
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        // A concrete field map stays an explicit refusal until its MIR arm
        // exists; the generic `unsupported_expr` fallback must not own it.
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => {
            return Err(CodegenError::not_yet(
                "space maps are not emitted".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_space_map_unsupported")],
            ));
        }
        HirExpressionKind::MapFields { .. } => {
            return Err(CodegenError::not_yet(
                "field map over a record or class is not emitted".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_map_fields_unsupported")],
            ));
        }
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            descending,
            ..
        } => {
            if expr.ty.is_some_and(|ty| {
                let target = optional_payload(codegen, ty).unwrap_or(ty);
                control::is_intervallum_type(codegen, target)
            }) {
                control::write_swift_intervallum_value(
                    codegen,
                    start,
                    end,
                    step.as_deref(),
                    *kind,
                    *implied_start,
                    writer,
                )?;
            } else {
                control::write_swift_range(
                    codegen,
                    start,
                    end,
                    step.as_deref(),
                    *kind,
                    *descending,
                    writer,
                )?;
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            control::generate_discerne_expr(codegen, scrutinees, arms, writer)?;
        }
        HirExpressionKind::Block(block) => {
            control::generate_block_expr(codegen, block, writer)?;
        }
        HirExpressionKind::Struct(def_id, fields) => {
            collection::generate_struct_expr(codegen, *def_id, expr.ty, fields, writer)?;
        }
        HirExpressionKind::Throw(value) => {
            // Non-nominal types (text, int, bool, etc.) don't conform to
            // Swift's Error protocol. Wrap in FaberRuntimeError, imported from
            // the FaberRuntime SwiftPM package: textus/ascii use `.error(String)`
            // and other non-Error payloads use `.value(Any)`. Union catch
            // bindings reconstruct their union carrier at the catch site so
            // locally caught member throws still unwrap as their member type.
            let peeled_ty = value.ty.map(|mut ty_id| {
                loop {
                    match codegen.types.get(codegen.types.peel_access_marker(ty_id).1) {
                        Type::Alias(_, inner) => ty_id = *inner,
                        other => break other,
                    }
                }
            });
            match peeled_ty {
                Some(
                    Type::Primitive(radix_types::Primitive::Ascii) | Type::BoundedAscii { .. },
                ) => {
                    writer.write("throw FaberRuntimeError.error(String(decoding: ");
                    generate_expr(codegen, value, writer)?;
                    writer.write(", as: UTF8.self))");
                }
                Some(Type::Primitive(radix_types::Primitive::String)) => {
                    writer.write("throw FaberRuntimeError.error(");
                    generate_expr(codegen, value, writer)?;
                    writer.write(")");
                }
                Some(Type::BoundedString { .. }) => {
                    writer.write("throw FaberRuntimeError.value(");
                    bounded_string::write_storage(codegen, value, writer)?;
                    writer.write(")");
                }
                Some(Type::Struct(_) | Type::Enum(_) | Type::Interface(_)) | None => {
                    writer.write("throw ");
                    generate_expr(codegen, value, writer)?;
                }
                Some(_) => {
                    writer.write("throw FaberRuntimeError.value(");
                    if let Some(swift_ty) = value
                        .ty
                        .and_then(|ty_id| crate::types::type_to_swift(codegen, ty_id).ok())
                    {
                        writer.write("(");
                        generate_expr(codegen, value, writer)?;
                        writer.write(" as ");
                        writer.write(&swift_ty);
                        writer.write(")");
                    } else {
                        generate_expr(codegen, value, writer)?;
                    }
                    writer.write(")");
                }
            }
        }
        _ => return Err(unsupported_expr(expr)),
    }
    Ok(())
}

/// Emit the late expression constructs.
fn generate_slot_expr_late(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::CallDefault { body, default, .. } => {
            // The trap body's trailing failable expression yields the default
            // on failure through its `⇥` channel; `mori` stays fatal, which
            // Swift's `try?` never catches. Setting `in_call_default` suppresses
            // redundant inner `try` / `try?` / `faberTryBang` markers under
            // this outer `try?` (while preserving any outer default frame).
            let Some(tail) = call_default_tail(body) else {
                return Err(unsupported_expr(expr));
            };
            writer.write("((try? ");
            let prev = codegen.in_call_default.replace(true);
            let body_result = generate_expr(codegen, tail, writer);
            codegen.in_call_default.set(prev);
            body_result?;
            writer.write(") ?? ");
            generate_expr(codegen, default, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Handled { body, catch } => {
            control::generate_handled_expr(codegen, body, catch, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::decimal_store_applies(codegen, source, *target) => {
            exact::generate_decimal_store(codegen, source, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::implicit_store_applies(codegen, source, *target) => {
            exact::generate_implicit_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::float_store_applies(codegen, source, *target) => {
            exact::generate_float_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: Some(route),
            source,
            recovery,
            ..
        } => {
            conversion_route::generate_conversio_route_expr(
                codegen,
                source,
                route,
                recovery.as_deref(),
                expr,
                writer,
            )?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target,
            params,
            recovery,
            ..
        } => {
            control::generate_conversio_expr(
                codegen,
                source,
                target,
                params,
                recovery.as_deref(),
                writer,
            )?;
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            option::generate_optional_chain_expr(codegen, object, chain, expr.ty, writer)?;
        }
        HirExpressionKind::NonNull(object, chain) => {
            option::generate_non_null_expr(codegen, object, chain, writer)?;
        }

        HirExpressionKind::Assert(cond, message) => {
            // A failed `adfirma` aborts with its message (or "assertion
            // failed"): the runner's assert keeps earlier stdout and writes
            // the `abort:` line itself, so Swift's `assert` (debug-only,
            // differently worded) is not the carrier.
            codegen.uses_trap_helpers.set(true);
            writer.write("if !(");
            generate_expr(codegen, cond, writer)?;
            writer.write(") { faberAbort(");
            match message {
                Some(msg) => {
                    write_string_describing(codegen, msg, writer)?;
                }
                None => writer.write("\"assertion failed\""),
            }
            writer.write(") }");
        }

        HirExpressionKind::FormatCall(template, args) => {
            literal::generate_scriptum_expr(codegen, *template, args, writer)?;
        }

        HirExpressionKind::Format { value, spec } => {
            crate::format_value::generate_format_expr(codegen, value, *spec, writer)?;
        }

        _ => return Err(unsupported_expr(expr)),
    }
    Ok(())
}

/// Emit the last expression constructs.
fn generate_slot_expr_last(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => {
            // `b ← copy c`: a genus value, bare or applied generic, is
            // rebuilt into a fresh instance, preserving aliases within its
            // supported nested class graph.
            let mut ty = inner.ty;
            while let Some(id) = ty {
                match codegen.types.get(id) {
                    Type::Alias(_, next) | Type::Ref(_, next) => ty = Some(*next),
                    _ => break,
                }
            }
            match ty.map(|id| (id, codegen.types.get(id))) {
                Some((_, Type::Tensor(element, _))) => {
                    // Tensor cells with value carriers can share Swift's array buffer until
                    // the first write; the backing tensor handle itself must be distinct.
                    if !matches!(
                        codegen.ty(*element),
                        Type::Primitive(
                            Primitive::Bool
                                | Primitive::Float
                                | Primitive::Int
                                | Primitive::Signed
                                | Primitive::Unsigned
                                | Primitive::Ascii
                                | Primitive::String
                                | Primitive::Instant
                        ) | Type::SizedNumeric(..)
                            | Type::Bits(_)
                    ) {
                        return Err(crate::types::not_yet(
                            "copy of a tensor with non-scalar elements",
                        ));
                    }
                    writer.write("(");
                    generate_expr(codegen, inner, writer)?;
                    writer.write(").copied()");
                }
                Some((_, Type::Struct(def_id))) => {
                    collection::write_struct_duplicate(codegen, *def_id, inner, writer)?;
                }
                Some((applied, Type::Applied(base, _))) => {
                    if let Type::Struct(def_id) = codegen.types.get(*base) {
                        collection::write_applied_struct_duplicate(
                            codegen, *def_id, applied, inner, writer,
                        )?;
                    } else {
                        generate_expr(codegen, inner, writer)?;
                    }
                }
                Some((id, _)) if collection::type_holds_class_instance(codegen, id, 0) => {
                    collection::write_value_duplicate(codegen, id, inner, writer)?;
                }
                _ => generate_expr(codegen, inner, writer)?,
            }
        }
        HirExpressionKind::Marked { marker, .. } => {
            return Err(CodegenError::not_yet(
                format!(
                    "value-side `{marker:?}` marker is only supported as `copy` on an assignment"
                ),
                vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
            ));
        }

        HirExpressionKind::ReadLine => {
            // `read` consumes all of stdin to EOF and keeps every newline,
            // including the last; immediate EOF is `none`. `FileHandle` needs
            // Foundation, which `needs` marks for this arm.
            writer.write(
                "({ () -> String? in let data = FileHandle.standardInput.readDataToEndOfFile(); return data.isEmpty ? nil : String(decoding: data, as: UTF8.self) })()",
            );
        }

        HirExpressionKind::Panic(value) => {
            // `mori`: the explicit program abort keeps its own `abort: <text>`
            // stderr line (the trap contract), never Swift's fatal-error trap.
            codegen.uses_trap_helpers.set(true);
            writer.write("faberAbort(");
            write_string_describing(codegen, value, writer)?;
            writer.write(")");
        }

        HirExpressionKind::ForRange { .. } => {
            // NR-5 (nary-range-walk): explicit fail-closed row
            // (enum-consumer law). Well-formed programs never produce
            // `IteraRange` on any route: a comma head lowers to nested
            // `Itera`, a multi-source range clause is refused in lowering,
            // and a one-range multi-binder shape fails typecheck. The arm
            // stays so the refusal keeps its name and the generic
            // not-implemented wildcard below never owns this variant.
            return Err(CodegenError::not_yet(
                "range-product itera expressions are not yet lowered for the Swift target"
                    .to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_range_product_unsupported",
                )],
            ));
        }
        HirExpressionKind::TypeCheck {
            positive, expr, ty, ..
        } => {
            typecheck::generate_type_check_expr(codegen, *positive, expr, *ty, writer)?;
        }
        HirExpressionKind::Error => {
            return Err(CodegenError {
                message: "cannot emit Swift for error expression".to_owned(),
                args: Vec::new(),
            });
        }
        HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
            let ret_ty = ret_ty.or_else(|| {
                let Type::Func(sig) = codegen
                    .types
                    .get(codegen.types.peel_access_marker(expr.ty?).1)
                else {
                    return None;
                };
                (codegen.types.is_ref_view(sig.ret) && bounded_string::is_bounded(codegen, sig.ret))
                    .then_some(sig.ret)
            });
            let saved_carried = codegen.replace_carried_step(None);
            let result = collection::generate_closure_expr(
                codegen, params, ret_ty, *err_ty, expr.ty, body, writer,
            );
            codegen.replace_carried_step(saved_carried);
            result?;
        }
        HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_) => {
            return Err(radix_codegen_shared::shaped_conversion_target_unsupported_named("swift"));
        }
        HirExpressionKind::ShapedCompare(_) => {
            return Err(radix_codegen_shared::shaped_compare_target_unsupported_named("swift"));
        }
        HirExpressionKind::Sort {
            direction,
            source_mode,
            source,
            binding,
            body,
            ..
        } => {
            sort::generate_sort_expr(
                codegen,
                expr,
                *direction,
                *source_mode,
                source,
                binding.as_ref(),
                body.as_ref(),
                writer,
            )?;
        }
        _ => {
            return Err(unsupported_expr(expr));
        }
    }
    Ok(())
}

/// Emit an expression used as a method-call receiver, field object, or index
/// object. Null-check narrowing refines a binding's HIR type to its
/// non-null core `T` without changing the Swift storage (`T?`), so a narrowed
/// binding used as a receiver/object must be force-unwrapped before the
/// member/index access. Fires only for a `Path` binding whose declared type
/// is Option-shaped and whose use-site type is non-option — the narrowed-use
/// mismatch is the only reachable case (typecheck rejects nullable receivers
/// outside a narrowed block). Swift's source-level `!.` remains unsupported;
/// this is the backend-emitted unwrap for a binding the null check already
/// proved non-nil.
pub(super) fn generate_narrowed_use_expr(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The unwrap itself lives at the Path read ([`generate_slot_expr`]); this
    // entry point marks the semantic narrowed use.
    generate_expr(codegen, expr, writer)
}

/// True when `expr` is a `Path` binding whose declared Swift type is
/// Option-shaped (`T?`) but whose use-site HIR type is its non-null core —
/// the codegen signature of a null-check-narrowed use.
fn narrowed_use_requires_unwrap(codegen: &super::SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Path(def_id) = &expr.kind else {
        return false;
    };
    let use_site_is_non_option = expr
        .ty
        .is_some_and(|ty| !is_swift_optional_type(codegen, ty));
    let storage_is_option = codegen.is_optional_binding(*def_id)
        || codegen
            .binding_type(*def_id)
            .is_some_and(|ty| is_swift_optional_type(codegen, ty));
    use_site_is_non_option && storage_is_option
}

/// Whether `object.field` declares optional Swift storage (`T?`).
pub(super) fn field_storage_is_optional(
    codegen: &super::SwiftCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
) -> bool {
    let Some(mut ty) = object.ty else {
        return false;
    };
    loop {
        ty = codegen.types.peel_access_marker(ty).1;
        match codegen.ty(ty) {
            Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Option(inner)
            | Type::Applied(inner, _) => ty = *inner,
            Type::Struct(def_id) => {
                return codegen
                    .struct_instance_fields(*def_id)
                    .is_some_and(|fields| {
                        fields.iter().any(|(name, field_ty, sponte)| {
                            *name == field
                                && (*sponte || is_swift_optional_type(codegen, *field_ty))
                        })
                    });
            }
            Type::Record(fields) => {
                return fields
                    .get(&field)
                    .is_some_and(|field_ty| is_swift_optional_type(codegen, *field_ty));
            }
            Type::Enum(def_id) => {
                return codegen
                    .commune_field(*def_id, field)
                    .is_some_and(|field_ty| is_swift_optional_type(codegen, field_ty));
            }
            _ => return false,
        }
    }
}

/// True when a `Field` expression accesses an optional struct/record/commune
/// member (`T?`) whose use-site HIR type was narrowed to non-optional `T`
/// (e.g. inside `if x.field ≢ null { ... }`).
pub(super) fn field_narrowed_use_requires_unwrap(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    field: radix_lexer::Symbol,
) -> bool {
    let use_site_is_non_option = expr
        .ty
        .is_some_and(|ty| !is_swift_optional_type(codegen, ty));
    use_site_is_non_option && field_storage_is_optional(codegen, object, field)
}

/// Whether `expr` as emitted in Swift actually has a Swift `Optional` (`T?`)
/// type. An `OptionalChain` on a non-optional chain (or a `Call` through one)
/// is typed `Option<T>` in HIR but emitted as plain `T` in Swift unless a link
/// is nullable.
pub(super) fn expr_is_swift_optional(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
) -> bool {
    match &expr.kind {
        HirExpressionKind::OptionalChain(object, chain) => {
            option::optional_chain_produces_swift_optional(codegen, object, chain)
                || expr_has_nested_optional_type(codegen, expr.ty)
        }
        HirExpressionKind::Call(callee, ..)
            if matches!(callee.kind, HirExpressionKind::OptionalChain(..)) =>
        {
            expr_is_swift_optional(codegen, callee)
                || callee_return_is_swift_optional(codegen, callee)
                || expr_has_nested_optional_type(codegen, expr.ty)
        }
        _ => expr
            .ty
            .is_some_and(|ty| is_swift_optional_type(codegen, ty)),
    }
}

/// Whether `callee.ty` (peeling `Option`/`Ref`/`Alias`) is a `Func` whose
/// return type is Swift-optional.
fn callee_return_is_swift_optional(
    codegen: &super::SwiftCodegen<'_>,
    callee: &HirExpression,
) -> bool {
    let Some(mut ty) = callee.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Option(next) | Type::Ref(_, next) | Type::Alias(_, next) => ty = *next,
            Type::Func(sig) => return is_swift_optional_type(codegen, sig.ret),
            _ => return false,
        }
    }
}

/// Whether `ty` is `Option<inner>` where `inner` is itself Swift-optional.
fn expr_has_nested_optional_type(
    codegen: &super::SwiftCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> bool {
    ty.is_some_and(|id| match codegen.types.get(id) {
        Type::Option(inner) => is_swift_optional_type(codegen, *inner),
        _ => false,
    })
}

/// Does the expression perform a function call (potentially effectful)?
///
/// Used by the `↤` (`ConversioAssign`) arm to decide whether a destination's
/// receiver/index components must be bound to a temp so they are evaluated
/// exactly once. Place expressions are paths, index accesses, and field
/// accesses, so only the call-bearing leaves and the composite place shapes
/// (plus binary/unary index arithmetic and type ascriptions around them) are
/// walked — a call is always treated as effectful because purity is not
/// visible at this level.
fn is_effectful(expr: &HirExpression) -> bool {
    match &expr.kind {
        // A copy-into writes existing storage; treating it as pure
        // could let the call-bearing chain be dropped.
        HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..)
        | HirExpressionKind::CopyInto { .. } => true,
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            is_effectful(lhs) || is_effectful(rhs)
        }
        HirExpressionKind::Unary(_, operand) => is_effectful(operand),
        HirExpressionKind::Index(object, index) => is_effectful(object) || is_effectful(index),
        HirExpressionKind::Field(object, _) => is_effectful(object),
        HirExpressionKind::OptionalChain(object, chain) => match chain {
            HirOptionalChainKind::Member(_) => is_effectful(object),
            HirOptionalChainKind::Index(index) => is_effectful(object) || is_effectful(index),
            HirOptionalChainKind::Call(_) => true,
        },
        HirExpressionKind::Ascribe { source, .. } => is_effectful(source),
        // A none-valued conditional is rendered as the constant none token
        // unless this reports an effect. The selected arm, and the condition,
        // still have to run; the other arm must not.
        HirExpressionKind::If {
            cond,
            then_block,
            else_block,
            then_catch,
        } => {
            is_effectful(cond)
                || block_is_effectful(then_block)
                || else_block.as_ref().is_some_and(block_is_effectful)
                || then_catch
                    .as_ref()
                    .is_some_and(|catch| block_is_effectful(&catch.body))
        }
        HirExpressionKind::Block(block) => block_is_effectful(block),
        _ => false,
    }
}

/// Whether a block evaluates a call or another effect [`is_effectful`] sees.
fn block_is_effectful(block: &HirBlock) -> bool {
    block.statements.iter().any(statement_is_effectful)
        || block.expr.as_deref().is_some_and(is_effectful)
}

fn statement_is_effectful(statement: &HirStatement) -> bool {
    match &statement.kind {
        HirStatementKind::Expr(expr) => is_effectful(expr),
        HirStatementKind::Local(local) => local.init.as_ref().is_some_and(is_effectful),
        HirStatementKind::IncDec(_) => true,
        _ => false,
    }
}

/// Binding inside the tuple display closure (underscore convention of the
/// other compiler temps).
const TUPLE_SHOW_TEMP: &str = "_fabshow";

/// The element type of a `cursor<T>` value, peeling transparent aliases and references.
pub(super) fn cursor_element_type(
    codegen: &super::SwiftCodegen<'_>,
    mut ty: TypeId,
) -> Option<TypeId> {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Cursor(item) => return Some(*item),
            _ => return None,
        }
    }
}

fn is_ascii_value_type(codegen: &super::SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    ty = codegen.types.peel_access_marker(ty).1;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => return true,
            _ => return false,
        }
    }
}

/// The Swift carrier of an ascii-producing expression is `[UInt8]`, even
/// when HIR gives a range or concatenation the ordinary list type. Preserve
/// the source text display by recognizing those operations from their ascii
/// operands as well as from their result type.
fn is_ascii_value_expr(codegen: &super::SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if expr.ty.is_some_and(|ty| is_ascii_value_type(codegen, ty)) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Index(receiver, index) => {
            matches!(index.kind, HirExpressionKind::Range { .. })
                && receiver
                    .ty
                    .is_some_and(|ty| is_ascii_value_type(codegen, ty))
        }
        HirExpressionKind::Binary(radix_hir::HirBinOp::Add, lhs, rhs) => {
            is_ascii_value_expr(codegen, lhs) && is_ascii_value_expr(codegen, rhs)
        }
        _ => false,
    }
}

/// Emit a scribe argument, converting Faber values to their Swift print form.
///
/// Handles optional values (`Type::Option`) by unwrapping and printing
/// `nihil` when absent, Faber booleans as `verum`/`falsum`, `nihil` as
/// `"nihil"`, and Ascii byte arrays as UTF-8 strings. When `as_string` is
/// Emit a Swift `String` expression for `expr`, routing structural records
/// that declare a `description` field (and generic type parameters when such
/// a record exists in the module) through `__FaberRecordDescribable`.
pub(super) fn write_string_describing(
    codegen: &super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(method) = expr
        .ty
        .and_then(|ty| crate::types::record_description_method_for_type(codegen, ty))
    {
        writer.write("(");
        generate_expr(codegen, expr, writer)?;
        writer.write(").");
        writer.write(&method);
        writer.write("()");
    } else if expr
        .ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Param(_)))
        && codegen.has_description_field_record()
    {
        writer.write(&format!(
            "({{ (v: Any) -> String in if let d = v as? __FaberRecordDescribable {{ return d.{}() }}; return String(describing: v) }})(",
            codegen.record_describable_method()
        ));
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
    } else {
        writer.write("String(describing: ");
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// set, plain values are wrapped in `String(describing:)` (used by `mone`).
pub(super) fn write_scribe_arg_value(
    codegen: &super::SwiftCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
    as_string: bool,
) -> Result<(), CodegenError> {
    let peeled_ty = arg.ty.map(|ty| peel_transparent_type(codegen, ty));
    let is_optional = arg
        .ty
        .is_some_and(|ty| optional_payload(codegen, ty).is_some());
    let is_nil = is_nil_literal_expr(arg)
        || peeled_ty
            .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Primitive(Primitive::None)));
    let is_bool = peeled_ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Primitive(Primitive::Bool)));
    let is_ascii = is_ascii_value_expr(codegen, arg);
    let is_json = arg.ty.is_some_and(|ty| is_json_type(codegen, ty));
    let intervallum_ty = arg
        .ty
        .filter(|ty| control::is_intervallum_type(codegen, *ty));
    // D2.8: a `list` shows each element as a composite member when Swift's
    // own element description differs (chars, ascii, booleans, options).
    // A `tabula` always does: Swift prints `["k": v]`, Faber `{"k": v}`.
    // A tensor always does too: its native description names the carrier,
    // whereas Faber shows the flat row-major elements.
    let member_list = peeled_ty.filter(|ty| {
        collection::is_tensor_type(codegen, *ty)
            || matches!(codegen.types.get(*ty), Type::Vector(..) | Type::Matrix(..))
            || matches!(
                codegen.ty(codegen.types.peel_access_marker(*ty).1),
                Type::BoundedBytes { .. }
            )
            || (matches!(
                codegen.types.get(*ty),
                Type::Map(..)
                    | Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
                    | Type::Set(_)
            ) && crate::show::needs_member_show(codegen, *ty))
    });
    // A tuple prints as `iuncta [a, b]`; its operand is bound once because the
    // member show reads each position off it.
    let tuple_ty = peeled_ty.filter(|ty| matches!(codegen.types.get(*ty), Type::Tuple(_)));

    if is_json {
        writer.write("faberJSONShow(");
        generate_expr(codegen, arg, writer)?;
        writer.write(")");
    } else if decimal::is_decimal(codegen, arg) {
        // D2.6: a decimal prints in its shortest form; an unstored
        // computation shows its exact value.
        decimal::write_display(codegen, arg, writer)?;
    } else if is_decimal_lista(codegen, arg) {
        writer.write("faberDecFmtList(");
        generate_expr(codegen, arg, writer)?;
        writer.write(")");
    } else if let Some(ty) = intervallum_ty {
        control::write_swift_intervallum_display(codegen, arg, ty, writer)?;
    } else if let Some(item) = arg.ty.and_then(|ty| cursor_element_type(codegen, ty)) {
        // A cursor shows the elements it materializes, in list shape, so a
        // printed generator renders `[1, 2]` rather than its Swift carrier.
        let mut operand = CodeWriter::new();
        generate_expr(codegen, arg, &mut operand)?;
        let item = crate::show::show_member(codegen, "$0", item, false);
        writer.write(&format!(
            "(\"[\" + Array({}).map {{ {item} }}.joined(separator: \", \") + \"]\")",
            operand.finish()
        ));
    } else if let Some(ty) = tuple_ty {
        let mut operand = CodeWriter::new();
        generate_expr(codegen, arg, &mut operand)?;
        writer.write(&format!(
            "({{ let {TUPLE_SHOW_TEMP} = {}; return {} }})()",
            operand.finish(),
            crate::show::show_member(codegen, TUPLE_SHOW_TEMP, ty, false)
        ));
    } else if let Some(ty) = member_list {
        let mut operand = CodeWriter::new();
        generate_expr(codegen, arg, &mut operand)?;
        writer.write(&crate::show::show_member(
            codegen,
            &format!("({})", operand.finish()),
            ty,
            false,
        ));
    } else if let Some(product) = reduction::printed_product(codegen, arg) {
        // A proven wide product fold prints every digit of its exact value.
        reduction::generate_printed_product(codegen, &product, writer)?;
        if as_string {
            writer.write(".description");
        }
    } else if exact::is_exact_node(codegen, arg) {
        // An exact integer operation prints its exact value, which may lie
        // past its own type (`i64::MAX + 1` is 2^63).
        if exact::is_magnus_exact_operand(codegen, arg) {
            if as_string {
                writer.write("String(describing: ");
                exact::generate_magnus_exact_operand(codegen, arg, writer)?;
                writer.write(")");
            } else {
                exact::generate_magnus_exact_operand(codegen, arg, writer)?;
            }
        } else if as_string {
            writer.write("String(");
            exact::generate_exact_operand(codegen, arg, writer)?;
            writer.write(")");
        } else {
            exact::generate_exact_operand(codegen, arg, writer)?;
        }
    } else if inf::is_inf_expr(codegen, arg) {
        generate_expr(codegen, arg, writer)?;
        writer.write(".description");
    } else if is_optional {
        write_optional_scribe_arg(codegen, arg, writer)?;
    } else if is_nil {
        if is_effectful(arg) {
            let mut body = CodeWriter::new();
            generate_expr(codegen, arg, &mut body)?;
            let rendered = body.finish();
            let (has_try, has_await) = collection::swift_expr_escaping_effects(&rendered);
            let try_kw = if has_try { "try " } else { "" };
            let await_kw = if has_await { "await " } else { "" };
            let async_sig = if has_await { " async" } else { "" };
            let throws_sig = if has_try { " throws" } else { "" };
            let none = &codegen.display_tokens().none;
            writer.write(&format!(
                "({try_kw}{await_kw}({{ (){async_sig}{throws_sig} -> String in {rendered}; return \"{none}\" }})())"
            ));
        } else {
            writer.write(&format!("\"{}\"", codegen.display_tokens().none));
        }
    } else if is_bool {
        let tokens = codegen.display_tokens();
        writer.write("(");
        generate_expr(codegen, arg, writer)?;
        writer.write(&format!(" ? \"{}\" : \"{}\")", tokens.true_, tokens.false_));
    } else if let Some(ty) = arg
        .ty
        .filter(|ty| crate::bits::bits_width(codegen, *ty).is_some())
    {
        // A raw-bits value prints as hex at its full width.
        let mut operand = CodeWriter::new();
        generate_expr(codegen, arg, &mut operand)?;
        let shown = crate::bits::show_bits(codegen, &operand.finish(), ty).unwrap_or_default();
        writer.write(&shown);
    } else if is_ascii {
        writer.write("String(decoding: ");
        generate_expr(codegen, arg, writer)?;
        writer.write(", as: UTF8.self)");
    } else if let Some(ty) = arg
        .ty
        .filter(|ty| crate::float_display::is_float(codegen, *ty))
    {
        // A float prints `NaN` / `inf` and plain digits, as every target does.
        let mut operand = CodeWriter::new();
        generate_expr(codegen, arg, &mut operand)?;
        let shown =
            crate::float_display::show_float(codegen, &operand.finish(), ty).unwrap_or_default();
        writer.write(&shown);
    } else if as_string
        || arg
            .ty
            .and_then(|ty| crate::types::record_description_method_for_type(codegen, ty))
            .is_some()
        || (peeled_ty.is_some_and(|ty| matches!(codegen.types.get(ty), Type::Param(_)))
            && codegen.has_description_field_record())
    {
        write_string_describing(codegen, arg, writer)?;
    } else {
        generate_expr(codegen, arg, writer)?;
    }
    Ok(())
}

/// Emit an optional scribe argument: unwrap it, printing `nihil` when nil.
fn write_optional_scribe_arg(
    codegen: &super::SwiftCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_nil_literal_expr(arg) {
        writer.write(&format!("\"{}\"", codegen.display_tokens().none));
        return Ok(());
    }
    // Optional value: print unwrapped (`nihil` when nil) so Faber's
    // `∪ nihil` semantics survive Swift's Optional description. The
    // value is parenthesized so `.map` applies to the optional, not to
    // an inner member's type (e.g. `ae lia?.locus?.urbs` must map the
    // `String?`, not the `String`'s characters).
    let inner = arg.ty.and_then(|ty| optional_payload(codegen, ty));
    let peeled_inner = inner.map(|ty| peel_transparent_type(codegen, ty));
    let inner_is_bool = peeled_inner
        .is_some_and(|inner| matches!(codegen.types.get(inner), Type::Primitive(Primitive::Bool)));
    let inner_is_ascii = peeled_inner.is_some_and(|inner| is_ascii_value_type(codegen, inner));
    let inner_is_none = peeled_inner
        .is_some_and(|inner| matches!(codegen.types.get(inner), Type::Primitive(Primitive::None)));
    // Payloads whose Swift `String(describing:)` differs from Faber's
    // display route through `show_member` (decimals, floats, bits, tuples,
    // ranges, cursors, nested options, json, records with `description`,
    // and collections needing member display).
    let inner_uses_member_show = peeled_inner.is_some_and(|inner| {
        matches!(
            codegen.types.get(inner),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) || matches!(
            codegen.types.get(inner),
            Type::Tuple(_)
                | Type::Range(..)
                | Type::Cursor(_)
                | Type::BoundedBytes { .. }
                | Type::Primitive(Primitive::Json)
                | Type::Vector(..)
                | Type::Matrix(..)
        ) || optional_payload(codegen, inner).is_some()
            || crate::float_display::is_float(codegen, inner)
            || crate::types::record_description_method_for_type(codegen, inner).is_some()
            || (matches!(codegen.types.get(inner), Type::Param(_))
                && codegen.has_description_field_record())
            || crate::bits::bits_width(codegen, inner).is_some()
            || collection::is_tensor_type(codegen, inner)
            || (matches!(
                codegen.types.get(inner),
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Queue(_)
                    | Type::BoundedQueue { .. }
                    | Type::Stack(_)
                    | Type::BoundedStack { .. }
                    | Type::Set(_)
                    | Type::Map(..)
            ) && crate::show::needs_member_show(codegen, inner))
    });
    let tokens = codegen.display_tokens();
    let wrap_some = !expr_is_swift_optional(codegen, arg);
    writer.write(if wrap_some { "((Optional.some(" } else { "((" });
    generate_expr(codegen, arg, writer)?;
    writer.write(if wrap_some { "))" } else { ")" });
    if let (true, Some(inner)) = (inner_uses_member_show, peeled_inner) {
        let shown = crate::show::show_member(codegen, "$0", inner, false);
        writer.write(&format!(".map {{ {shown} }} ?? \"{}\")", tokens.none));
    } else if inner_is_bool {
        writer.write(&format!(
            ".map {{ $0 ? \"{}\" : \"{}\" }} ?? \"{}\")",
            tokens.true_, tokens.false_, tokens.none
        ));
    } else if inner_is_ascii {
        writer.write(&format!(
            ".map {{ String(decoding: $0, as: UTF8.self) }} ?? \"{}\")",
            tokens.none
        ));
    } else if inner_is_none {
        writer.write(&format!(
            ".map {{ _ in \"{}\" }} ?? \"{}\")",
            tokens.none, tokens.none
        ));
    } else {
        writer.write(&format!(
            ".map {{ String(describing: $0) }} ?? \"{}\")",
            tokens.none
        ));
    }
    Ok(())
}

/// Whether `print` and `§` show `arg` through [`write_scribe_arg_value`]
/// rather than as the bare Swift value: an option, `nihil`, a range, a
/// generator cursor, a decimal `list`, a `list` whose elements need the
/// member show (options, booleans, chars, ranges, cursors), or a `tabula`.
pub(super) fn shows_through_scribe_value(
    codegen: &super::SwiftCodegen<'_>,
    arg: &HirExpression,
) -> bool {
    if is_nil_literal_expr(arg) {
        return true;
    }
    if arg.ty.is_some_and(|ty| {
        crate::float_display::is_float(codegen, ty)
            || crate::bits::bits_width(codegen, ty).is_some()
            || collection::is_tensor_type(codegen, ty)
            || is_json_type(codegen, ty)
            || control::is_intervallum_type(codegen, ty)
            || cursor_element_type(codegen, ty).is_some()
            || optional_payload(codegen, ty).is_some()
    }) {
        return true;
    }
    match arg
        .ty
        .map(|ty| codegen.types.get(peel_transparent_type(codegen, ty)))
    {
        Some(
            Type::Primitive(Primitive::None)
            | Type::Matrix(..)
            | Type::Map(..)
            | Type::Tuple(_)
            | Type::BoundedBytes { .. },
        ) => true,
        Some(
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::Queue(elem)
            | Type::BoundedQueue { element: elem, .. }
            | Type::Stack(elem)
            | Type::BoundedStack { element: elem, .. }
            | Type::Set(elem)
            | Type::Vector(elem, _),
        ) => crate::show::needs_member_show(codegen, *elem),
        _ => false,
    }
}

/// Whether `expr` is a `list` of decimals (displays through the decimal list
/// renderer, since the element carriers do not know their scale).
fn is_decimal_lista(codegen: &super::SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match expr
        .ty
        .map(|ty| codegen.types.get(peel_transparent_type(codegen, ty)))
    {
        Some(Type::Array(elem)) => matches!(
            codegen.types.get(peel_transparent_type(codegen, *elem)),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ),
        _ => false,
    }
}

#[cfg(test)]
#[path = "copy_into_test.rs"]
mod copy_into_test;
