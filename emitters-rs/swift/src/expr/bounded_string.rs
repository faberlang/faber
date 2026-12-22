//! Swift `String` can store a short payload inline, so forwarding a plain
//! `String` is not always a zero-copy view. Bounded text has immutable shared
//! storage; an update to its owning place replaces that storage.

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{Primitive, Type, TypeId};

use crate::SwiftCodegen;

pub(crate) const SUPPORT: &str = r#"public final class FaberBoundedString: Hashable, CustomStringConvertible, Sendable {
    public let text: String
    public init(_ text: String) { self.text = text }
    public var description: String { text }
    public static func == (lhs: FaberBoundedString, rhs: FaberBoundedString) -> Bool { lhs.text == rhs.text }
    public func hash(into hasher: inout Hasher) { hasher.combine(text) }
    static func store(_ text: String) -> FaberBoundedString { FaberBoundedString(text) }
    static func store(_ storage: FaberBoundedString) -> FaberBoundedString { storage }
    static func read(_ text: String) -> String { text }
    static func read(_ storage: FaberBoundedString) -> String { storage.text }
}"#;

pub(crate) fn is_bounded(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(codegen.types.peel_access_marker(ty).1),
        Type::BoundedString { .. }
    )
}

pub(super) fn is_text(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(codegen.types.peel_access_marker(ty).1),
        Type::Primitive(Primitive::String)
    )
}

pub(crate) fn is_bounded_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_bounded(codegen, ty)) || is_storage_path(codegen, expr)
}

fn is_storage_path(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Path(def) if codegen.binding_type(def).is_some_and(|ty| is_bounded(codegen, ty)))
}

pub(super) fn write_storage(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_storage_path(codegen, expr) {
        return super::generate_slot_expr(codegen, expr, writer);
    }
    // A value expression can produce either native text (e.g. a literal)
    // or existing storage (e.g. a projection or call). Only the former
    // allocates; the overload for an existing carrier forwards its identity.
    writer.write("FaberBoundedString.store(");
    if super::is_ascii_carrier(codegen, expr) {
        writer.write("String(decoding: ");
        super::generate_operand(codegen, expr, writer)?;
        writer.write(", as: UTF8.self)");
    } else {
        super::generate_operand(codegen, expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Most values are emitted as operands. Bounded string destinations instead
/// need the storage carrier, not the native string read from it.
pub(crate) fn write_typed_value(
    codegen: &SwiftCodegen<'_>,
    value: &HirExpression,
    ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if ty.is_some_and(|ty| is_bounded(codegen, ty)) {
        crate::expr::generate_expr_for_dest(codegen, value, ty, writer)
    } else {
        super::generate_expr(codegen, value, writer)
    }
}
