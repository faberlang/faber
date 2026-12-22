//! The failable positional read `c.at(i)` (la `apud`) over a list, text or
//! tabula, and the bare tabula subscript (need 65f5bb07).
//!
//! An out-of-range index or a missing key raises `FaberError` carrying the
//! runner's report text, so a `fac`/`cape` handler, a `⇥` channel and an
//! unhandled failure take it through the same exception carrier a failed
//! conversion uses. The bare bracket read of a tabula has no failable form, so
//! it raises the runner's `map missing key` trap as a `FaberTrap` (the
//! runner's `Index` on a map is an internal failure, not an error-channel
//! miss). A bounded text or bytes receiver is not lowered, so it stays
//! refused by name.

use crate::PythonCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_intrinsics::IntrinsicId;
use radix_lexer::Symbol;
use radix_types::{Primitive, Type};

/// Which receiver an `at` read is over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AtRead {
    /// A list or a text: lowered to the `_faber_at` helper.
    Sequence,
    /// A tabula: lowered to the `_faber_at_map` helper.
    Map,
    /// A receiver kind this target does not lower: refused by name.
    Unsupported,
}

/// The support functions a unit's `at` reads and tabula subscripts call.
#[derive(Clone, Copy, Default)]
pub(crate) struct AtUses {
    /// A list/text `apud`: needs `_faber_at` and `FaberError`.
    pub(crate) sequence: bool,
    /// A tabula `apud`: needs `_faber_at_map` and `FaberError`.
    pub(crate) map_at: bool,
    /// A tabula bracket read: needs `_faber_map_read` (a `KeyError` trap).
    pub(crate) map_index: bool,
}

impl AtUses {
    /// Whether the `FaberError` class must be emitted for this unit.
    pub(crate) fn needs_faber_error(self) -> bool {
        self.sequence || self.map_at
    }

    /// Whether the `FaberTrap` class must be emitted for this unit: the bare
    /// tabula subscript read raises the runner's missing-key trap.
    pub(crate) fn needs_faber_trap(self) -> bool {
        self.map_index
    }
}

/// The helper list/text and tabula `apud` receivers share; a Python `str`
/// indexes by code point, which is the runner's text index. A tabula key has
/// no order, so the map twin only checks presence.
const HELPER: &[&str] = &[
    "def _faber_at(xs, i):",
    "    if i < 0 or i >= len(xs):",
    "        raise FaberError(\"at: index out of range or key missing\")",
    "    return xs[i]",
];

const MAP_HELPER: &[&str] = &[
    "def _faber_at_map(m, k):",
    "    if k not in m:",
    "        raise FaberError(\"at: index out of range or key missing\")",
    "    return m[k]",
];

/// The runner's bare tabula subscript traps with `map missing key`
/// (`radix-mir-interpreter` `collection_index`); the Python twin raises it as
/// a `FaberTrap` — the shared carrier, outside `cape` and `FaberError`.
const MAP_INDEX_HELPER: &[&str] = &[
    "def _faber_map_read(m, k):",
    "    if k not in m:",
    "        raise FaberTrap(\"map missing key\", {trap_class})",
    "    return m[k]",
];

/// The `at` read kind of `name` on `recv`, when it is one.
pub(crate) fn classify(
    codegen: &PythonCodegen<'_>,
    name: Symbol,
    recv: &HirExpression,
) -> Option<AtRead> {
    if crate::intrinsic::canonical_id(codegen.resolve_symbol(name)) != Some(IntrinsicId::At) {
        return None;
    }
    match crate::arith::peel_type(codegen, recv.ty?) {
        Type::Array(_)
        | Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Some(AtRead::Sequence),
        Type::Map(_, _) => Some(AtRead::Map),
        Type::BoundedArray { .. }
        | Type::BoundedBytes { .. }
        | Type::Primitive(Primitive::Bytes) => Some(AtRead::Unsupported),
        _ => None,
    }
}

/// Emit the `apud` read over a list or text: `_faber_at(recv, index)`.
pub(crate) fn write(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_helper_call(codegen, "_faber_at", recv, index, writer)
}

/// Emit the `apud` read over a tabula: `_faber_at_map(recv, key)`.
pub(crate) fn write_map(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_helper_call(codegen, "_faber_at_map", recv, index, writer)
}

fn write_helper_call(
    codegen: &PythonCodegen<'_>,
    helper: &str,
    recv: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(helper);
    writer.write("(");
    crate::expr::generate_expr(codegen, recv, writer)?;
    writer.write(", ");
    crate::expr::generate_expr(codegen, index, writer)?;
    writer.write(")");
    Ok(())
}

/// Which `at`/subscript helpers the unit needs.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> AtUses {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: AtUses,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::MethodCall(recv, name, _, args, _) if args.len() == 1 => {
                    match classify(self.codegen, *name, recv) {
                        Some(AtRead::Sequence) => self.uses.sequence = true,
                        Some(AtRead::Map) => self.uses.map_at = true,
                        Some(AtRead::Unsupported) | None => {}
                    }
                }
                HirExpressionKind::Index(recv, _)
                    if crate::expr::is_map_expr(self.codegen, recv) =>
                {
                    self.uses.map_index = true;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: AtUses::default(),
    };
    finder.visit_program(hir);
    finder.uses
}

/// Emit the helpers `uses` selects.
pub(crate) fn write_helper(writer: &mut CodeWriter, uses: AtUses) {
    if uses.sequence {
        for line in HELPER {
            writer.writeln(line);
        }
        writer.newline();
    }
    if uses.map_at {
        for line in MAP_HELPER {
            writer.writeln(line);
        }
        writer.newline();
    }
    if uses.map_index {
        for line in MAP_INDEX_HELPER {
            writer.writeln(&line.replace(
                "{trap_class}",
                &crate::trap::program_logic_class().to_string(),
            ));
        }
        writer.newline();
    }
}
