//! Rust carrier for the ordering contract (DECISIONS D1.4).
//!
//! Norma's `Orderable<T>` is compiler-supplied, so Rust never names it. A
//! bound `T implet Orderable<T>` becomes `T: FaberOrd`, a call through that
//! bound becomes `FaberOrd::faber_cmp(&a, &b)`, and tuple glyphs compare
//! through the same trait. The trait is generated into the module with impls
//! for every built-in that conforms, for tuples of conforming elements, and
//! for each genus whose `implet` clause names the contract (its own
//! `compare` supplies the order).
//!
//! `fractus` uses `total_cmp` (IEEE 754 totalOrder, operator default F2);
//! `String` compares by UTF-8 bytes, which is code-point order (D1.6).

use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirExpression, HirModule};
use radix_types::{Type, TypeTable};

/// The generated trait every ordering witness implements.
pub(crate) const FABER_ORD_TRAIT: &str = "FaberOrd";

/// Its one method.
pub(crate) const FABER_ORD_METHOD: &str = "faber_cmp";

/// Largest tuple arity (`iuncta` allows 16 elements).
const MAX_TUPLE_ARITY: usize = 16;

/// Whether the module needs the `FaberOrd` carrier.
pub(crate) fn module_needs_faber_ord(hir: &HirModule, types: &TypeTable) -> bool {
    if types.ordering_contract.is_some() {
        return true;
    }
    let mut finder = TupleOrderFinder {
        types,
        found: false,
    };
    radix_hir::visit::walk_program(&mut finder, hir);
    finder.found
}

struct TupleOrderFinder<'a> {
    types: &'a TypeTable,
    found: bool,
}

impl radix_hir::visit::HirVisitor for TupleOrderFinder<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let radix_hir::HirExpressionKind::Binary(op, lhs, _) = &expr.kind
            && is_tuple_order(self.types, *op, lhs)
        {
            self.found = true;
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

/// Whether `op` orders two tuples.
pub(crate) fn is_tuple_order(
    types: &TypeTable,
    op: radix_hir::HirBinOp,
    lhs: &HirExpression,
) -> bool {
    use radix_hir::HirBinOp;
    matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && lhs
        .ty
        .is_some_and(|ty| matches!(types.get(types.peel_access_marker(ty).1), Type::Tuple(_)))
}

/// Whether `receiver.method(…)` is `compare` through an ordering bound on a
/// type parameter.
pub(crate) fn is_ordering_bound_call(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    types.ordering_contract.is_some()
        && codegen.resolve_symbol(method) == radix_types::ordering::ORDERING_METHOD
        && receiver
            .ty
            .is_some_and(|ty| matches!(types.get(types.peel_access_marker(ty).1), Type::Param(_)))
}

/// Emit the trait, the built-in impls, and one impl per conforming genus.
///
/// `with_runtime` says whether the module already depends on the `faber`
/// runtime crate, which carries `faber::Instans`.
pub(crate) fn generate_faber_ord(
    codegen: &RustCodegen<'_>,
    with_runtime: bool,
    writer: &mut CodeWriter,
) {
    writer.writeln("/// Ordering contract carrier (D1.4): negative, zero, or positive.");
    writer.writeln(&format!("pub trait {FABER_ORD_TRAIT} {{"));
    writer.indented(|writer| {
        writer.writeln(&format!(
            "fn {FABER_ORD_METHOD}(&self, other: &Self) -> i64;"
        ));
    });
    writer.writeln("}");
    for int in ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"] {
        write_impl(writer, int, "self.cmp(other) as i64");
    }
    for float in ["f32", "f64"] {
        write_impl(writer, float, "self.total_cmp(other) as i64");
    }
    write_impl(writer, "String", "self.as_str().cmp(other.as_str()) as i64");
    write_impl(writer, "&str", "(*self).cmp(*other) as i64");
    if with_runtime {
        write_impl(writer, "faber::Instans", "self.cmp(other) as i64");
    }
    write_tuple_impls(writer);
    for genus in codegen.heritage().ordering_generic_defs() {
        let name = codegen.resolve_def(genus).to_owned();
        write_impl(writer, &name, "self.compare(other.clone())");
    }
}

fn write_impl(writer: &mut CodeWriter, ty: &str, body: &str) {
    writer.writeln(&format!("impl {FABER_ORD_TRAIT} for {ty} {{"));
    writer.indented(|writer| {
        writer.writeln(&format!(
            "fn {FABER_ORD_METHOD}(&self, other: &Self) -> i64 {{ {body} }}"
        ));
    });
    writer.writeln("}");
}

/// Lexicographic impls for tuple arities 1 through 16.
fn write_tuple_impls(writer: &mut CodeWriter) {
    for arity in 1..=MAX_TUPLE_ARITY {
        let params: Vec<String> = (0..arity).map(|i| format!("A{i}")).collect();
        let bounds: Vec<String> = params
            .iter()
            .map(|p| format!("{p}: {FABER_ORD_TRAIT}"))
            .collect();
        let tuple = if arity == 1 {
            "(A0,)".to_owned()
        } else {
            format!("({})", params.join(", "))
        };
        writer.writeln(&format!(
            "impl<{}> {FABER_ORD_TRAIT} for {tuple} {{",
            bounds.join(", ")
        ));
        writer.indented(|writer| {
            writer.writeln(&format!(
                "fn {FABER_ORD_METHOD}(&self, other: &Self) -> i64 {{"
            ));
            writer.indented(|writer| {
                for i in 0..arity {
                    writer.writeln(&format!(
                        "let c = self.{i}.{FABER_ORD_METHOD}(&other.{i}); if c != 0 {{ return c; }}"
                    ));
                }
                writer.writeln("0");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    }
}
