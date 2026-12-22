//! Structural `≡` / `≢` over values that hold a genus or a variant (need
//! 6254642d), and whole-value `≅` / `≇` over the same carriers.
//!
//! A Python class instance without `__eq__` compares by identity, and adding
//! `__eq__` would drop `__hash__` and break a genus used as a key. The
//! comparison is one emitted `_faber_eq` helper called at the `≡` site: own
//! fields in declaration order (instance `__dict__` order is `__init__` order),
//! recursing into nested instances, lists, tuples and dicts; `none` equals only
//! `none`; a scalar compares with `==`. Operands whose type holds no genus or
//! variant keep the plain operator, which is already structural in Python.

use crate::PythonCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirModule};
use radix_types::{Type, TypeId};

const HELPER: &[&str] = &[
    "def _faber_eq(a, b):",
    "    if a is None or b is None:",
    "        return a is None and b is None",
    "    if type(a).__name__ == \"_FaberTensor\" or type(b).__name__ == \"_FaberTensor\":",
    "        return type(a) is type(b) and a.shape == b.shape and len(a.data) == len(b.data) and all(_faber_eq(x, y) for x, y in zip(a.data, b.data))",
    "    if isinstance(a, (list, tuple)):",
    "        return (",
    "            isinstance(b, (list, tuple))",
    "            and len(a) == len(b)",
    "            and all(_faber_eq(x, y) for x, y in zip(a, b))",
    "        )",
    "    if isinstance(a, dict):",
    "        return (",
    "            isinstance(b, dict)",
    "            and len(a) == len(b)",
    "            and all(k in b and _faber_eq(v, b[k]) for k, v in a.items())",
    "        )",
    "    if hasattr(a, \"__dict__\") and not isinstance(a, type):",
    "        return (",
    "            type(a) is type(b)",
    "            and len(vars(a)) == len(vars(b))",
    "            and all(k in vars(b) and _faber_eq(v, vars(b)[k]) for k, v in vars(a).items())",
    "        )",
    "    return a == b",
];

/// Whether a value of `ty` holds a genus or a variant anywhere inside it.
fn holds_user_value(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match crate::arith::peel_type(codegen, ty) {
        Type::Struct(_) | Type::Enum(_) | Type::Tensor(_, _) => true,
        Type::Applied(base, _) => holds_user_value(codegen, *base),
        Type::Option(inner) | Type::Array(inner) => holds_user_value(codegen, *inner),
        Type::BoundedArray { element, .. } => holds_user_value(codegen, *element),
        Type::Tuple(elems) => elems.iter().any(|elem| holds_user_value(codegen, *elem)),
        Type::Map(_, value) | Type::Ledger(_, value) => holds_user_value(codegen, *value),
        _ => false,
    }
}

/// Whether `expr` is a value that holds a genus, a variant or a tensor, and so
/// compares structurally rather than by Python identity.
pub(crate) fn expr_holds_user_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| holds_user_value(codegen, ty))
}

/// The comparison's negation flag when `op` over `lhs`/`rhs` is a structural
/// equality of a genus-bearing value, else `None`.
pub(crate) fn classify(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<bool> {
    let negated = match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => true,
        _ => return None,
    };
    (expr_holds_user_value(codegen, lhs) || expr_holds_user_value(codegen, rhs)).then_some(negated)
}

/// Emit `_faber_eq(a, b)` or `(not _faber_eq(a, b))`.
pub(crate) fn write(
    codegen: &PythonCodegen<'_>,
    negated: bool,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), radix_codegen_shared::CodegenError> {
    writer.write(if negated {
        "(not _faber_eq("
    } else {
        "_faber_eq("
    });
    crate::expr::generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    crate::expr::generate_expr(codegen, rhs, writer)?;
    writer.write(if negated { "))" } else { ")" });
    Ok(())
}

/// Whether the unit contains a structural comparison, which needs the helper.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
                && classify(self.codegen, *op, lhs, rhs).is_some()
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// Emit the `_faber_eq` helper when the unit uses it.
pub(crate) fn write_helper(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }
    for line in HELPER {
        writer.writeln(line);
    }
    writer.newline();
}
