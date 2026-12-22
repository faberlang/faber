//! Elementwise list operators (the `lista` lift).
//!
//! `+ - * / % ÷` between a list and a scalar, `+ -` `⊙ ⊘` `÷` between two
//! lists, unary `-` (and `not` over a `lista<bivalens>`), and the per-element
//! ordering comparisons `≺ ≻ ≼ ≽` lower as comprehensions over the Python list
//! carrier, following the MIR runner row for row: `/` and `⊘` floor on
//! integer elements (Python `//` floors, like Faber `/`), `÷` always divides
//! truly, `%` takes the divisor's sign, and two lists pair by position with a
//! hard trap on unequal lengths — `list add length mismatch` exits the
//! program, exactly the runner's wording, and no `cape` catches it.
//!
//! The whole-value forms keep their own paths: `≡` stays the structural
//! equality helper, `≅`/`≇` over two lists compare the lists themselves (the
//! checker types them as one `bivalens`, never a mask), and the tensor glyphs
//! stay refused by the tensor gate. The runner-only wording no other executor
//! pins (`and`/`or` between two lists) declines by name here rather than
//! guessing a comparison.

use crate::PythonCodegen;
use crate::arith::{peel, peel_type};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirModule, HirUnOp};
use radix_types::{Type, TypeId};

/// Issue shared with the other emitters' list-lift gate. Keep the identity
/// here because Python deliberately bypasses that gate to lower its own subset.
const LIST_LIFT_ISSUE: &str = "lista_lift_unsupported_on_target";

/// The element type of a list operand, or `None` when the operand is scalar.
/// A rank-one tensor shares the Python list carrier, so its element lifts
/// elementwise exactly like a list's; other ranks refuse at the type gate.
fn element_of(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> Option<TypeId> {
    match peel_type(codegen, peel(codegen, ty?)) {
        Type::Array(element) | Type::BoundedArray { element, .. } => Some(*element),
        Type::Tensor(..) => crate::scan::rank_one_tensor_element(codegen, ty),
        _ => None,
    }
}

/// Whether the type carries a list shape, including a ranged array which the
/// Python list-lift writer cannot represent yet.
pub(crate) fn has_list_shape(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            peel_type(codegen, peel(codegen, ty)),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    })
}

fn is_ranged_array(codegen: &PythonCodegen<'_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            peel_type(codegen, peel(codegen, ty)),
            Type::RangedArray { .. }
        )
    })
}

/// Whether an element type is a float (its `/` divides truly).
fn is_float_element(codegen: &PythonCodegen<'_>, element: TypeId) -> bool {
    crate::types::is_fractus(codegen, element)
}

/// A Python list-lift row admitted by the emitter, or a shaped operation it
/// must refuse rather than letting the ordinary Python operator handle it.
pub(super) enum BinaryLift {
    NotLifted,
    Lowered,
    Refused(String),
}

/// Classify every list-shaped binary before emitting any operand. The exact
/// lowering surface is the union of the zip rows and scalar-broadcast rows;
/// operators outside it are refused when they denote an elementwise lift.
pub(super) fn classify_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    left: Option<TypeId>,
    right: Option<TypeId>,
) -> BinaryLift {
    if left.is_none() && right.is_none() {
        return BinaryLift::NotLifted;
    }
    let label = binary_label(op);
    if matches!(op, HirBinOp::And | HirBinOp::Or) {
        return BinaryLift::Refused(label.to_owned());
    }
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
        && [left, right]
            .into_iter()
            .flatten()
            .any(|element| is_float_element(codegen, element))
    {
        return BinaryLift::Refused(label.to_owned());
    }

    let lowerable = match (left, right) {
        (Some(_), Some(_)) => zip_form(op).is_some(),
        (Some(_), None) | (None, Some(_)) => broadcast_form(op).is_some(),
        (None, None) => false,
    };
    if lowerable {
        return BinaryLift::Lowered;
    }

    if is_list_lift_operator(op) {
        BinaryLift::Refused(label.to_owned())
    } else {
        BinaryLift::NotLifted
    }
}

/// Operators whose typed list result/operands denote elementwise work. Exact
/// whole-list equality, membership, and coalescing are deliberately not lifts.
fn is_list_lift_operator(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod
            | HirBinOp::Dot
            | HirBinOp::Cross
            | HirBinOp::TensorProduct
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Operator label carried by the shared lift-gate diagnostic.
fn binary_label(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Mod => "%",
        HirBinOp::Dot => "⋅",
        HirBinOp::Cross => "×",
        HirBinOp::TensorProduct => "⊗",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::FuzzyEq => "≈",
        HirBinOp::FuzzyNotEq => "≉",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "≼",
        HirBinOp::GtEq => "≽",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        HirBinOp::BitAnd => "&",
        HirBinOp::BitOr => "|",
        HirBinOp::BitXor => "^",
        HirBinOp::Shl => "<<",
        HirBinOp::Shr => ">>",
        _ => "unknown",
    }
}

/// A valid shaped list operation Python does not lower yet. Its `op` fact names
/// the authored operator, never the Python fallback.
pub(crate) fn not_yet(label: impl std::fmt::Display) -> CodegenError {
    let mut error = refused_lift(label);
    radix_codegen_shared::mark_not_yet(&mut error);
    error
}

/// The shared list-lift refusal for a shaped operation Python does not
/// lower. Its `op` fact names the authored operator, never the Python fallback.
fn refused_lift(label: impl std::fmt::Display) -> CodegenError {
    CodegenError {
        message: format!("list elementwise {label} is not supported on the python target"),
        args: vec![
            DiagnosticArg::new("issue", LIST_LIFT_ISSUE),
            DiagnosticArg::new("op", label.to_string()),
            DiagnosticArg::new("target", "python"),
        ],
    }
}

/// The elementwise spelling of an operator: the Python token, the runner's
/// trap name for the two-list form, and whether the token depends on the
/// element family.
struct Form {
    token: &'static str,
    trap: &'static str,
}

/// The two-list form of an operator, when the checker lets one reach codegen.
fn zip_form(op: HirBinOp) -> Option<Form> {
    Some(match op {
        HirBinOp::Add => Form {
            token: "+",
            trap: "add",
        },
        HirBinOp::Sub => Form {
            token: "-",
            trap: "sub",
        },
        // `*` and `/` between two lists are check errors that name these
        // glyphs; only the glyphs reach codegen.
        HirBinOp::Hadamard => Form {
            token: "*",
            trap: "mul",
        },
        HirBinOp::HadamardDiv => Form {
            token: "/",
            trap: "div",
        },
        HirBinOp::TrueDiv => Form {
            token: "/",
            trap: "true div",
        },
        HirBinOp::Lt => Form {
            token: "<",
            trap: "lt",
        },
        HirBinOp::Gt => Form {
            token: ">",
            trap: "gt",
        },
        HirBinOp::LtEq => Form {
            token: "<=",
            trap: "lt-eq",
        },
        HirBinOp::GtEq => Form {
            token: ">=",
            trap: "gt-eq",
        },
        HirBinOp::ApproxEq => Form {
            token: "==",
            trap: "value-eq",
        },
        HirBinOp::ApproxNotEq => Form {
            token: "!=",
            trap: "value-not-eq",
        },
        _ => return None,
    })
}

/// The broadcast form (a list against a scalar), when one exists: `*` and
/// `/` and `%` broadcast, though their two-list forms are check errors that
/// name `⊙` and `⊘`.
fn broadcast_form(op: HirBinOp) -> Option<Form> {
    if let Some(form) = zip_form(op) {
        return Some(form);
    }
    Some(match op {
        HirBinOp::Mul => Form {
            token: "*",
            trap: "",
        },
        HirBinOp::Div => Form {
            token: "/",
            trap: "",
        },
        HirBinOp::Mod => Form {
            token: "%",
            trap: "",
        },
        _ => return None,
    })
}

/// Emit an elementwise binary, or `Ok(false)` when neither operand is a list.
pub(crate) fn write_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if write_tensor_binary(codegen, op, lhs, rhs, result_ty, writer)? {
        return Ok(true);
    }
    let (left, right) = (element_of(codegen, lhs.ty), element_of(codegen, rhs.ty));
    if (is_ranged_array(codegen, lhs.ty) || is_ranged_array(codegen, rhs.ty))
        && is_list_lift_operator(op)
    {
        return Err(not_yet(binary_label(op)));
    }
    // `≅`/`≇` over two lists compare the lists themselves: the checker types
    // the comparison as one `bivalens`, so a list-shaped result would mean an
    // elementwise mask. Compare scalar elements explicitly: Python's native
    // list comparison treats identical NaN objects as equal. Lists holding a
    // genus, variant or tensor keep the structural helper downstream.
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
        && left.is_some()
        && right.is_some()
        && result_ty.is_some_and(|ty| !has_list_shape(codegen, Some(ty)))
    {
        if crate::structural_eq::expr_holds_user_value(codegen, lhs)
            || crate::structural_eq::expr_holds_user_value(codegen, rhs)
        {
            return Ok(false);
        }
        writer.write(if op == HirBinOp::ApproxNotEq {
            "(not (lambda a, b: len(a) == len(b) and all(x == y for x, y in zip(a, b)))("
        } else {
            "((lambda a, b: len(a) == len(b) and all(x == y for x, y in zip(a, b)))("
        });
        crate::expr::generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        crate::expr::generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        return Ok(true);
    }
    match classify_binary(codegen, op, left, right) {
        BinaryLift::NotLifted => return Ok(false),
        BinaryLift::Refused(label) => return Err(not_yet(label)),
        BinaryLift::Lowered => {}
    }
    let Some(element) = left.or(right) else {
        return Err(not_yet(binary_label(op)));
    };
    let token = |form: &Form| -> &'static str {
        // `/` and `⊘` floor on integer elements (Python `//` floors, like
        // Faber `/`) and divide truly on floats.
        let floors = matches!(op, HirBinOp::HadamardDiv | HirBinOp::Div)
            && !is_float_element(codegen, element);
        if floors { "//" } else { form.token }
    };
    match (left, right) {
        (Some(_), Some(_)) => {
            // Pair forms must have a runner trap label as well as a lane
            // operator; ordinary `*`, `/`, and `%` are scalar broadcasts,
            // not pairwise list forms (use the dedicated glyphs instead).
            let Some(form) = zip_form(op) else {
                return Err(not_yet(binary_label(op)));
            };
            let token = token(&form);
            writer.write(&format!("_faber_lista_zip(\"{}\", ", form.trap));
            crate::expr::generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            crate::expr::generate_expr(codegen, rhs, writer)?;
            writer.write(&format!(", lambda a, b: a {token} b)"));
        }
        (Some(_), None) => {
            let Some(form) = broadcast_form(op) else {
                return Ok(false);
            };
            let token = token(&form);
            writer.write(&format!("[a {token} "));
            write_parenthesised(codegen, rhs, writer)?;
            writer.write(" for a in ");
            write_parenthesised(codegen, lhs, writer)?;
            writer.write("]");
        }
        (None, Some(_)) => {
            let Some(form) = broadcast_form(op) else {
                return Ok(false);
            };
            let token = token(&form);
            writer.write("[");
            write_parenthesised(codegen, lhs, writer)?;
            writer.write(&format!(" {token} a for a in "));
            write_parenthesised(codegen, rhs, writer)?;
            writer.write("]");
        }
        (None, None) => return Ok(false),
    }
    Ok(true)
}

/// A scalar operand of a broadcast: parenthesised so the comprehension keeps
/// the authored grouping.
fn write_parenthesised(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    crate::expr::generate_expr(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

fn tensor_type(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty
        .is_some_and(|ty| matches!(peel_type(codegen, peel(codegen, ty)), Type::Tensor(..)))
}

fn tensor_operand_element(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    let ty = peel(codegen, expr.ty?);
    match peel_type(codegen, ty) {
        Type::Tensor(element, _) => Some(*element),
        _ => Some(ty),
    }
}

fn is_integer_type(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    crate::types::is_numerus(codegen, ty)
}

fn write_tensor_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let left = tensor_type(codegen, lhs);
    let right = tensor_type(codegen, rhs);
    if !left && !right {
        return Ok(false);
    }
    // Whole-value `≅`/`≇` over tensors gives one `bivalens`; only a tensor
    // result is the elementwise mask. Leave the scalar form to the structural
    // helper that follows the list lift.
    let tensor_result = result_ty
        .is_some_and(|ty| matches!(peel_type(codegen, peel(codegen, ty)), Type::Tensor(..)));
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) && !tensor_result {
        return Ok(false);
    }
    let token = match op {
        HirBinOp::Add => Some("+"),
        HirBinOp::Sub => Some("-"),
        HirBinOp::Mul if left != right => Some("*"),
        HirBinOp::Div if left != right => {
            let element = tensor_operand_element(codegen, if left { lhs } else { rhs });
            Some(
                if element.is_some_and(|element| crate::types::is_fractus(codegen, element)) {
                    "float_div"
                } else {
                    "integer_div"
                },
            )
        }
        HirBinOp::Mod if left != right => {
            let element = tensor_operand_element(codegen, if left { lhs } else { rhs });
            Some(
                if element.is_some_and(|element| crate::types::is_fractus(codegen, element)) {
                    "float_mod"
                } else {
                    "integer_mod"
                },
            )
        }
        HirBinOp::Hadamard if left && right => Some("*"),
        HirBinOp::HadamardDiv if left && right => {
            let element = tensor_operand_element(codegen, lhs);
            Some(
                if element.is_some_and(|element| crate::types::is_fractus(codegen, element)) {
                    "float_div"
                } else {
                    "integer_div"
                },
            )
        }
        HirBinOp::TrueDiv => {
            let integer_inputs = [lhs, rhs].into_iter().all(|operand| {
                tensor_operand_element(codegen, operand)
                    .is_some_and(|element| is_integer_type(codegen, element))
            });
            Some(if integer_inputs {
                "true_div_integer"
            } else {
                "true_div"
            })
        }
        HirBinOp::Lt => Some("<"),
        HirBinOp::Gt => Some(">"),
        HirBinOp::LtEq => Some("<="),
        HirBinOp::GtEq => Some(">="),
        HirBinOp::ApproxEq => Some("=="),
        HirBinOp::ApproxNotEq => Some("!="),
        HirBinOp::And => Some("and"),
        HirBinOp::Or => Some("or"),
        HirBinOp::Coalesce => Some("coalesce"),
        _ => None,
    };
    let Some(token) = token else {
        return Ok(false);
    };
    writer.write("_FaberTensor.lift(");
    crate::expr::generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    crate::expr::generate_expr(codegen, rhs, writer)?;
    writer.write(", lambda __l, __r: ");
    let output_element = result_ty.and_then(|ty| match peel_type(codegen, peel(codegen, ty)) {
        Type::Tensor(element, _) => Some(*element),
        _ => None,
    });
    let narrow = output_element.is_some_and(|element| crate::arith::is_f32(codegen, element));
    let wrap_narrow = narrow && token != "true_div_integer";
    if wrap_narrow {
        writer.write("_faber_tensor_f32(");
    }
    match token {
        "true_div_integer" => {
            writer.write("_faber_tdiv(__l, __r, narrow=");
            writer.write(if narrow { "True" } else { "False" });
            writer.write(")");
        }
        "true_div" | "float_div" => writer.write("_faber_fdiv(__l, __r)"),
        "integer_div" => writer.write("_faber_div(__l, __r)"),
        "integer_mod" => writer.write("_faber_mod(__l, __r)"),
        "float_mod" => writer.write("_faber_fmod(__l, __r)"),
        "coalesce" => writer.write("__l if __l is not None else __r"),
        "and" => writer.write("bool(__l) and bool(__r)"),
        "or" => writer.write("bool(__l) or bool(__r)"),
        _ => {
            writer.write("__l ");
            writer.write(token);
            writer.write(" __r");
        }
    }
    if wrap_narrow {
        writer.write(")");
    }
    writer.write(", store_policy=");
    if let Some(policy) =
        output_element.and_then(|element| crate::store::tensor_store_policy(codegen, element))
    {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(")");
    Ok(true)
}

/// Emit an elementwise unary (`-xs`, `not xs`), or `Ok(false)` when the
/// operand is not a list.
pub(crate) fn write_unary(
    codegen: &PythonCodegen<'_>,
    op: HirUnOp,
    inner: &HirExpression,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if is_ranged_array(codegen, inner.ty) {
        return Err(not_yet(match op {
            HirUnOp::Neg => "-",
            HirUnOp::Not => "non",
            HirUnOp::BitNot => "∼",
        }));
    }
    if tensor_type(codegen, inner) {
        if !matches!(op, HirUnOp::Neg | HirUnOp::Not) {
            return Err(not_yet("∼"));
        }
        writer.write("_FaberTensor.map(");
        crate::expr::generate_expr(codegen, inner, writer)?;
        writer.write(if op == HirUnOp::Neg {
            ", lambda a: -a"
        } else {
            ", lambda a: not a"
        });
        writer.write(", store_policy=");
        let output_element = result_ty.and_then(|ty| match peel_type(codegen, peel(codegen, ty)) {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        });
        if let Some(policy) =
            output_element.and_then(|element| crate::store::tensor_store_policy(codegen, element))
        {
            writer.write(&policy);
        } else {
            writer.write("None");
        }
        writer.write(")");
        return Ok(true);
    }
    if element_of(codegen, inner.ty).is_none() {
        return Ok(false);
    }
    match op {
        HirUnOp::Neg => {
            writer.write("[-a for a in ");
            write_parenthesised(codegen, inner, writer)?;
            writer.write("]");
        }
        HirUnOp::Not => {
            writer.write("[not a for a in ");
            write_parenthesised(codegen, inner, writer)?;
            writer.write("]");
        }
        HirUnOp::BitNot => {
            return Err(not_yet("∼"));
        }
    }
    Ok(true)
}

/// Whether the unit pairs two lists (the length trap helper is needed).
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
                && element_of(self.codegen, lhs.ty).is_some()
                && element_of(self.codegen, rhs.ty).is_some()
                && zip_form(*op).is_some()
            {
                self.uses = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: false,
    };
    finder.visit_program(hir);
    finder.uses
}

/// The two-list pairing helper: equal lengths pair by position, unequal
/// lengths end the program with the runner's wording, carried by `FaberTrap`
/// so `cape` cannot catch it.
pub(crate) fn write_trap_helper(writer: &mut CodeWriter) {
    let raise = format!(
        "        raise FaberTrap(\"list \" + name + \" length mismatch\", {})",
        crate::trap::program_logic_class()
    );
    for line in [
        "def _faber_lista_zip(name, left, right, op):",
        "    if len(left) != len(right):",
        raise.as_str(),
        "    return [op(a, b) for a, b in zip(left, right)]",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}
