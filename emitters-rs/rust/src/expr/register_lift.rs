//! Elementwise lift of scalar operators over `vector<T, size N>` and
//! `matrix<T, [R, C]>`.
//!
//! A register is a Rust array (`[T; N]`, `[[T; C]; R]`), so a lifted operator is
//! one `std::array::from_fn` per axis whose body is the scalar operator over
//! the lane. Each lane form spells the scalar operator the way the scalar
//! emitters do: floats compare through `f64`, `≅` is numeric value equality,
//! `÷` is the true quotient and traps on a zero integer divisor, and `⊔ ⊓` are
//! the IEEE extremum. Integer lanes of the arithmetic forms (`+ - * / % ⊘`, `-`)
//! compute in `i128` through `faber::exact` and narrow once at the store.

use super::{
    CodegenError, ExprEmitter, HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirLiteral,
    HirUnOp, Primitive, Symbol, Type, TypeId, type_from_id, type_to_rust,
};
use radix_intrinsics::IntrinsicId;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Vector,
    Matrix,
    /// The `faber::Tensor` carrier: a runtime-shaped buffer, lifted through
    /// `convert_elements` / `lift_with` / `lift_with3`.
    Tensor,
    /// A `list<T>` (a `Vec<T>`): lifted through iterator `zip`/`map`.
    List,
}

/// A lane kind: the Rust spelling for a float or integer lane, or a boolean.
#[derive(Clone, PartialEq, Eq)]
enum Lane {
    Float,
    Int,
    Bool,
}

fn peeled(emitter: &ExprEmitter<'_, '_>, ty: TypeId) -> Type {
    let mut ty = emitter.types.peel_access_marker(ty).1;
    while let Type::Alias(_, inner) = emitter.types.get(ty) {
        ty = *inner;
    }
    type_from_id(ty, emitter.types)
}

/// The register shape and lane element of a type, when it is one.
fn register(emitter: &ExprEmitter<'_, '_>, ty: Option<TypeId>) -> Option<(Shape, TypeId)> {
    match peeled(emitter, ty?) {
        Type::Vector(element, _) => Some((Shape::Vector, element)),
        Type::Matrix(element, _) => Some((Shape::Matrix, element)),
        Type::Tensor(element, _) => Some((Shape::Tensor, element)),
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => Some((Shape::List, element)),
        _ => None,
    }
}

fn is_bounded_list(emitter: &ExprEmitter<'_, '_>, ty: Option<TypeId>) -> bool {
    ty.is_some_and(|ty| matches!(peeled(emitter, ty), Type::BoundedArray { .. }))
}

/// Whether a scalar integer operand can be annotated at the register's element
/// width: an integer lane wants that annotation so the lane body narrows once,
/// like the register, but a literal outside the element width must keep its own
/// type — Rust rejects an out-of-range literal, and the `i128` lane arithmetic
/// plus the store is what traps at run time.
fn scalar_fits_element(
    emitter: &ExprEmitter<'_, '_>,
    operand: &HirExpression,
    element: TypeId,
) -> bool {
    match integer_literal_value(operand) {
        Some(value) => numerus_integer_width(emitter.types, element)
            .and_then(NumericWidth::integer_range)
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&value)),
        None => operand
            .ty
            .is_some_and(|ty| emitter.types.is_assignable(ty, element)),
    }
}

/// The value of a plain or negated integer literal, when the operand is one.
fn integer_literal_value(operand: &HirExpression) -> Option<i128> {
    match &operand.kind {
        HirExpressionKind::Literal(HirLiteral::Int(n)) => Some(i128::from(*n)),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => Some(-i128::from(*n)),
            _ => None,
        },
        _ => None,
    }
}

fn lane_of(emitter: &ExprEmitter<'_, '_>, element: TypeId) -> Option<Lane> {
    match peeled(emitter, element) {
        Type::Primitive(Primitive::Float) => Some(Lane::Float),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            Some(Lane::Float)
        }
        Type::Primitive(Primitive::Int) => Some(Lane::Int),
        Type::SizedNumeric(Primitive::Int, width)
            if !width.is_decimal() && !width.is_unbounded() =>
        {
            Some(Lane::Int)
        }
        Type::Primitive(Primitive::Bool) => Some(Lane::Bool),
        _ => None,
    }
}

fn is_scalar(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    register(emitter, expr.ty).is_none()
}

/// The lifted form of an expression: its operands in operator order.
enum Form<'a> {
    Binary(HirBinOp, &'a HirExpression, &'a HirExpression),
    Neg(&'a HirExpression),
    Not(&'a HirExpression),
    Select(&'a HirExpression, &'a HirExpression, &'a HirExpression),
    Extremum(bool, &'a HirExpression, &'a HirExpression),
    /// A register conditional whose branches are not plain values.
    Refused(&'a HirExpression),
}

impl<'a> Form<'a> {
    fn operands(&self) -> Vec<&'a HirExpression> {
        match *self {
            Form::Binary(_, a, b) | Form::Extremum(_, a, b) => vec![a, b],
            Form::Neg(a) | Form::Not(a) | Form::Refused(a) => vec![a],
            Form::Select(c, t, e) => vec![c, t, e],
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Form::Binary(op, ..) => match op {
                HirBinOp::Add => "+",
                HirBinOp::Sub => "-",
                HirBinOp::Mul => "*",
                HirBinOp::Div => "/",
                HirBinOp::Mod => "%",
                HirBinOp::TrueDiv => "÷",
                HirBinOp::Lt => "<",
                HirBinOp::Gt => ">",
                HirBinOp::LtEq => "≼",
                HirBinOp::GtEq => "≽",
                HirBinOp::ApproxEq => "≅",
                HirBinOp::ApproxNotEq => "≇",
                HirBinOp::And => "and",
                HirBinOp::Or => "or",
                HirBinOp::FuzzyEq => "≈",
                HirBinOp::FuzzyNotEq => "≉",
                HirBinOp::Hadamard => "⊙",
                HirBinOp::HadamardDiv => "⊘",
                HirBinOp::Coalesce => "coalesce",
                _ => "operator",
            },
            Form::Neg(_) => "-",
            Form::Not(_) => "not",
            Form::Select(..) | Form::Refused(_) => "✓ ✗",
            Form::Extremum(..) => "⊔ ⊓",
        }
    }
}

/// The tail value of a block that is only a value (`c ✓ a ✗ b` lowers to a
/// conditional with one-expression branches).
fn branch_value(block: &radix_hir::HirBlock) -> Option<&HirExpression> {
    if block.statements.is_empty() {
        block.expr.as_deref()
    } else {
        None
    }
}

fn binary_form<'a>(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &'a HirExpression,
    rhs: &'a HirExpression,
    result_ty: Option<TypeId>,
) -> Option<Form<'a>> {
    let (left, right) = (register(emitter, lhs.ty), register(emitter, rhs.ty));
    let guide = left.or(right)?;
    let tensor = guide.0 == Shape::Tensor;
    if guide.0 == Shape::List {
        return list_binary_form(emitter, op, lhs, rhs, result_ty);
    }
    // WHY: `⊘` takes the lifted lane spelling, not the runtime `divide`
    // kernel: the lane body is the same floored integer division / bare IEEE
    // float division the scalar operator and `/` use, and the runtime kernel
    // exists only for `Tensor<f32>` (integer elementwise division had no
    // lowering at all).
    let always = matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::HadamardDiv
            | HirBinOp::Mod
            | HirBinOp::TrueDiv
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::And
            | HirBinOp::Or
    );
    // `≅`/`≇` between two registers is one whole-value `bivalens`, not a lane
    // mask (#5694): only the `.eq()`/`.neq()` method twins, whose result is a
    // boolean register of the same shape, lift here. The glyph form lowers
    // through `generate_register_whole_eq` instead.
    let mask_result = result_ty
        .and_then(|ty| register(emitter, Some(ty)))
        .is_some_and(|(result_shape, _)| result_shape == guide.0);
    let equality_mask =
        matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) && (tensor || mask_result);
    // The tensor-only forms have no lane spelling here; they reach the
    // refusal, never the scalar operator between tensors.
    let tensor_refused = tensor
        && matches!(
            op,
            HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq | HirBinOp::Coalesce
        );
    if !always && !equality_mask && !tensor_refused {
        return None;
    }
    if let (Some((left_shape, left_lane)), Some((right_shape, right_lane))) = (left, right) {
        if left_shape != right_shape {
            return None;
        }
        // Two registers keep their own emitters for `+ -`, as do two tensors of
        // one element type.
        if matches!(op, HirBinOp::Add | HirBinOp::Sub)
            && (!tensor || emitter.types.equals(left_lane, right_lane))
        {
            return None;
        }
    } else if (left.is_some() && !is_scalar(emitter, rhs))
        || (right.is_some() && !is_scalar(emitter, lhs))
    {
        return None;
    }
    // A shifted edge view (`t.disloco(..) vel k`) is the runtime's `coalesce`.
    if matches!(op, HirBinOp::Coalesce)
        && right.is_none()
        && matches!(&lhs.kind, HirExpressionKind::MethodCall(_, name, ..)
            if IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(*name))
                == Some(IntrinsicId::Shift))
    {
        return None;
    }
    Some(Form::Binary(op, lhs, rhs))
}

/// The elementwise list forms: `% ÷ ⊙ ⊘ and or`, the comparisons that type as a
/// list of `bivalens`, and `+ - * /` whose result element is wider than the
/// operand's (the same-element forms keep their own emitters).
fn list_binary_form<'a>(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &'a HirExpression,
    rhs: &'a HirExpression,
    result_ty: Option<TypeId>,
) -> Option<Form<'a>> {
    let (left, right) = (register(emitter, lhs.ty), register(emitter, rhs.ty));
    let result_is_list = result_ty
        .and_then(|ty| register(emitter, Some(ty)))
        .is_some_and(|(shape, _)| shape == Shape::List);
    let lifted = match op {
        HirBinOp::Mod
        | HirBinOp::TrueDiv
        | HirBinOp::Hadamard
        | HirBinOp::HadamardDiv
        | HirBinOp::And
        | HirBinOp::Or => true,
        HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq
        | HirBinOp::ApproxEq
        | HirBinOp::ApproxNotEq => result_is_list,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div => {
            let result_lane = result_ty
                .and_then(|ty| register(emitter, Some(ty)))
                .map(|(_, lane)| lane);
            let operand_lane = left.or(right).map(|(_, lane)| lane);
            match (result_lane, operand_lane) {
                (Some(result), Some(operand)) => !emitter.types.equals(result, operand),
                _ => false,
            }
        }
        _ => false,
    };
    if !lifted {
        return None;
    }
    // A scalar beside a list must not itself be a register or a list.
    if (left.is_some() && right.is_none() && !is_scalar(emitter, rhs))
        || (right.is_some() && left.is_none() && !is_scalar(emitter, lhs))
    {
        return None;
    }
    Some(Form::Binary(op, lhs, rhs))
}

fn lifted_form<'a>(emitter: &ExprEmitter<'_, '_>, expr: &'a HirExpression) -> Option<Form<'a>> {
    let is_register = |e: &HirExpression| register(emitter, e.ty).is_some();
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => binary_form(emitter, *op, lhs, rhs, expr.ty),
        HirExpressionKind::Unary(op, operand) if is_register(operand) => match op {
            HirUnOp::Neg => Some(Form::Neg(operand)),
            HirUnOp::Not => Some(Form::Not(operand)),
            HirUnOp::BitNot => None,
        },
        HirExpressionKind::If { cond, .. }
            if register(emitter, cond.ty).is_some_and(|(shape, _)| shape == Shape::List) =>
        {
            None
        }
        HirExpressionKind::If {
            cond,
            then_catch: Some(_),
            ..
        }
        | HirExpressionKind::If {
            cond,
            else_block: None,
            ..
        } if is_register(cond) => Some(Form::Refused(cond)),
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } if is_register(cond) => match (branch_value(then_block), branch_value(else_block)) {
            (Some(then_value), Some(else_value)) => {
                Some(Form::Select(cond, then_value, else_value))
            }
            _ => Some(Form::Refused(cond)),
        },
        HirExpressionKind::MethodCall(receiver, name, _, args, _)
            if register(emitter, receiver.ty).is_some_and(|(shape, _)| shape != Shape::List)
                && args.len() == 1
                && matches!(
                    IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(*name)),
                    Some(IntrinsicId::Maximum | IntrinsicId::Minimum)
                ) =>
        {
            let is_max = IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(*name))
                == Some(IntrinsicId::Maximum);
            // `t.maximus(k)` over a tensor and a scalar is the clamp twin.
            let tensor_receiver =
                register(emitter, receiver.ty).is_some_and(|(shape, _)| shape == Shape::Tensor);
            if tensor_receiver && is_scalar(emitter, &args[0].expr) {
                return None;
            }
            Some(Form::Extremum(is_max, receiver, &args[0].expr))
        }
        _ => None,
    }
}

fn refusal(shape: Shape, label: &str) -> CodegenError {
    let (name, issue) = match shape {
        Shape::Vector => ("vector", "vector_lift_unsupported_on_target"),
        Shape::Matrix => ("matrix", "matrix_lift_unsupported_on_target"),
        Shape::Tensor => ("tensor", "tensor_lift_unsupported_on_target"),
        Shape::List => ("list", "lista_lift_unsupported_on_target"),
    };
    CodegenError::not_yet(
        format!("{name} {label} over these lanes is not supported on the HirRust target"),
        vec![
            radix_diagnostics::DiagnosticArg::new("issue", issue),
            radix_diagnostics::DiagnosticArg::new("op", label),
            radix_diagnostics::DiagnosticArg::new("target", "HirRust"),
        ],
    )
}

/// The scalar operator over lane expressions `a`, `b` (and `c` for the select),
/// or `None` for a lane combination with no lifted spelling.
fn lane_body(form: &Form<'_>, lane: &Lane, result_rust: &str, names: &[String]) -> Option<String> {
    let a = names.first()?;
    match form {
        Form::Binary(op, ..) => {
            let b = names.get(1)?;
            let op = match op {
                HirBinOp::Hadamard => &HirBinOp::Mul,
                HirBinOp::HadamardDiv => &HirBinOp::Div,
                other => other,
            };
            match (op, lane) {
                (HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul, Lane::Int) => {
                    let symbol = match op {
                        HirBinOp::Add => "+",
                        HirBinOp::Sub => "-",
                        _ => "*",
                    };
                    Some(format!(
                        "faber::exact::fit::<{result_rust}>(({a} as i128) {symbol} ({b} as i128))"
                    ))
                }
                (HirBinOp::Div, Lane::Int) => Some(format!(
                    "faber::exact::fit::<{result_rust}>(faber::exact::div({a} as i128, {b} as i128))"
                )),
                (HirBinOp::Mod, Lane::Int) => Some(format!(
                    "faber::exact::fit::<{result_rust}>(faber::exact::rem({a} as i128, {b} as i128))"
                )),
                (HirBinOp::Add, Lane::Float) => Some(format!("({a} + {b})")),
                (HirBinOp::Sub, Lane::Float) => Some(format!("({a} - {b})")),
                (HirBinOp::Mul, Lane::Float) => Some(format!("({a} * {b})")),
                (HirBinOp::Div, Lane::Float) => Some(format!("({a} / {b})")),
                (HirBinOp::Mod, Lane::Float) => Some(format!(
                    "{{ let __r = {a} % {b}; if __r == 0.0 {{ if {b} < 0.0 {{ -0.0 }} else {{ 0.0 }} }} else if (__r < 0.0) != ({b} < 0.0) {{ __r + {b} }} else {{ __r }} }}"
                )),
                (HirBinOp::TrueDiv, Lane::Float) => Some(format!("({a} / {b})")),
                (HirBinOp::TrueDiv, Lane::Int) => Some(format!(
                    "(({a} as i128 as {result_rust}) / (match {b} as i128 {{ 0 => faber::trap::fail(\"integer division failed\"), __divisor => __divisor as {result_rust} }}))"
                )),
                (
                    HirBinOp::Lt
                    | HirBinOp::Gt
                    | HirBinOp::LtEq
                    | HirBinOp::GtEq
                    | HirBinOp::ApproxEq
                    | HirBinOp::ApproxNotEq,
                    Lane::Float | Lane::Int,
                ) => {
                    let cast = if *lane == Lane::Float { "f64" } else { "i128" };
                    let symbol = match op {
                        HirBinOp::Lt => "<",
                        HirBinOp::Gt => ">",
                        HirBinOp::LtEq => "<=",
                        HirBinOp::GtEq => ">=",
                        HirBinOp::ApproxEq => "==",
                        _ => "!=",
                    };
                    Some(format!("(({a} as {cast}) {symbol} ({b} as {cast}))"))
                }
                (HirBinOp::And, Lane::Bool) => Some(format!("({a} && {b})")),
                (HirBinOp::Or, Lane::Bool) => Some(format!("({a} || {b})")),
                _ => None,
            }
        }
        Form::Neg(_) => match lane {
            Lane::Float => Some(format!("(-{a})")),
            Lane::Int => Some(format!(
                "faber::exact::store::<{result_rust}>(-({a} as i128), \"collection element\")"
            )),
            Lane::Bool => None,
        },
        Form::Not(_) => (*lane == Lane::Bool).then(|| format!("(!{a})")),
        Form::Refused(_) => None,
        Form::Select(..) => {
            let (then_value, else_value) = (names.get(1)?, names.get(2)?);
            if *lane == Lane::Int {
                Some(format!(
                    "faber::exact::store::<{result_rust}>(if {a} {{ {then_value} as i128 }} else {{ {else_value} as i128 }}, \"collection element\")"
                ))
            } else {
                Some(format!(
                    "(if {a} {{ {then_value} }} else {{ {else_value} }})"
                ))
            }
        }
        Form::Extremum(is_max, ..) => {
            let b = names.get(1)?;
            match lane {
                Lane::Float => Some(format!(
                    "{{ let (__l, __r) = (({a} as {result_rust}), ({b} as {result_rust})); {} }}",
                    super::call::ieee_extremum_body(*is_max, "__l", "__r")
                )),
                Lane::Int => Some(format!(
                    "(({a} as {result_rust}).{}({b} as {result_rust}))",
                    if *is_max { "max" } else { "min" }
                )),
                Lane::Bool => None,
            }
        }
    }
}

/// Emit `expr` as a lifted register operator. `Ok(false)` when `expr` is not
/// one; a lifted form with a lane combination that has no spelling is refused.
pub(super) fn try_generate_register_lift(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<bool, CodegenError> {
    let Some(form) = lifted_form(emitter, expr) else {
        return Ok(false);
    };
    generate_form(emitter, &form, expr.ty)
}

/// Lower shaped equality methods using the existing elementwise comparison path.
pub(super) fn try_generate_mask_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let op = match IntrinsicId::from_canonical_key(emitter.codegen.resolve_symbol(method)) {
        Some(IntrinsicId::Eq) => HirBinOp::ApproxEq,
        Some(IntrinsicId::Neq) => HirBinOp::ApproxNotEq,
        _ => return Ok(false),
    };
    let [arg] = args else { return Ok(false) };
    if !matches!(
        register(emitter, receiver.ty),
        Some((Shape::Vector | Shape::Matrix | Shape::Tensor, _))
    ) {
        return Ok(false);
    }
    try_generate_register_binary(emitter, op, receiver, &arg.expr, result_ty)
}

/// [`try_generate_register_lift`] for a binary operator whose operands are at
/// hand rather than the whole expression.
pub(super) fn try_generate_register_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    if generate_register_whole_eq(emitter, op, lhs, rhs, result_ty)? {
        return Ok(true);
    }
    let Some(form) = binary_form(emitter, op, lhs, rhs, result_ty) else {
        return Ok(false);
    };
    generate_form(emitter, &form, result_ty)
}

/// Glyph `≅`/`≇` between two same-kind `vector`/`matrix` registers: one
/// whole-value `bivalens`, the conjunction of the per-lane value equality,
/// exactly as the MIR runner lowers it (#5694). The `.eq()`/`.neq()` method
/// twins produce the lane mask instead and keep the lift walk. Same-lane
/// operands of different element widths compare through the lane body, and a
/// lane combination with no spelling is refused. `Ok(false)` when the pair is
/// not two same-kind registers with a scalar result.
fn generate_register_whole_eq(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    if !matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq) {
        return Ok(false);
    }
    // A register result is the `.eq()`/`.neq()` mask twin: the lift walk owns it.
    if result_ty
        .and_then(|ty| register(emitter, Some(ty)))
        .is_some()
    {
        return Ok(false);
    }
    let (left, right) = (register(emitter, lhs.ty), register(emitter, rhs.ty));
    let (Some((left_shape, left_elem)), Some((right_shape, right_elem))) = (left, right) else {
        return Ok(false);
    };
    if left_shape != right_shape || !matches!(left_shape, Shape::Vector | Shape::Matrix) {
        return Ok(false);
    }
    let label = Form::Binary(op, lhs, rhs).label();
    let (Some(left_lane), Some(right_lane)) =
        (lane_of(emitter, left_elem), lane_of(emitter, right_elem))
    else {
        return Err(refusal(left_shape, label));
    };
    if left_lane != right_lane {
        return Err(refusal(left_shape, label));
    }
    if emitter.types.equals(left_elem, right_elem) {
        // One Rust `==`/`!=` over the two registers: both operands evaluate
        // once, in source order, and elementwise equality is the verdict.
        let symbol = if matches!(op, HirBinOp::ApproxNotEq) {
            "!="
        } else {
            "=="
        };
        emitter.writer.write("(");
        emitter.generate_narrowed_use(lhs)?;
        emitter.writer.write(&format!(") {symbol} ("));
        emitter.generate_narrowed_use(rhs)?;
        emitter.writer.write(")");
        return Ok(true);
    }
    let form = Form::Binary(HirBinOp::ApproxEq, lhs, rhs);
    let (left, right) = (
        emitter.codegen.temp_name('t', lhs.id.0),
        emitter.codegen.temp_name('t', rhs.id.0),
    );
    let names = match left_shape {
        Shape::Vector => vec![format!("{left}[i]"), format!("{right}[i]")],
        _ => vec![format!("{left}[i][j]"), format!("{right}[i][j]")],
    };
    let Some(body) = lane_body(&form, &left_lane, "bool", &names) else {
        return Err(refusal(left_shape, label));
    };
    emitter.writer.write("{ let ");
    emitter.writer.write(&left);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(lhs)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&right);
    emitter.writer.write(" = ");
    emitter.generate_narrowed_use(rhs)?;
    emitter.writer.write("; ");
    if matches!(op, HirBinOp::ApproxNotEq) {
        emitter.writer.write("!");
    }
    match left_shape {
        Shape::Vector => {
            emitter
                .writer
                .write(&format!("(0..{left}.len()).all(|i| {body}) }}"));
        }
        _ => {
            emitter.writer.write(&format!(
                "(0..{left}.len()).all(|i| (0..{left}[i].len()).all(|j| {body})) }}"
            ));
        }
    }
    Ok(true)
}

fn generate_form(
    emitter: &mut ExprEmitter<'_, '_>,
    form: &Form<'_>,
    result_ty: Option<TypeId>,
) -> Result<bool, CodegenError> {
    let operands = form.operands();
    let Some((shape, _)) = operands
        .iter()
        .find_map(|operand| register(emitter, operand.ty))
    else {
        return Ok(false);
    };
    let Some(result_ty) = result_ty else {
        return Err(refusal(shape, form.label()));
    };
    if matches!(form, Form::Refused(_)) {
        return Err(refusal(shape, form.label()));
    }
    if let Form::Binary(HirBinOp::Coalesce, nullable, fallback) = form {
        return generate_tensor_coalesce(emitter, nullable, fallback);
    }
    // The bounded list carrier spells through the same walk: `iter` and
    // `len` exist on `ListaN`, and a bounded result stores through
    // `try_from_vec` with the capacity trap, like the arithmetic emitter.
    // The lane kind is the one the operator acts on: the register operands'
    // lanes (a mask select acts on the branch lanes, a comparison on the
    // operands, never on its own boolean result).
    let acting: Vec<&HirExpression> = match form {
        Form::Select(_, then_value, else_value) => vec![*then_value, *else_value],
        _ => operands.clone(),
    };
    let lane_ty = |operand: &HirExpression| match register(emitter, operand.ty) {
        Some((_, element)) => Some(element),
        None => operand.ty,
    };
    let mut lane = None;
    for operand in &acting {
        let Some(this) = lane_ty(operand).and_then(|ty| lane_of(emitter, ty)) else {
            return Err(refusal(shape, form.label()));
        };
        if lane.as_ref().is_some_and(|seen| *seen != this) {
            return Err(refusal(shape, form.label()));
        }
        lane = Some(this);
    }
    let Some(lane) = lane else {
        return Err(refusal(shape, form.label()));
    };
    let mask_lane = matches!(*form, Form::Select(..)).then(|| {
        operands
            .first()
            .and_then(|cond| register(emitter, cond.ty))
            .and_then(|(_, element)| lane_of(emitter, element))
    });
    if let Some(mask) = mask_lane
        && mask != Some(Lane::Bool)
    {
        return Err(refusal(shape, form.label()));
    }
    let result_lane_ty = register(emitter, Some(result_ty)).map(|(_, element)| element);
    let result_rust = result_lane_ty.map_or_else(
        || "f64".to_owned(),
        |element| type_to_rust(emitter.codegen, element, emitter.types),
    );
    // The lanes the operator acts on are the register operands' lanes; a
    // scalar operand takes that lane type (a bare float literal is otherwise
    // an `f64`, an integer literal an `i64`), and an operator whose result
    // keeps the lane type is spelled with the register's own array type.
    let guide = acting.iter().find_map(|operand| {
        register(emitter, operand.ty).and_then(|(_, element)| operand.ty.map(|ty| (ty, element)))
    });
    let keeps_lane = matches!(
        form,
        Form::Neg(_)
            | Form::Select(..)
            | Form::Extremum(..)
            | Form::Binary(
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod,
                ..
            )
    );
    let result_array = match guide {
        Some((register_ty, _)) if keeps_lane && lane == Lane::Float => {
            type_to_rust(emitter.codegen, register_ty, emitter.types)
        }
        _ => type_to_rust(emitter.codegen, result_ty, emitter.types),
    };

    let mut temps = Vec::new();
    let mut lane_names = Vec::new();
    let mut tensor_temps: Vec<String> = Vec::new();
    for operand in &operands {
        let temp = emitter.codegen.temp_name('t', operand.id.0);
        let element = match (register(emitter, operand.ty), shape) {
            (Some(_), Shape::Vector) => format!("{temp}[i]"),
            (Some(_), Shape::Matrix) => format!("{temp}[i][j]"),
            (Some(_), Shape::Tensor | Shape::List) => {
                tensor_temps.push(temp.clone());
                format!("__x{}", tensor_temps.len() - 1)
            }
            (None, _) => temp.clone(),
        };
        temps.push(temp);
        lane_names.push(element);
    }
    let Some(body) = lane_body(form, &lane, &result_rust, &lane_names) else {
        return Err(refusal(shape, form.label()));
    };
    let tensor_mark = (shape == Shape::Tensor)
        .then(|| super::conversion_outcome::begin_handled_conversion_match(emitter, None));

    emitter.writer.write("{ ");
    for (operand, temp) in operands.iter().zip(&temps) {
        emitter.writer.write("let ");
        emitter.writer.write(temp);
        if register(emitter, operand.ty).is_some() {
            emitter
                .writer
                .write(if matches!(shape, Shape::Tensor | Shape::List) {
                    " = &"
                } else {
                    " = "
                });
            emitter.generate_narrowed_use(operand)?;
        } else if let Some(ty) = guide
            .filter(|_| lane != Lane::Bool)
            .filter(|(_, element)| {
                lane != Lane::Int || scalar_fits_element(emitter, operand, *element)
            })
            .filter(|_| acting.iter().any(|acted| std::ptr::eq(*acted, *operand)))
            .map(|(_, element)| element)
            .or(operand.ty)
        {
            let rust_ty = type_to_rust(emitter.codegen, ty, emitter.types);
            emitter.writer.write(&format!(": {rust_ty} = "));
            emitter.expr_as_type(operand, ty)?;
        } else {
            emitter.writer.write(" = ");
            emitter.expr(operand)?;
        }
        emitter.writer.write("; ");
    }
    match shape {
        Shape::Vector => emitter.writer.write(&format!(
            "let __out: {result_array} = std::array::from_fn(|i| {body}); __out }}"
        )),
        Shape::Matrix => emitter.writer.write(&format!(
            "let __out: {result_array} = std::array::from_fn(|i| std::array::from_fn(|j| {body})); __out }}"
        )),
        Shape::List => {
            for pair in tensor_temps.windows(2) {
                emitter.writer.write(&format!(
                    "if {}.len() != {}.len() {{ faber::trap::fail(\"list operands differ in length\") }} ",
                    pair[0], pair[1]
                ));
            }
            let (pattern, chain) = match tensor_temps.as_slice() {
                [only] => ("&__x0".to_owned(), format!("{only}.iter()")),
                [first, second] => (
                    "(&__x0, &__x1)".to_owned(),
                    format!("{first}.iter().zip({second}.iter())"),
                ),
                [first, second, third] => (
                    "((&__x0, &__x1), &__x2)".to_owned(),
                    format!("{first}.iter().zip({second}.iter()).zip({third}.iter())"),
                ),
                _ => return Err(refusal(shape, form.label())),
            };
            // A bounded result stores through the `ListaN` carrier: the walk
            // collects the plain `Vec`, and the carrier's own capacity check
            // applies once at the store (the operands' length match is
            // already guarded above, so this cannot overflow).
            if is_bounded_list(emitter, Some(result_ty)) {
                let carrier = type_to_rust(emitter.codegen, result_ty, emitter.types);
                emitter.writer.write(&format!(
                    "faber::trap::ok(<{carrier}>::try_from_vec(\
                     {chain}.map(|{pattern}| {body}).collect::<Vec<{result_rust}>>()), \
                     faber::Trap::Capacity) }}"
                ));
            } else {
                emitter.writer.write(&format!(
                    "{chain}.map(|{pattern}| {body}).collect::<Vec<{result_rust}>>() }}"
                ));
            }
        }
        Shape::Tensor => {
            let params = (0..tensor_temps.len())
                .map(|index| format!("__x{index}"))
                .collect::<Vec<_>>()
                .join(", ");
            let call = match tensor_temps.as_slice() {
                [only] => format!("{only}.convert_elements(|{params}| {body})"),
                [first, second] => format!("{first}.lift_with({second}, |{params}| {body})"),
                [first, second, third] => {
                    format!("{first}.lift_with3({second}, {third}, |{params}| {body})")
                }
                _ => return Err(refusal(shape, form.label())),
            };
            emitter.writer.write(&format!("{call} }}"));
        }
    }
    if let Some(mark) = tensor_mark {
        super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)?;
    }
    Ok(true)
}

/// `tensor<T ∪ none> vel k` and `vel tensor<T>`: each absent cell takes the
/// fallback, a fresh `tensor<T>`.
fn generate_tensor_coalesce(
    emitter: &mut ExprEmitter<'_, '_>,
    nullable: &HirExpression,
    fallback: &HirExpression,
) -> Result<bool, CodegenError> {
    let nullable_cells = register(emitter, nullable.ty).is_some_and(|(shape, lane)| {
        shape == Shape::Tensor && matches!(peeled(emitter, lane), Type::Option(_))
    });
    let fallback_tensor =
        register(emitter, fallback.ty).is_some_and(|(shape, _)| shape == Shape::Tensor);
    if !nullable_cells || (!fallback_tensor && register(emitter, fallback.ty).is_some()) {
        return Err(refusal(Shape::Tensor, "coalesce"));
    }
    let (left, right) = (
        emitter.codegen.temp_name('t', nullable.id.0),
        emitter.codegen.temp_name('t', fallback.id.0),
    );
    let mark = super::conversion_outcome::begin_handled_conversion_match(emitter, None);
    emitter.writer.write(&format!("{{ let {left} = &"));
    emitter.generate_narrowed_use(nullable)?;
    emitter.writer.write(&format!("; let {right}"));
    if fallback_tensor {
        emitter.writer.write(" = &");
        emitter.generate_narrowed_use(fallback)?;
        emitter.writer.write(&format!(
            "; {left}.lift_with({right}, |__x0, __x1| __x0.unwrap_or(__x1)) }}"
        ));
    } else {
        // The fallback takes the cell's value type, not the literal's own.
        let cell =
            register(emitter, nullable.ty).and_then(|(_, lane)| match peeled(emitter, lane) {
                Type::Option(inner) => Some(inner),
                _ => None,
            });
        if let Some(inner) = cell {
            let rust_ty = type_to_rust(emitter.codegen, inner, emitter.types);
            emitter.writer.write(&format!(": {rust_ty} = "));
            emitter.expr_as_type(fallback, inner)?;
        } else {
            emitter.writer.write(" = ");
            emitter.expr(fallback)?;
        }
        emitter.writer.write(&format!(
            "; {left}.convert_elements(|__x0| __x0.unwrap_or({right}.clone())) }}"
        ));
    }
    super::conversion_outcome::write_result_exact_err_outcome_at(emitter, mark, None)?;
    Ok(true)
}

#[cfg(test)]
#[path = "register_lift_refusal_test.rs"]
mod refusal_label_tests;
