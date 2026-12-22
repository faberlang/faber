//! Rust lowering for typed queue/stack elementwise arithmetic.
//!
//! The public carrier owns access order, live-window length, and capacity
//! validation. Nested arithmetic stays in exact element carriers until the
//! result cells are materialized; width and policy apply only at that store.

use super::trap_form;
use super::{
    CodegenError, ExprEmitter, HirBinOp, HirExpression, HirExpressionKind, Type, TypeId, TypeTable,
    type_from_id, type_to_rust,
};
use radix_codegen_shared::runtime_api::{
    DEC_ADD, DEC_DIV, DEC_MUL, DEC_OF, DEC_STORE, DEC_SUB, EXACT_ADD, EXACT_DIV, EXACT_MUL,
    EXACT_STORE, EXACT_SUB, INF_DIV,
};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_types::{NumericWidth, Primitive};

#[derive(Clone, Copy)]
enum Domain {
    Integer,
    Decimal,
    Float(NumericWidth),
    Unbounded,
}

impl Domain {
    fn rust_type(self) -> &'static str {
        match self {
            Self::Integer => "i128",
            Self::Decimal => "(i128, u32)",
            Self::Float(width) => width.rust_type(),
            Self::Unbounded => "faber::Magnus",
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Self::Integer => "0_i128",
            Self::Decimal => "(0_i128, 0_u32)",
            Self::Float(NumericWidth::F32) => "0_f32",
            Self::Float(_) => "0_f64",
            Self::Unbounded => "faber::Magnus::zero()",
        }
    }
}

fn element_type(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match type_from_id(ty, types) {
        Type::Queue(element)
        | Type::BoundedQueue { element, .. }
        | Type::Stack(element)
        | Type::BoundedStack { element, .. } => Some(element),
        _ => None,
    }
}

fn is_collection(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| element_type(ty, types).is_some())
}

pub(super) fn has_arithmetic_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    is_collection(lhs, types) || is_collection(rhs, types)
}

fn arithmetic_domain(element: TypeId, types: &TypeTable) -> Result<Domain, CodegenError> {
    let width = crate::float_cell::effective_width(types, element)
        .ok_or_else(|| gap("element is not numeric"))?;
    if width.is_unbounded() {
        Ok(Domain::Unbounded)
    } else if width.is_decimal() {
        Ok(Domain::Decimal)
    } else if matches!(
        type_from_id(element, types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        Ok(Domain::Float(width))
    } else {
        Ok(Domain::Integer)
    }
}

fn gap(detail: &str) -> CodegenError {
    CodegenError {
        message: format!("queue/stack arithmetic {detail}"),
        args: Vec::new(),
    }
}

pub(super) fn generate_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let result_ty = result_ty.ok_or_else(|| gap("result type is missing"))?;
    let element =
        element_type(result_ty, emitter.types).ok_or_else(|| gap("result is not a carrier"))?;
    let domain = arithmetic_domain(element, emitter.types)?;
    let output = emitter.codegen.temp_name('r', lhs.id.0);
    let result = type_to_rust(emitter.codegen, result_ty, emitter.types);
    emitter
        .writer
        .write(&format!("{{ let {output}: {result} = ("));
    generate_computation(emitter, op, lhs, rhs, result_ty, domain)?;
    emitter
        .writer
        .write(&format!(").sparge(&{}, |value, _| ", domain.zero()));
    write_element_store(emitter, element, domain)?;
    emitter.writer.write(&format!("); {output} }}"));
    Ok(())
}

fn computation_type(
    emitter: &ExprEmitter<'_, '_>,
    ty: TypeId,
    domain: Domain,
) -> Result<String, CodegenError> {
    let element = domain.rust_type();
    match type_from_id(ty, emitter.types) {
        Type::Queue(_) => Ok(format!("faber::Queue<{element}>")),
        Type::Stack(_) => Ok(format!("faber::Stack<{element}>")),
        Type::BoundedQueue { capacity, .. } => {
            let capacity =
                crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
            Ok(format!("faber::QueueN<{element}, {capacity}>"))
        }
        Type::BoundedStack { capacity, .. } => {
            let capacity =
                crate::figura::format_figura(capacity, emitter.types, emitter.codegen.interner());
            Ok(format!("faber::StackN<{element}, {capacity}>"))
        }
        _ => Err(gap("computation is not a carrier")),
    }
}

fn generate_computation(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: TypeId,
    domain: Domain,
) -> Result<(), CodegenError> {
    let lhs_collection = is_collection(lhs, emitter.types);
    let rhs_collection = is_collection(rhs, emitter.types);
    let left = emitter.codegen.temp_name('t', lhs.id.0);
    let right = emitter.codegen.temp_name('t', rhs.id.0);
    let output = emitter.codegen.temp_name('r', rhs.id.0);
    let result = computation_type(emitter, result_ty, domain)?;
    emitter.writer.write(&format!("{{ let {left} = &("));
    generate_operand(emitter, lhs, domain)?;
    emitter.writer.write(&format!("); let {right} = &("));
    generate_operand(emitter, rhs, domain)?;
    // The result type anchors the capacity parameter, including min(N1,N2).
    emitter
        .writer
        .write(&format!("); let {output}: {result} = "));
    if lhs_collection && rhs_collection {
        // The shared trap contract words a length mismatch between two
        // elementwise operands as `list <operation> length mismatch`
        // (`radix_runtime_contract::trap::text::list_lift_length_mismatch`);
        // the emitted text mirrors that wording as a static payload for
        // `ok_static`, so the one stderr line carries the contract text.
        emitter.writer.write(&trap_form::ok_static_open());
        emitter
            .writer
            .write(&format!("{left}.combina({right}, |left, right| "));
    } else if lhs_collection {
        emitter
            .writer
            .write(&format!("{left}.sparge({right}, |left, right| "));
    } else {
        emitter
            .writer
            .write(&format!("{right}.sparge({left}, |right, left| "));
    }
    write_element_computation(emitter, op, domain)?;
    emitter.writer.write(")");
    if lhs_collection && rhs_collection {
        emitter
            .writer
            .write(&format!(".map_err(|_| {:?})", length_mismatch_text(op)));
        emitter.writer.write(")");
    }
    emitter.writer.write(&format!("; {output} }}"));
    Ok(())
}

/// The static length-mismatch text of an elementwise queue/stack operation,
/// mirroring `list_lift_length_mismatch`'s wording for the operations this
/// emitter lowers.
fn length_mismatch_text(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "list add length mismatch",
        HirBinOp::Sub => "list sub length mismatch",
        HirBinOp::Mul | HirBinOp::Hadamard => "list mul length mismatch",
        HirBinOp::Div | HirBinOp::HadamardDiv => "list div length mismatch",
        _ => "list add length mismatch",
    }
}

fn generate_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    domain: Domain,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind
        && has_arithmetic_operand(lhs, rhs, emitter.types)
    {
        let ty = expr
            .ty
            .ok_or_else(|| gap("nested result type is missing"))?;
        return generate_computation(emitter, *op, lhs, rhs, ty, domain);
    }
    if is_collection(expr, emitter.types) {
        if matches!(domain, Domain::Integer | Domain::Decimal) {
            let element = expr
                .ty
                .and_then(|ty| element_type(ty, emitter.types))
                .ok_or_else(|| gap("operand element is missing"))?;
            let width = crate::float_cell::effective_width(emitter.types, element)
                .ok_or_else(|| gap("operand width is missing"))?;
            let native = crate::types::numeric_carrier_rust_type(width);
            emitter.writer.write("(");
            emitter.generate_narrowed_use(expr)?;
            emitter
                .writer
                .write(&format!(").sparge(&0_{native}, |value, _| "));
            if matches!(domain, Domain::Integer) {
                emitter.writer.write("*value as i128");
            } else {
                let of = super::exact_int::helper(&DEC_OF)?;
                emitter.writer.write(&format!("{of}(*value)"));
            }
            emitter.writer.write(")");
            Ok(())
        } else {
            emitter.generate_narrowed_use(expr)
        }
    } else {
        match domain {
            Domain::Integer => super::exact_int::write_exact(emitter, expr, false),
            Domain::Decimal => super::decimal::write_dec(emitter, expr),
            Domain::Float(_) | Domain::Unbounded => emitter.generate_narrowed_use(expr),
        }
    }
}

fn write_element_computation(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    domain: Domain,
) -> Result<(), CodegenError> {
    // `⊙` / `⊘` between two queues or stacks are the elementwise `*` / `/`.
    let op = match op {
        HirBinOp::Hadamard => HirBinOp::Mul,
        HirBinOp::HadamardDiv => HirBinOp::Div,
        other => other,
    };
    let item = match (domain, op) {
        (Domain::Integer, HirBinOp::Add) => Some(&EXACT_ADD),
        (Domain::Integer, HirBinOp::Sub) => Some(&EXACT_SUB),
        (Domain::Integer, HirBinOp::Mul) => Some(&EXACT_MUL),
        (Domain::Integer, HirBinOp::Div) => Some(&EXACT_DIV),
        (Domain::Decimal, HirBinOp::Add) => Some(&DEC_ADD),
        (Domain::Decimal, HirBinOp::Sub) => Some(&DEC_SUB),
        (Domain::Decimal, HirBinOp::Mul) => Some(&DEC_MUL),
        (Domain::Decimal, HirBinOp::Div) => Some(&DEC_DIV),
        (Domain::Unbounded, HirBinOp::Div) => Some(&INF_DIV),
        _ => None,
    };
    // `Magnus` helpers take their operands by value; every other carrier is
    // borrowed inside the closure.
    let borrow = if matches!(domain, Domain::Unbounded) {
        ""
    } else {
        "*"
    };
    if let Some(item) = item {
        let helper = super::exact_int::helper(item)?;
        emitter
            .writer
            .write(&format!("{helper}({borrow}left, {borrow}right)"));
    } else {
        emitter.writer.write(&format!(
            "{borrow}left {} {borrow}right",
            super::ops::binop_to_rust(op)?
        ));
    }
    Ok(())
}

fn write_element_store(
    emitter: &mut ExprEmitter<'_, '_>,
    element: TypeId,
    domain: Domain,
) -> Result<(), CodegenError> {
    if let Type::Alias(_, inner) = emitter.types.get(element) {
        return write_element_store(emitter, *inner, domain);
    }
    match domain {
        Domain::Unbounded => emitter.writer.write("value.clone()"),
        Domain::Decimal => {
            let store = super::exact_int::helper(&DEC_STORE)?;
            emitter
                .writer
                .write(&format!("{store}(*value, \"collection element\", \"\")"));
        }
        Domain::Float(width) => {
            if let Some((policy, width, lo, hi, hi_inclusive)) =
                crate::float_cell::ranged_float_cell(emitter.types, element)
            {
                let display =
                    radix_types::ranged_float_display(policy, width, lo, hi, hi_inclusive);
                let tail = format!(
                    "{:?}",
                    format!(" does not fit in `{display}` (collection element)")
                );
                let lo_expr = crate::float_cell::float_bits_expr(width, lo);
                let fail = super::trap_form::fail_open();
                match policy {
                    radix_types::FloatPolicy::Trapping => {
                        let hi_expr = crate::float_cell::float_bits_expr(width, hi);
                        let hi_op = if hi_inclusive { "<=" } else { "<" };
                        emitter.writer.write(&format!(
                            "{{ if !(*value >= {lo_expr} && *value {hi_op} {hi_expr}) {{ {fail}format_args!(\"{{}}{{}}\", *value, {tail})); }} *value }}"
                        ));
                    }
                    radix_types::FloatPolicy::Saturating => {
                        let hi_clamp = crate::float_cell::ranged_float_clamp_upper_expr(
                            width,
                            hi,
                            hi_inclusive,
                        );
                        emitter.writer.write(&format!(
                            "{{ if value.is_nan() {{ {fail}format_args!(\"{{}}{{}}\", *value, {tail})); }} else if *value < {lo_expr} {{ {lo_expr} }} else if *value > {hi_clamp} {{ {hi_clamp} }} else {{ *value }} }}"
                        ));
                    }
                }
            } else if let Some(saturating_width) =
                crate::float_cell::saturating_float_cell(emitter.types, element)
            {
                let display = format!("saturating<{}>", saturating_width.faber_spelling("float"));
                let tail = format!(
                    "{:?}",
                    format!(" does not fit in `{display}` (collection element)")
                );
                let (lo_expr, hi_expr) =
                    crate::float_cell::unranged_saturating_bounds(saturating_width);
                let fail = super::trap_form::fail_open();
                emitter.writer.write(&format!(
                    "{{ if value.is_nan() {{ {fail}format_args!(\"{{}}{{}}\", *value, {tail})); }} else if *value < {lo_expr} {{ {lo_expr} }} else if *value > {hi_expr} {{ {hi_expr} }} else {{ *value }} }}"
                ));
            } else if crate::float_cell::trapping_float_cell(emitter.types, element).is_some() {
                let ty = width.rust_type();
                emitter.writer.write(&format!("{{ if !value.is_finite() {{ {}format_args!(\"{{value}} does not fit in `{ty}` (collection element)\")); }} *value }}", super::trap_form::fail_open()));
            } else {
                emitter.writer.write("*value");
            }
        }
        Domain::Integer => {
            let width = crate::float_cell::effective_width(emitter.types, element)
                .ok_or_else(|| gap("result width is missing"))?;
            let ty = crate::types::numeric_carrier_rust_type(width);
            match emitter.types.get(element) {
                Type::ModularWord(_) if width.is_non_native_int() => {
                    super::ops::write_word_reduced_value(emitter, width, |e| {
                        e.writer.write("*value");
                        Ok(())
                    })?;
                }
                Type::ModularWord(_) => emitter.writer.write(&format!("(*value as {ty})")),
                Type::SaturatingWord(_) if width.is_non_native_int() => {
                    let Some((lo, hi)) = width.integer_range() else {
                        return Err(gap("result width has no finite range"));
                    };
                    emitter
                        .writer
                        .write(&format!("((*value).clamp({lo}_i128, {hi}_i128) as {ty})"));
                }
                Type::SaturatingWord(_) => emitter.writer.write(&format!(
                    "((*value).clamp(i128::from({ty}::MIN), i128::from({ty}::MAX)) as {ty})"
                )),
                _ => {
                    let site = HirStoreSite {
                        kind: HirStoreKind::Element,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    };
                    let store = super::exact_int::store_helper(&EXACT_STORE, &site)?;
                    if width.is_non_native_int() {
                        let Some((lo, hi)) = width.integer_range() else {
                            return Err(gap("result width has no finite range"));
                        };
                        let tail = format!(
                            "{:?}",
                            format!(
                                " does not fit in `{}` (collection element)",
                                width.faber_spelling("integer")
                            )
                        );
                        let fail = super::trap_form::fail_open();
                        emitter.writer.write(&format!("{{ if *value < {lo}_i128 || *value > {hi}_i128 {{ {fail}format_args!(\"{{}}{{}}\", *value, {tail})); }} "));
                    }
                    emitter
                        .writer
                        .write(&format!("{store}::<{ty}>(*value, \"collection element\")"));
                    if width.is_non_native_int() {
                        emitter.writer.write(" }");
                    }
                }
            }
        }
    }
    Ok(())
}
