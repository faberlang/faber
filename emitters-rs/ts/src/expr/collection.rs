// TypeScript expression collection helpers.

use radix_codegen_shared::unsupported::{self, Target};

fn write_unary_expr(
    codegen: &TsCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match op {
        HirUnOp::Neg if decimal_expr_width(operand, codegen).is_some() => {
            // D11.7: negation is exact; the store rounds.
            writer.write(&format!(
                "{}({}(",
                codegen.runtime_helper(&DEC_STORE),
                codegen.runtime_helper(&DEC_NEG)
            ));
            write_dec(codegen, operand, writer)?;
            writer.write("), \"\", \"\")");
        }
        HirUnOp::Neg => {
            writer.write("-");
            generate_expr(codegen, operand, writer)?;
        }
        HirUnOp::Not => {
            writer.write("!");
            generate_expr(codegen, operand, writer)?;
        }
        HirUnOp::BitNot => {
            writer.write("~");
            generate_expr(codegen, operand, writer)?;
        }
    }
    Ok(())
}

/// Whether a `≈` operand is a scaled decimal or a dynamic integer carrier, so
/// it needs [`write_fuzzy_operand`]'s conversion (and single evaluation).
fn fuzzy_operand_converts(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    decimal_expr_width(expr, codegen).is_some()
        || expr.ty.is_some_and(|ty| {
            crate::types::is_dynamic_integer_type(exact::peel(codegen.types.get(ty), codegen.types))
        })
}

/// One `≈` operand as a JS `number` (ruling 22): a decimal carrier is a
/// scaled integer, so it is unscaled by its static type; dynamic integers
/// convert to number only for the deliberately approximate comparison.
fn write_fuzzy_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if decimal_expr_width(expr, codegen).is_some() {
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_F64)));
        write_dec(codegen, expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    if fuzzy_operand_converts(expr, codegen) {
        writer.write("Number(");
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
        Ok(())
    } else {
        generate_expr(codegen, expr, writer)
    }
}

/// `≈` / `≉`: integer pairs use the exact scaled relative-tolerance rule.
/// Pairs involving a float use relative tolerance `1e-9` in the float
/// operand's width (`f32` when only `f32` floats take part, else `f64`).
/// Converting or `f32` comparisons evaluate each operand once.
fn write_fuzzy_comparison(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if [lhs, rhs].into_iter().all(|operand| {
        operand
            .ty
            .is_some_and(|ty| exact::shape_of_type_id(codegen.types, ty).is_some())
    }) {
        if op == HirBinOp::FuzzyNotEq {
            writer.write("!");
        }
        // Reuse the unbounded helper: the scaled difference must not round
        // through f64 or overflow even when both cells are narrow integers.
        writer.write(&format!(
            "{}(BigInt(",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::INF_APPROX)
        ));
        generate_expr(codegen, lhs, writer)?;
        writer.write("), BigInt(");
        generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        return Ok(());
    }
    let mut saw_f32 = false;
    for operand in [lhs, rhs] {
        match operand
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        {
            Some(
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F64),
            ) => {
                saw_f32 = false;
                break;
            }
            Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) => saw_f32 = true,
            _ => {}
        }
    }
    if matches!(op, HirBinOp::FuzzyNotEq) {
        writer.write("!");
    }
    if !saw_f32 && !fuzzy_operand_converts(lhs, codegen) && !fuzzy_operand_converts(rhs, codegen) {
        // Plain `number` operands at f64 width: the direct compare.
        writer.write("(Math.abs(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(" - ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(") <= 1e-9 * Math.max(Math.abs(");
        generate_expr(codegen, lhs, writer)?;
        writer.write("), Math.abs(");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")))");
        return Ok(());
    }
    writer.write(if saw_f32 {
        "((a: number, b: number) => { const x = Math.fround(a), y = Math.fround(b); return Math.abs(Math.fround(x - y)) <= Math.fround(Math.fround(1e-9) * Math.max(Math.abs(x), Math.abs(y))); })("
    } else {
        "((a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b)))("
    });
    write_fuzzy_operand(codegen, lhs, writer)?;
    writer.write(", ");
    write_fuzzy_operand(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Glyph products on the builtin carriers: `⋅` dispatches by operand rank,
/// `×` is the three-lane cross product, and `⊗` is the vector outer product.
/// Each contraction uses the operands in their written order. Integer terms
/// stay exact through the shared split carrier; result cells apply their own
/// policy once when the completed value lands in the result.
fn try_generate_glyph_product(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let lhs_ty = lhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let rhs_ty = rhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    match (op, lhs_ty, rhs_ty) {
        (HirBinOp::Dot, Some(Type::Vector(left_elem, _)), Some(Type::Vector(_right_elem, _))) => {
            write_vector_dot(codegen, lhs, rhs, *left_elem, expr.ty, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, Some(Type::Matrix(left_elem, _)), Some(Type::Matrix(_, _))) => {
            write_matrix_matmul(codegen, lhs, rhs, *left_elem, expr, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, Some(Type::Matrix(left_elem, _)), Some(Type::Vector(_, _))) => {
            write_matrix_vector_product(codegen, lhs, rhs, *left_elem, expr.ty, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, Some(Type::Vector(left_elem, _)), Some(Type::Matrix(_, _))) => {
            write_vector_matrix_product(codegen, lhs, rhs, *left_elem, expr.ty, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, Some(Type::Tensor(..)), Some(Type::Tensor(..))) => {
            tensor_lift::generate_matmul(codegen, lhs, rhs, writer)?;
            Ok(true)
        }
        (HirBinOp::Cross, Some(Type::Vector(left_elem, _)), Some(Type::Vector(_, _))) => {
            write_vector_cross(codegen, lhs, rhs, *left_elem, expr.ty, writer)?;
            Ok(true)
        }
        (HirBinOp::TensorProduct, Some(Type::Vector(left_elem, _)), Some(Type::Vector(_, _))) => {
            write_vector_outer(codegen, lhs, rhs, *left_elem, expr, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn glyph_element_type(codegen: &TsCodegen<'_>, ty: TypeId) -> Result<TypeId, CodegenError> {
    match exact::peel(codegen.types.get(ty), codegen.types) {
        Type::Vector(element, _) | Type::Matrix(element, _) => Ok(*element),
        _ => Err(CodegenError {
            message: "glyph product result is not a vector or matrix".to_owned(),
            args: Vec::new(),
        }),
    }
}

fn is_f32_glyph_element(codegen: &TsCodegen<'_>, element: TypeId) -> bool {
    matches!(
        exact::peel(codegen.types.get(element), codegen.types),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    )
}

fn write_glyph_product_term(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    left: &str,
    right: &str,
    writer: &mut CodeWriter,
) {
    if exact::shape_of_type_id(codegen.types, element).is_some() {
        writer.write(&format!(
            "{}(",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_MUL)
        ));
        writer.write(left);
        writer.write(", ");
        writer.write(right);
        writer.write(")");
    } else if is_f32_glyph_element(codegen, element) {
        writer.write("Math.fround(");
        writer.write(left);
        writer.write(" * ");
        writer.write(right);
        writer.write(")");
    } else {
        writer.write(left);
        writer.write(" * ");
        writer.write(right);
    }
}

fn write_glyph_sum(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    sum: &str,
    term: impl FnOnce(&mut CodeWriter),
    writer: &mut CodeWriter,
) {
    if exact::shape_of_type_id(codegen.types, element).is_some() {
        writer.write(&format!(
            "{}(",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_ADD)
        ));
        writer.write(sum);
        writer.write(", ");
        term(writer);
        writer.write(")");
    } else if is_f32_glyph_element(codegen, element) {
        writer.write("Math.fround(");
        writer.write(sum);
        writer.write(" + ");
        term(writer);
        writer.write(")");
    } else {
        writer.write(sum);
        writer.write(" + ");
        term(writer);
    }
}

/// Apply the element policy to a finished glyph result cell. The contraction
/// is exact; wrapping, clamping, trapping and f32 rounding happen only here.
fn write_glyph_cell_store(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(shape) = exact::shape_of_type_id(codegen.types, element) {
        // Wide saturating/trapping stores emit bigint bounds; a plain-number
        // glyph total would take the runtime's mixed-carrier branch and skip
        // the clamp/check, so force the wide value to bigint first.
        let value_bi;
        let value = if crate::types::is_bigint_word(shape.width) {
            value_bi = format!("BigInt({value})");
            &value_bi
        } else {
            value
        };
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Assignment,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        match shape.policy {
            exact::Policy::Trapping => {
                let store = codegen
                    .runtime_store_helper(&radix_codegen_shared::runtime_api::EXACT_STORE, &site);
                let (lo, hi) = shape.bounds();
                let (lo, hi) = (shape.bound_js(lo), shape.bound_js(hi));
                writer.write(&format!(
                    "{store}({value}, {lo}, {hi}, {}, \"collection element\", \"\")",
                    exact::js_string(&shape.trap_name())
                ));
            }
            exact::Policy::Wrapping if shape.range.is_some() => {
                return exact::write_ranged_wrap_store(
                    shape,
                    |writer| {
                        writer.write(value);
                        Ok(())
                    },
                    writer,
                );
            }
            exact::Policy::Wrapping => {
                let wrap = codegen
                    .runtime_store_helper(&radix_codegen_shared::runtime_api::EXACT_WRAP, &site);
                writer.write(&format!(
                    "{wrap}({value}, {}, {})",
                    shape.width.int_bit_width().unwrap_or(64),
                    shape.width.is_signed_int()
                ));
            }
            exact::Policy::Saturating => {
                let clamp = codegen
                    .runtime_store_helper(&radix_codegen_shared::runtime_api::EXACT_CLAMP, &site);
                let (lo, hi) = shape.bounds();
                let (lo, hi) = (shape.bound_js(lo), shape.bound_js(hi));
                writer.write(&format!("{clamp}({value}, {lo}, {hi})"));
            }
        }
        return Ok(());
    }

    if let Some(cell) = ranged_float::cell(codegen, element) {
        ranged_float::write_store_wrapper_str(
            codegen,
            cell,
            " (collection element)",
            value,
            writer,
        );
        return Ok(());
    }

    if let Some(width) = exact::saturating_float_cell(codegen, element) {
        let message = exact::js_string(&format!(
            "NaN does not fit in `saturating<{}>` (collection element)",
            width.rust_type()
        ));
        writer.write(&format!(
            "((__s: number): number => {{ const __r = {}; if (Number.isNaN(__r)) {{ throw __faberRaise({message},70,false); }} return {}; }})({value})",
            exact::saturating_float_rounded(codegen, width),
            exact::saturating_float_clamp(width)
        ));
        return Ok(());
    }

    if let Some(width) = exact::trapping_float_cell(codegen, element) {
        let rounded = exact::float_cell_rounded(width);
        let fault = exact::float_cell_fault(width);
        let message = exact::js_string(&format!(
            " does not fit in `{}` (collection element)",
            width.rust_type()
        ));
        writer.write(&format!(
            "((__s: number): number => {{ const __r = {rounded}; if ({fault}) {{ throw __faberRaise((Number.isFinite(__r) ? String(__r) : Number.isNaN(__r) ? \"NaN\" : __r > 0 ? \"inf\" : \"-inf\") + {message},70,false); }} return __r; }})({value})"
        ));
        return Ok(());
    }

    if matches!(
        exact::peel(codegen.types.get(element), codegen.types),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ) {
        writer.write("Math.fround(");
        writer.write(value);
        writer.write(")");
    } else {
        writer.write(value);
    }
    Ok(())
}

fn write_result_cell_map(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    source: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(source);
    writer.write(".map((cell: any) => ");
    write_glyph_cell_store(codegen, element, "cell", writer)?;
    writer.write(")");
    Ok(())
}

fn write_matrix_constructor(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("new ");
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX));
    writer.write("<");
    writer.write(&types::type_to_ts(codegen, element)?);
    writer.write(">(out.map((cell: any) => ");
    write_glyph_cell_store(codegen, element, "cell", writer)?;
    writer.write("), [rows, cols])");
    Ok(())
}

fn write_vector_dot(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((left: any[], right: any[]) => { if (left.length !== right.length) { throw __faberRaise(\"vector productum shape mismatch\",70,false); } let total: any = 0; for (let i = 0; i < left.length; i++) { total = ");
    write_glyph_sum(
        codegen,
        input_element,
        "total",
        |writer| {
            write_glyph_product_term(codegen, input_element, "left[i]", "right[i]", writer);
        },
        writer,
    );
    writer.write("; } return ");
    if let Some(result_ty) = result_ty {
        write_glyph_cell_store(codegen, result_ty, "total", writer)?;
    } else {
        writer.write("total");
    }
    writer.write("; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_matrix_matmul(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let output_element = glyph_element_type(
        codegen,
        result.ty.ok_or_else(|| CodegenError {
            message: "matrix product has no result type".to_owned(),
            args: Vec::new(),
        })?,
    )?;
    writer.write("((left: any, right: any) => { const rows = left.shape[0], inner = left.shape[1], cols = right.shape[1]; if (left.shape[1] !== right.shape[0]) { throw __faberRaise(\"matrix productum shape mismatch\",70,false); } const out: any[] = new Array(rows * cols).fill(0); for (let i = 0; i < rows; i++) { for (let k = 0; k < inner; k++) { const lv = left.data[i * inner + k]; for (let j = 0; j < cols; j++) { out[i * cols + j] = ");
    write_glyph_sum(
        codegen,
        input_element,
        "out[i * cols + j]",
        |writer| {
            write_glyph_product_term(
                codegen,
                input_element,
                "lv",
                "right.data[k * cols + j]",
                writer,
            );
        },
        writer,
    );
    writer.write("; } } } return ");
    write_matrix_constructor(codegen, output_element, writer)?;
    writer.write("; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_matrix_vector_product(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let output_element = glyph_element_type(
        codegen,
        result_ty.ok_or_else(|| CodegenError {
            message: "matrix-vector product has no result type".to_owned(),
            args: Vec::new(),
        })?,
    )?;
    writer.write("((left: any, right: any[]) => { const rows = left.shape[0], cols = left.shape[1]; if (cols !== right.length) { throw __faberRaise(\"matrix application shape mismatch\",70,false); } const out: any[] = new Array(rows); for (let i = 0; i < rows; i++) { let total: any = 0; for (let k = 0; k < cols; k++) { total = ");
    write_glyph_sum(
        codegen,
        input_element,
        "total",
        |writer| {
            write_glyph_product_term(
                codegen,
                input_element,
                "left.data[i * cols + k]",
                "right[k]",
                writer,
            );
        },
        writer,
    );
    writer.write("; } out[i] = total; } return ");
    write_result_cell_map(codegen, output_element, "out", writer)?;
    writer.write("; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_vector_matrix_product(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let output_element = glyph_element_type(
        codegen,
        result_ty.ok_or_else(|| CodegenError {
            message: "vector-matrix product has no result type".to_owned(),
            args: Vec::new(),
        })?,
    )?;
    writer.write("((left: any[], right: any) => { const rows = right.shape[0], cols = right.shape[1]; if (left.length !== rows) { throw __faberRaise(\"matrix productum shape mismatch\",70,false); } const out: any[] = new Array(cols); for (let j = 0; j < cols; j++) { let total: any = 0; for (let i = 0; i < rows; i++) { total = ");
    write_glyph_sum(
        codegen,
        input_element,
        "total",
        |writer| {
            write_glyph_product_term(
                codegen,
                input_element,
                "left[i]",
                "right.data[i * cols + j]",
                writer,
            );
        },
        writer,
    );
    writer.write("; } out[j] = total; } return ");
    write_result_cell_map(codegen, output_element, "out", writer)?;
    writer.write("; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_glyph_cross_component(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    left_a: &str,
    right_a: &str,
    left_b: &str,
    right_b: &str,
    writer: &mut CodeWriter,
) {
    if exact::shape_of_type_id(codegen.types, element).is_some() {
        writer.write(&format!(
            "{}(",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_SUB)
        ));
        write_glyph_product_term(codegen, element, left_a, right_a, writer);
        writer.write(", ");
        write_glyph_product_term(codegen, element, left_b, right_b, writer);
        writer.write(")");
    } else if is_f32_glyph_element(codegen, element) {
        writer.write("Math.fround(Math.fround(");
        writer.write(left_a);
        writer.write(" * ");
        writer.write(right_a);
        writer.write(") - Math.fround(");
        writer.write(left_b);
        writer.write(" * ");
        writer.write(right_b);
        writer.write("))");
    } else {
        writer.write(left_a);
        writer.write(" * ");
        writer.write(right_a);
        writer.write(" - ");
        writer.write(left_b);
        writer.write(" * ");
        writer.write(right_b);
    }
}

fn write_vector_cross(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let output_element = glyph_element_type(
        codegen,
        result_ty.ok_or_else(|| CodegenError {
            message: "cross product has no result type".to_owned(),
            args: Vec::new(),
        })?,
    )?;
    writer.write("((left: any[], right: any[]) => {");
    for (index, (a, b, c, d)) in [(1, 2, 2, 1), (2, 0, 0, 2), (0, 1, 1, 0)]
        .into_iter()
        .enumerate()
    {
        if index > 0 {
            writer.write("; ");
        }
        writer.write("const v");
        writer.write(&index.to_string());
        writer.write(" = ");
        write_glyph_cross_component(
            codegen,
            input_element,
            &format!("left[{a}]"),
            &format!("right[{b}]"),
            &format!("left[{c}]"),
            &format!("right[{d}]"),
            writer,
        );
    }
    writer.write("; return [");
    for index in 0..3 {
        if index > 0 {
            writer.write(", ");
        }
        let name = format!("v{index}");
        write_glyph_cell_store(codegen, output_element, &name, writer)?;
    }
    writer.write("]; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_vector_outer(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    result: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let output_element = glyph_element_type(
        codegen,
        result.ty.ok_or_else(|| CodegenError {
            message: "outer product has no result type".to_owned(),
            args: Vec::new(),
        })?,
    )?;
    writer.write("((left: any[], right: any[]) => { const rows = left.length, cols = right.length; const out: any[] = left.flatMap((lv: any) => right.map((rv: any) => ");
    write_glyph_product_term(codegen, input_element, "lv", "rv", writer);
    writer.write(")); return ");
    write_matrix_constructor(codegen, output_element, writer)?;
    writer.write("; })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// The carrier method used by `matrix.matmul(other)` follows the same
/// operand-order and element-store rules as the `⋅` glyph.
fn try_generate_matrix_matmul(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [other] = args else {
        return Ok(false);
    };
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        != Some(radix_intrinsics::IntrinsicId::Matmul)
    {
        return Ok(false);
    }
    let Some(Type::Matrix(element, _)) = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    else {
        return Ok(false);
    };
    if !matches!(
        other
            .expr
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Matrix(..))
    ) {
        return Ok(false);
    }
    write_matrix_matmul(codegen, receiver, &other.expr, *element, expr, writer)?;
    Ok(true)
}

/// Lower the matrix methods whose runtime names are part of the TypeScript
/// carrier contract. In particular, the translated reader spellings `apply`
/// and `invert` resolve to `applica` and `inversa` here; the inverse remains
/// nullable for singular matrices.
fn try_generate_matrix_method(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(Type::Matrix(_, _)) = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    else {
        return Ok(false);
    };

    match (
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        args,
    ) {
        (Some(radix_intrinsics::IntrinsicId::Apply), [vector]) => {
            let Some(Type::Matrix(input_element, _)) = receiver
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
            else {
                return Ok(false);
            };
            write_matrix_vector_product(
                codegen,
                receiver,
                &vector.expr,
                *input_element,
                expr.ty,
                writer,
            )?;
            Ok(true)
        }
        (Some(radix_intrinsics::IntrinsicId::Invert), []) => {
            let result_ty = expr.ty.ok_or_else(|| CodegenError {
                message: "matrix inversa result has no type".to_owned(),
                args: Vec::new(),
            })?;
            let inner = match normalize_receiver_type(codegen.types.get(result_ty), codegen) {
                Type::Option(inner) => *inner,
                _ => return Ok(false),
            };
            let element = glyph_element_type(codegen, inner)?;
            writer.write("((__m: any) => __m === null ? null : new ");
            writer
                .write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX));
            writer.write("<");
            writer.write(&types::type_to_ts(codegen, element)?);
            writer.write(">(");
            write_result_cell_map(codegen, element, "__m.data", writer)?;
            writer.write(", __m.shape))( ");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".inversa())");
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Membership (`∈` / `∉`, the resolved `InRange` / `Between` and their
/// negations) and reverse membership (`∋` / `∌`, `Contains` / `NotContains`).
/// Forward text membership and all reverse forms bind LHS strictly before RHS
/// inside an IIFE so written evaluation order and single evaluation hold.
/// Spaces and ledgers fail closed.
fn try_generate_membership(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrapped: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(op, HirBinOp::Contains | HirBinOp::NotContains) {
        let negated = matches!(op, HirBinOp::NotContains);
        let lhs_type = lhs
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
        let method = match lhs_type {
            Some(Type::Space(_)) => {
                return Err(CodegenError {
                    message: "reverse membership over spaces is not yet supported on TypeScript"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            Some(Type::Ledger(..)) => {
                return Err(CodegenError {
                    message: "reverse membership over ledger is not yet supported on TypeScript"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            Some(Type::Range(..)) => "continet",
            Some(
                Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. },
            ) => "includes",
            Some(Type::Set(_) | Type::Map(_, _)) => "has",
            _ => {
                return Err(CodegenError {
                    message:
                        "reverse membership requires a collection, range, or text left operand"
                            .to_owned(),
                    args: Vec::new(),
                });
            }
        };
        let delimit = negated && wrapped;
        if delimit {
            writer.write("(");
        }
        if negated {
            writer.write("!");
        }
        writer.write("(() => { const __lhs = ");
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &lhs.kind
            && matches!(lhs_type, Some(Type::Range(..)))
        {
            write_intervallum_expr(
                codegen,
                start,
                end,
                *kind,
                step.as_deref(),
                *descending,
                lhs.ty,
                writer,
            )?;
        } else {
            generate_expr(codegen, lhs, writer)?;
        }
        writer.write("; const __rhs = ");
        generate_expr_bare(codegen, rhs, writer)?;
        writer.write("; return __lhs.");
        writer.write(method);
        writer.write("(__rhs); })()");
        if delimit {
            writer.write(")");
        }
        return Ok(true);
    }
    let (negated, range) = match op {
        HirBinOp::InRange => (false, true),
        HirBinOp::NotInRange => (true, true),
        HirBinOp::Between => (false, false),
        HirBinOp::NotBetween => (true, false),
        _ => return Ok(false),
    };
    let rhs_type = rhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let method = if range {
        if !matches!(rhs_type, Some(Type::Range(..))) {
            return Err(CodegenError {
                message: "range membership requires an intervallum right operand".to_owned(),
                args: Vec::new(),
            });
        }
        "continet"
    } else {
        match rhs_type {
            Some(
                Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. },
            ) => {
                let delimit = negated && wrapped;
                if delimit {
                    writer.write("(");
                }
                if negated {
                    writer.write("!");
                }
                writer.write("(() => { const __lhs = ");
                generate_expr_bare(codegen, lhs, writer)?;
                writer.write("; const __rhs = ");
                generate_expr_bare(codegen, rhs, writer)?;
                writer.write("; return __rhs.includes(__lhs); })()");
                if delimit {
                    writer.write(")");
                }
                return Ok(true);
            }
            Some(Type::Space(_)) => {
                return Err(CodegenError {
                    message: "membership over spaces is not yet supported on TypeScript".to_owned(),
                    args: Vec::new(),
                });
            }
            Some(Type::Ledger(..)) => {
                return Err(CodegenError {
                    message: "membership over ledger is not yet supported on TypeScript".to_owned(),
                    args: Vec::new(),
                });
            }
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }) => {
                "includes"
            }
            Some(Type::Set(_) | Type::Map(_, _)) => "has",
            Some(Type::Range(..)) => "continet",
            _ => {
                return Err(CodegenError {
                    message: "collection membership requires a list, set, map, text, or intervallum right operand".to_owned(),
                    args: Vec::new(),
                });
            }
        }
    };
    let delimit = negated && wrapped;
    if delimit {
        writer.write("(");
    }
    if negated {
        writer.write("!");
    }
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        ..
    } = &rhs.kind
        && matches!(rhs_type, Some(Type::Range(..)))
    {
        // A literal range names its bound type: bare `new intervallum.Intervallum(0, 10)`
        // infers the literal union `0 | 10` and `continet(5)` then fails
        // strict type-checking.
        write_intervallum_expr(
            codegen,
            start,
            end,
            *kind,
            step.as_deref(),
            *descending,
            rhs.ty,
            writer,
        )?;
    } else {
        generate_expr(codegen, rhs, writer)?;
    }
    writer.write(".");
    writer.write(method);
    writer.write("(");
    generate_expr_bare(codegen, lhs, writer)?;
    writer.write(")");
    if delimit {
        writer.write(")");
    }
    Ok(true)
}

fn binop_to_ts(op: HirBinOp) -> Result<&'static str, CodegenError> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    match op {
        Add => Ok("+"),
        Sub => Ok("-"),
        Mul => Ok("*"),
        Div => Ok("/"),
        Mod => Ok("%"),
        Eq | StrictEq | ApproxEq | FuzzyEq | Is => Ok("==="),
        NotEq | StrictNotEq | ApproxNotEq | FuzzyNotEq | IsNot => Ok("!=="),
        Lt => Ok("<"),
        Gt => Ok(">"),
        LtEq => Ok("<="),
        GtEq => Ok(">="),
        And => Ok("&&"),
        Or => Ok("||"),
        Coalesce => Ok("??"),
        BitAnd => Ok("&"),
        BitOr => Ok("|"),
        BitXor => Ok("^"),
        Shl => Ok("<<"),
        Shr => Ok(">>"),
        // Membership is routed to `try_generate_membership` before the token
        // map; reaching here is a codegen contract failure, never `&&`.
        InRange | Between | NotInRange | NotBetween => Err(CodegenError {
            message: "membership `∈` / `∉` has no TypeScript operator token".to_owned(),
            args: Vec::new(),
        }),
        Contains | NotContains => Err(CodegenError {
            message: "reverse membership `∋` / `∌` has no TypeScript operator token".to_owned(),
            args: Vec::new(),
        }),
        // Interim 1A: glyph products fail closed on the TS lane; Phase 3 parity.
        Dot | Cross | TensorProduct | Hadamard | HadamardDiv | TrueDiv => {
            Err(unsupported::glyph_binop(op, Target::HirTypeScript))
        }
    }
}

/// The operation word the list-lift length trap names, matching the MIR lift's
/// `mismatch_operation` so every backend reads the same contract message.
fn list_lift_operation(op: HirBinOp) -> Result<&'static str, CodegenError> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    Ok(match op {
        Add => "add",
        Sub => "sub",
        Mul | Hadamard => "mul",
        Div | HadamardDiv => "div",
        Mod => "mod",
        TrueDiv => "true div",
        Lt => "lt",
        Gt => "gt",
        LtEq => "lt-eq",
        GtEq => "gt-eq",
        Eq | StrictEq | ApproxEq | FuzzyEq | Is => "value-eq",
        NotEq | StrictNotEq | ApproxNotEq | FuzzyNotEq | IsNot => "value-not-eq",
        And => "and",
        Or => "or",
        Dot | Cross | TensorProduct | Coalesce | BitAnd | BitOr | BitXor | Shl | Shr | InRange
        | Between | NotInRange | NotBetween | Contains | NotContains => {
            return Err(CodegenError {
                message: format!("unsupported TypeScript list lift operation: {op:?}"),
                args: Vec::new(),
            });
        }
    })
}

fn is_list_family_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
    )
}

fn is_list_arithmetic_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> bool {
    [lhs.ty, rhs.ty]
        .into_iter()
        .flatten()
        .any(|ty| is_list_family_type(normalize_receiver_type(codegen.types.get(ty), codegen)))
}

/// Whether `lhs op rhs` is an elementwise list lift: a list operand on one
/// side and an op the carrier lowers per element. Comparisons and equality
/// lift only when the result is a list of bivalens — a whole-value verdict
/// keeps its own structural reader. An unbounded float result (`÷`) lifts
/// through the plain operator like the scalar row does.
fn is_list_lift_operand(
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> bool {
    if !is_list_arithmetic_operand(lhs, rhs, codegen) {
        return false;
    }
    let lifts = matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv
            | HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    );
    if !lifts {
        return false;
    }
    // A comparison's elementwise shape is proven by a list result; a
    // boolean verdict is the whole-value reader's row (still handled
    // below it).
    if matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    ) {
        return expr.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Array(element) | Type::BoundedArray { element, .. }
                    if matches!(
                        codegen.types.get(*element),
                        Type::Primitive(Primitive::Bool)
                    )
            )
        });
    }
    true
}

fn is_queue_stack_arithmetic_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> bool {
    [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::Queue(_) | Type::BoundedQueue { .. } | Type::Stack(_) | Type::BoundedStack { .. }
        )
    })
}

fn list_family_element_type(ty: &Type) -> Option<TypeId> {
    match ty {
        Type::Array(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => Some(*element),
        _ => None,
    }
}

fn list_integer_operand(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let Some(ty) = expr.ty else {
        return matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_)));
    };
    let resolved = normalize_receiver_type(codegen.types.get(ty), codegen);
    let value_type = list_family_element_type(resolved).unwrap_or(ty);
    exact::shape_of_type_id(codegen.types, value_type).is_some()
}

fn list_elementwise_helper(
    op: HirBinOp,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<&'static radix_codegen_shared::runtime_api::RuntimeItem> {
    if list_integer_operand(lhs, codegen) && list_integer_operand(rhs, codegen) {
        if op == HirBinOp::TrueDiv {
            return Some(&radix_codegen_shared::runtime_api::EXACT_TRUE_DIV);
        }
        return exact::exact_fn(op);
    }
    if op == HirBinOp::Mod {
        let is_float = expr
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
            .and_then(list_family_element_type)
            .is_some_and(|element| {
                matches!(
                    exact::peel(codegen.types.get(element), codegen.types),
                    Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
                )
            });
        if is_float {
            return Some(&radix_codegen_shared::runtime_api::EXACT_FLOAT_REM);
        }
    }
    None
}

fn write_list_elementwise_value(
    codegen: &TsCodegen<'_>,
    helper: Option<&radix_codegen_shared::runtime_api::RuntimeItem>,
    binop: HirBinOp,
    store_element: Option<TypeId>,
    left: &str,
    op: &str,
    right: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let (Some(element), Some(helper), Some(shape)) = (
        store_element,
        helper,
        store_element.and_then(|element| exact::shape_of_type_id(codegen.types, element)),
    ) {
        // Wide add/sub/mul can exceed the 64-bit exact helper envelope before
        // the destination policy gets to reduce or reject the result.
        let mut value = if crate::types::is_bigint_word(shape.width) {
            match binop {
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul => {
                    format!("(BigInt({left}) {op} BigInt({right}))")
                }
                _ => format!("{}({left}, {right})", codegen.runtime_helper(helper)),
            }
        } else {
            format!("{}({left}, {right})", codegen.runtime_helper(helper))
        };
        // Force wide ranged stores through the runtime's exact bigint bounds path.
        if shape.range.is_some() && crate::types::is_bigint_word(shape.width) {
            value = format!("BigInt({value})");
        }
        let narrow = !crate::types::is_dynamic_integer_type(exact::peel(
            codegen.types.get(element),
            codegen.types,
        ));
        if narrow {
            writer.write("Number(");
        }
        write_glyph_cell_store(codegen, element, &value, writer)?;
        if narrow {
            writer.write(")");
        }
        return Ok(());
    }
    if let Some(helper) = helper {
        writer.write(&codegen.runtime_helper(helper));
        writer.write("(");
        writer.write(left);
        writer.write(", ");
        writer.write(right);
        writer.write(")");
    } else {
        writer.write(left);
        writer.write(" ");
        writer.write(op);
        writer.write(" ");
        writer.write(right);
    }
    Ok(())
}

fn generate_list_elementwise(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let lhs_is_list = lhs.ty.is_some_and(|ty| {
        is_list_family_type(normalize_receiver_type(codegen.types.get(ty), codegen))
    });
    let rhs_is_list = rhs.ty.is_some_and(|ty| {
        is_list_family_type(normalize_receiver_type(codegen.types.get(ty), codegen))
    });
    // `⊙` / `⊘` are the elementwise `*` / `/`. `÷` keeps `TrueDiv` for
    // integer helper dispatch (and skips integer normalization), while its
    // float fallback emits `/`.
    let op = match op {
        HirBinOp::Hadamard => HirBinOp::Mul,
        HirBinOp::HadamardDiv => HirBinOp::Div,
        other => other,
    };
    let operation = list_lift_operation(op)?;
    let token = match op {
        HirBinOp::TrueDiv => "/",
        other => binop_to_ts(other)?,
    };
    let helper = list_elementwise_helper(op, expr, lhs, rhs, codegen);
    let result_element = expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .and_then(list_family_element_type);
    let store_element = result_element.filter(|element| {
        helper.is_some()
            && op != HirBinOp::TrueDiv
            && exact::shape_of_type_id(codegen.types, *element).is_some()
            && !matches!(
                exact::peel(codegen.types.get(*element), codegen.types),
                Type::Primitive(Primitive::Int)
            )
    });
    writer.write("((left: any, right: any): any[] => { ");
    if lhs_is_list && rhs_is_list {
        writer.write("if (!Array.isArray(left) || !Array.isArray(right)) throw __faberRaise(\"list elementwise operand mismatch\",70,false); ");
        let mismatch = radix_runtime_contract::trap::text::list_lift_length_mismatch(operation);
        writer.write(&format!(
            "if (left.length !== right.length) throw __faberRaise(\"{mismatch}\",70,false); "
        ));
        writer.write("return left.map((value: any, index: number) => ");
        write_list_elementwise_value(
            codegen,
            helper,
            op,
            store_element,
            "value",
            token,
            "right[index]",
            writer,
        )?;
        writer.write(");");
    } else if lhs_is_list {
        writer.write(
            "if (!Array.isArray(left)) throw __faberRaise(\"list elementwise operand mismatch\",70,false); ",
        );
        writer.write("return left.map((value: any) => ");
        write_list_elementwise_value(
            codegen,
            helper,
            op,
            store_element,
            "value",
            token,
            "right",
            writer,
        )?;
        writer.write(");");
    } else if rhs_is_list {
        writer.write(
            "if (!Array.isArray(right)) throw __faberRaise(\"list elementwise operand mismatch\",70,false); ",
        );
        writer.write("return right.map((value: any) => ");
        write_list_elementwise_value(
            codegen,
            helper,
            op,
            store_element,
            "left",
            token,
            "value",
            writer,
        )?;
        writer.write(");");
    } else {
        return Err(CodegenError {
            message: "lista elementwise lowering requires a lista operand".to_owned(),
            args: Vec::new(),
        });
    }
    writer.write(" })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn is_addita_family_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let Some(mut ty) = expr.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) => return true,
            _ => return false,
        }
    }
}

/// Writes `lhs <op> rhs` without the outer parentheses.
///
/// A comparison operand whose carrier is a primitive gets an `as <carrier>`
/// cast. The `number` cast is skipped when TypeScript already types the
/// operand `number` (see [`NumberOperand`]).
fn write_binary_operands(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let float_result = expr.ty.is_some_and(|ty| {
        matches!(
            exact::peel(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    });
    if float_result
        && matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod
        )
    {
        write_array_index(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(match op {
            HirBinOp::TrueDiv => "/",
            other => binop_to_ts(other)?,
        });
        writer.write(" ");
        write_array_index(codegen, rhs, writer)?;
        return Ok(());
    }
    if matches!(op, HirBinOp::Coalesce) && try_generate_raw_nullish_source(codegen, lhs, writer)? {
        // `vel` already maps to `??`; keep JS undefined-producing APIs
        // raw here so strict TypeScript does not flag `(x ?? null) ?? y`.
    } else if comparison_operand_carrier(op, lhs, codegen) == Some("number")
        && comparison_operand_carrier(op, rhs, codegen) == Some("number")
    {
        let left = NumberOperand::render(codegen, lhs)?;
        let right = NumberOperand::render(codegen, rhs)?;
        left.write(right.kind, writer);
        writer.write(" ");
        writer.write(binop_to_ts(op)?);
        writer.write(" ");
        right.write(left.kind, writer);
        return Ok(());
    } else if is_bigint_number_mix(op, lhs, rhs, codegen) {
        // WHY: a `wrapping<u64>` rides the exact `bigint` carrier while a
        // `number` rides `number`; `bigint === number` is TS2367 and an `as
        // number` join would alias integers above 2^53. Compare by value in
        // the `bigint` carrier, exactly as the ≅/≇ lossless join does.
        write_bigint_equality_operand(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(binop_to_ts(op)?);
        writer.write(" ");
        write_bigint_equality_operand(codegen, rhs, writer)?;
        return Ok(());
    } else {
        write_binary_operand(codegen, op, lhs, writer)?;
    }
    writer.write(" ");
    writer.write(binop_to_ts(op)?);
    writer.write(" ");
    write_binary_operand(codegen, op, rhs, writer)
}

fn write_binary_operand(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && let Some(text) = unstored_f32_literal(codegen, operand)
    {
        writer.write(&text);
        return Ok(());
    }
    let Some(carrier) = comparison_operand_carrier(op, operand, codegen) else {
        return exact::generate_integer_value(codegen, operand, writer);
    };

    writer.write("(");
    exact::generate_integer_value(codegen, operand, writer)?;
    writer.write(" as ");
    writer.write(carrier);
    writer.write(")");
    Ok(())
}

/// How TypeScript types one side of a `number` comparison, as far as the
/// `as number` cast is concerned.
///
/// TS2367 rejects `===` between two literal types with no overlap, and an
/// earlier `x === 1` narrows a reference `x` to the literal `1` inside its
/// branch, so a later `x === 2` there fails. The cast defeats both.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberKind {
    /// A call, method call or arithmetic result: a fresh value typed `number`.
    Fresh,
    /// A reference (`x`, `a.b`, `a[0]`): typed `number` but narrowable.
    Reference,
    /// A numeric literal: its own literal type.
    Literal,
    /// Anything else (a conditional, a block): may carry a literal union.
    Other,
}

struct NumberOperand {
    text: String,
    kind: NumberKind,
}

impl NumberOperand {
    fn render(codegen: &TsCodegen<'_>, operand: &HirExpression) -> Result<Self, CodegenError> {
        // A comparison does not store, so an f32-typed literal keeps the
        // authored f64 value. Rounding it here makes `1 ÷ 3 ≻ 0.33333334`
        // compare equal binary32 neighbors.
        if let Some(text) = unstored_f32_literal(codegen, operand) {
            return Ok(Self {
                text,
                kind: NumberKind::Literal,
            });
        }
        let mut buffer = CodeWriter::new();
        exact::generate_integer_value(codegen, operand, &mut buffer)?;
        let text = buffer.finish();
        let kind = if is_numeric_literal(operand) {
            NumberKind::Literal
        } else if is_reference_chain(&text) {
            NumberKind::Reference
        } else if matches!(
            operand.kind,
            HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
                | HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
        ) {
            NumberKind::Fresh
        } else {
            NumberKind::Other
        };
        Ok(Self { text, kind })
    }

    /// Whether the operand needs its cast, given what it is compared with.
    fn needs_cast(&self, other: NumberKind) -> bool {
        match self.kind {
            NumberKind::Fresh => false,
            NumberKind::Reference | NumberKind::Literal => {
                matches!(other, NumberKind::Literal | NumberKind::Other)
            }
            NumberKind::Other => true,
        }
    }

    fn write(&self, other: NumberKind, writer: &mut CodeWriter) {
        if self.needs_cast(other) {
            writer.write("(");
            writer.write(&self.text);
            writer.write(" as number)");
        } else if is_tight_operand(&self.text) {
            writer.write(&self.text);
        } else {
            writer.write("(");
            writer.write(&self.text);
            writer.write(")");
        }
    }
}

/// Exact decimal of an f32-typed comparison literal whose f32 image differs.
fn unstored_f32_literal(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<String> {
    match &expr.kind {
        HirExpressionKind::Unary(HirUnOp::Neg, inner) if f32_typed(codegen, expr) => {
            let text = unstored_f32_literal(codegen, inner)?;
            Some(match text.strip_prefix('-') {
                Some(rest) => rest.to_owned(),
                None => format!("-{text}"),
            })
        }
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) if f32_typed(codegen, expr) => {
            #[allow(clippy::cast_possible_truncation)]
            let rounded = f64::from(*value as f32);
            if rounded.to_bits() == value.to_bits() {
                None
            } else {
                Some(ts_float_literal(*value))
            }
        }
        _ => None,
    }
}

fn f32_typed(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            exact::peel(codegen.types.get(ty), codegen.types),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        )
    })
}

fn is_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => is_numeric_literal(inner),
        _ => false,
    }
}

/// `x`, `a.b`, `a[i]`: text TypeScript can narrow.
fn is_reference_chain(text: &str) -> bool {
    let mut depth = 0usize;
    for ch in text.chars() {
        match ch {
            '[' => depth += 1,
            ']' => match depth.checked_sub(1) {
                Some(next) => depth = next,
                None => return false,
            },
            _ if depth > 0 => {
                if matches!(ch, '(' | ')' | '{' | '}' | '"' | '\'' | '`') {
                    return false;
                }
            }
            _ if ch.is_alphanumeric() || matches!(ch, '_' | '$' | '.') => {}
            _ => return false,
        }
    }
    depth == 0 && !text.is_empty()
}

/// Whether `text` binds tighter than any binary operator, so it can stand as
/// an operand without parentheses: a number, or a name with member, index and
/// call suffixes. Quotes and template text inside a group are skipped; a
/// template substitution or a top-level quote answers `false` (parentheses
/// are never wrong).
fn is_tight_operand(text: &str) -> bool {
    let body = text.strip_prefix('-').unwrap_or(text);
    if body.starts_with(|c: char| c.is_ascii_digit()) {
        return body
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_'));
    }
    if text.starts_with('-') {
        return false;
    }
    let mut chars = text.chars().peekable();
    let mut depth = 0usize;
    while let Some(ch) = chars.next() {
        match ch {
            '(' | '[' | '{' => {
                if depth == 0 && ch == '{' {
                    return false;
                }
                depth += 1;
            }
            ')' | ']' | '}' => match depth.checked_sub(1) {
                Some(next) => depth = next,
                None => return false,
            },
            '"' | '\'' if depth > 0 => loop {
                match chars.next() {
                    Some('\\') => {
                        chars.next();
                    }
                    Some(c) if c == ch => break,
                    Some(_) => {}
                    None => return false,
                }
            },
            '`' if depth > 0 => loop {
                match chars.next() {
                    Some('\\') => {
                        chars.next();
                    }
                    Some('$') if chars.peek() == Some(&'{') => return false,
                    Some('`') => break,
                    Some(_) => {}
                    None => return false,
                }
            },
            _ if depth > 0 => {}
            _ if ch.is_alphanumeric() || matches!(ch, '_' | '$' | '.') => {}
            _ => return false,
        }
    }
    depth == 0 && !text.is_empty()
}

fn try_generate_raw_nullish_source(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match &expr.kind {
        HirExpressionKind::Index(object, index) if is_map_expr(object, codegen) => {
            generate_expr(codegen, object, writer)?;
            writer.write(".get(");
            generate_expr(codegen, index, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
            let method_name =
                radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method));
            let receiver_type = receiver
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
            if matches!(receiver_type, Some(Type::Map(_, _)))
                && method_name == Some(radix_intrinsics::IntrinsicId::Get)
                && args.len() == 1
            {
                generate_expr(codegen, receiver, writer)?;
                writer.write(".get(");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            // need cb2b9c47: the list optional read's `?? null` normalisation
            // is dropped under a coalesce; the fallback owns the nullish test.
            if matches!(
                receiver_type,
                Some(
                    Type::Array(_) | Type::BoundedArray { .. } | Type::Primitive(Primitive::Bytes),
                )
            ) && method_name == Some(radix_intrinsics::IntrinsicId::Get)
                && args.len() == 1
            {
                generate_expr(codegen, receiver, writer)?;
                writer.write("[");
                write_array_index(codegen, &args[0].expr, writer)?;
                writer.write("]");
                return Ok(true);
            }
            if matches!(
                receiver_type,
                Some(
                    Type::Array(_) | Type::BoundedArray { .. } | Type::Primitive(Primitive::Bytes),
                )
            ) && args.is_empty()
                && matches!(
                    method_name,
                    Some(radix_intrinsics::IntrinsicId::RemoveFirst)
                        | Some(radix_intrinsics::IntrinsicId::RemoveLast)
                )
            {
                generate_expr(codegen, receiver, writer)?;
                writer.write(
                    if method_name == Some(radix_intrinsics::IntrinsicId::RemoveFirst) {
                        ".shift()"
                    } else {
                        ".pop()"
                    },
                );
                return Ok(true);
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Structural `≡` / `≢` over genus values and the collections and optionals
/// that hold them (need 6254642d).
///
/// WHY: `≡` is the structural equality every type has: two separately built
/// `Point { 1, 2 }` are `≡`, and so is a shared bind or a `copy`. JavaScript
/// `===` is identity on objects, so a genus, list, map, set or tuple operand
/// compares through an inline deep-equality walk: own fields in declaration
/// order, array elements, map entries and set members by contents, `null` and
/// `undefined` both the none value. A comparison against the `null` literal
/// uses `== null`, which also narrows in TypeScript. Tagged valor tests
/// remain separate from these native optional comparisons.
///
/// A `lista` pair's `≅` / `≇` asks the same whole-list question — equal length
/// and equal elements, one `bivalens` — so it takes the same walk; `===` on
/// two separately built lists is identity and answers `falsum` for equal
/// contents. A tensor pair keeps its own whole-value emitter, and a scalar
/// `≅` its exact value comparison.
fn try_write_structural_equality(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let negated = match op {
        HirBinOp::Eq | HirBinOp::StrictEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq => true,
        HirBinOp::ApproxEq | HirBinOp::ApproxNotEq if is_list_value_equality(lhs, rhs, codegen) => {
            matches!(op, HirBinOp::ApproxNotEq)
        }
        _ => return Ok(false),
    };
    if [lhs, rhs]
        .iter()
        .any(|operand| matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Nil)))
    {
        return Ok(false);
    }
    let structural = |operand: &HirExpression| {
        operand
            .ty
            .is_some_and(|ty| carries_structural_equality(ty, codegen, 0))
    };
    if !(structural(lhs) || structural(rhs)) {
        return Ok(false);
    }
    if negated {
        writer.write("!");
    }
    writer.write(STRUCTURAL_EQUALITY_HELPER);
    writer.write("(");
    generate_expr_bare(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr_bare(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

/// Whether both operands are an ordinary or bounded `lista`, the pair whose
/// `≅` / `≇` the checker types as one whole-list verdict.
fn is_list_value_equality(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> bool {
    let is_list = |operand: &HirExpression| {
        operand.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Array(_) | Type::BoundedArray { .. }
            )
        })
    };
    is_list(lhs) && is_list(rhs)
}

/// Whether `ty` is an object carrier whose `≡` is a deep comparison.
fn carries_structural_equality(ty: TypeId, codegen: &TsCodegen<'_>, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Struct(_)
        | Type::Enum(_)
        | Type::Tuple(_)
        | Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::BoundedBytes { .. }
        | Type::Primitive(Primitive::Bytes)
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Map(..)
        | Type::Set(_)
        | Type::Record(_) => true,
        Type::Option(inner) => carries_structural_equality(*inner, codegen, depth + 1),
        _ => false,
    }
}

const STRUCTURAL_EQUALITY_HELPER: &str = "((a: any, b: any): boolean => { const eq = (x: any, y: any): boolean => { if (x === y) return true; if (x === null || x === undefined || y === null || y === undefined) return (x === null || x === undefined) && (y === null || y === undefined); if (typeof x !== \"object\" || typeof y !== \"object\") return false; if (Array.isArray(x) || Array.isArray(y)) { if (!Array.isArray(x) || !Array.isArray(y) || x.length !== y.length) return false; for (let i = 0; i < x.length; i++) { if (!eq(x[i], y[i])) return false; } return true; } if (x instanceof Map || y instanceof Map) { if (!(x instanceof Map) || !(y instanceof Map) || x.size !== y.size) return false; for (const [k, v] of x) { if (!y.has(k) || !eq(v, y.get(k))) return false; } return true; } if (x instanceof Set || y instanceof Set) { if (!(x instanceof Set) || !(y instanceof Set) || x.size !== y.size) return false; for (const v of x) { if (!y.has(v)) return false; } return true; } if (Object.getPrototypeOf(x) !== Object.getPrototypeOf(y)) return false; const kx = Object.keys(x); if (kx.length !== Object.keys(y).length) return false; for (const k of kx) { if (!Object.prototype.hasOwnProperty.call(y, k) || !eq(x[k], y[k])) return false; } return true; }; return eq(a, b); })";

/// E3b (equality-tier-respelling): lossless ≅/≇ integer join.
///
/// WHY: both operands are i64/u64-ranged integers before the `number` cast;
/// the number carrier aliases them above 2^53 (round-to-even) and wraps
/// nothing across signedness (`-1` vs `u64::MAX`). The risky class compares
/// through `BigInt` — exact for literals (string-form `BigInt("...")`) and
/// for bigint-carried `modulus<u64>` values. Small same-sign pairs keep the
/// landed `(x as number) === (y as number)` join.
///
/// EDGE: a number-carried variable that already lost precision at storage
/// cannot be recovered here (OQ2 carrier limit — no carrier rework in E3b).
fn try_write_lossless_integer_equality(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let (Some(lhs_width), Some(rhs_width)) = (
        integer_equality_width(lhs, codegen),
        integer_equality_width(rhs, codegen),
    ) else {
        return Ok(false);
    };
    let mixed_sign = lhs_width.is_signed_int() != rhs_width.is_signed_int();
    let u64_carrier =
        matches!(lhs_width, NumericWidth::U64) || matches!(rhs_width, NumericWidth::U64);
    let big_literal = int_literal_exceeds_float53(lhs) || int_literal_exceeds_float53(rhs);
    if !(mixed_sign || u64_carrier || big_literal) {
        return Ok(false);
    }
    writer.write("(");
    write_bigint_equality_operand(codegen, lhs, writer)?;
    writer.write(" ");
    writer.write(binop_to_ts(op)?);
    writer.write(" ");
    write_bigint_equality_operand(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

fn integer_equality_width(expr: &HirExpression, codegen: &TsCodegen<'_>) -> Option<NumericWidth> {
    let ty = expr.ty?;
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
        Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => Some(*width),
        _ => None,
    }
}

fn exact_int_literal_text(expr: &HirExpression) -> Option<String> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(value.to_string()),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(format!("-{value}")),
            _ => None,
        },
        _ => None,
    }
}

/// 2^53 is the last exactly representable integer boundary; distinct
/// integers above it can alias through the number carrier.
fn int_literal_exceeds_float53(expr: &HirExpression) -> bool {
    exact_int_literal_text(expr).is_some_and(|text| {
        text.trim_start_matches('-')
            .parse::<u64>()
            .is_ok_and(|magnitude| magnitude > 1u64 << 53)
    })
}

fn write_bigint_equality_operand(
    codegen: &TsCodegen<'_>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: a plain decimal literal is parsed by JS as a float64 before
    // `BigInt(...)` sees it, so lossless literals must travel as strings.
    if let Some(text) = exact_int_literal_text(operand) {
        writer.write("BigInt(");
        writer.write(&format!("{text:?}"));
        writer.write(")");
        return Ok(());
    }
    writer.write("BigInt(");
    exact::generate_integer_value(codegen, operand, writer)?;
    writer.write(")");
    Ok(())
}

fn comparison_operand_carrier(
    op: HirBinOp,
    operand: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<&'static str> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    if !matches!(
        op,
        Eq | NotEq | ApproxEq | ApproxNotEq | FuzzyEq | FuzzyNotEq | StrictEq | StrictNotEq
    ) {
        return None;
    }

    match operand
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(_, _),
        ) => Some("number"),
        Some(Type::ModularWord(width)) if crate::types::is_bigint_word(*width) => Some("bigint"),
        Some(Type::Primitive(Primitive::String | Primitive::Ascii)) => Some("string"),
        Some(Type::Primitive(Primitive::Bool)) => Some("boolean"),
        // A numeric literal the checker left untyped is on the `number`
        // carrier (ruling 19(h)); without it two disjoint literal types
        // (`42.145 ≅ 42`) reach `===` bare and tsc reads TS2367.
        None if is_numeric_literal(operand) => Some("number"),
        _ => None,
    }
}

/// Whether an equality joins a `bigint`-carried operand with a `number` one;
/// such a pair needs both sides in the `bigint` carrier.
fn is_bigint_number_mix(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> bool {
    matches!(
        (
            comparison_operand_carrier(op, lhs, codegen),
            comparison_operand_carrier(op, rhs, codegen),
        ),
        (Some("bigint"), Some("number")) | (Some("number"), Some("bigint"))
    )
}
