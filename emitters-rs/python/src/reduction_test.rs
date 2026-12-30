//! Integer product reductions pass element width and signedness to
//! `_faber_reduce_int` across range, whole-tensor grid, and grouped-tensor
//! grid paths, trapping with `integer overflow` (exit 70) when outside the
//! declared integer width and returning the exact value when in range.

use super::*;
use crate::test_support::run_python;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirRangeKind, HirRangeStepFact, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn int_lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Int(value)),
        Some(ty),
    )
}

fn reduction_expr(
    id: u32,
    op: HirReductionOp,
    source: HirExpression,
    coordinates: Vec<(DefId, radix_lexer::Symbol)>,
    group: Option<HirExpression>,
    binding: Option<(DefId, radix_lexer::Symbol)>,
    body: Option<HirBlock>,
    ty: TypeId,
) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Reduction {
            op,
            source: Box::new(source),
            lockstep: Vec::new(),
            coordinates,
            walk_coordinates: Vec::new(),
            group: group.map(Box::new),
            filum: None,
            binding,
            filter: None,
            body,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(ty),
    )
}

fn emit_result_module(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> Result<String, String> {
    let code = PythonCodegen::new(hir, types, interner)
        .generate(hir, types, interner)
        .map_err(|err| format!("{err:?}"))?
        .code;
    // Record the entry binding into a module global so the Python proof prints
    // the exact runtime value (including tensor shape/elements) without altering
    // the generated trap handler.
    let needle = "    l_res = ";
    if !code.contains(needle) {
        return Err(format!("missing `l_res =` in emitted Python:\n{code}"));
    }
    let instrumented = code.replacen(needle, "    global __probe_res\n    __probe_res = ", 1);
    Ok(format!(
        "__probe_res = None\n{instrumented}\nif __probe_res is not None:\n    print(list(__probe_res) if hasattr(__probe_res, '_data') else __probe_res)\n"
    ))
}

fn run_range_product(
    width: NumericWidth,
    start: u64,
    end: u64,
) -> Result<(String, crate::test_support::PythonRun), String> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let elem = types.sized_numeric(Primitive::Int, width);
    let range_len = types.intern_index(IndexExpr::Literal(end.saturating_sub(start) + 1));
    let range_ty = types.intern(Type::Range(elem, range_len));
    let res_name = interner.intern("res");
    let source = expr(
        1,
        HirExpressionKind::Range {
            start: Box::new(int_lit(2, start, elem)),
            end: Box::new(int_lit(3, end, elem)),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Inclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        Some(range_ty),
    );
    let reduction = reduction_expr(
        4,
        HirReductionOp::Product,
        source,
        Vec::new(),
        None,
        None,
        None,
        elem,
    );
    let local = HirLocal {
        def_id: DefId(10),
        name: res_name,
        ty: Some(elem),
        init: Some(reduction),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(5),
                kind: HirStatementKind::Local(local),
                span: span(),
            }],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = emit_result_module(&hir, &types, &interner)?;
    let run = run_python(&code);
    Ok((code, run))
}

fn run_grid_product(
    elem_width: NumericWidth,
    res_width: NumericWidth,
    dims: &[usize],
    values: &[i64],
    grouped_axis: Option<usize>,
) -> Result<(String, crate::test_support::PythonRun), String> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let elem = types.sized_numeric(Primitive::Int, elem_width);
    let res_elem = types.sized_numeric(Primitive::Int, res_width);
    let shape_ids: Vec<_> = dims
        .iter()
        .map(|d| types.intern_index(IndexExpr::Literal(*d as u64)))
        .collect();
    let shape = if shape_ids.len() == 1 {
        shape_ids[0]
    } else {
        types.intern_index(IndexExpr::Tuple(shape_ids.clone()))
    };
    let tensor_ty = types.intern(Type::Tensor(elem, shape));
    let out_ty = match grouped_axis {
        Some(axis) => types.intern(Type::Tensor(res_elem, shape_ids[axis])),
        None => res_elem,
    };
    let src_name = interner.intern("src");
    let res_name = interner.intern("res");
    let src_def = DefId(20);
    let res_def = DefId(21);
    let coord_defs: Vec<_> = (0..dims.len())
        .map(|idx| (DefId(30 + idx as u32), interner.intern(&format!("i{idx}"))))
        .collect();
    let elem_def = (DefId(40), interner.intern("x"));
    let src_local = HirLocal {
        def_id: src_def,
        name: src_name,
        ty: Some(tensor_ty),
        init: Some(expr(
            1,
            HirExpressionKind::Array(Vec::new()),
            Some(tensor_ty),
        )),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let group_expr = grouped_axis.map(|axis| {
        expr(
            2,
            HirExpressionKind::Path(coord_defs[axis].0),
            Some(res_elem),
        )
    });
    let reduction = reduction_expr(
        3,
        HirReductionOp::Product,
        expr(4, HirExpressionKind::Path(src_def), Some(tensor_ty)),
        if grouped_axis.is_some() {
            coord_defs
        } else {
            Vec::new()
        },
        group_expr,
        Some(elem_def),
        Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr(
                5,
                HirExpressionKind::Path(elem_def.0),
                Some(elem),
            ))),
            span(),
        )),
        out_ty,
    );
    let res_local = HirLocal {
        def_id: res_def,
        name: res_name,
        ty: Some(out_ty),
        init: Some(reduction),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: HirLocalSize::None,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                HirStatement {
                    id: HirId(6),
                    kind: HirStatementKind::Local(src_local),
                    span: span(),
                },
                HirStatement {
                    id: HirId(7),
                    kind: HirStatementKind::Local(res_local),
                    span: span(),
                },
            ],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let emitted = emit_result_module(&hir, &types, &interner)?;
    let values_py = values
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let dims_py = dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let code = emitted.replacen(
        "    l_src = []",
        &format!("    l_src = _FaberTensor.from_flat([{values_py}], [{dims_py}], None)"),
        1,
    );
    let run = run_python(&code);
    Ok((code, run))
}

#[test]
fn narrow_product_overflow_and_in_range() -> Result<(), String> {
    // 1. Range u8: 1..=5 => 120 (fits u8), 1..=6 => 720 (overflows u8).
    let (code, ok) = run_range_product(NumericWidth::U8, 1, 5)?;
    assert!(code.contains("bits=8, signed=False"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "120",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) = run_range_product(NumericWidth::U8, 1, 6)?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 2. Range i8: 1..=5 => 120 (fits i8), 1..=6 => 720 (overflows i8).
    let (code, ok) = run_range_product(NumericWidth::I8, 1, 5)?;
    assert!(code.contains("bits=8, signed=True"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "120",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) = run_range_product(NumericWidth::I8, 1, 6)?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 3. Whole-tensor grid u8: [15, 17] => 255, [16, 16] => overflow.
    let (code, ok) = run_grid_product(NumericWidth::U8, NumericWidth::U8, &[2], &[15, 17], None)?;
    assert!(code.contains("bits=8, signed=False"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "255",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) = run_grid_product(NumericWidth::U8, NumericWidth::U8, &[2], &[16, 16], None)?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 4. Whole-tensor grid i8: [-16, 8] => -128, [-128, -1] => overflow (128 > 127).
    let (code, ok) = run_grid_product(NumericWidth::I8, NumericWidth::I8, &[2], &[-16, 8], None)?;
    assert!(code.contains("bits=8, signed=True"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "-128",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) =
        run_grid_product(NumericWidth::I8, NumericWidth::I8, &[2], &[-128, -1], None)?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 5. Whole-tensor grid i64: intermediate 2^63 overflows i64 even though * 0 yields 0.
    let (code, ovf) = run_grid_product(
        NumericWidth::I64,
        NumericWidth::I64,
        &[3],
        &[4_294_967_296, 2_147_483_648, 0],
        None,
    )?;
    assert!(code.contains("bits=64, signed=True"), "{code}");
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 6. Grouped grid u8: [[15, 17], [3, 4]] => [255, 12], [[15, 17], [16, 16]] => overflow.
    let (code, ok) = run_grid_product(
        NumericWidth::U8,
        NumericWidth::U8,
        &[2, 2],
        &[15, 17, 3, 4],
        Some(0),
    )?;
    assert!(code.contains("bits=8, signed=False"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "[255, 12]",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) = run_grid_product(
        NumericWidth::U8,
        NumericWidth::U8,
        &[2, 2],
        &[15, 17, 16, 16],
        Some(0),
    )?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 7. Grouped grid i8: [[-16, 8], [12, 10]] => [-128, 120], [[-128, -1], [1, 1]] => overflow.
    let (code, ok) = run_grid_product(
        NumericWidth::I8,
        NumericWidth::I8,
        &[2, 2],
        &[-16, 8, 12, 10],
        Some(0),
    )?;
    assert!(code.contains("bits=8, signed=True"), "{code}");
    assert!(
        ok.success && ok.stdout.trim() == "[-128, 120]",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    let (_code, ovf) = run_grid_product(
        NumericWidth::I8,
        NumericWidth::I8,
        &[2, 2],
        &[-128, -1, 1, 1],
        Some(0),
    )?;
    assert_eq!(ovf.exit_code, Some(70), "{}\n{}", ovf.stdout, ovf.stderr);
    assert!(ovf.stderr.contains("integer overflow"), "{}", ovf.stderr);

    // 8. Unbounded `inf` range product stays unbounded without bits=.
    let (code, ok) = run_range_product(NumericWidth::Inf, 1, 21)?;
    let call_line = code
        .lines()
        .find(|line| line.starts_with("    __probe_res = "))
        .unwrap_or_default();
    assert!(
        call_line.contains("unbounded=True") && !call_line.contains("bits="),
        "{call_line}"
    );
    assert!(
        ok.success && ok.stdout.trim() == "51090942171709440000",
        "{}\n{}",
        ok.stdout,
        ok.stderr
    );

    Ok(())
}
