use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirParam, HirParamMode,
    HirScanGroupDomain, HirScanKeyDomain, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, TypeTable};

fn scan_code(
    op: HirReductionOp,
    total: HirScanTotal,
    term_type: Primitive,
    result_type: Primitive,
    descending: bool,
    grouped: bool,
) -> Result<String, CodegenError> {
    scan_code_with_directive(
        op,
        total,
        term_type,
        result_type,
        descending,
        grouped,
        radix_hir::HirFilumDirective::Lane,
    )
}

fn scan_code_with_directive(
    op: HirReductionOp,
    total: HirScanTotal,
    term_type: Primitive,
    result_type: Primitive,
    descending: bool,
    grouped: bool,
    directive: radix_hir::HirFilumDirective,
) -> Result<String, CodegenError> {
    let mut interner = Interner::new();
    let function_name = interner.intern("prefixes");
    let input_name = interner.intern("values");
    let coordinate_name = interner.intern("index");
    let value_name = interner.intern("value");
    let mut types = TypeTable::new();
    let term_ty = if term_type == Primitive::Float {
        types.sized_numeric(term_type, NumericWidth::F32)
    } else {
        types.primitive(term_type)
    };
    let result_ty = if result_type == Primitive::Float {
        types.sized_numeric(result_type, NumericWidth::F32)
    } else {
        types.primitive(result_type)
    };
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let input_tensor = types.tensor_with_shape(term_ty, shape);
    let output_tensor = types.tensor_with_shape(result_ty, shape);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(11)),
        ty: Some(input_tensor),
        span: Span::new(0, 1),
    };
    let term = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(DefId(13)),
        ty: Some(term_ty),
        span: Span::new(0, 1),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(3),
            kind: HirStatementKind::Return(Some(term)),
            span: Span::new(0, 1),
        }],
        None,
        Span::new(0, 1),
    );
    let coordinate_ty = types.primitive(Primitive::Int);
    let group = grouped.then(|| {
        Box::new(HirExpression {
            id: HirId(8),
            kind: HirExpressionKind::Path(DefId(14)),
            ty: Some(coordinate_ty),
            span: Span::new(0, 1),
        })
    });
    let scan = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Scan {
            op,
            total,
            source: Box::new(source),
            coordinates: vec![(DefId(14), coordinate_name)],
            group,
            directive,
            group_domain: grouped.then_some(HirScanGroupDomain {
                key_domains: vec![HirScanKeyDomain::IntegerRange { min: 0, max: 3 }],
            }),
            order: if descending {
                HirSortDirection::Descending
            } else {
                HirSortDirection::Ascending
            },
            binding: (DefId(13), value_name),
            body,
        },
        ty: Some(output_tensor),
        span: Span::new(0, 1),
    };
    let function = HirFunction {
        name: function_name,
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: DefId(11),
            name: input_name,
            ty: input_tensor,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: Span::new(0, 1),
        }],
        cli_args: None,
        ret_ty: Some(output_tensor),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(5),
                kind: HirStatementKind::Return(Some(scan)),
                span: Span::new(0, 1),
            }],
            None,
            Span::new(0, 1),
        )),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        is_arena: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let hir = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(6),
            def_id: DefId(10),
            kind: HirItemKind::Function(Box::new(function)),
            span: Span::new(0, 1),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    PythonCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .map(|output| output.code)
}

#[test]
fn boolean_and_count_scans_keep_boolean_and_integer_carriers_distinct() {
    let all = scan_code(
        HirReductionOp::All,
        HirScanTotal::Inclusive,
        Primitive::Bool,
        Primitive::Bool,
        false,
        false,
    )
    .expect("boolean scan emits");
    assert!(all.contains("operator\").and_"));
    assert!(all.contains("_FaberTensor"));

    let count = scan_code(
        HirReductionOp::Count,
        HirScanTotal::Inclusive,
        Primitive::Bool,
        Primitive::Int,
        false,
        false,
    )
    .expect("count scan emits");
    assert!(count.contains("int("));
    assert!(count.contains("_faber_int("));
    assert!(count.contains("[1:]"));
    assert!(count.contains("_FaberTensor"));
}

#[test]
fn descending_scan_reverses_traversal_and_restores_source_positions() {
    let descending = scan_code(
        HirReductionOp::Any,
        HirScanTotal::Exclusive,
        Primitive::Bool,
        Primitive::Bool,
        true,
        false,
    )
    .expect("descending boolean scan emits");
    assert!(descending.contains("list(reversed("));
    assert!(descending.contains("reversed(list(enumerate("));
    assert!(descending.contains("initial=False"));
    assert!(descending.contains("[:-1]"));
}

#[test]
fn exclusive_extrema_remain_a_named_refusal() {
    let error = scan_code(
        HirReductionOp::Max,
        HirScanTotal::Exclusive,
        Primitive::Int,
        Primitive::Int,
        false,
        false,
    )
    .expect_err("exclusive extrema have no neutral carrier");
    assert!(error.args.iter().any(|arg| arg.value == "scan"));
}

#[test]
fn parameterized_scan_operator_is_a_not_yet_refusal() {
    let error = scan_code(
        HirReductionOp::Param(radix_lexer::Symbol(7)),
        HirScanTotal::Inclusive,
        Primitive::Int,
        Primitive::Int,
        false,
        false,
    )
    .expect_err("unresolved scan operator must not emit a fold");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported_not_yet"),
        "{error:?}"
    );
    assert!(
        error.args.iter().any(|arg| arg.value == "scan"),
        "{error:?}"
    );
}

#[test]
fn ordered_scan_refuses_before_grouped_or_ungrouped_emission() {
    for grouped in [false, true] {
        let error = scan_code_with_directive(
            HirReductionOp::Sum,
            HirScanTotal::Inclusive,
            Primitive::Float,
            Primitive::Float,
            false,
            grouped,
            radix_hir::HirFilumDirective::Ordered,
        )
        .unwrap_err();
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "construct" && arg.value == "ordered thread scan"),
            "{error:?}"
        );
    }
}
