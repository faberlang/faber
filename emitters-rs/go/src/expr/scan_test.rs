//! Go blocked scan lowering tests.

use super::*;
use radix_hir::{
    DefId, HirBlock, HirId, HirLiteral, HirModule, HirReductionOp, HirScanGroupDomain,
    HirScanKeyDomain, HirScanTotal, HirSortDirection,
};
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn make_f32_scan(
    interner: &mut Interner,
    types: &mut TypeTable,
    op: HirReductionOp,
    total: HirScanTotal,
    order: HirSortDirection,
    group: Option<HirExpression>,
    group_domain: Option<HirScanGroupDomain>,
) -> (HirExpression, DefId, DefId) {
    let item = interner.intern("item");
    let coordinate = interner.intern("index");
    let element = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let extent = types.intern_index(IndexExpr::Literal(2048));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = types.tensor_with_shape(element, shape);
    let span = Span::new(0, 1);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span,
    };
    let binding_def = DefId(3);
    let coord_def = DefId(2);
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(binding_def),
        ty: Some(element),
        span,
    };
    let body = HirBlock::simple(Vec::new(), Some(Box::new(value)), span);
    let expression = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Scan {
            op,
            total,
            source: Box::new(source),
            coordinates: vec![(coord_def, coordinate)],
            group: group.map(Box::new),
            group_domain,
            directive: radix_hir::HirFilumDirective::Lane,
            order,
            binding: (binding_def, item),
            body,
        },
        ty: Some(tensor),
        span,
    };
    (expression, coord_def, binding_def)
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn issue_of(error: &CodegenError) -> &str {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .expect("refusal carries issue arg")
}

#[test]
fn unused_scan_binder_does_not_get_a_local() {
    let mut interner = Interner::new();
    let item = interner.intern("item");
    let coordinate = interner.intern("index");
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = types.tensor_with_shape(element, shape);
    let span = Span::new(0, 1);
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: Some(tensor),
        span,
    };
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Float(1.0)),
        ty: Some(element),
        span,
    };
    let body = HirBlock::simple(Vec::new(), Some(Box::new(value)), span);
    let binding = (DefId(3), item);
    let expression = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Scan {
            op: HirReductionOp::Sum,
            total: HirScanTotal::Inclusive,
            source: Box::new(source),
            coordinates: vec![(DefId(2), coordinate)],
            group: None,
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: None,
            order: HirSortDirection::Ascending,
            binding,
            body,
        },
        ty: Some(tensor),
        span,
    };
    let hir = empty_module();
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let binding_name = codegen.resolve_def(binding.0).to_owned();
    let mut writer = CodeWriter::new();
    scan::generate_scan_expr(&codegen, &expression, &mut writer).expect("scan emits");
    let code = writer.finish();
    assert!(!code.contains(&format!("{binding_name} := ")), "{code}");
}

#[test]
fn blocked_scan_emits_three_phase_1024_element_structure() {
    for (total, order) in [
        (HirScanTotal::Inclusive, HirSortDirection::Ascending),
        (HirScanTotal::Exclusive, HirSortDirection::Ascending),
        (HirScanTotal::Inclusive, HirSortDirection::Descending),
        (HirScanTotal::Exclusive, HirSortDirection::Descending),
    ] {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let (expression, _, _) = make_f32_scan(
            &mut interner,
            &mut types,
            HirReductionOp::Sum,
            total,
            order,
            None,
            None,
        );
        let hir = empty_module();
        let codegen = GoCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        scan::generate_scan_expr(&codegen, &expression, &mut writer).expect("blocked scan emits");
        let code = writer.finish();
        for expected in [
            "/ 1024",
            "* 1024",
            "+ 1024",
            "make([]float32, ",
            "float32(float32(",
        ] {
            assert!(code.contains(expected), "missing {expected} in:\n{code}");
        }
        assert!(
            code.matches("make([]float32, ").count() >= 3,
            "expected output, block totals, and exclusive offsets slices in:\n{code}"
        );
        if order == HirSortDirection::Descending {
            assert!(
                code.matches(" - 1").count() >= 2,
                "descending scan must reverse index in both local and offset-add phases:\n{code}"
            );
        }
    }
}

#[test]
fn grouped_blocked_scan_tracks_per_block_maps_and_offsets() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let key_expr = HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(int_ty),
        span: Span::new(0, 1),
    };
    let domain = HirScanGroupDomain {
        key_domains: vec![HirScanKeyDomain::IntegerRange { min: -3, max: 1 }],
    };
    let (expression, _, _) = make_f32_scan(
        &mut interner,
        &mut types,
        HirReductionOp::Sum,
        HirScanTotal::Inclusive,
        HirSortDirection::Descending,
        Some(key_expr),
        Some(domain),
    );
    let hir = empty_module();
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let mut writer = CodeWriter::new();
    scan::generate_scan_expr(&codegen, &expression, &mut writer)
        .expect("grouped blocked scan emits");
    let code = writer.finish();
    for expected in [
        "make([]int64, len(",
        "make([]map[int64]float32, ",
        "make(map[int64]float32)",
        "1024",
        "< -3 ||",
        "> 1",
        "tensor set invalid index",
    ] {
        assert!(code.contains(expected), "missing {expected} in:\n{code}");
    }
}

#[test]
fn unsupported_scan_forms_fail_closed() {
    // Unsupported operator (Product)
    {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let (expression, _, _) = make_f32_scan(
            &mut interner,
            &mut types,
            HirReductionOp::Product,
            HirScanTotal::Inclusive,
            HirSortDirection::Ascending,
            None,
            None,
        );
        let hir = empty_module();
        let codegen = GoCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        let err = scan::generate_scan_expr(&codegen, &expression, &mut writer)
            .expect_err("product scan fails closed");
        assert_eq!(issue_of(&err), "go_scan_expression_unsupported_not_yet");
    }

    // Unresolved `<via V>` order policy parameter
    {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let policy = interner.intern("V");
        let (expression, _, _) = make_f32_scan(
            &mut interner,
            &mut types,
            HirReductionOp::Sum,
            HirScanTotal::Inclusive,
            HirSortDirection::Param(policy),
            None,
            None,
        );
        let hir = empty_module();
        let codegen = GoCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        let err = scan::generate_scan_expr(&codegen, &expression, &mut writer)
            .expect_err("policy param order fails closed");
        assert_eq!(issue_of(&err), "go_scan_expression_unsupported_not_yet");
    }

    // Grouped scan missing finite domain
    {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let key_expr = HirExpression {
            id: HirId(9),
            kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
            ty: Some(int_ty),
            span: Span::new(0, 1),
        };
        let (expression, _, _) = make_f32_scan(
            &mut interner,
            &mut types,
            HirReductionOp::Sum,
            HirScanTotal::Inclusive,
            HirSortDirection::Ascending,
            Some(key_expr),
            None,
        );
        let hir = empty_module();
        let codegen = GoCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        let err = scan::generate_scan_expr(&codegen, &expression, &mut writer)
            .expect_err("unbounded group fails closed");
        assert_eq!(issue_of(&err), "go_scan_expression_unsupported_not_yet");
    }

    // Rank-2 tensor scan fails closed
    {
        let mut interner = Interner::new();
        let mut types = TypeTable::new();
        let element = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
        let ext = types.intern_index(IndexExpr::Literal(4));
        let shape = types.intern_index(IndexExpr::Tuple(vec![ext, ext]));
        let tensor = types.tensor_with_shape(element, shape);
        let span = Span::new(0, 1);
        let expression = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Scan {
                op: HirReductionOp::Sum,
                total: HirScanTotal::Inclusive,
                source: Box::new(HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Path(DefId(1)),
                    ty: Some(tensor),
                    span,
                }),
                coordinates: vec![
                    (DefId(2), interner.intern("i")),
                    (DefId(4), interner.intern("j")),
                ],
                group: None,
                directive: radix_hir::HirFilumDirective::Lane,
                group_domain: None,
                order: HirSortDirection::Ascending,
                binding: (DefId(3), interner.intern("v")),
                body: HirBlock::simple(
                    Vec::new(),
                    Some(Box::new(HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Path(DefId(3)),
                        ty: Some(element),
                        span,
                    })),
                    span,
                ),
            },
            ty: Some(tensor),
            span,
        };
        let hir = empty_module();
        let codegen = GoCodegen::new(&hir, &types, &interner);
        let mut writer = CodeWriter::new();
        let err = scan::generate_scan_expr(&codegen, &expression, &mut writer)
            .expect_err("rank-2 scan fails closed");
        assert_eq!(issue_of(&err), "go_scan_expression_unsupported_not_yet");
    }
}
