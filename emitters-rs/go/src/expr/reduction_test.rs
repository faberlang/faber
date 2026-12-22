use super::*;
use radix_hir::{HirId, HirLiteral, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

#[test]
fn mutable_kernel_walk_binder_is_declared_even_when_store_only() {
    let mut interner = Interner::new();
    let binding = (radix_hir::DefId(7), interner.intern("item"));
    let types = TypeTable::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let names = Names {
        src: "src".into(),
        acc: "acc".into(),
        score: "score".into(),
        seen: "seen".into(),
        win: "win".into(),
        pos: "pos".into(),
        elem: "elem".into(),
        dims: "dims".into(),
        rest: "rest".into(),
        value: "value".into(),
        key: "key".into(),
        result_extents: "extents".into(),
        bucket_count: "buckets".into(),
    };
    let shapes = Shapes {
        failable: false,
        result_ty: types.primitive(Primitive::Int),
        result: "float32".into(),
        int: "int".into(),
        term: "float32".into(),
        acc: "float32".into(),
        acc_result: "float32".into(),
        integer: None,
        big_term: false,
        wide_fold: None,
    };
    let walk = Walk {
        op: Op::Sum,
        rank: 0,
        matrix_source: false,
        range_source: false,
        coordinates: &[],
        binding: Some(binding),
        prelude: &[],
        raw_binding: None,
        filter: None,
        mutable: true,
        keys: &[],
        extents: &[],
        buckets: "1",
        term: None,
        term_block: None,
        float_term: true,
    };
    let kernel_names = KernelWalkNames::new(&codegen);
    let mut writer = CodeWriter::new();
    write_kernel_walk_item(&codegen, &mut writer, &names, &shapes, &walk, &kernel_names)
        .expect("kernel walk item emits");
    let code = writer.finish();
    assert!(code.contains(":= elem; _ = "), "{code}");
}

#[test]
fn implied_prologue_checks_step_before_empty_admission() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let range = types.intervallum(int);
    let span = Span::new(0, 1);
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(int),
        span,
    };
    let source = HirExpression {
        id: HirId(42),
        kind: HirExpressionKind::Range {
            start: Box::new(literal(1, 0)),
            end: Box::new(literal(2, 0)),
            step: Some(Box::new(literal(3, 0))),
            step_fact: radix_hir::HirRangeStepFact::Unknown,
            kind: radix_hir::HirRangeKind::Exclusive,
            implied_start: true,
            descending: false,
        },
        ty: Some(range),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = GoCodegen::new(&hir, &types, &interner);
    let names = Names::new(&codegen);
    let shapes = Shapes {
        failable: false,
        result_ty: types.primitive(Primitive::Int),
        result: "int".into(),
        int: "int".into(),
        term: "int".into(),
        acc: "int".into(),
        acc_result: "int".into(),
        integer: None,
        big_term: false,
        wide_fold: None,
    };
    let walk = Walk {
        op: Op::Sum,
        rank: 1,
        matrix_source: false,
        range_source: true,
        coordinates: &[],
        binding: None,
        prelude: &[],
        raw_binding: None,
        filter: None,
        mutable: false,
        keys: &[],
        extents: &[],
        buckets: &names.bucket_count,
        term: None,
        term_block: None,
        float_term: false,
    };
    let mut writer = CodeWriter::new();
    write_range_walk(&codegen, &source, &mut writer, &names, &shapes, &walk).unwrap();
    let code = writer.finish();
    // The supplied zero step is evaluated once into the walker's stride and
    // checked for positivity: a missing condition or an unconditional trap
    // must not pass, even though the implied empty range runs no iterations.
    let stride = codegen.temp_name('d', 0);
    assert!(code.contains(&format!("{stride} := int(0)")), "{code}");
    assert!(code.contains(&format!("if {stride} <= 0")), "{code}");
    assert!(code.contains("range step must be positive"), "{code}");
    assert!(
        code.find("range step must be positive") < code.find("for "),
        "{code}"
    );
}
