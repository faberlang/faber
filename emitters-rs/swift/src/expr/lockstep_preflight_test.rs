use super::*;
use radix_hir::{DefId, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{SemanticMutability, TypeTable};

#[test]
fn lockstep_refuses_before_writing_or_marking_helpers() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(0));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = types.intern(Type::Tensor(number, shape));
    let tensor_alias = types.intern(Type::Alias(DefId(13), tensor));
    let tensor_ref = types.intern(Type::Ref(SemanticMutability::Immutable, tensor_alias));
    let mut interner = Interner::new();
    let name = interner.intern("value");
    let locals = (1..=2)
        .map(|id| radix_hir::HirStatement {
            id: HirId(id),
            span: Span::new(0, 0),
            kind: HirStatementKind::Local(radix_hir::HirLocal {
                def_id: DefId(id),
                name,
                ty: None,
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
        })
        .collect();
    let module = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(locals, None, Span::new(0, 0))),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let inf = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::Inf);
    let inf_interval = types.intervallum(inf);
    let inf_alias = types.intern(Type::Alias(DefId(14), inf_interval));
    let codegen = SwiftCodegen::new(&module, &types, &interner);
    let span = Span::new(0, 0);
    let literal = HirExpression {
        id: HirId(1),
        ty: None,
        span,
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
    };
    let direct = HirExpression {
        id: HirId(2),
        ty: None,
        span,
        kind: HirExpressionKind::Range {
            start: Box::new(literal.clone()),
            end: Box::new(literal.clone()),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            descending: false,
            implied_start: false,
        },
    };
    let effect = HirExpression {
        id: HirId(4),
        ty: None,
        span,
        kind: HirExpressionKind::Call(Box::new(literal.clone()), vec![], vec![], None),
    };
    let body = HirBlock::simple(vec![], None, span);
    for sources in [vec![], vec![literal.clone()]] {
        let bindings: Vec<_> = (0..sources.len())
            .map(|i| (DefId(i as u32), name))
            .collect();
        let mut writer = CodeWriter::new();
        writer.write("prefix");
        assert!(
            generate_lockstep_walk(
                &codegen,
                &sources,
                &[],
                &bindings,
                false,
                &body,
                &mut writer
            )
            .is_err()
        );
        assert_eq!(writer.finish(), "prefix");
        assert!(!codegen.uses_trap_helpers.get());
    }
    // Arbitrary-precision ranges are supported, including in mixed heads.
    let inf_bound = HirExpression {
        id: HirId(7),
        ty: Some(inf),
        span,
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
    };
    let inf_range = HirExpression {
        id: HirId(8),
        ty: Some(inf),
        span,
        kind: HirExpressionKind::Range {
            start: Box::new(inf_bound.clone()),
            end: Box::new(inf_bound),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            descending: false,
            implied_start: false,
        },
    };
    for sources in [
        vec![inf_range.clone(), effect.clone()],
        vec![effect.clone(), inf_range.clone()],
    ] {
        let fresh = SwiftCodegen::new(&module, &types, &interner);
        let mut writer = CodeWriter::new();
        generate_lockstep_walk(
            &fresh,
            &sources,
            &[],
            &[(DefId(1), name), (DefId(2), name)],
            false,
            &body,
            &mut writer,
        )
        .unwrap();
        assert!(
            writer
                .finish()
                .contains("iteration sources must have equal length")
        );
    }
    let tensor_source = HirExpression {
        id: HirId(6),
        ty: Some(tensor_ref),
        span,
        kind: HirExpressionKind::Path(DefId(6)),
    };
    for sources in [
        vec![tensor_source.clone(), effect.clone()],
        vec![effect.clone(), tensor_source.clone()],
        vec![inf_range.clone(), tensor_source.clone()],
        vec![tensor_source, inf_range.clone()],
    ] {
        let mut writer = CodeWriter::new();
        writer.write("prefix");
        let err = generate_lockstep_walk(
            &codegen,
            &sources,
            &[],
            &[(DefId(1), name), (DefId(2), name)],
            false,
            &body,
            &mut writer,
        )
        .unwrap_err();
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "swift_lockstep_tensor_source_not_yet")
        );
        assert_eq!(writer.finish(), "prefix");
        assert!(!codegen.uses_trap_helpers.get());
    }
    let stored_inf = HirExpression {
        id: HirId(9),
        ty: Some(inf_alias),
        span,
        kind: HirExpressionKind::Path(DefId(1)),
    };
    for sources in [
        vec![inf_range.clone(), stored_inf.clone()],
        vec![stored_inf, inf_range],
    ] {
        let mut writer = CodeWriter::new();
        writer.write("prefix");
        let err = generate_lockstep_walk(
            &codegen,
            &sources,
            &[],
            &[(DefId(1), name), (DefId(2), name)],
            false,
            &body,
            &mut writer,
        )
        .unwrap_err();
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "inf_target_unsupported_not_yet")
        );
        assert_eq!(writer.finish(), "prefix");
        assert!(!codegen.uses_magnus.get());
        assert!(!codegen.uses_trap_helpers.get());
    }
    let list = HirExpression {
        id: HirId(5),
        ty: None,
        span,
        kind: HirExpressionKind::Array(vec![]),
    };
    let mut writer = CodeWriter::new();
    writer.write("prefix");
    let err = generate_lockstep_walk(
        &codegen,
        &[list.clone(), list.clone()],
        &[(DefId(3), name), (DefId(4), name)],
        &[(DefId(1), name), (DefId(2), name)],
        false,
        &body,
        &mut writer,
    )
    .unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "swift_lockstep_arity_invalid")
    );
    assert_eq!(writer.finish(), "prefix");
    assert!(!codegen.uses_trap_helpers.get());
    let mut writer = CodeWriter::new();
    generate_lockstep_walk(
        &codegen,
        &[list.clone(), list.clone()],
        &[],
        &[(DefId(1), name), (DefId(2), name)],
        false,
        &body,
        &mut writer,
    )
    .unwrap();
    assert!(writer.finish().contains(".count"));
    assert!(codegen.uses_trap_helpers.get());
    // A range-led head now emits: the written range is held once, the list
    // companion is captured after it, lengths are compared before the walk,
    // and one shared index drives both binders.
    let fresh = SwiftCodegen::new(&module, &types, &interner);
    let mut writer = CodeWriter::new();
    writer.write("prefix");
    generate_lockstep_walk(
        &fresh,
        &[direct, list],
        &[],
        &[(DefId(1), name), (DefId(2), name)],
        false,
        &body,
        &mut writer,
    )
    .unwrap();
    let out = writer.finish();
    let from0 = out.find("_from0 = Int(1)").expect("held range start");
    let to0 = out.find("_to0 = Int(1)").expect("held range end");
    let list_temp = out.find("_l1 = ").expect("list capture");
    let len0 = out.find("_empty0 = ").expect("range extent");
    let check = out
        .find("iteration sources must have equal length")
        .expect("length check");
    let walk = out.find(" in 0..<").expect("shared walk");
    assert!(
        from0 < to0 && to0 < list_temp && list_temp < len0 && len0 < check && check < walk,
        "{out}"
    );
    assert!(out[walk..].contains("[_fablockstep"), "{out}");
    assert!(fresh.uses_trap_helpers.get());
}
