//! Symbol-bearing intrinsic payloads must survive merging independently
//! interned modules.

use super::remap::{remap_constant_text_symbols, remap_runtime_call_text_symbols};
use radix_mir::{
    MirConstant, MirFilumCoordinate, MirFilumReduceOp, MirIntrinsic, MirLocalId, MirProvider,
    MirProviderKind, MirRuntimeCall, MirShapeBinding, MirShapeCheck, MirShapeExpr,
    MirShapeRelation, MirStatement, MirStatementKind, MirType,
};
use radix_module::lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

#[test]
fn provider_route_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let module = vec![source.intern("norma:process"), source.intern("process")];
    let name = source.intern("pid");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    target.intern("another-entry-symbol");
    target.intern("not-a-provider-name");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Provider(MirProvider {
            kind: MirProviderKind::Package,
            module,
            name,
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Numerus)),
    };
    remap_runtime_call_text_symbols(&mut call, &source, &mut target);
    let MirIntrinsic::Provider(provider) = call.intrinsic else {
        panic!("provider identity changed")
    };
    assert_eq!(target.resolve(provider.module[0]), "norma:process");
    assert_eq!(target.resolve(provider.module[1]), "process");
    assert_eq!(target.resolve(provider.name), "pid");
    assert_eq!(provider.kind, MirProviderKind::Package);
}

#[test]
fn reduction_declaration_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let filum_name = source.intern("filum_f");
    let term_binder_name = source.intern("term");
    let coordinate_name = source.intern("lane");
    let template = source.intern("lane {}");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    target.intern("another-entry-symbol");
    target.intern("third-entry-symbol");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::FilumReduce(MirFilumReduceOp {
            op: radix_mir::MirReduceOp::Sum,
            form: radix_mir::MirFilumForm::Declared,
            term_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            group: None,
            filum_binder: Some(filum_name),
            term_binder: MirLocalId(0),
            term_binder_name: Some(term_binder_name),
            coordinates: vec![MirFilumCoordinate {
                local: MirLocalId(1),
                name: Some(coordinate_name),
            }],
            lane_width: 32,
            term_body: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString { template },
                        args: vec![],
                        return_ty: MirType::semantic(types.primitive(Primitive::Textus)),
                    },
                },
                span: Span::default(),
            }],
            term_captures: None,
            term_result: MirLocalId(2),
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Numerus)),
    };
    remap_runtime_call_text_symbols(&mut call, &source, &mut target);
    let MirIntrinsic::FilumReduce(reduction) = call.intrinsic else {
        panic!("reduction identity changed")
    };
    let reduction_binder = reduction.filum_binder.expect("reduction binder name");
    assert_eq!(target.resolve(reduction_binder), "filum_f");
    let term_binder = reduction.term_binder_name.expect("term binder name");
    assert_eq!(target.resolve(term_binder), "term");
    let coordinate = reduction.coordinates[0].name.expect("coordinate name");
    assert_eq!(target.resolve(coordinate), "lane");
    // The captured term body is real MIR: its nested intrinsics ride the same
    // remap, or the merged program resolves a foreign symbol as template text.
    let MirStatementKind::RuntimeCall { call, .. } = &reduction.term_body[0].kind else {
        panic!("expected nested runtime call")
    };
    let MirIntrinsic::FormatString { template } = &call.intrinsic else {
        panic!("expected nested format string")
    };
    assert_eq!(target.resolve(*template), "lane {}");
}

#[test]
fn shape_check_size_binding_field_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let field = source.intern("extent");
    let witness = MirShapeExpr::TensorFieldAxis {
        argument: 0,
        fields: vec![field],
        axis: 1,
    };
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");
    let types = TypeTable::new();
    let mut call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![MirShapeRelation {
                left: MirShapeExpr::Literal(1),
                right: MirShapeExpr::Literal(1),
            }],
            size_bindings: vec![MirShapeBinding {
                parameter: 0,
                witness,
            }],
        }),
        args: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Vacuum)),
    };

    remap_runtime_call_text_symbols(&mut call, &source, &mut target);

    let MirIntrinsic::TensorShapeCheck(check) = call.intrinsic else {
        panic!("shape-check identity changed")
    };
    let MirShapeExpr::TensorFieldAxis { fields, .. } = &check.size_bindings[0].witness else {
        panic!("shape-binding witness changed")
    };
    assert_eq!(target.resolve(fields[0]), "extent");
}

#[test]
fn constant_text_symbols_keep_their_text_after_module_merge() {
    let mut source = Interner::new();
    let string = source.intern("salve");
    let pattern = source.intern("^a+$");
    let flags = source.intern("im");
    let mut target = Interner::new();
    target.intern("unrelated-entry-symbol");

    let mut constant = MirConstant::String(string);
    remap_constant_text_symbols(&mut constant, &source, &mut target);
    let MirConstant::String(string) = constant else {
        panic!("constant kind changed")
    };
    assert_eq!(target.resolve(string), "salve");

    let mut constant = MirConstant::Regex {
        pattern,
        flags: Some(flags),
    };
    remap_constant_text_symbols(&mut constant, &source, &mut target);
    let MirConstant::Regex { pattern, flags } = constant else {
        panic!("constant kind changed")
    };
    assert_eq!(target.resolve(pattern), "^a+$");
    assert_eq!(target.resolve(flags.expect("flags")), "im");
}
