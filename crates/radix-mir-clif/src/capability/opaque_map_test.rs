//! Narrow representation guards supplement the source-to-JIT tests.

use super::*;

#[test]
fn opaque_intersection_map_keeps_key_and_nested_type_guards() {
    let mut types = TypeTable::new();
    let a = types.intern(Type::Interface(DefId(1)));
    let b = types.intern(Type::Interface(DefId(2)));
    let intersection = types.intern(Type::Intersection(vec![a, b]));
    let text = types.primitive(Primitive::String);
    let bad_key_ty = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::D64,
    ));
    let map = types.intern(Type::Map(text, intersection));
    let bad_key = types.intern(Type::Map(bad_key_ty, intersection));
    let nested = types.intern(Type::Array(map));
    let ledger = types.intern(Type::Ledger(text, intersection));
    let parameter = types.intern(Type::Param(radix_lexer::Symbol(99)));
    let unresolved = types.intern(Type::Intersection(vec![a, parameter]));
    let generic_map = types.intern(Type::Map(text, unresolved));
    let signatures = FxHashMap::default();
    let mut capability = ClifCapability::new(&types, &signatures, None, None, false);
    capability.opaque_intersection_maps = true;

    capability.check_slot_type(MirType::semantic(map));
    assert!(capability.gaps.is_empty(), "direct handle is admitted");
    capability.check_slot_type(MirType::semantic(bad_key));
    capability.check_slot_type(MirType::semantic(nested));
    capability.check_slot_type(MirType::semantic(ledger));
    capability.check_slot_type(MirType::semantic(generic_map));
    assert_eq!(capability.gaps[0].slug(), "clif_sized_numeric_not_yet");
    for gap in &capability.gaps[1..] {
        assert_eq!(gap.slug(), "clif_union_not_yet");
    }
    assert_eq!(capability.gaps.len(), 4);
    // The general lookup and an unproven direct slot remain strict, even when lowering
    // is invoked through the low-level entry that bypasses capability classification.
    assert!(crate::lower::rep_of(&types, MirType::semantic(map)).is_err());
    assert!(crate::lower::direct_slot_rep(&types, MirType::semantic(map), false).is_err());
    assert!(crate::lower::direct_slot_rep(&types, MirType::semantic(map), true).is_ok());
    assert!(crate::lower::direct_slot_rep(&types, MirType::semantic(bad_key), true).is_err());
}

#[test]
fn opaque_map_proof_rejects_device_async_and_failable_routes() {
    use radix_lexer::Span;
    use radix_mir::{
        MirBlock, MirBlockId, MirCallee, MirFunctionId, MirLocalId, MirParamMode, MirPlaceBase,
    };

    let mut types = TypeTable::new();
    let a = types.intern(Type::Interface(DefId(1)));
    let b = types.intern(Type::Interface(DefId(2)));
    let intersection = types.intern(Type::Intersection(vec![a, b]));
    let map = types.intern(Type::Map(types.primitive(Primitive::String), intersection));
    let span = Span::default();
    let id = MirFunctionId(0);
    let param = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: MirType::semantic(map),
        mode: MirParamMode::Owned,
        span,
    };
    let mut program = MirProgram {
        functions: vec![MirFunction {
            id,
            source: None,
            name: None,
            params: vec![param],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    assert!(opaque_map::safe_program(&types, &program, None));
    let mut device = DeviceRoute::default();
    device.dispatch_targets.insert(id);
    assert!(!opaque_map::safe_program(&types, &program, Some(&device)));
    program.functions[0].is_async = true;
    assert!(!opaque_map::safe_program(&types, &program, None));
    program.functions[0].is_async = false;
    program.functions[0].is_generator = true;
    assert!(!opaque_map::safe_program(&types, &program, None));
    program.functions[0].is_generator = false;
    // Even a projected argument that the direct-slot use counter cannot type must
    // not enter a candidate parameter through the alternate-exit ABI.
    let record = types.intern(Type::Struct(DefId(3)));
    program.functions[0].locals = vec![
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: MirType::semantic(record),
            mutable: false,
            span,
        },
        MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: MirType::semantic(types.primitive(Primitive::Int)),
            mutable: false,
            span,
        },
    ];
    let projected = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Field(radix_lexer::Symbol(1))],
    });
    program.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(id),
                args: vec![projected.clone()],
            },
            span,
        });
    assert!(!opaque_map::safe_program(&types, &program, None));
    program.functions[0].blocks[0].statements.clear();
    program.functions[0].error_ty = Some(MirType::semantic(types.primitive(Primitive::Int)));
    program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Function(id),
        args: vec![projected],
        ok_block: MirBlockId(0),
        error_place: MirPlace::local(MirLocalId(2)),
        error_block: MirBlockId(0),
    };
    assert!(!opaque_map::safe_program(&types, &program, None));
}
