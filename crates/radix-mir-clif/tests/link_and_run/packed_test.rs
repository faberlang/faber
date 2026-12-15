//! Kernel-free packed tensor object programs.
use super::*;

fn image_program(bytes: bool, mismatch: bool, interner: &mut Interner) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let carrier = types.bits(if bytes {
        radix_types::BitsWidth::B8
    } else {
        radix_types::BitsWidth::B32
    });
    let image = MirType::semantic(types.array(carrier));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let construct = |id, value: Vec<MirAggregateItem>| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: image,
                fields: MirAggregateFields::Ordered(value),
            },
        })
    };
    let le = interner.intern("le");
    let convert = |destination, source, recovery| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: image,
                    target_ty: tensor,
                    params: if bytes { vec![le] } else { vec![] },
                    recovery,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![MirOperand::Place(place(source))],
                return_ty: tensor,
            },
        })
    };
    let n = if bytes { 4 } else { 1 };
    let items = |count| {
        (0..count)
            .map(|_| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))))
            .collect()
    };
    let statements = vec![
        construct(0, items(n)),
        convert(1, 0, None),
        construct(2, items(if mismatch { n + 1 } else { n })),
        convert(3, 2, Some(MirOperand::Place(place(1)))),
        nota(MirOperand::Place(place(3)), unit),
    ];
    let locals = [image, tensor, image, tensor]
        .into_iter()
        .enumerate()
        .map(|(id, ty)| local(id as u32, ty))
        .collect();
    (
        MirProgram {
            functions: vec![function(
                1,
                vec![],
                locals,
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        },
        types,
    )
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn packed_image_object_recovers_count_mismatches() {
    assert!(
        std::env::var_os("FABER_CLIF_PREBUILT_ARCHIVE").is_some(),
        "supply a prebuilt archive via FABER_CLIF_PREBUILT_ARCHIVE"
    );
    for bytes in [false, true] {
        for mismatch in [false, true] {
            let mut interner = Interner::new();
            let (program, types) = image_program(bytes, mismatch, &mut interner);
            let run = build_and_run_emitter("packed-image", &program, &types, &mut interner, true);
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "[0, 0, 0, 0]");
            if mismatch {
                let mut interner = Interner::new();
                let (mut program, types) = image_program(bytes, mismatch, &mut interner);
                let MirStatementKind::RuntimeCall { call, .. } =
                    &mut program.functions[0].blocks[0].statements[3].kind
                else {
                    unreachable!()
                };
                let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
                    unreachable!()
                };
                conversion.recovery = None;
                let run = build_and_run_emitter(
                    "packed-image-uncaught",
                    &program,
                    &types,
                    &mut interner,
                    true,
                );
                assert_eq!(run.status.code(), Some(70));
                let text = String::from_utf8_lossy(&run.stderr);
                let expected = if bytes {
                    radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH.to_owned()
                } else {
                    radix_runtime_contract::trap::text::conversion_failed("lista", "tensor")
                };
                assert!(text.contains(&expected), "{text:?} expected {expected:?}");
            }
        }
    }
}

fn arithmetic_program(
    value: i64,
    store: bool,
    recovery: bool,
    interner: &mut Interner,
) -> (MirProgram, TypeTable) {
    let mut types = TypeTable::new();
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(5));
    let extent = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let source = MirType::semantic(types.intern(Type::Tensor(wide, shape)));
    let target = MirType::semantic(types.intern(Type::Tensor(narrow, shape)));
    let list = MirType::semantic(types.array(wide));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let slot = interner.intern("packed_result");
    let place = |id| MirPlace::local(MirLocalId(id));
    let call = |dest, intrinsic, args, ty| {
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(dest)),
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty: ty,
            },
        })
    };
    let conversion = |from, to, store, recovery| {
        MirIntrinsic::Convert(MirConversion {
            store,
            flavor: MirConversionFlavor::Runtime,
            source_ty: from,
            target_ty: to,
            params: vec![],
            recovery,
            recovery_block: None,
            struct_defaults: vec![],
        })
    };
    let array = |id, values: Vec<i64>| {
        statement(MirStatementKind::Construct {
            destination: place(id),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list,
                fields: MirAggregateFields::Ordered(
                    values
                        .into_iter()
                        .map(|v| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(v)))
                        })
                        .collect(),
                ),
            },
        })
    };
    let op = |id| MirOperand::Place(place(id));
    let mut statements = vec![
        array(0, vec![value]),
        call(1, conversion(list, source, None, None), vec![op(0)], source),
        array(2, vec![7]),
        call(3, conversion(list, source, None, None), vec![op(2)], source),
        call(
            4,
            conversion(source, target, None, None),
            vec![op(3)],
            target,
        ),
    ];
    if store {
        // The lift's semantic result is wide, but it is consumed only by the store.
        let wide_element = types.primitive(Primitive::Int);
        let lifted = MirType::semantic(types.intern(Type::Tensor(wide_element, shape)));
        statements.push(call(
            5,
            MirIntrinsic::TensorLift(MirLiftOp::Add),
            vec![op(1), MirOperand::Constant(MirConstant::Int(1))],
            lifted,
        ));
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Declaration,
            slot: Some(slot),
            inferred_from: None,
            inferred_text: None,
        };
        statements.push(call(
            6,
            conversion(lifted, target, Some(site), None),
            vec![op(5)],
            target,
        ));
        statements.push(nota(op(6), unit));
        let locals = [list, source, list, source, target, lifted, target]
            .into_iter()
            .enumerate()
            .map(|(id, ty)| local(id as u32, ty))
            .collect();
        return (
            MirProgram {
                functions: vec![function(
                    1,
                    vec![],
                    locals,
                    vec![],
                    vec![block(0, statements, MirTerminatorKind::Return(None))],
                    unit,
                )],
            },
            types,
        );
    }
    statements.push(call(
        5,
        conversion(source, target, None, recovery.then(|| op(4))),
        vec![op(1)],
        target,
    ));
    statements.push(nota(op(5), unit));
    let locals = [list, source, list, source, target, target]
        .into_iter()
        .enumerate()
        .map(|(id, ty)| local(id as u32, ty))
        .collect();
    (
        MirProgram {
            functions: vec![function(
                1,
                vec![],
                locals,
                vec![],
                vec![block(0, statements, MirTerminatorKind::Return(None))],
                unit,
            )],
        },
        types,
    )
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn packed_narrowing_and_lift_store_objects() {
    assert!(
        std::env::var_os("FABER_CLIF_PREBUILT_ARCHIVE").is_some(),
        "supply a prebuilt archive via FABER_CLIF_PREBUILT_ARCHIVE"
    );
    for (value, store, recovery, expected) in [
        (12, false, true, Some("[12]")),
        (40, false, true, Some("[7]")),
        (40, false, false, None),
        (12, true, false, Some("[13]")),
        (40, true, false, None),
    ] {
        let mut interner = Interner::new();
        let (program, types) = arithmetic_program(value, store, recovery, &mut interner);
        let run = build_and_run_emitter("packed-arithmetic", &program, &types, &mut interner, true);
        if let Some(expected) = expected {
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), expected);
        } else {
            assert_eq!(run.status.code(), Some(70));
            if store {
                assert!(
                    String::from_utf8_lossy(&run.stderr).contains("declaration of `packed_result`")
                );
            }
        }
    }
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn packed_transpose_object_traps_on_invalid_view() {
    assert!(
        std::env::var_os("FABER_CLIF_PREBUILT_ARCHIVE").is_some(),
        "supply a prebuilt archive via FABER_CLIF_PREBUILT_ARCHIVE"
    );
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let transposed = types.intern_index(IndexExpr::Tuple(vec![three, two]));
    let source = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let target = MirType::semantic(types.intern(Type::Tensor(element, transposed)));
    let list = MirType::semantic(types.array(element));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let place = |id| MirPlace::local(MirLocalId(id));
    let op = |id| MirOperand::Place(place(id));
    let statements = vec![
        statement(MirStatementKind::Construct {
            destination: place(0),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list,
                fields: MirAggregateFields::Ordered(
                    (1..=6)
                        .map(|n| {
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(n)))
                        })
                        .collect(),
                ),
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(1)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: list,
                    target_ty: source,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![op(0)],
                return_ty: source,
            },
        }),
        statement(MirStatementKind::RuntimeCall {
            destination: Some(place(2)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorPermute(
                    MirTensorPermute::from_usizes(&[1, 0]).unwrap(),
                ),
                args: vec![op(1)],
                return_ty: target,
            },
        }),
        nota(op(2), unit),
    ];
    let locals = [list, source, target]
        .into_iter()
        .enumerate()
        .map(|(id, ty)| local(id as u32, ty))
        .collect();
    let program = MirProgram {
        functions: vec![function(
            1,
            vec![],
            locals,
            vec![],
            vec![block(0, statements, MirTerminatorKind::Return(None))],
            unit,
        )],
    };
    let mut interner = Interner::new();
    let run = build_and_run_emitter("packed-transpose", &program, &types, &mut interner, true);
    assert_eq!(run.status.code(), Some(70));
    assert!(
        String::from_utf8_lossy(&run.stderr)
            .contains(radix_runtime_contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE)
    );
}
