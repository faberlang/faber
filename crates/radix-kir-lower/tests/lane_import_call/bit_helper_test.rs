//! Linked helper calls exercise lane lowering before whole-program composition.
use super::*;
use radix_mir::{
    MirBinOp, MirConversion, MirConversionFlavor, MirIntrinsic, MirRuntimeCall, MirTemp, MirTempId,
};
use radix_types::BitsWidth;

fn convert(destination: u32, operand: u32, source: MirType, target: MirType) -> MirStatement {
    statement(MirStatementKind::RuntimeCall {
        destination: Some(local(destination)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Cast,
                source_ty: source,
                target_ty: target,
                params: vec![],
                recovery: None,
                recovery_block: None,
                struct_defaults: vec![],
            }),
            args: vec![read(operand)],
            return_ty: target,
        },
    })
}

#[test]
fn linked_bit_helpers_and_fault_policy() {
    let mut fixture = Fixture::new();
    let u32_ty = fixture.numeric(Primitive::Int, NumericWidth::U32);
    let bits = MirType::semantic(fixture.table.intern(Type::Bits(BitsWidth::B32)));
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(u32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let and = statement(MirStatementKind::Assign {
        place: local(1),
        value: MirValue {
            id: MirValueId(1),
            ty: u32_ty,
            span: Span::default(),
            kind: MirValueKind::Binary {
                op: MirBinOp::BitAnd,
                lhs: read(0),
                rhs: MirOperand::Constant(MirConstant::Int(127)),
            },
        },
    });
    let mut signature = signature(u32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let context = fixture.context();
    for mode in 0..6 {
        let ops = match mode {
            0 => vec![and.clone()],
            1 | 4 | 5 => vec![convert(2, 0, u32_ty, bits), convert(1, 2, bits, u32_ty)],
            2 => vec![
                and.clone(),
                convert(2, 1, u32_ty, bits),
                convert(3, 2, bits, u32_ty),
            ],
            _ => vec![statement(MirStatementKind::Assign {
                place: local(1),
                value: MirValue {
                    id: MirValueId(1),
                    ty: u32_ty,
                    span: Span::default(),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Div,
                        lhs: read(0),
                        rhs: read(0),
                    },
                },
            })],
        };
        let mut callee = function(
            &[u32_ty],
            &[(u32_ty, true), (bits, true), (u32_ty, true)],
            ops,
            if mode == 2 { 3 } else { 1 },
            u32_ty,
        );
        callee.id = MirFunctionId(17);
        let invoke = statement(MirStatementKind::Call {
            destination: Some(local(2)),
            callee: MirCallee::Function(callee.id),
            args: vec![if mode >= 4 {
                MirOperand::Temp(MirTempId(0))
            } else {
                read(1)
            }],
        });
        let store = statement(MirStatementKind::Assign {
            place: MirPlace {
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
                ..local(0)
            },
            value: MirValue {
                id: MirValueId(10),
                kind: MirValueKind::Operand(read(2)),
                ty: u32_ty,
                span: Span::default(),
            },
        });
        let mut caller = function(
            &[out_ty, u32_ty],
            &[(u32_ty, true)],
            vec![invoke, store],
            2,
            unit,
        );
        if mode >= 4 {
            caller.temps.push(MirTemp {
                id: MirTempId(0),
                ty: u32_ty,
                span: Span::default(),
            });
            caller.blocks[0].statements.insert(
                0,
                statement(MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(11),
                        ty: u32_ty,
                        span: Span::default(),
                        kind: MirValueKind::Binary {
                            op: if mode == 4 {
                                MirBinOp::Add
                            } else {
                                MirBinOp::Mul
                            },
                            lhs: read(1),
                            rhs: if mode == 4 {
                                MirOperand::Constant(MirConstant::Int(1))
                            } else {
                                read(1)
                            },
                        },
                    },
                }),
            );
        }
        caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        let functions = vec![callee];
        let kernel = LaneKernel {
            name: "bits",
            function: &caller,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: None,
            functions: &functions,
            recoverable: &[],
            checked_slots: &[],
        };
        let lowered = lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        );
        if mode == 3 {
            assert!(
                lowered
                    .unwrap_err()
                    .to_string()
                    .contains("a term that can fault")
            );
            continue;
        }
        let program = lowered.unwrap_or_else(|e| panic!("mode {mode}: {e:?}"));
        for value in [0_u32, 1, 127, 128, 255, 0x80000000, u32::MAX] {
            let mut memory = Memory::new()
                .with_scalar("b0", Value::Int(value.into()))
                .with_buffer("b1", Buffer::zeroed(ScalarType::U32, 1));
            let result = radix_kir_oracle::run(&program, &mut memory).unwrap();
            if (mode == 4 && value == u32::MAX) || (mode == 5 && value > 65535) {
                assert!(result.fault.is_some(), "out-of-range argument must fault");
                continue;
            }
            assert_eq!(result.fault, None);
            let expected = match mode {
                1 => value,
                4 => value + 1,
                5 => value * value,
                _ => value & 127,
            };
            assert_eq!(
                memory.buffer("b1").unwrap().read(0).unwrap(),
                Value::Int(expected.into())
            );
        }
    }
}
