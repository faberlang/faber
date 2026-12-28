//! Shader-stage dot4 survives MIR expansion and executes as a KIR integer dot.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;
use common::mir_kernel::*;
use radix_kir::{Determinism, Expr, KernelTier, ScalarType, Stmt, Target};
use radix_kir_lower::lane::{LaneKernel, lower_single_lane_kernel};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::vector_expand::expand_vector_ops;
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive};

#[test]
fn shader_dot4_lowers_and_matches_rust() {
    for (a_signed, b_signed, projected, dynamic_b, constant_a) in [
        (true, true, false, false, false),
        (true, false, false, false, false),
        (false, true, false, false, false),
        (false, false, false, false, false),
        (true, false, true, false, false),
        (false, true, true, false, false),
        (true, true, false, true, false),
        (false, false, false, true, false),
        (true, false, false, false, true),
        (false, true, false, false, true),
    ] {
        let mut types = Types::new();
        let a_ty = types.sized(if a_signed {
            NumericWidth::I8
        } else {
            NumericWidth::U8
        });
        let b_ty = types.sized(if b_signed {
            NumericWidth::I8
        } else {
            NumericWidth::U8
        });
        let i32_ty = types.sized(NumericWidth::I32);
        let width = types.table.intern_index(IndexExpr::Literal(4));
        let a_vec = types.table.vector_with_width(a_ty, width);
        let b_vec = types.table.vector_with_width(b_ty, width);
        let input = types.tensor(if projected { a_vec } else { a_ty });
        let output = types.tensor(i32_ty);
        let b_values: [i64; 4] = if dynamic_b && b_signed {
            [3, -4, 5, -6]
        } else if dynamic_b {
            [3, 252, 5, 250]
        } else if b_signed {
            [-128, -1, 1, 127]
        } else {
            [255, 128, 1, 0]
        };
        let construct = |id, ty, fields| MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(id)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Vector,
                    ty: mir(ty),
                    fields: MirAggregateFields::Ordered(fields),
                },
            },
            span: Span::default(),
        };
        let statements = vec![
            construct(
                0,
                a_vec,
                (0..4)
                    .map(|i| {
                        let operand = if constant_a {
                            let values = if a_signed {
                                [-128, -1, 1, 127]
                            } else {
                                [128, 255, 1, 127]
                            };
                            int(values[i as usize])
                        } else {
                            cell_operand(INPUT, i)
                        };
                        MirAggregateItem::Operand(operand)
                    })
                    .collect(),
            ),
            construct(
                1,
                b_vec,
                if dynamic_b {
                    (4..8)
                        .map(|i| MirAggregateItem::Operand(cell_operand(INPUT, i)))
                        .collect()
                } else {
                    b_values
                        .iter()
                        .map(|v| MirAggregateItem::Operand(int(*v)))
                        .collect()
                },
            ),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::VectorOp(MirVectorOp::IntDot {
                            a_signed,
                            b_signed,
                        }),
                        args: vec![temp(0), temp(1)],
                        return_ty: mir(i32_ty),
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: cell(OUTPUT, 0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(temp(2)),
                        ty: mir(i32_ty),
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            },
        ];
        let mut statements = statements;
        if projected {
            statements.remove(0);
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statements[1].kind {
                call.args[0] = cell_operand(INPUT, 0);
            }
        }
        let param = |id, ty| MirParam {
            local: MirLocalId(id),
            name: None,
            ty: mir(ty),
            mode: MirParamMode::Owned,
            span: Span::default(),
        };
        let mut function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(INPUT, input), param(OUTPUT, output)],
            locals: vec![],
            temps: [a_vec, b_vec, i32_ty]
                .into_iter()
                .enumerate()
                .map(|(id, ty)| MirTemp {
                    id: MirTempId(id as u32),
                    ty: mir(ty),
                    span: Span::default(),
                })
                .collect(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: mir(types.table.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span: Span::default(),
        };
        assert!(expand_vector_ops(&types.table, &mut function).is_empty());
        assert!(matches!(
            &function.blocks[0].statements[if projected { 1 } else { 2 }].kind,
            MirStatementKind::RuntimeCall {
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::VectorOp(MirVectorOp::IntDot { .. }),
                    ..
                },
                ..
            }
        ));
        let context = MirValidationContext::new(&types.table);
        validate_program(
            &MirProgram {
                functions: vec![function.clone()],
            },
            &context,
        )
        .expect("valid shader dot4");
        let resource = |binding, role, access, local, element| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty: mir(element),
            element_count: CELLS,
            source_local: Some(MirLocalId(local)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        };
        let signature = MirKernelSignature {
            function: function.id,
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                INPUT,
                if projected { a_vec } else { a_ty },
            ),
            output: resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                OUTPUT,
                i32_ty,
            ),
            extra_inputs: vec![],
            extra_outputs: vec![],
            accumulation_buffers: vec![],
            builtin_inputs: vec![],
            called_builtins: vec![],
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let sites = checked_sites(&function, &types.table);
        let slots: Vec<u32> = (0..sites.len() as u32).map(|i| 100 + i).collect();
        let kernel = LaneKernel {
            name: "k",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &slots,
        };
        let program = lower_single_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::default(),
        )
        .expect("lower dot4");
        radix_kir::validate::validate(&program, &Target::cranelift()).expect("well-typed KIR");
        fn has_dot(e: &Expr) -> bool {
            match e {
                Expr::IntDot { .. } => true,
                Expr::Unary(_, x) | Expr::Convert { value: x, .. } => has_dot(x),
                _ => false,
            }
        }
        assert!(program.stages.iter().flat_map(|s| &s.kernel().unwrap().body).any(|s| matches!(s, Stmt::Let { value, .. } | Stmt::Store { value, .. } | Stmt::Assign { value, .. } if has_dot(value))), "KIR integer dot missing: {program:?}");
        let mut bytes = vec![128, 255, 1, 127, 3, 252, 5, 250];
        if projected {
            bytes.resize(CELLS as usize * 4, 0);
        }
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    if a_signed {
                        ScalarType::I8
                    } else {
                        ScalarType::U8
                    },
                    bytes.clone(),
                ),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::I32, CELLS as usize));
        let execution = run(&program, &mut memory).expect("oracle");
        assert_eq!(execution.fault, None);
        let out = memory.buffer("b1").unwrap().bytes();
        let actual = i32::from_le_bytes(out[..4].try_into().unwrap());
        let expected: i32 = bytes[..4]
            .iter()
            .zip(b_values)
            .map(|(a, b)| {
                (if a_signed {
                    i32::from(*a as i8)
                } else {
                    i32::from(*a)
                }) * b as i32
            })
            .sum();
        assert_eq!(actual, expected, "signedness {a_signed}/{b_signed}");
    }
}
