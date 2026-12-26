//! MSL codegen assertions migrated from `radix-kir-lower` unit and
//! integration tests:
//!
//! - Fused GEMM epilogues (`bias_silu`, `scaled_residual`,
//!   `paired_separate_swiglu`, `paired_concat_glu`)
//! - Bitwise range fault pruning, masked recovery elision, and compound
//!   overflow-guard elision
//! - Lifted and pointwise float extrema native `fmax`/`fmin` gating (f32 vs
//!   f16/bf16, tier & determinism)
//! - Narrow/widened mixed-input `simdgroup_multiply_accumulate` emission and
//!   edge/determinism fallback
//! - Mixed narrow/f32 GEMV and transposed GEMM buffer parameter types + `float`
//!   accumulation
//! - Record-field alignment (`device const ushort*`/`uint*` vs
//!   `kir_packed2`/`kir_packed4`)

use faber_emit_metal::kir::{MetalModule, MetalPrinter};
use radix_hir::DefId;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, CompareOp, Expr, Stmt};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::types::AccessWidth;
use radix_kir::{AlignFact, Determinism, KernelTier, Launch, ScalarType, Size, Target, validate};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::gemm_epilogue::{
    EpilogueCalls, FusedEpilogue, GemmEpilogue, PairedWeightForm, lower_fused_gemm_tile,
    recognize_chain, recognize_paired_chain,
};
use radix_kir_lower::kernel_plan::{
    MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy, SharedMemoryLayout,
};
use radix_kir_lower::lane::{
    LaneKernel, lower_lane_kernel, lower_lane_kernel_with_prelaunch_and_buffer_alignment,
    lower_tensor_kernel,
};
use radix_kir_lower::product::{ProductSpec, RightLayout, build_mixed_classes};
use radix_kir_lower::product_recipe::{OperandRanks, ProductOperands, lower_product_kernel};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirKernelBuiltin,
    MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLiftOp, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection,
    MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, MirWorkgroupSize,
};
use radix_types::{
    FloatPolicy, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable,
};
use std::collections::BTreeMap;

fn print_msl(program: &radix_kir::Program) -> String {
    let target = Target::metal();
    validate(program, &target).expect("KIR validates for Metal");
    MetalPrinter
        .print(program, &target)
        .expect("MetalPrinter emits MSL")
        .artifact
        .text()
        .expect("Metal text artifact")
        .to_owned()
}

// ---------------------------------------------------------------------------
// 1. Fused GEMM epilogues (from `gemm_epilogue_test.rs`)
// ---------------------------------------------------------------------------

const EPILOGUE_CALLS: EpilogueCalls = EpilogueCalls {
    silu: DefId(11),
    sigmoid: DefId(12),
};

fn ep_place(local: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local)),
        projections: Vec::new(),
    }
}

fn ep_read(local: u32) -> MirOperand {
    MirOperand::Place(ep_place(local))
}

fn ep_assign(id: u32, destination: u32, kind: MirValueKind) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::Assign {
            place: ep_place(destination),
            value: MirValue {
                id: MirValueId(id),
                span: Span::default(),
                kind,
                ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

fn ep_binary(id: u32, destination: u32, op: MirBinOp, lhs: u32, rhs: u32) -> MirStatement {
    ep_assign(
        id,
        destination,
        MirValueKind::Binary {
            op,
            lhs: ep_read(lhs),
            rhs: ep_read(rhs),
        },
    )
}

fn ep_call(destination: u32, callee: DefId, arg: u32) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::Call {
            destination: Some(ep_place(destination)),
            callee: MirCallee::Definition {
                source: callee,
                type_args: Vec::new(),
            },
            args: vec![ep_read(arg)],
        },
    }
}

fn ep_chain(tail: Vec<MirStatement>) -> Vec<MirStatement> {
    let mut stmts = vec![ep_assign(0, 1, MirValueKind::Operand(ep_read(9)))];
    stmts.extend(tail);
    stmts
}

#[test]
fn fused_gemm_epilogues_emit_expected_msl() {
    let metal = Target::metal();
    let check_msl = |name: &str, fused: &FusedEpilogue, expected_msl: &[&str]| {
        let program = lower_fused_gemm_tile(
            name,
            fused,
            &metal,
            KernelTier::Default,
            Determinism::Bounded,
            0.5,
        )
        .expect("fused epilogue must lower to Metal KIR");
        let text = print_msl(&program);
        for needle in expected_msl {
            assert!(
                text.contains(needle),
                "{name}: missing `{needle}` in:\n{text}"
            );
        }
    };

    // 1. Bias + SiLU.
    let bias_silu_stmts = ep_chain(vec![
        ep_binary(1, 2, MirBinOp::Add, 1, 3),
        ep_call(4, EPILOGUE_CALLS.silu, 2),
    ]);
    let bias_silu = recognize_chain(
        &bias_silu_stmts,
        &ep_place(1),
        MirScalarLayout::F32,
        false,
        &EPILOGUE_CALLS,
    )
    .unwrap();
    check_msl(
        "bias_silu",
        &bias_silu,
        &["v = v + b;", "v / (1.0f + exp(-v))", "simdgroup_store("],
    );

    // 2. Scaled residual (in-place on `residual`).
    let res_stmts = ep_chain(vec![
        ep_binary(1, 2, MirBinOp::Mul, 5, 1),
        ep_binary(2, 4, MirBinOp::Add, 4, 2),
    ]);
    let res = recognize_chain(
        &res_stmts,
        &ep_place(1),
        MirScalarLayout::F32,
        false,
        &EPILOGUE_CALLS,
    )
    .unwrap();
    check_msl(
        "scaled_residual",
        &res,
        &[
            "simdgroup_load(kir_frag1_r, &b_residual[0u]",
            "kir_frag1_r[i] += (0.5f) * kir_frag1[i];",
            "simdgroup_store(kir_frag1_r, &b_residual[0u]",
        ],
    );

    // 3. Separate paired weights SwiGLU with biases (`w_gate`, `w_up`).
    let sep_stmts = ep_chain(vec![
        ep_binary(1, 3, MirBinOp::Add, 1, 6),
        ep_binary(2, 5, MirBinOp::Add, 2, 7),
        ep_call(8, EPILOGUE_CALLS.silu, 3),
        ep_binary(4, 4, MirBinOp::Mul, 8, 5),
    ]);
    let sep = recognize_paired_chain(
        &sep_stmts,
        &ep_place(1),
        &ep_place(2),
        MirScalarLayout::F32,
        false,
        &EPILOGUE_CALLS,
    )
    .unwrap();
    check_msl(
        "paired_separate_swiglu",
        &sep,
        &[
            "v = v + ba;",
            "g = g + bb;",
            "(v / (1.0f + exp(-v))) * g;",
            "simdgroup_store(",
        ],
    );

    // 4. Concatenated `[2N, K]` weight GLU (`w_concat` only).
    let concat = FusedEpilogue {
        epilogue: GemmEpilogue::PairedGlu {
            bias_a: None,
            bias_b: None,
        },
        destination: ep_place(7),
        consumed_stmts: 1,
        eliminated: Vec::new(),
        paired_weights: Some(PairedWeightForm::Concatenated { half_width: 8 }),
    };
    check_msl(
        "paired_concat_glu",
        &concat,
        &[
            "&b_w_concat[0u]",
            "&b_w_concat[8u]",
            "v * (1.0f / (1.0f + exp(-g)));",
            "simdgroup_store(",
        ],
    );
}

// ---------------------------------------------------------------------------
// 2. Bitwise range pruning, masked recovery, and compound guard elision
//    (from `simplify_bitwise_test.rs`)
// ---------------------------------------------------------------------------

#[test]
fn bitwise_ops_print_without_fault_write_and_compound_guard_elides_overflow_check() {
    let target = Target::metal();

    // Bitwise u32 ops without fault guards print `|`, `^`, `>>` and no `kir_fault_write(`.
    {
        let mut k = KernelBuilder::new("bits");
        let a = k.buffer("a", ScalarType::U32, Access::Read);
        let b = k.buffer("b", ScalarType::U32, Access::Read);
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let x = k.bind(expr::convert(a.load(expr::lit_u32(0)), ScalarType::I64));
        let y = k.bind(expr::convert(b.load(expr::lit_u32(0)), ScalarType::I64));
        let mask = expr::lit_int(ScalarType::I64, 0x8fff_8fff);
        let salt = expr::lit_int(ScalarType::I64, 0x3b60_3b60);
        let values = [
            Expr::arith(ArithOp::BitOr, x.clone(), y.clone()),
            Expr::arith(ArithOp::BitXor, x.clone(), y.clone()),
            Expr::arith(ArithOp::Shr, x.clone(), y.clone()),
            Expr::arith(ArithOp::BitXor, Expr::arith(ArithOp::BitAnd, x, mask), salt),
        ];
        for (i, value) in values.into_iter().enumerate() {
            let value = k.bind(value);
            k.store(
                out.at(expr::lit_u32(u32::try_from(i).unwrap())),
                expr::convert(value, ScalarType::U32),
            );
        }
        let mut p = ProgramBuilder::new("bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let source = print_msl(&p.build());
        assert!(
            source.contains(" | ") && source.contains(" ^ ") && source.contains(" >> "),
            "{source}"
        );
        assert!(!source.contains("kir_fault_write("), "{source}");
    }

    // Masked vs unmasked recovery through real `lower_lane_kernel` (which runs `simplify`):
    // `2147483647` (`i32::MAX`) appears in MSL iff unmasked.
    for masked in [true, false] {
        let mut types = TypeTable::new();
        let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
        let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let void_id = types.primitive(Primitive::Void);
        let shape = types.intern_index(IndexExpr::Literal(4));
        let in_tensor = MirType::semantic(types.tensor_with_shape(i64_id, shape));
        let out_tensor = MirType::semantic(types.tensor_with_shape(i32_id, shape));
        let span = Span::default();
        let mut stmts = Vec::new();
        let read_in = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        };
        let write_out = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        };
        let source_op = if masked {
            stmts.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::BitAnd,
                            lhs: MirOperand::Place(read_in),
                            rhs: MirOperand::Constant(MirConstant::Int(15)),
                        },
                        ty: MirType::semantic(i64_id),
                        span,
                    },
                },
                span,
            });
            MirOperand::Place(MirPlace::local(MirLocalId(2)))
        } else {
            MirOperand::Place(read_in)
        };
        stmts.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: MirType::semantic(i64_id),
                        target_ty: MirType::semantic(i32_id),
                        params: Vec::new(),
                        recovery: Some(MirOperand::Constant(MirConstant::Int(0))),
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![source_op],
                    return_ty: MirType::semantic(i32_id),
                },
            },
            span,
        });
        stmts.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: write_out,
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                    ty: MirType::semantic(i32_id),
                    span,
                },
            },
            span,
        });
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            is_arena: false,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: in_tensor,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: out_tensor,
                    mode: MirParamMode::MutRef,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: in_tensor,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: out_tensor,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(i64_id),
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: MirType::semantic(i32_id),
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(void_id),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let signature = MirKernelSignature {
            function: MirFunctionId(0),
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: MirType::semantic(i64_id),
                element_count: 4,
                source_local: Some(MirLocalId(0)),
                source_name: Some("input".into()),
                reduced_projection: None,
                class_origin: None,
            },
            extra_inputs: Vec::new(),
            output: MirKernelResource {
                group: 0,
                binding: 1,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: MirType::semantic(i32_id),
                element_count: 4,
                source_local: Some(MirLocalId(1)),
                source_name: Some("out".into()),
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "recovery",
            function: &function,
            signature: &signature,
            context: &context,
            domain: 0,
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Unsafe, Determinism::Bounded).unwrap();
        let text = print_msl(&program);
        assert_eq!(text.contains("2147483647"), !masked, "{text}");
    }

    // Computed compound guard (`0 <= g && g <= 255`) lets `MetalPrinter` elide
    // `if (kir_mul_overflows(` for `g * 16`.
    for bounded in [true, false] {
        let mut k = KernelBuilder::new("guarded");
        let input = k.buffer("input", ScalarType::I64, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let g = k.bind(input.load(expr::lit_u32(0)));
        let cond = if bounded {
            Expr::arith(
                ArithOp::And,
                Expr::compare(CompareOp::Ge, g.clone(), int(0)),
                Expr::compare(CompareOp::Le, g.clone(), int(255)),
            )
        } else {
            Expr::compare(CompareOp::Ge, g.clone(), int(0))
        };
        k.push(Stmt::If {
            cond,
            then_block: vec![Stmt::Store {
                target: out.at(expr::lit_u32(0)),
                value: Expr::arith(ArithOp::Mul, g, int(16)),
                width: AccessWidth::W1,
                policy: radix_kir::ir::StorePolicy::Trapping,
                align: AlignFact::Element,
            }],
            else_block: Vec::new(),
        });
        let mut p = ProgramBuilder::new("guarded", &target, KernelTier::Unsafe);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = print_msl(&p.build());
        assert_eq!(text.contains("if (kir_mul_overflows("), !bounded, "{text}");
    }
}

// ---------------------------------------------------------------------------
// 3. Lifted & pointwise float extrema native `fmax`/`fmin` gating
//    (from `tensor_scalar_sqrt_test.rs` & `lane_policy_float.rs`)
// ---------------------------------------------------------------------------

fn tensor_lift_extremum_program(
    op: MirLiftOp,
    width: NumericWidth,
    trapping: bool,
    tier: KernelTier,
    det: Determinism,
) -> radix_kir::Program {
    let mut types = TypeTable::new();
    let scalar = if trapping {
        types.intern(Type::PolicyFloat(FloatPolicy::Trapping, width))
    } else {
        types.sized_numeric(Primitive::Float, width)
    };
    let void_id = types.primitive(Primitive::Void);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(scalar, shape));
    let scalar_ty = MirType::semantic(scalar);
    let span = Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        is_arena: false,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::MutRef,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(op),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        ],
                        return_ty: tensor_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(void_id),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: scalar_ty,
            element_count: 4,
            source_local: Some(MirLocalId(0)),
            source_name: Some("a".into()),
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: scalar_ty,
            element_count: 4,
            source_local: Some(MirLocalId(1)),
            source_name: Some("out".into()),
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 4, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "extremum",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::metal(),
        tier,
        det,
    )
    .unwrap()
}

#[test]
fn lifted_extrema_use_native_msl_only_when_unsafe_bounded_and_f32() {
    for (op, name) in [(MirLiftOp::Max, "max"), (MirLiftOp::Min, "min")] {
        let native = format!("f{name}(");
        for (tier, det) in [
            (KernelTier::Unsafe, Determinism::Bounded),
            (KernelTier::Unsafe, Determinism::Deterministic),
            (KernelTier::Default, Determinism::Bounded),
        ] {
            let program = tensor_lift_extremum_program(op, NumericWidth::F32, false, tier, det);
            let text = print_msl(&program);
            assert_eq!(
                text.contains(&native),
                tier == KernelTier::Unsafe && det == Determinism::Bounded,
                "{text}"
            );
        }
        for (width, trapping) in [
            (NumericWidth::F16, false),
            (NumericWidth::BF16, false),
            (NumericWidth::F32, false),
            (NumericWidth::F16, true),
            (NumericWidth::BF16, true),
            (NumericWidth::F32, true),
        ] {
            let program = tensor_lift_extremum_program(
                op,
                width,
                trapping,
                KernelTier::Unsafe,
                Determinism::Bounded,
            );
            let text = print_msl(&program);
            assert_eq!(
                text.contains(&native),
                width == NumericWidth::F32,
                "{width:?}: {text}"
            );
            if width != NumericWidth::F32 && !trapping {
                assert!(text.contains(" != "), "{width:?}: {text}");
            }
        }
    }
}

fn pointwise_collection_extremum_program(
    op: MirCollectionOp,
    width: NumericWidth,
    tier: KernelTier,
    det: Determinism,
) -> radix_kir::Program {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Float, width);
    let void_id = types.primitive(Primitive::Void);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.tensor_with_shape(float, shape));
    let span = Span::default();
    let cell = |local: u32, idx: i64| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(idx),
        ))],
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        is_arena: false,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor,
                mode: MirParamMode::MutRef,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: MirType::semantic(float),
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args: vec![
                                MirOperand::Place(cell(0, 0)),
                                MirOperand::Place(cell(0, 1)),
                            ],
                            return_ty: MirType::semantic(float),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: cell(1, 0),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(2),
                            ))),
                            ty: MirType::semantic(float),
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(void_id),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: MirType::semantic(float),
            element_count: 4,
            source_local: Some(MirLocalId(0)),
            source_name: Some("input".into()),
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs: Vec::new(),
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: MirType::semantic(float),
            element_count: 4,
            source_local: Some(MirLocalId(1)),
            source_name: Some("output".into()),
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "pointwise_extremum",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(&kernel, &Target::metal(), tier, det).unwrap()
}

#[test]
fn pointwise_collection_extrema_msl_modes_and_half_expansion() {
    for (op, name) in [
        (MirCollectionOp::Maximum, "max"),
        (MirCollectionOp::Minimum, "min"),
    ] {
        let native = format!("f{name}(");
        for (tier, deterministic) in [
            (KernelTier::Unsafe, false),
            (KernelTier::Unsafe, true),
            (KernelTier::Default, false),
            (KernelTier::Relaxed, false),
        ] {
            let det = if deterministic {
                Determinism::Deterministic
            } else {
                Determinism::Bounded
            };
            let program = pointwise_collection_extremum_program(op, NumericWidth::F32, tier, det);
            let text = print_msl(&program);
            assert_eq!(
                text.contains(&native),
                tier == KernelTier::Unsafe && !deterministic,
                "{text}"
            );
            if tier != KernelTier::Unsafe || deterministic {
                assert!(text.contains(" != "), "{text}");
            }
        }
        for width in [NumericWidth::F16, NumericWidth::BF16] {
            let program = pointwise_collection_extremum_program(
                op,
                width,
                KernelTier::Unsafe,
                Determinism::Bounded,
            );
            let text = print_msl(&program);
            assert!(!text.contains(&native), "{width:?}: {text}");
            assert!(text.contains(" != "), "{width:?}: {text}");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Narrow & widened mixed-input products (`narrow_product.rs` &
//    `widened_product_test.rs`)
// ---------------------------------------------------------------------------

fn narrow_product_spec(elem: ScalarType) -> ProductSpec {
    ProductSpec {
        name: "mixed".into(),
        left: ("a".into(), elem),
        right: ("b".into(), elem),
        output: ("c".into(), ScalarType::F32),
        m: Size::lit(32),
        n: Size::lit(16),
        k: Size::lit(32),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
    }
}

#[test]
fn narrow_product_metal_emits_simdgroup_mma_and_falls_back_for_edges_and_determinism() {
    let target = Target::metal();
    for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
        let mut spec = narrow_product_spec(ScalarType::F16);
        spec.layout = layout;
        let programs = build_mixed_classes(&spec, &target, KernelTier::Default).unwrap();
        assert_eq!(programs.len(), 1);
        let text = print_msl(&programs[0]);
        assert!(text.contains("simdgroup_multiply_accumulate("), "{text}");
        assert!(!text.contains("tf32"), "{text}");
        assert!(text.contains("simdgroup_half8x8"), "{text}");
        assert!(text.contains("simdgroup_float8x8"), "{text}");
    }

    for elem in [ScalarType::F16, ScalarType::Bf16] {
        for deterministic in [false, true] {
            let mut spec = narrow_product_spec(elem);
            if deterministic {
                spec.determinism = Determinism::Deterministic;
            } else {
                spec.k = Size::lit(31);
            }
            let programs = build_mixed_classes(&spec, &target, KernelTier::Relaxed).unwrap();
            for program in programs {
                let text = print_msl(&program);
                assert!(
                    !text.contains(".bf16.bf16.") && !text.contains(".f16.f16."),
                    "{text}"
                );
                assert!(!text.contains("tf32"), "{text}");
                if deterministic {
                    assert!(!text.contains("simdgroup_multiply_accumulate"), "{text}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Mixed narrow/f32 GEMV and GEMM (from `product_recipe_test.rs`)
// ---------------------------------------------------------------------------

fn runtime_matmul_plan(right_transposed: bool) -> CollectionKernelPlan {
    let shared = |name: &str| SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 16,
        buffer_name: name.to_owned(),
    };
    CollectionKernelPlan::TiledMatMul(MatMulPlan {
        dims: MatMulDims::Runtime {
            class: MatMulClass::Tiled,
        },
        m: 0,
        k: 0,
        n: 0,
        left_layout: MirScalarLayout::F32,
        right_layout: MirScalarLayout::F32,
        tile: 16,
        workgroup_x: 16,
        workgroup_y: 16,
        shared_memory: MatMulSharedMemory {
            shared_a: shared("a"),
            shared_b: shared("b"),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
        batch: 1,
        right_batch: 1,
        right_transposed,
        right_view: None,
    })
}

#[test]
fn mixed_narrow_f32_gemv_and_gemm_emit_narrow_params_and_float_accumulation_on_metal() {
    let gemv_plan = runtime_matmul_plan(false);
    let gemm_plan = runtime_matmul_plan(true);
    let target = Target::metal();

    for (narrow, narrow_msl) in [(ScalarType::F16, "half"), (ScalarType::Bf16, "bfloat")] {
        for (left_elem, right_elem) in [(narrow, ScalarType::F32), (ScalarType::F32, narrow)] {
            let elems = BTreeMap::from([(0, left_elem), (1, right_elem), (2, ScalarType::F32)]);

            let gemv_operands = ProductOperands {
                left: 0,
                left_count: 4,
                right: 1,
                output: 2,
                layout: RightLayout::RowMajor,
                left_widened: false,
                right_widened: false,
                scaled: None,
            };
            let gemv_programs = lower_product_kernel(
                "gemv_mixed",
                &gemv_plan,
                gemv_operands,
                Some(OperandRanks { left: 2, right: 1 }),
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("mixed narrow/f32 GEMV lowers to Metal");
            assert!(!gemv_programs.is_empty());
            for program in &gemv_programs {
                validate(program, &target).expect("valid Metal KIR");
                let mut module = MetalModule::default();
                MetalPrinter
                    .print_into(&mut module, program, &target)
                    .expect("emit MSL");
                let msl = module.text();
                assert!(
                    msl.contains(narrow_msl),
                    "expected {narrow_msl} buffer parameter in MSL:\n{msl}"
                );
                assert!(
                    msl.contains("float"),
                    "expected float accumulation in MSL:\n{msl}"
                );
            }

            let gemm_operands = ProductOperands {
                left: 0,
                left_count: 4,
                right: 1,
                output: 2,
                layout: RightLayout::OutIn,
                left_widened: false,
                right_widened: false,
                scaled: None,
            };
            let gemm_programs = lower_product_kernel(
                "gemm_mixed_t",
                &gemm_plan,
                gemm_operands,
                Some(OperandRanks { left: 2, right: 2 }),
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .expect("mixed narrow/f32 transposed GEMM lowers to Metal");
            assert!(!gemm_programs.is_empty());
            for program in &gemm_programs {
                validate(program, &target).expect("valid Metal KIR");
                let mut module = MetalModule::default();
                MetalPrinter
                    .print_into(&mut module, program, &target)
                    .expect("emit MSL");
                let msl = module.text();
                assert!(
                    msl.contains(narrow_msl),
                    "expected {narrow_msl} buffer parameter in MSL:\n{msl}"
                );
                assert!(
                    msl.contains("float"),
                    "expected float accumulation in MSL:\n{msl}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Record-field alignment (`lane_records/alignment_test.rs`)
// ---------------------------------------------------------------------------

#[test]
fn record_scale_and_indexed_word_alignment_emit_aligned_ptr_or_packed_helpers_on_metal() {
    const BLOCK_DEF: DefId = DefId(910);
    let metal = Target::metal();
    let span = Span::default();

    // Part A: 16-bit `f16` scale field after `[u8; 52]` and `[u8; 64]` prefix.
    for prefix in [52, 64] {
        let mut table = TypeTable::new();
        let mut interner = Interner::new();
        let pad = interner.intern("pad");
        let scale = interner.intern("scale");
        let u8_t = table.sized_numeric(Primitive::Int, NumericWidth::U8);
        let pad_cap = table.intern_index(IndexExpr::Literal(prefix));
        let pad_t = table.bounded_array(u8_t, pad_cap);
        let f16_t = table.sized_numeric(Primitive::Float, NumericWidth::F16);
        let f32_t = table.sized_numeric(Primitive::Float, NumericWidth::F32);
        let i64_t = table.sized_numeric(Primitive::Int, NumericWidth::I64);
        let void_t = table.primitive(Primitive::Void);
        let block = table.intern(Type::Struct(BLOCK_DEF));
        let shape = table.intern_index(IndexExpr::Literal(64));
        let input_ty = MirType::semantic(table.tensor_with_shape(block, shape));
        let output_ty = MirType::semantic(table.tensor_with_shape(f32_t, shape));
        let lane = MirLocalId(10);
        let lane_idx = || MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane)));
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            is_arena: false,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: input_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: output_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: lane,
                name: None,
                ty: MirType::semantic(i64_t),
                mutable: false,
                span,
            }],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: MirType::semantic(f32_t),
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Cast,
                                    source_ty: MirType::semantic(f16_t),
                                    target_ty: MirType::semantic(f32_t),
                                    params: Vec::new(),
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![lane_idx(), MirProjection::Field(scale)],
                                })],
                                return_ty: MirType::semantic(f32_t),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(1)),
                                projections: vec![lane_idx()],
                            },
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                                ty: MirType::semantic(f32_t),
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(void_t),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let signature = MirKernelSignature {
            function: function.id,
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: MirType::semantic(block),
                element_count: 64,
                source_local: Some(MirLocalId(0)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_inputs: Vec::new(),
            output: MirKernelResource {
                group: 0,
                binding: 1,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: MirType::semantic(f32_t),
                element_count: 64,
                source_local: Some(MirLocalId(1)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: vec![MirKernelBuiltinInput {
                local: lane,
                source_name: None,
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: MirType::semantic(i64_t),
            }],
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let mut context = MirValidationContext::new(&table);
        context.interner = MirInterner::Borrowed(&interner);
        context
            .struct_fields
            .entry(BLOCK_DEF)
            .or_default()
            .insert(pad, MirType::semantic(pad_t));
        context
            .struct_fields
            .entry(BLOCK_DEF)
            .or_default()
            .insert(scale, MirType::semantic(f16_t));
        context
            .struct_field_order
            .insert(BLOCK_DEF, vec![pad, scale]);
        let kernel = LaneKernel {
            name: "scale_alignment",
            function: &function,
            signature: &signature,
            context: &context,
            domain: 0,
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        for (base, aligned) in [(1, false), (16, true)] {
            let program = lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                &kernel,
                None,
                &metal,
                KernelTier::Default,
                Determinism::Bounded,
                base,
            )
            .unwrap();
            let text = print_msl(&program);
            assert_eq!(text.contains("device const ushort*"), aligned, "{text}");
            assert_eq!(text.contains("kir_packed2"), !aligned, "{text}");
        }
    }

    // Part B: 32-bit indexed record word load across binding base alignments.
    {
        let mut table = TypeTable::new();
        let mut interner = Interner::new();
        let values = interner.intern("values");
        let f32_t = table.sized_numeric(Primitive::Float, NumericWidth::F32);
        let i64_t = table.sized_numeric(Primitive::Int, NumericWidth::I64);
        let void_t = table.primitive(Primitive::Void);
        let cap = table.intern_index(IndexExpr::Literal(64));
        let array_t = table.bounded_array(f32_t, cap);
        let block = table.intern(Type::Struct(BLOCK_DEF));
        let shape = table.intern_index(IndexExpr::Literal(64));
        let input_ty = MirType::semantic(table.tensor_with_shape(block, shape));
        let output_ty = MirType::semantic(table.tensor_with_shape(f32_t, shape));
        let lane = MirLocalId(10);
        let lane_idx = || MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane)));
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            is_arena: false,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: input_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: output_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![MirLocal {
                id: lane,
                name: None,
                ty: MirType::semantic(i64_t),
                mutable: false,
                span,
            }],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![lane_idx()],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![
                                    lane_idx(),
                                    MirProjection::Field(values),
                                    lane_idx(),
                                ],
                            })),
                            ty: MirType::semantic(f32_t),
                            span,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(void_t),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let signature = MirKernelSignature {
            function: function.id,
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: MirType::semantic(block),
                element_count: 64,
                source_local: Some(MirLocalId(0)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_inputs: Vec::new(),
            output: MirKernelResource {
                group: 0,
                binding: 1,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: MirType::semantic(f32_t),
                element_count: 64,
                source_local: Some(MirLocalId(1)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: vec![MirKernelBuiltinInput {
                local: lane,
                source_name: None,
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: MirType::semantic(i64_t),
            }],
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let mut context = MirValidationContext::new(&table);
        context.interner = MirInterner::Borrowed(&interner);
        context
            .struct_fields
            .entry(BLOCK_DEF)
            .or_default()
            .insert(values, MirType::semantic(array_t));
        context.struct_field_order.insert(BLOCK_DEF, vec![values]);
        let kernel = LaneKernel {
            name: "word_alignment",
            function: &function,
            signature: &signature,
            context: &context,
            domain: 0,
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        for (base, aligned) in [
            (0, false),
            (1, false),
            (2, false),
            (3, false),
            (4, true),
            (6, false),
            (12, true),
            (16, true),
        ] {
            let program = lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                &kernel,
                None,
                &metal,
                KernelTier::Default,
                Determinism::Bounded,
                base,
            )
            .unwrap();
            let text = print_msl(&program);
            assert_eq!(text.contains("device const uint*"), aligned, "{text}");
            assert_eq!(text.contains("kir_packed4"), !aligned, "{text}");
        }
    }
}

#[test]
fn softmax_math_tier_dispatch_matches_metal_contract() {
    use radix_kir_lower::row_stats::{RowKind, RowParam, RowStatSpec, build_classes};

    let target = Target::metal();
    for (tier, determinism) in [
        (KernelTier::Default, Determinism::Bounded),
        (KernelTier::Default, Determinism::Deterministic),
        (KernelTier::Relaxed, Determinism::Bounded),
        (KernelTier::Unsafe, Determinism::Bounded),
    ] {
        let spec = RowStatSpec {
            name: "softmax".into(),
            kind: RowKind::Softmax { mask: None },
            params: vec![
                RowParam::Input("x".into(), ScalarType::F32),
                RowParam::Output("out".into(), ScalarType::F32),
            ],
            rows: Size::lit(4),
            width: Size::lit(128),
            epsilon: None,
            scale: None,
            determinism,
        };
        let programs = build_classes(&spec, &target, tier).expect("softmax builds");
        assert!(!programs.is_empty());
        for program in &programs {
            let text = print_msl(program);
            match (tier, determinism) {
                (KernelTier::Default, Determinism::Bounded) => {
                    assert!(
                        text.contains("precise::exp("),
                        "expected precise::exp in Default Bounded softmax:\n{text}"
                    );
                    assert!(!text.contains("kir_math_exp("), "{text}");
                    assert!(!text.contains("KIR_HELPER_MATH_EXP"), "{text}");
                    assert!(!text.contains("fast::exp("), "{text}");
                    assert!(!text.contains("#pragma clang fp contract(off)"), "{text}");
                }
                (_, Determinism::Deterministic) => {
                    assert!(
                        text.contains("kir_math_exp(")
                            && text.contains("KIR_HELPER_MATH_EXP")
                            && text.contains("#pragma clang fp contract(off)"),
                        "expected kir_math_exp in Deterministic softmax:\n{text}"
                    );
                    assert!(!text.contains("precise::exp("), "{text}");
                    assert!(!text.contains("fast::exp("), "{text}");
                }
                (KernelTier::Relaxed | KernelTier::Unsafe, Determinism::Bounded) => {
                    assert!(
                        text.contains("fast::exp("),
                        "expected fast::exp in {tier:?} Bounded softmax:\n{text}"
                    );
                    assert!(!text.contains("kir_math_exp("), "{text}");
                    assert!(!text.contains("KIR_HELPER_MATH_EXP"), "{text}");
                    assert!(!text.contains("precise::exp("), "{text}");
                }
            }
        }
    }
}

#[test]
fn lowered_lane_hypot_emits_kir_math_hypot_across_widths_and_modes() {
    for width in [NumericWidth::F16, NumericWidth::BF16, NumericWidth::F32] {
        for (tier, det) in [
            (KernelTier::Default, Determinism::Bounded),
            (KernelTier::Default, Determinism::Deterministic),
            (KernelTier::Relaxed, Determinism::Bounded),
            (KernelTier::Unsafe, Determinism::Bounded),
        ] {
            let mut types = TypeTable::new();
            let float = types.sized_numeric(Primitive::Float, width);
            let void_id = types.primitive(Primitive::Void);
            let shape = types.intern_index(IndexExpr::Literal(4));
            let tensor = MirType::semantic(types.tensor_with_shape(float, shape));
            let span = Span::default();
            let cell = |local: u32, idx: i64| MirPlace {
                base: MirPlaceBase::Local(MirLocalId(local)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(idx),
                ))],
            };
            let function = MirFunction {
                id: MirFunctionId(0),
                source: None,
                is_arena: false,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(0),
                        name: None,
                        ty: tensor,
                        mode: MirParamMode::Owned,
                        span,
                    },
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: tensor,
                        mode: MirParamMode::MutRef,
                        span,
                    },
                ],
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: tensor,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: tensor,
                        mutable: true,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(2),
                        name: None,
                        ty: MirType::semantic(float),
                        mutable: false,
                        span,
                    },
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Hypot),
                                    args: vec![
                                        MirOperand::Place(cell(0, 0)),
                                        MirOperand::Constant(MirConstant::Float(1.0)),
                                    ],
                                    return_ty: MirType::semantic(float),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: cell(1, 0),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Operand(MirOperand::Place(
                                        MirPlace::local(MirLocalId(2)),
                                    )),
                                    ty: MirType::semantic(float),
                                    span,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span,
                    },
                    span,
                }],
                return_ty: MirType::semantic(void_id),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            };
            let signature = MirKernelSignature {
                function: MirFunctionId(0),
                input: MirKernelResource {
                    group: 0,
                    binding: 0,
                    kind: MirKernelResourceKind::StorageBuffer,
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty: MirType::semantic(float),
                    element_count: 4,
                    source_local: Some(MirLocalId(0)),
                    source_name: Some("a".into()),
                    reduced_projection: None,
                    class_origin: None,
                },
                extra_inputs: Vec::new(),
                output: MirKernelResource {
                    group: 0,
                    binding: 1,
                    kind: MirKernelResourceKind::StorageBuffer,
                    role: MirKernelResourceRole::Output,
                    access: MirKernelResourceAccess::Write,
                    element_ty: MirType::semantic(float),
                    element_count: 4,
                    source_local: Some(MirLocalId(1)),
                    source_name: Some("o".into()),
                    reduced_projection: None,
                    class_origin: None,
                },
                extra_outputs: Vec::new(),
                accumulation_buffers: Vec::new(),
                builtin_inputs: Vec::new(),
                called_builtins: Vec::new(),
                workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            };
            let context = MirValidationContext::new(&types);
            let kernel = LaneKernel {
                name: "k_hypot",
                function: &function,
                signature: &signature,
                context: &context,
                domain: 0,
                rank: 1,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let program = lower_lane_kernel(&kernel, &Target::metal(), tier, det)
                .unwrap_or_else(|e| panic!("width={width:?} tier={tier:?} det={det:?}: {e:?}"));
            let msl = print_msl(&program);
            assert!(
                msl.contains("kir_math_hypot("),
                "width={width:?} tier={tier:?} det={det:?}:\n{msl}"
            );
            assert!(
                msl.contains("#ifndef KIR_HELPER_MATH_HYPOT"),
                "width={width:?} tier={tier:?} det={det:?}:\n{msl}"
            );
            assert!(
                msl.contains("precise::sqrt(metal::fma(r, r, 1.0f))"),
                "width={width:?} tier={tier:?} det={det:?}:\n{msl}"
            );
        }
    }
}

#[test]
fn lowered_lane_ranged_u8_policies_emit_valid_msl() {
    for policy in [
        IntPolicy::Saturating,
        IntPolicy::Wrapping,
        IntPolicy::Trapping,
    ] {
        let mut types = TypeTable::new();
        let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let ranged_u8 = types.ranged_int(policy, NumericWidth::U8, 10, 240);
        let void_id = types.primitive(Primitive::Void);
        let shape = types.intern_index(IndexExpr::Literal(4));
        let in_tensor = MirType::semantic(types.tensor_with_shape(i32_id, shape));
        let out_tensor = MirType::semantic(types.tensor_with_shape(ranged_u8, shape));
        let span = Span::default();
        let cell = |local: u32, idx: i64| MirPlace {
            base: MirPlaceBase::Local(MirLocalId(local)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(idx),
            ))],
        };
        let function = MirFunction {
            id: MirFunctionId(0),
            source: None,
            is_arena: false,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: in_tensor,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: out_tensor,
                    mode: MirParamMode::MutRef,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: in_tensor,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: out_tensor,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: MirType::semantic(ranged_u8),
                    mutable: false,
                    span,
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Cast,
                                    source_ty: MirType::semantic(i32_id),
                                    target_ty: MirType::semantic(ranged_u8),
                                    params: Vec::new(),
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(cell(0, 0))],
                                return_ty: MirType::semantic(ranged_u8),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: cell(1, 0),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(2),
                                ))),
                                ty: MirType::semantic(ranged_u8),
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(void_id),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let signature = MirKernelSignature {
            function: MirFunctionId(0),
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: MirType::semantic(i32_id),
                element_count: 4,
                source_local: Some(MirLocalId(0)),
                source_name: Some("a".into()),
                reduced_projection: None,
                class_origin: None,
            },
            extra_inputs: Vec::new(),
            output: MirKernelResource {
                group: 0,
                binding: 1,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Output,
                access: MirKernelResourceAccess::Write,
                element_ty: MirType::semantic(ranged_u8),
                element_count: 4,
                source_local: Some(MirLocalId(1)),
                source_name: Some("o".into()),
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = MirValidationContext::new(&types);
        let kernel = LaneKernel {
            name: "k_ranged_u8",
            function: &function,
            signature: &signature,
            context: &context,
            domain: 0,
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program = lower_lane_kernel(
            &kernel,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("policy={policy:?}: {e:?}"));
        let msl = print_msl(&program);
        assert!(
            msl.contains("device uchar* b_b1"),
            "policy={policy:?} expected u8 output buffer:\n{msl}"
        );
        match policy {
            IntPolicy::Saturating => {
                assert!(
                    msl.contains("10") && msl.contains("240"),
                    "saturating bounds missing:\n{msl}"
                );
            }
            IntPolicy::Wrapping => {
                assert!(
                    msl.contains("231") || msl.contains("%"),
                    "wrapping span missing:\n{msl}"
                );
            }
            IntPolicy::Trapping => {
                assert!(
                    msl.contains("kir_fault_write"),
                    "trapping fault guard missing:\n{msl}"
                );
            }
        }
    }
}
