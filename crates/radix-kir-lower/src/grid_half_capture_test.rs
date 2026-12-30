//! Half captures of a grid reduction: a specialized literal must widen to the
//! same f32 the generic binding gets after declared f16 or bf16 storage.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumForm, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirIntrinsic, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirReduceOp,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

const INEXACT: f64 = 1.0 + (1.0 / 4096.0);

enum Literal {
    Float(f64),
    Int(i64),
    UInt(u64),
}

/// Declared half storage of the literal, widened back to f32.
fn stored_f32(literal: &Literal) -> f32 {
    match literal {
        Literal::Float(_) => 1.0,
        Literal::Int(2049) | Literal::UInt(2049) => 2048.0,
        Literal::Int(_) | Literal::UInt(_) => panic!("uncovered literal"),
    }
}

fn constant(literal: &Literal) -> MirConstant {
    match literal {
        Literal::Float(value) => MirConstant::Float(*value),
        Literal::Int(value) => MirConstant::Int(*value),
        Literal::UInt(value) => MirConstant::UInt(*value),
    }
}

/// One-element sum whose term returns a captured half scalar.
fn half_capture_program(format: NumericWidth, literal: &Literal, specialized: bool) -> f32 {
    let mut types = TypeTable::new();
    let half_id = types.sized_numeric(Primitive::Float, format);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let half = MirType::semantic(half_id);
    let f32_ty = MirType::semantic(f32_id);
    let i64 = MirType::semantic(i64_id);
    let shape = types.intern_index(IndexExpr::Literal(1));
    let tensor = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(0, tensor, MirParamMode::Owned),
            param(1, half, MirParamMode::Owned),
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
                ty: half,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: f32_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op: MirReduceOp::Sum,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(4),
                            term_binder_name: None,
                            coordinates: vec![MirFilumCoordinate {
                                local: MirLocalId(3),
                                name: None,
                            }],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: Some(1),
                            term_result: MirLocalId(2),
                            term_ty: half,
                            group: None,
                        }),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(1)),
                            if specialized {
                                MirOperand::Constant(constant(literal))
                            } else {
                                MirOperand::Place(MirPlace::local(MirLocalId(1)))
                            },
                            MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                        ],
                        return_ty: f32_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(2, half, MirParamMode::Owned),
            param(3, i64, MirParamMode::Owned),
            param(4, f32_ty, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: half,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: f32_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: half,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource =
        |binding, role, access, element_ty, element_count, source_local| MirKernelResource {
            group: 0,
            binding,
            kind: MirKernelResourceKind::StorageBuffer,
            role,
            access,
            element_ty,
            element_count,
            source_local,
            source_name: Some(format!("b{binding}")),
            reduced_projection: None,
            class_origin: None,
        };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            f32_ty,
            1,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            f32_ty,
            1,
            None,
        ),
        extra_inputs: vec![resource(
            2,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            half,
            1,
            Some(MirLocalId(1)),
        )],
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let emission = KernelEmission {
        function: kernel,
        signature,
        types: None,
    };
    let plan = CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: 1,
        group_shape: None,
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(MirReduceOp::Sum, 4, 1),
    };
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let operands = super::grid_operands(&emission, &plan, &functions, &context)
        .unwrap_or_else(|error| panic!("{format:?} specialized={specialized}: {error}"));
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    let programs = super::lower_grid_kernel(
        "half",
        &operands,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("{format:?} specialized={specialized}: {error}"));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("b0", 0, 1);
    if !specialized {
        memory = memory.with_scalar("b2", Value::F32(stored_f32(literal)));
    }
    run(&programs[0], &mut memory)
        .unwrap_or_else(|error| panic!("{format:?} specialized={specialized}: {error}"));
    memory.buffer("b1").unwrap().f32s()[0]
}

#[test]
fn half_constant_captures_match_the_stored_widen_for_both_formats() {
    let cases = [
        Literal::Float(INEXACT),
        Literal::Float(1.0),
        Literal::Int(2049),
        Literal::UInt(2049),
    ];
    for format in [NumericWidth::F16, NumericWidth::BF16] {
        for literal in &cases {
            let generic = half_capture_program(format, literal, false);
            let specialized = half_capture_program(format, literal, true);
            let stored = stored_f32(literal);
            assert_eq!(
                generic.to_bits(),
                stored.to_bits(),
                "{format:?} generic term {generic} is not the stored widen {stored}"
            );
            assert_eq!(
                specialized.to_bits(),
                generic.to_bits(),
                "{format:?} specialized term {specialized} differs from generic {generic}"
            );
            if matches!(literal, Literal::Float(INEXACT)) {
                let raw = INEXACT as f32;
                assert_ne!(specialized.to_bits(), raw.to_bits());
                assert_eq!(specialized - 1.0, 0.0, "{format:?} subtraction");
            }
            if matches!(literal, Literal::Int(2049) | Literal::UInt(2049)) {
                assert_ne!(specialized.to_bits(), 2049.0f32.to_bits());
            }
        }
    }
}
