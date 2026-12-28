#![cfg(test)]

//! Nested lane reduction lowering, oracle, and refusal tests.

#[path = "recoverable_cooperative_test.rs"]
mod recoverable_cooperative_test;
#[path = "recoverable_spanned_test.rs"]
mod recoverable_spanned_test;

use super::super::{lower_group_lane_kernel, lower_lane_kernel};
use super::*;
use radix_kir::{Determinism, KernelTier, Launch, ScalarType, Size, Stmt, Target};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_lexer::Span;
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFilumCoordinate, MirFilumGroupOp,
    MirFilumReduceOp, MirFunctionId, MirIntrinsic, MirKernelBuiltin, MirKernelBuiltinInput,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue,
    MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn reduction(op: MirReduceOp) -> MirFilumReduceOp {
    MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Nested,
        filum_binder: None,
        term_binder: MirLocalId(0),
        term_binder_name: None,
        coordinates: Vec::new(),
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(0),
        term_ty: MirType::semantic(TypeId(0)),
        group: None,
    }
}

fn function(reduction: Option<MirFilumReduceOp>) -> MirFunction {
    let statements = reduction
        .map(|reduction| {
            vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(reduction),
                        args: Vec::new(),
                        return_ty: MirType::semantic(TypeId(0)),
                    },
                },
                span: Span::default(),
            }]
        })
        .unwrap_or_default();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// The signature of a one-input, one-output kernel over unit resources. Only
/// the refusals that fire before the call is parsed may be asserted through
/// it.
fn plain_signature() -> MirKernelSignature {
    let scalar = MirType::semantic(TypeId(0));
    let resource = |binding, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: scalar,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    }
}

fn expect_form(reduction: MirFilumReduceOp, expected: &str) {
    let types = TypeTable::new();
    let function = function(Some(reduction));
    let context = radix_mir::MirValidationContext::new(&types);
    let signature = plain_signature();
    let kernel = LaneKernel {
        name: "nested",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&kernel, None).unwrap_err(),
        LowerError::Unsupported {
            form: expected.into(),
            class: RefusalClass::NotYet,
        }
    );
}

/// A nested reduction site over an `f32` source of `source_cells` runtime
/// shaped cells, stored to one cell of an `f32` output, with `args` as the
/// call's operands. Returns the function, its signature and its validation
/// context, all borrowing `types`.
fn nested_site<'a>(
    types: &'a mut TypeTable,
    reduction: MirFilumReduceOp,
    args: Vec<MirOperand>,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'a>,
) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let source_shape = types.intern_index(IndexExpr::Literal(1));
    let output_shape = types.intern_index(IndexExpr::Literal(1));
    let source_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), source_shape)));
    let output_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), output_shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let reduce = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(reduction),
                args,
                return_ty: f32_ty,
            },
        },
        span: Span::default(),
    };
    let store = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                ty: f32_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: output_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: f32_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![reduce, store],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, local, ty, count, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            f32_ty,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            f32_ty,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(types);
    (function, signature, context)
}

/// Lower the nested sum of `n` source cells to `target`, with `coalesce` as
/// the call's empty-source value.
fn sum_program(coalesce: Option<f32>) -> radix_kir::Program {
    sum_program_for_target(coalesce, &Target::metal())
}

fn sum_program_for_target(coalesce: Option<f32>, target: &Target) -> radix_kir::Program {
    let mut types = TypeTable::new();
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    if let Some(value) = coalesce {
        args.push(MirOperand::Constant(MirConstant::Float(f64::from(value))));
    }
    let (function, signature, context) = nested_site(&mut types, nested, args);
    let kernel = LaneKernel {
        name: "nested_sum",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
        .expect("an element-only nested sum lowers")
}

/// The op, scope and order of every fold of the program's first stage.
fn fold_shapes(
    program: &radix_kir::Program,
) -> Vec<(
    radix_kir::fold::FoldOp,
    radix_kir::fold::FoldScope,
    radix_kir::fold::FoldOrder,
)> {
    let kernel = program.stages[0]
        .kernel()
        .expect("nested sum is a kernel stage");
    kernel
        .body
        .iter()
        .filter_map(|statement| match statement {
            Stmt::Fold(fold) => Some((fold.op, fold.scope, fold.order.clone())),
            _ => None,
        })
        .collect()
}

/// Whether a block holds a fault statement at any depth.
fn block_has_fault(block: &[Stmt]) -> bool {
    block.iter().any(|statement| match statement {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_fault(then_block) || block_has_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_has_fault(body),
        _ => false,
    })
}

/// The first kernel stage of a lowered program.
fn first_kernel(program: &radix_kir::Program) -> &radix_kir::Kernel {
    program.stages[0]
        .kernel()
        .expect("a nested reduction is a kernel stage")
}

/// Whether `expr` names the X group coordinate at any depth.
fn mentions_group_x(expr: &radix_kir::Expr) -> bool {
    matches!(expr, radix_kir::Expr::GroupId(radix_kir::ir::Axis::X))
        || expr.children().into_iter().any(mentions_group_x)
}

/// The index of the first scratch store of `block` at any depth.
fn scratch_store_index(block: &[Stmt]) -> Option<&radix_kir::Expr> {
    block.iter().find_map(|statement| match statement {
        Stmt::Store {
            target: radix_kir::Place::Scratch { index, .. },
            ..
        } => Some(index.as_ref()),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => scratch_store_index(then_block).or_else(|| scratch_store_index(else_block)),
        Stmt::For { body, .. } | Stmt::Loop { body } => scratch_store_index(body),
        _ => None,
    })
}

/// The index of the first scratch load a fold of `block` reads.
fn fold_scratch_index(block: &[Stmt]) -> Option<&radix_kir::Expr> {
    block.iter().find_map(|statement| match statement {
        Stmt::Fold(fold) => match fold.domain.elem.as_ref() {
            radix_kir::Expr::Load {
                from: radix_kir::Place::Scratch { index, .. },
                ..
            } => Some(index.as_ref()),
            _ => None,
        },
        _ => None,
    })
}

#[test]
fn f32_nested_sums_match_the_defined_256_fold_on_the_oracle() {
    for n in [1, 3, 255, 256, 257, 1000] {
        for rounding_sensitive in [false, true] {
            let values: Vec<f32> = (0..n)
                .map(|i| {
                    if rounding_sensitive {
                        match i {
                            0 => 1.0e20,
                            1 => -1.0e20,
                            256 => 3.0,
                            _ => 0.0,
                        }
                    } else {
                        ((i * 37 % 101) as f32 - 50.0) * 0.03125
                    }
                })
                .collect();
            let mut source = Buffer::zeroed(radix_kir::ScalarType::F32, n);
            for (index, value) in values.iter().enumerate() {
                source
                    .write(
                        index as i128,
                        &Value::F32(*value),
                        radix_kir::ir::StorePolicy::Plain,
                    )
                    .expect("the source value fits");
            }
            let mut memory = Memory::new()
                .with_buffer("b0", source)
                .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
                .with_extent("b0", 0, n as u64);
            let program = sum_program(None);
            if n == 1 {
                let stage = &program.stages[0];
                assert_eq!(program.stages.len(), 1);
                assert_eq!(stage.launch, Launch::linear(Size::lit(256), Size::lit(1)));
                let kernel = stage.kernel().expect("nested sum is a kernel stage");
                assert_eq!(kernel.domain, radix_kir::program::KernelDomain::Cooperative);
                assert_eq!(kernel.shared.len(), 0);
                assert!(
                    kernel
                        .body
                        .iter()
                        .all(|statement| !matches!(statement, Stmt::Barrier))
                );
                let fold_list = fold_shapes(&program);
                assert_eq!(fold_list.len(), 1, "one fold per nested site");
                assert_eq!(fold_list[0].0, radix_kir::fold::FoldOp::Sum);
                assert_eq!(fold_list[0].1, radix_kir::fold::FoldScope::Workgroup);
                assert_eq!(fold_list[0].2, radix_kir::fold::FoldOrder::defined(256));
                assert!(kernel.body.iter().any(|statement| matches!(
                    statement,
                    Stmt::If { cond, then_block, .. }
                        if *cond == radix_kir::Expr::compare(
                            radix_kir::ir::CompareOp::Eq,
                            radix_kir::build::expr::thread_x(),
                            radix_kir::build::expr::lit_u32(0),
                        ) && then_block.iter().any(|inner| matches!(inner,
                            Stmt::Store { target: radix_kir::Place::Buffer { .. }, .. }))
                )));
            }
            radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs nested sum");
            let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
                panic!("the nested sum writes f32");
            };
            let expected =
                radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
                    .expect("sum has a defined fold");
            assert_eq!(actual.to_bits(), expected.to_bits(), "n={n}");
            if !rounding_sensitive {
                assert_eq!(actual.to_bits(), values.iter().sum::<f32>().to_bits());
            }
            if n == 257 && rounding_sensitive {
                // The strided fold loses 3 to rounding before combining the first
                // two partials; a sequential reduction instead returns 3.
                assert_eq!(actual.to_bits(), 0.0_f32.to_bits());
                assert_eq!(values.iter().sum::<f32>(), 3.0);
            }
        }
    }
}

#[test]
fn cpu_target_nested_sum_matches_defined_order_on_oracle() {
    let program = sum_program_for_target(None, &Target::cranelift());
    radix_kir::validate(&program, &Target::cranelift()).unwrap();
    assert_eq!(
        program.stages[0].launch,
        Launch::linear(Size::lit(1), Size::lit(1))
    );
    for n in [1, 255, 256, 257, 1000] {
        let values: Vec<f32> = (0..n)
            .map(|i| match i {
                0 => 1.0e20,
                1 => -1.0e20,
                256 => 3.0,
                _ => 0.0,
            })
            .collect();
        let mut source = Buffer::zeroed(radix_kir::ScalarType::F32, n);
        for (i, value) in values.iter().enumerate() {
            source
                .write(
                    i as i128,
                    &Value::F32(*value),
                    radix_kir::ir::StorePolicy::Plain,
                )
                .unwrap();
        }
        let mut memory = Memory::new()
            .with_buffer("b0", source)
            .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
            .with_extent("b0", 0, n as u64);
        radix_kir_oracle::run(&program, &mut memory).unwrap();
        let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
            panic!("the nested sum writes f32");
        };
        let expected =
            radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256).unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits(), "n={n}");
        if n == 257 {
            assert_eq!(actual.to_bits(), 0.0_f32.to_bits());
            assert_eq!(values.iter().sum::<f32>(), 3.0);
        }
    }
}

#[test]
fn a_nested_sum_emits_one_defined_fold_on_both_targets() {
    for target in [Target::cranelift(), Target::metal()] {
        let mut types = TypeTable::new();
        let mut nested = reduction(MirReduceOp::Sum);
        nested.term_ty =
            MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
        let args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
        let (function, signature, context) = nested_site(&mut types, nested, args);
        let kernel = LaneKernel {
            name: "nested_sum",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: Some(256),
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .expect("an element-only nested sum lowers");
        radix_kir::validate(&program, &target).expect("the nested sum validates for its target");
        let fold_list = fold_shapes(&program);
        assert_eq!(fold_list.len(), 1, "one fold per nested site");
        assert_eq!(fold_list[0].0, radix_kir::fold::FoldOp::Sum);
        let expected_scope = if target.kind == radix_kir::TargetKind::Cranelift {
            radix_kir::fold::FoldScope::Serial
        } else {
            radix_kir::fold::FoldScope::Workgroup
        };
        assert_eq!(fold_list[0].1, expected_scope);
        assert_eq!(fold_list[0].2, radix_kir::fold::FoldOrder::defined(256));
    }
}

#[test]
fn an_empty_nested_sum_uses_its_coalesce_value() {
    let program = sum_program(Some(17.25));
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::zeroed(radix_kir::ScalarType::F32, 0))
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
        .with_extent("b0", 0, 0);
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the empty reduction");
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::F32(17.25),
    );
}

/// The first refusal `preflight` raises for `function`, over an empty type
/// table.
fn preflight_error(function: &MirFunction, types: &TypeTable) -> LowerError {
    let context = radix_mir::MirValidationContext::new(types);
    let signature = plain_signature();
    let kernel = LaneKernel {
        name: "nested",
        function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    preflight(&kernel, None).unwrap_err()
}

#[test]
fn a_nested_plan_without_a_site_is_refused_by_identity() {
    let refused = LowerError::Unsupported {
        form: "a nested-workgroup plan with no nested reduction".into(),
        class: RefusalClass::NotYet,
    };
    let types = TypeTable::new();
    assert_eq!(preflight_error(&function(None), &types), refused);

    // Exercise the public production entry point: cooperative mode may not
    // silently lower a plan that claims nested work but contains no site.
    let function = function(None);
    let types = TypeTable::new();
    let context = radix_mir::MirValidationContext::new(&types);
    let signature = plain_signature();
    let kernel = LaneKernel {
        name: "nested_guard",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err(),
        refused
    );
}

#[test]
fn an_element_only_nested_reduction_passes_preflight() {
    let mut types = TypeTable::new();
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    let (function, _, context) = nested_site(&mut types, nested.clone(), args.clone());
    let kernel = LaneKernel {
        name: "nested",
        function: &function,
        signature: &radix_mir::MirKernelSignature {
            function: MirFunctionId(0),
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: nested.term_ty,
                element_count: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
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
                element_ty: nested.term_ty,
                element_count: 1,
                source_local: Some(MirLocalId(1)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(preflight(&kernel, None), Ok(()));
}

#[test]
fn a_function_term_passes_preflight() {
    let mut types = TypeTable::new();
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    nested.term_captures = Some(0);
    let args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
    ];
    let (function, _, context) = nested_site(&mut types, nested.clone(), args.clone());
    let kernel = LaneKernel {
        name: "nested",
        function: &function,
        signature: &radix_mir::MirKernelSignature {
            function: MirFunctionId(0),
            input: MirKernelResource {
                group: 0,
                binding: 0,
                kind: MirKernelResourceKind::StorageBuffer,
                role: MirKernelResourceRole::Input,
                access: MirKernelResourceAccess::Read,
                element_ty: nested.term_ty,
                element_count: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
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
                element_ty: nested.term_ty,
                element_count: 1,
                source_local: Some(MirLocalId(1)),
                source_name: None,
                reduced_projection: None,
                class_origin: None,
            },
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(preflight(&kernel, None), Ok(()));
}

#[test]
fn bool_fold_storage_still_type_checks() {
    let mut kernel = radix_kir::build::KernelBuilder::new("bool_arrays");
    let shared = kernel.shared("shared_bool", ScalarType::Bool, Size::lit(1));
    let private = kernel.private("private_bool", ScalarType::Bool, Size::lit(1));
    kernel.fold(
        radix_kir::fold::FoldOp::Any,
        ScalarType::Bool,
        radix_kir::fold::FoldScope::Serial,
        radix_kir::fold::FoldOrder::defined(1),
        Size::lit(1),
        |index| shared.load(index),
    );
    kernel.fold(
        radix_kir::fold::FoldOp::All,
        ScalarType::Bool,
        radix_kir::fold::FoldScope::Serial,
        radix_kir::fold::FoldOrder::defined(1),
        Size::lit(1),
        |index| private.load(index),
    );
    let target = Target::cranelift();
    let mut program =
        radix_kir::build::ProgramBuilder::new("bool_arrays", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    radix_kir::check_legal(&program.build()).expect("bool array elements and folds type-check");
}

fn buffer_store(name: &str, value: radix_kir::Expr) -> radix_kir::Stmt {
    radix_kir::Stmt::Store {
        target: radix_kir::Place::Buffer {
            param: name.to_owned(),
            index: Box::new(radix_kir::Expr::u32(0)),
        },
        value,
        width: radix_kir::types::AccessWidth::W1,
        policy: radix_kir::ir::StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}

#[test]
fn serial_pass_keeps_empty_and_effect_only_bodies() {
    for body in [
        Vec::new(),
        vec![buffer_store("out", radix_kir::Expr::u32(7))],
    ] {
        let var = radix_kir::VarId(42);
        let end = expr::lit_int(ScalarType::I64, 9);
        let pass = serial_pass(var, end.clone(), body.clone());
        assert_eq!(
            pass,
            Stmt::For {
                var,
                from: expr::lit_int(ScalarType::I64, 0),
                to: end,
                step: Size::lit(1),
                law: None,
                body,
            }
        );
    }
}

#[test]
fn strided_pass_preserves_thread_start_and_effects_without_a_barrier() {
    let var = radix_kir::VarId(43);
    let from = radix_kir::Expr::ThreadId(radix_kir::ir::Axis::X);
    let end = radix_kir::Expr::u32(17);
    let body = vec![buffer_store("out", radix_kir::Expr::u32(7))];
    assert_eq!(
        strided_pass(var, from.clone(), end.clone(), Size::lit(8), body.clone()),
        Stmt::For {
            var,
            from,
            to: end,
            step: Size::lit(8),
            law: None,
            body,
        }
    );
}

#[test]
fn cooperative_launch_preserves_empty_and_dynamic_group_counts() {
    for total in [
        Size::lit(0),
        Size::Extent {
            buffer: "input".into(),
            axis: 0,
        },
    ] {
        for (target, width) in [(Target::cranelift(), 1), (Target::metal(), 256)] {
            assert_eq!(
                super::super::cooperative_launch(&target, 256, total.clone()),
                Launch::linear(Size::lit(width), total.clone())
            );
        }
    }
}

#[test]
fn nested_store_guard_reaches_buffer_stores_inside_control_flow() {
    let block = vec![radix_kir::Stmt::If {
        cond: radix_kir::Expr::Const(radix_kir::ir::Constant::Bool(true)),
        then_block: vec![buffer_store("out", radix_kir::Expr::u32(1))],
        else_block: Vec::new(),
    }];
    for group in [false, true] {
        let guarded = guard_nested(block.clone(), group).unwrap();
        let radix_kir::Stmt::If { then_block, .. } = &guarded[0] else {
            panic!("the source branch remains in place");
        };
        let [
            radix_kir::Stmt::If {
                cond,
                then_block: guarded_store,
                ..
            },
        ] = then_block.as_slice()
        else {
            panic!("the global store is guarded");
        };
        assert_eq!(
            cond,
            &radix_kir::Expr::compare(
                radix_kir::ir::CompareOp::Eq,
                radix_kir::build::expr::thread_x(),
                radix_kir::build::expr::lit_u32(0),
            )
        );
        assert!(matches!(
            guarded_store.as_slice(),
            [radix_kir::Stmt::Store {
                target: radix_kir::Place::Buffer { param, .. }, ..
            }] if param == "out"
        ));
    }
}

#[test]
fn nested_postpass_guards_only_the_store_of_a_fault_check() {
    let guarded = guard_nested(
        vec![
            radix_kir::Stmt::If {
                cond: radix_kir::Expr::Const(radix_kir::ir::Constant::Bool(true)),
                then_block: vec![radix_kir::Stmt::Fault(radix_kir::ir::FaultRecord {
                    code: radix_kir::FAULT_FATAL_ARITHMETIC,
                    detail: None,
                })],
                else_block: Vec::new(),
            },
            buffer_store("out", radix_kir::Expr::u32(1)),
        ],
        false,
    )
    .unwrap();
    assert!(matches!(
        guarded[0],
        radix_kir::Stmt::If { ref then_block, .. }
            if matches!(then_block.as_slice(), [radix_kir::Stmt::Fault(_)])
    ));
    assert!(matches!(
        guarded[1],
        radix_kir::Stmt::If { ref then_block, .. }
            if matches!(then_block.as_slice(), [radix_kir::Stmt::Store { .. }])
    ));
}

#[test]
fn nested_postpass_refuses_a_trapping_store_left_for_the_guard() {
    let trapping = radix_kir::Stmt::Store {
        target: radix_kir::Place::Buffer {
            param: "out".to_owned(),
            index: Box::new(radix_kir::Expr::u32(0)),
        },
        value: radix_kir::Expr::u32(1),
        width: radix_kir::types::AccessWidth::W1,
        policy: radix_kir::ir::StorePolicy::Trapping,
        align: radix_kir::AlignFact::Element,
    };
    assert_eq!(
        guard_nested(vec![trapping], false).unwrap_err(),
        LowerError::Unsupported {
            form: "a checked narrowing store in a lane body with a nested reduction".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn nested_postpass_refuses_a_read_write_buffer_alias() {
    let read = radix_kir::Expr::Load {
        from: radix_kir::Place::Buffer {
            param: "same".to_owned(),
            index: Box::new(radix_kir::Expr::u32(0)),
        },
        width: radix_kir::types::AccessWidth::W1,
        align: radix_kir::param::AlignFact::Element,
    };
    assert_eq!(
        guard_nested(vec![buffer_store("same", read)], false).unwrap_err(),
        LowerError::Unsupported {
            form: "a nested reduction in a lane body that reads a tensor it writes".into(),
            class: RefusalClass::NotYet,
        }
    );
}

/// The cooperative guard reads a nested fold's element expression, so a body
/// whose nested source is read inside the fold and written by any store is
/// still refused by the same identity.
#[test]
fn nested_postpass_refuses_a_read_inside_the_fold_of_a_written_buffer() {
    let read = radix_kir::Expr::Load {
        from: radix_kir::Place::Buffer {
            param: "same".to_owned(),
            index: Box::new(radix_kir::Expr::u32(0)),
        },
        width: radix_kir::types::AccessWidth::W1,
        align: radix_kir::param::AlignFact::Element,
    };
    let fold = Stmt::Fold(radix_kir::fold::Fold {
        op: radix_kir::fold::FoldOp::Sum,
        ty: ScalarType::F32,
        domain: radix_kir::fold::Domain {
            count: Size::lit(1),
            index: radix_kir::VarId(9),
            elem: Box::new(read),
        },
        scope: radix_kir::fold::FoldScope::Workgroup,
        order: radix_kir::fold::FoldOrder::defined(256),
        result: radix_kir::VarId(10),
    });
    assert_eq!(
        guard_nested(
            vec![fold, buffer_store("same", radix_kir::Expr::u32(0))],
            false
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a nested reduction in a lane body that reads a tensor it writes".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn group_postpass_names_read_write_buffer_alias() {
    let read = radix_kir::Expr::Load {
        from: radix_kir::Place::Buffer {
            param: "same".to_owned(),
            index: Box::new(radix_kir::Expr::u32(0)),
        },
        width: radix_kir::types::AccessWidth::W1,
        align: radix_kir::param::AlignFact::Element,
    };
    assert_eq!(
        guard_nested(vec![buffer_store("same", read)], true).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group body that reads a tensor it writes".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn a_barrier_uniformity_validation_error_maps_by_form_identity() {
    let errors = [radix_kir::ValidationError::BarrierNotUniform {
        kernel: "nested".into(),
        operation: "barrier".into(),
        hazard: radix_kir::validate::ControlHazard::AfterDivergentExit,
    }];
    assert_eq!(
        barrier_uniformity_refusal(&errors),
        Some(LowerError::Unsupported {
            form: "a nested reduction under divergent control".into(),
            class: RefusalClass::NotYet,
        })
    );
}

#[test]
fn a_nested_reduction_that_reads_a_buffer_it_writes_is_refused_by_identity() {
    let source = MirLocalId(7);
    let mut function = function(Some(reduction(MirReduceOp::Sum)));
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        unreachable!();
    };
    call.args = vec![MirOperand::Place(MirPlace::local(source))];
    let ty = MirType::semantic(TypeId(0));
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(source),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    });
    let types = TypeTable::new();
    assert_eq!(
        preflight_error(&function, &types),
        LowerError::Unsupported {
            form: "a nested reduction in a lane body that reads a tensor it writes".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn a_store_to_a_different_buffer_is_not_a_nested_source_alias() {
    let source = MirLocalId(7);
    let destination = MirLocalId(8);
    let function = function(Some(reduction(MirReduceOp::Sum)));
    let args = [MirOperand::Place(MirPlace::local(source))];
    let mut function_with_store = function;
    function_with_store.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(destination),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                ty: MirType::semantic(TypeId(0)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    });
    assert!(!reads_a_buffer_it_writes(&function_with_store, &args));
}

#[test]
fn a_separate_reduction_form_does_not_satisfy_the_nested_plan() {
    let mut reduction_form = reduction(MirReduceOp::Sum);
    reduction_form.form = MirFilumForm::Grid;
    expect_form(
        reduction_form,
        "a nested-workgroup plan with no nested reduction",
    );
}

#[test]
fn unsupported_nested_reduction_forms_are_refused_by_identity() {
    let mut grouped = reduction(MirReduceOp::Sum);
    grouped.group = Some(MirFilumGroupOp {
        dimensions: vec![1],
        result_element_ty: MirType::semantic(TypeId(0)),
        keys: Vec::new(),
    });
    expect_form(grouped, "a grouped nested reduction");

    let mut inline = reduction(MirReduceOp::Sum);
    inline.term_body.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Duplicate,
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    });
    expect_form(inline, "a nested reduction term with statements");
}

#[test]
fn d64_nested_sums_and_products_are_refused_by_identity() {
    for op in [MirReduceOp::Sum, MirReduceOp::Product] {
        let mut types = TypeTable::new();
        let mut nested = reduction(op);
        nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
        let args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
        let (function, _, context) = nested_site(&mut types, nested, args);
        let kernel = LaneKernel {
            name: "nested_d64",
            function: &function,
            signature: &radix_mir::MirKernelSignature {
                function: MirFunctionId(0),
                input: MirKernelResource {
                    group: 0,
                    binding: 0,
                    kind: MirKernelResourceKind::StorageBuffer,
                    role: MirKernelResourceRole::Input,
                    access: MirKernelResourceAccess::Read,
                    element_ty: MirType::semantic(TypeId(0)),
                    element_count: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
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
                    element_ty: MirType::semantic(TypeId(0)),
                    element_count: 1,
                    source_local: Some(MirLocalId(1)),
                    source_name: None,
                    reduced_projection: None,
                    class_origin: None,
                },
                extra_outputs: Vec::new(),
                accumulation_buffers: Vec::new(),
                builtin_inputs: Vec::new(),
                called_builtins: Vec::new(),
                workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
                dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            },
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: Some(256),
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert_eq!(
            preflight(&kernel, None).unwrap_err(),
            LowerError::Unsupported {
                form: "a d64 nested reduction sum or product".into(),
                class: RefusalClass::NotYet,
            }
        );
    }
}

/// Lower a nested reduction that runs once per outer coordinate: the literal
/// `out_cells` of the written output is the cooperative lane count, and the
/// term captures the lane's own coordinate. Each lane stores its fold to its
/// own output cell, so distinct captures and results are observable.
fn lower_outer_capture_sites(
    out_cells: u64,
    source_shape: impl FnOnce(&mut TypeTable) -> IndexId,
    helpers: impl FnOnce(&mut TypeTable, MirType) -> Vec<MirFunction>,
    target: &Target,
) -> Result<radix_kir::Program, LowerError> {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let functions = helpers(&mut types, f32_ty);
    let source_shape = source_shape(&mut types);
    let output_shape = types.intern_index(IndexExpr::Literal(out_cells));
    let source_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), source_shape)));
    let output_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), output_shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let mut reduction = reduction(MirReduceOp::Sum);
    reduction.term_ty = f32_ty;
    reduction.term_captures = Some(1);
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(2))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(reduction),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        lane.clone(),
                        MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                    ],
                    return_ty: f32_ty,
                },
            },
            span: Span::default(),
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(1)),
                    projections: vec![MirProjection::ProvenIndex(lane)],
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                    ty: f32_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: output_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: f32_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, local, ty, count, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            f32_ty,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            f32_ty,
            out_cells,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(3),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "nested_outer_capture",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
}

/// One nested reduction site of a hand-built kernel: the operator, the
/// declared coordinate count, the operands after the source, and the declared
/// term captures.
struct Site {
    op: MirReduceOp,
    rank: u32,
    args: Vec<MirOperand>,
    captures: Option<u32>,
}

fn site(op: MirReduceOp) -> Site {
    Site {
        op,
        rank: 0,
        args: Vec::new(),
        captures: None,
    }
}

/// A kernel over an `f32` source of `source_shape` and an `f32` output of
/// `out_cells` literal cells, with one nested reduction per site, each result
/// stored to the output cell in order. `helpers` builds the program's term
/// functions over the source element's type.
fn lower_sites(
    sites: &[Site],
    out_cells: u64,
    source_shape: impl FnOnce(&mut TypeTable) -> IndexId,
    helpers: impl FnOnce(&mut TypeTable, MirType) -> Vec<MirFunction>,
    target: &Target,
) -> Result<radix_kir::Program, LowerError> {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let functions = helpers(&mut types, f32_ty);
    let source_shape = source_shape(&mut types);
    let output_shape = types.intern_index(IndexExpr::Literal(out_cells));
    let source_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), source_shape)));
    let output_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), output_shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let mut statements = Vec::new();
    let mut locals = Vec::new();
    let max_rank = sites.iter().map(|site| site.rank).max().unwrap_or(0);
    let extent_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let temps: Vec<_> = (0..max_rank)
        .map(|axis| MirTemp {
            id: MirTempId(axis),
            ty: extent_ty,
            span: Span::default(),
        })
        .collect();
    for axis in 0..max_rank {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(axis)),
                value: MirValue {
                    id: MirValueId(100 + axis),
                    kind: MirValueKind::TensorExtent {
                        tensor: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        axis,
                    },
                    ty: extent_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        });
    }
    for (index, site) in sites.iter().enumerate() {
        let mut reduction = reduction(site.op);
        reduction.term_ty = f32_ty;
        reduction.term_captures = site.captures;
        reduction.coordinates = (0..site.rank)
            .map(|axis| MirFilumCoordinate {
                local: MirLocalId(3 + axis),
                name: None,
            })
            .collect();
        let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
        if site.rank > 0
            && site
                .args
                .first()
                .is_none_or(|arg| !matches!(arg, MirOperand::Constant(MirConstant::Int(_))))
        {
            args.extend(
                (0..site.rank).map(|axis| MirOperand::Place(MirPlace::temp(MirTempId(axis)))),
            );
        }
        args.extend(site.args.iter().cloned());
        let result = MirLocalId(2 + index as u32);
        locals.push(MirLocal {
            id: result,
            name: None,
            ty: f32_ty,
            mutable: true,
            span: Span::default(),
        });
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(result)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(reduction),
                    args,
                    return_ty: f32_ty,
                },
            },
            span: Span::default(),
        });
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(1)),
                    projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                        MirConstant::Int(index as i64),
                    ))],
                },
                value: MirValue {
                    id: MirValueId(index as u32),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(result))),
                    ty: f32_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        });
    }
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: output_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, local, ty, count, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            f32_ty,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            f32_ty,
            out_cells,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "nested_sites",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
}

/// An `f32` source buffer of `values`, one `f32` output cell, and the source's
/// run-time extent.
fn f32_memory(values: &[f32], out_cells: u64) -> Memory {
    let mut source = Buffer::zeroed(radix_kir::ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        source
            .write(
                index as i128,
                &Value::F32(*value),
                radix_kir::ir::StorePolicy::Plain,
            )
            .expect("the source value fits");
    }
    Memory::new()
        .with_buffer("b0", source)
        .with_buffer(
            "b1",
            Buffer::zeroed(radix_kir::ScalarType::F32, out_cells as usize),
        )
        .with_extent("b0", 0, values.len() as u64)
}

fn faulting_integer_division_helper(
    types: &mut TypeTable,
    element_ty: MirType,
) -> Vec<MirFunction> {
    let int_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let param = |local, ty| MirParam {
        local,
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(MirLocalId(0), int_ty),
            param(MirLocalId(1), element_ty),
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: int_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Div,
                            lhs: MirOperand::Constant(MirConstant::Int(1)),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        },
                        ty: int_ty,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                // The term return coerces this integer quotient to `element_ty`.
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

#[test]
fn a_faulting_function_term_is_staged_before_the_fold() {
    for target in [Target::cranelift(), Target::metal()] {
        let program = lower_sites(
            &[Site {
                args: vec![
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                ],
                captures: Some(1),
                ..site(MirReduceOp::Sum)
            }],
            1,
            |types| types.intern_index(IndexExpr::Literal(1)),
            |types, element_ty| faulting_integer_division_helper(types, element_ty),
            &target,
        )
        .expect("a faulting function term lowers through its terms stage");
        radix_kir::validate(&program, &target).expect("the staged term validates");
        let kernel = first_kernel(&program);
        assert!(
            kernel
                .body
                .iter()
                .any(|statement| matches!(statement, Stmt::For { .. })),
            "the terms stage is a loop ahead of the fold"
        );
        assert!(
            block_has_fault(&kernel.body),
            "the term's fault record is kept"
        );
        assert!(
            program
                .scratch
                .iter()
                .any(|scratch| scratch.name.starts_with("nested_terms")),
            "the fold reads a nested_terms scratch"
        );
        assert_eq!(fold_shapes(&program).len(), 1, "still one fold");
    }
}

/// A term helper over `element_ty` that takes one scalar capture and the
/// element, and returns the element: the identity term, reached through
/// `lower_term` because a pass-through helper takes no capture.
fn captured_identity_helper(element_ty: MirType) -> Vec<MirFunction> {
    let param = |local| MirParam {
        local,
        name: None,
        ty: element_ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(MirLocalId(0)), param(MirLocalId(1))],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

fn element_identity_helper(element_ty: MirType) -> Vec<MirFunction> {
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: element_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

fn statement_term_helper(element_ty: MirType) -> Vec<MirFunction> {
    let param = |local| MirParam {
        local,
        name: None,
        ty: element_ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let local = MirLocalId(2);
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(MirLocalId(0)), param(MirLocalId(1))],
        locals: vec![MirLocal {
            id: local,
            name: None,
            ty: element_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(local),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        ))),
                        ty: element_ty,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(local)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

/// A non-faulting helper that must stage: it binds two intermediate values
/// before returning `element * 2 + capture`, so it is not a pure expression.
fn capture_offset_helper(element_ty: MirType) -> Vec<MirFunction> {
    let param = |local| MirParam {
        local,
        name: None,
        ty: element_ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let local = |id| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: element_ty,
        mutable: true,
        span: Span::default(),
    };
    let assign = |id, value_id, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(value_id),
                kind,
                ty: element_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(MirLocalId(0)), param(MirLocalId(1))],
        locals: vec![local(2), local(3)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    2,
                    0,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        rhs: MirOperand::Constant(MirConstant::Float(2.0)),
                    },
                ),
                assign(
                    3,
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        rhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(3),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

/// Coordinate weights are paired with distinct source elements so reversing
/// the axes cannot accidentally preserve the sum.
fn coordinate_weight_helper(types: &mut TypeTable, element_ty: MirType) -> Vec<MirFunction> {
    let index_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let param = |id, ty| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let local = |id, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: Span::default(),
    };
    let assign = |id, kind, ty| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let op = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    vec![MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, index_ty), param(1, index_ty), param(2, element_ty)],
        locals: vec![
            local(3, index_ty),
            local(4, index_ty),
            local(5, element_ty),
            local(6, element_ty),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: op(0),
                        rhs: MirOperand::Constant(MirConstant::Int(10)),
                    },
                    index_ty,
                ),
                assign(
                    4,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: op(3),
                        rhs: op(1),
                    },
                    index_ty,
                ),
                assign(5, MirValueKind::Operand(op(4)), element_ty),
                assign(
                    6,
                    MirValueKind::Binary {
                        op: MirBinOp::Mul,
                        lhs: op(5),
                        rhs: op(2),
                    },
                    element_ty,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(op(6))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: element_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }]
}

#[test]
fn rank_two_runtime_extents_keep_row_major_coordinate_element_pairs() {
    let target = Target::cranelift();
    let program = lower_sites(
        &[Site {
            rank: 2,
            captures: Some(0),
            args: vec![MirOperand::Constant(MirConstant::Function(MirFunctionId(
                1,
            )))],
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| {
            let a = types.intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ExpressionAxis {
                    expression: 0,
                    axis: 0,
                },
            ));
            let b = types.intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ExpressionAxis {
                    expression: 0,
                    axis: 1,
                },
            ));
            types.intern_index(IndexExpr::Tuple(vec![a, b]))
        },
        coordinate_weight_helper,
        &target,
    )
    .expect("rank-two term lowers");
    radix_kir::validate(&program, &target).expect("rank-two term validates");
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut memory = f32_memory(&values, 1)
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 3);
    assert_eq!(
        radix_kir_oracle::run(&program, &mut memory).unwrap().fault,
        None
    );
    let expected: f32 = values
        .iter()
        .enumerate()
        .map(|(j, x)| x * ((j / 3 * 10 + j % 3) as f32))
        .sum();
    let reversed: f32 = values
        .iter()
        .enumerate()
        .map(|(j, x)| x * ((j % 2 * 10 + j / 2) as f32))
        .sum();
    assert_ne!(expected, reversed);
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::F32(expected)
    );
}

#[test]
fn a_pass_through_function_term_folds_the_loaded_element() {
    let values = [1.5, 2.5, -0.5, 4.0, 0.25];
    let program = lower_sites(
        &[Site {
            args: vec![MirOperand::Constant(MirConstant::Function(MirFunctionId(
                1,
            )))],
            captures: Some(0),
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, element_ty| element_identity_helper(element_ty),
        &Target::metal(),
    )
    .expect("a pass-through function term lowers");
    let mut memory = f32_memory(&values, 1);
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the pass-through term");
    let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
        panic!("the nested sum writes f32");
    };
    let expected = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
        .expect("the reference fold is defined");
    assert_eq!(actual.to_bits(), expected.to_bits());
}

#[test]
fn a_function_term_with_lowered_statements_is_staged_before_the_fold() {
    let target = Target::cranelift();
    let program = lower_sites(
        &[Site {
            args: vec![
                MirOperand::Constant(MirConstant::Float(3.5)),
                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
            ],
            captures: Some(1),
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, element_ty| statement_term_helper(element_ty),
        &target,
    )
    .expect("a statement function term lowers through its terms stage");
    radix_kir::validate(&program, &target).expect("the staged statement term validates");
    let kernel = first_kernel(&program);
    assert!(
        kernel
            .body
            .iter()
            .any(|statement| matches!(statement, Stmt::For { .. })),
        "the terms stage is a loop ahead of the fold"
    );
    assert!(
        !block_has_fault(&kernel.body),
        "a statement term with no fault writes no fault record"
    );
    assert!(
        program
            .scratch
            .iter()
            .any(|scratch| scratch.name.starts_with("nested_terms")),
        "the fold reads a nested_terms scratch"
    );
    // The staged value is the fold's element: the sum is the plain fold.
    let values = [1.5, 2.5, -0.5, 4.0, 0.25];
    let mut memory = f32_memory(&values, 1);
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the staged term");
    let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
        panic!("the nested sum writes f32");
    };
    let expected = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
        .expect("the reference fold is defined");
    assert_eq!(actual.to_bits(), expected.to_bits());
}

#[test]
fn a_staged_function_term_partitions_its_scratch_across_outer_coordinates() {
    // Four outer coordinates over four source cells: each lane's term must
    // read only its own partition of the terms scratch. If the partitions
    // overlapped, every lane would fold the last writer's terms.
    let values = [1.0f32, 2.0, 3.0, 4.0];
    let groups = values.len() as u64;
    for target in [Target::cranelift(), Target::metal()] {
        let program = lower_outer_capture_sites(
            groups,
            |types| types.intern_index(IndexExpr::Literal(groups)),
            |_, element_ty| capture_offset_helper(element_ty),
            &target,
        )
        .expect("a staged term over distinct outer captures lowers");
        radix_kir::validate(&program, &target).expect("the partitioned stage validates");
        let cpu = target.kind == radix_kir::TargetKind::Cranelift;
        assert_eq!(
            program.stages[0].launch,
            Launch::linear(Size::lit(if cpu { 1 } else { 256 }), Size::lit(groups)),
            "each outer coordinate launches exactly one workgroup"
        );
        let kernel = first_kernel(&program);
        if cpu {
            assert!(
                kernel.body.iter().any(|statement| matches!(statement,
                    Stmt::For { from, step, .. }
                        if *from == expr::lit_int(ScalarType::I64, 0) && *step == Size::lit(1)
                )),
                "the CPU terms pass is serial"
            );
            assert!(
                kernel
                    .body
                    .iter()
                    .all(|statement| !matches!(statement, Stmt::Barrier)),
                "the CPU pass needs no workgroup barrier"
            );
        }
        assert!(
            kernel
                .body
                .iter()
                .any(|statement| matches!(statement, Stmt::For { .. })),
            "the terms stage is a loop ahead of the fold"
        );
        assert!(
            !block_has_fault(&kernel.body),
            "a non-faulting term writes no fault record"
        );
        assert!(
            program
                .scratch
                .iter()
                .any(|scratch| scratch.name.starts_with("nested_terms")),
            "the fold reads a nested_terms scratch"
        );
        let store_index = scratch_store_index(&kernel.body)
            .expect("the terms stage stores each element to the scratch");
        let fold_index =
            fold_scratch_index(&kernel.body).expect("the fold reads the terms scratch");
        assert!(
            mentions_group_x(store_index),
            "the scratch store is offset by the outer coordinate"
        );
        assert!(
            mentions_group_x(fold_index),
            "the fold reads the partition of its own outer coordinate"
        );
        let mut memory = f32_memory(&values, groups);
        radix_kir_oracle::run(&program, &mut memory)
            .expect("the oracle runs the partitioned stage");
        for group in 0..groups {
            let Value::F32(actual) = memory.buffer("b1").unwrap().read(group as i128).unwrap()
            else {
                panic!("the nested sum writes f32");
            };
            let terms: Vec<f32> = values
                .iter()
                .map(|value| value * 2.0 + group as f32)
                .collect();
            let expected = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &terms, 256)
                .expect("the reference fold is defined");
            assert_eq!(actual.to_bits(), expected.to_bits(), "group {group}");
        }
    }
}

#[test]
fn a_captured_function_term_folds_its_element_on_the_oracle() {
    let values = [1.5, 2.5, -0.5, 4.0, 0.25];
    let program = lower_sites(
        &[Site {
            op: MirReduceOp::Sum,
            args: vec![
                MirOperand::Constant(MirConstant::Float(3.5)),
                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
            ],
            captures: Some(1),
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, element_ty| captured_identity_helper(element_ty),
        &Target::metal(),
    )
    .expect("a captured function term lowers");
    radix_kir::validate(&program, &Target::metal()).expect("the captured function term validates");
    let fold_list = fold_shapes(&program);
    assert_eq!(fold_list.len(), 1);
    assert_eq!(fold_list[0].0, radix_kir::fold::FoldOp::Sum);
    assert_eq!(fold_list[0].2, radix_kir::fold::FoldOrder::defined(256));
    let mut memory = f32_memory(&values, 1);
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the term fold");
    let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
        panic!("the nested sum writes f32");
    };
    let expected = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
        .expect("the reference fold is defined");
    assert_eq!(actual.to_bits(), expected.to_bits());
}

#[test]
fn a_nested_argmax_follows_the_defined_order_on_the_oracle() {
    // A tie keeps the first index, a NaN loses to any number, and all-NaN
    // keeps the first index: zero.
    let mut long_tie = vec![-4.0; 1000];
    long_tie[256] = 9.0;
    long_tie[999] = 9.0;
    let cases: Vec<(Vec<f32>, f32)> = vec![
        (vec![7.0], 0.0),
        (vec![1.0, 5.0, -3.0, 5.0, 2.0], 1.0),
        (vec![1.0, f32::NAN, 3.0], 2.0),
        (vec![f32::NAN; 257], 0.0),
        (long_tie, 256.0),
    ];
    for (values, expected) in cases {
        // The result's integer-to-float store is exact through binary64, so
        // Cranelift (which has binary64) carries the value case.
        let target = Target::cranelift();
        let program = lower_sites(
            &[site(MirReduceOp::ArgMax)],
            1,
            |types| types.intern_index(IndexExpr::Literal(1)),
            |_, _| Vec::new(),
            &target,
        )
        .expect("a nested argmax lowers");
        radix_kir::validate(&program, &target).expect("the nested argmax validates");
        let fold_list = fold_shapes(&program);
        assert_eq!(fold_list.len(), 1);
        assert_eq!(fold_list[0].0, radix_kir::fold::FoldOp::ArgMax);
        assert_eq!(fold_list[0].2, radix_kir::fold::FoldOrder::defined(256));
        let mut memory = f32_memory(&values, 1);
        radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs the argmax");
        let Value::F32(actual) = memory.buffer("b1").unwrap().read(0).unwrap() else {
            panic!("the argmax stores f32");
        };
        assert_eq!(actual.to_bits(), expected.to_bits(), "values {values:?}");
    }
}

#[test]
fn two_nested_sites_lower_two_folds_and_match_the_oracle() {
    let values = [1.5, 2.0, -0.5, 4.0];
    let program = lower_sites(
        &[site(MirReduceOp::Sum), site(MirReduceOp::Product)],
        2,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, _| Vec::new(),
        &Target::metal(),
    )
    .expect("two nested sites lower");
    radix_kir::validate(&program, &Target::metal()).expect("two nested sites validate");
    let fold_list = fold_shapes(&program);
    assert_eq!(fold_list.len(), 2, "one fold per nested site");
    assert_eq!(fold_list[0].0, radix_kir::fold::FoldOp::Sum);
    assert_eq!(fold_list[1].0, radix_kir::fold::FoldOp::Product);
    assert_eq!(fold_list[0].2, radix_kir::fold::FoldOrder::defined(256));
    assert_eq!(fold_list[1].2, radix_kir::fold::FoldOrder::defined(256));
    let mut memory = f32_memory(&values, 2);
    radix_kir_oracle::run(&program, &mut memory).expect("the oracle runs both folds");
    let sum = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Sum, &values, 256)
        .expect("the reference sum is defined");
    let product = radix_kir::fold::defined_fold(radix_kir::fold::FoldOp::Product, &values, 256)
        .expect("the reference product is defined");
    let Value::F32(actual_sum) = memory.buffer("b1").unwrap().read(0).unwrap() else {
        panic!("the sum writes f32");
    };
    let Value::F32(actual_product) = memory.buffer("b1").unwrap().read(1).unwrap() else {
        panic!("the product writes f32");
    };
    assert_eq!(actual_sum.to_bits(), sum.to_bits());
    assert_eq!(actual_product.to_bits(), product.to_bits());
}

#[test]
fn nested_call_refusals_keep_their_identities() {
    let refused = |form: &str| LowerError::Unsupported {
        form: form.into(),
        class: RefusalClass::NotYet,
    };
    // A rank-one call whose extent operand is a literal over a run-time
    // shaped source is not this reduction.
    let error = lower_sites(
        &[Site {
            rank: 1,
            args: vec![MirOperand::Constant(MirConstant::Int(5))],
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, _| Vec::new(),
        &Target::cranelift(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        refused("a nested reduction whose extents are not its source's")
    );
    // A rank-zero call over a source whose shape is still unspecified has no
    // axes to fold.
    let error = lower_sites(
        &[site(MirReduceOp::Sum)],
        1,
        |types| types.intern_index(IndexExpr::Unspecified),
        |_, _| Vec::new(),
        &Target::cranelift(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        refused("a rank-zero nested reduction over an unshaped source")
    );
    // An arg fold over a two-axis source would return a coordinate tuple.
    let error = lower_sites(
        &[site(MirReduceOp::ArgMax)],
        1,
        |types| {
            let axes = [
                types.intern_index(IndexExpr::Literal(3)),
                types.intern_index(IndexExpr::Literal(4)),
            ];
            types.intern_index(IndexExpr::Tuple(axes.to_vec()))
        },
        |_, _| Vec::new(),
        &Target::cranelift(),
    )
    .unwrap_err();
    assert_eq!(error, refused("a nested arg reduction into a coordinate"));
    // A tensor operand cannot be fed to the helper's scalar capture parameter.
    let error = lower_sites(
        &[Site {
            args: vec![
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
            ],
            captures: Some(1),
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |_, element_ty| captured_identity_helper(element_ty),
        &Target::cranelift(),
    )
    .unwrap_err();
    assert_eq!(
        error,
        LowerError::Unsupported {
            form: "a nested reduction term that captures a tensor the kernel writes".into(),
            class: RefusalClass::NotYet,
        }
    );
}

/// A group region with no lane site lowers through the cooperative entry point.
fn group_kernel(
    types: &mut TypeTable,
    statements: Vec<MirStatement>,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    group_kernel_with_shape(types, statements, false)
}

fn group_kernel_with_shape(
    types: &mut TypeTable,
    statements: Vec<MirStatement>,
    prefix: bool,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = if prefix {
        let two = types.intern_index(IndexExpr::Literal(2));
        types.intern_index(IndexExpr::Tuple(vec![two, four]))
    } else {
        four
    };
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Lane,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, local, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count: if prefix { 8 } else { 4 },
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(types);
    (function, signature, context)
}

#[test]
fn a_group_region_launches_one_workgroup_per_outer_coordinate() {
    for target in [Target::cranelift(), Target::metal()] {
        let mut types = TypeTable::new();
        let (function, signature, context) = group_kernel(&mut types, Vec::new());
        let kernel = LaneKernel {
            name: "group_copy",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let program =
            lower_group_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .expect("a fold-free group region lowers");
        radix_kir::validate(&program, &target).expect("the group region validates for its target");
        let stage = program
            .stages
            .first()
            .expect("the group region lowers one stage");
        let (workgroup, grid) = stage
            .launch
            .eval(&radix_kir::NamedExtents::new())
            .expect("a literal group launch");
        // One workgroup per outer coordinate: four coordinates, one thread each
        // on Cranelift and the grid reduce width on a GPU.
        let threads = if target.kind == radix_kir::TargetKind::Cranelift {
            1
        } else {
            256
        };
        assert_eq!(workgroup, [threads, 1, 1]);
        assert_eq!(grid, [4, 1, 1]);
        assert!(matches!(kernel.nested_workgroup, None));
    }
}

#[test]
fn group_prefix_lane_grid_uses_prefix_extents() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_kernel_with_shape(&mut types, Vec::new(), true);
    let kernel = LaneKernel {
        name: "group_prefix",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let lower = |target: &Target, axes| {
        super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            target,
            KernelTier::Default,
            Determinism::Bounded,
            1,
            axes,
        )
    };
    let program = lower(&Target::cranelift(), 1).expect("fold-free prefix group lowers");
    radix_kir::validate(&program, &Target::cranelift()).unwrap();
    let extents = radix_kir::NamedExtents::new()
        .with("b1", 0, 2)
        .with("b1", 1, 4);
    let (workgroup, grid) = program.stages[0].launch.eval(&extents).unwrap();
    assert_eq!(workgroup, [1, 1, 1]);
    assert_eq!(grid, [2, 1, 1]);
    // A fold-free prefix group lowers on Metal too: one workgroup of the grid
    // reduce width per outer coordinate.
    let program = lower(&Target::metal(), 1).expect("a fold-free prefix group lowers on Metal");
    radix_kir::validate(&program, &Target::metal()).unwrap();
    let (workgroup, grid) = program.stages[0].launch.eval(&extents).unwrap();
    assert_eq!(workgroup, [256, 1, 1]);
    assert_eq!(grid, [2, 1, 1]);
    let program = lower(&Target::nvptx_sm80(), 1).expect("a fold-free prefix group lowers on CUDA");
    radix_kir::validate(&program, &Target::nvptx_sm80()).unwrap();
    assert!(lower(&Target::cranelift(), 0).is_err());
    assert!(lower(&Target::cranelift(), 3).is_err());
}

#[test]
fn group_region_lowering_guards_a_real_buffer_store() {
    let mut types = TypeTable::new();
    let (mut function, signature, context) = group_kernel(&mut types, Vec::new());
    let ty = signature.output.element_ty;
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                    MirPlace::local(MirLocalId(2)),
                ))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                        MirPlace::local(MirLocalId(2)),
                    ))],
                })),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    });
    let kernel = LaneKernel {
        name: "group_store",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_group_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("group store lowers");
    let body = &program.stages[0].kernel().unwrap().body;
    let guard = radix_kir::Expr::compare(
        radix_kir::ir::CompareOp::Eq,
        radix_kir::build::expr::thread_x(),
        radix_kir::build::expr::lit_u32(0),
    );
    assert!(body.iter().any(|statement| matches!(statement,
        Stmt::If { cond, then_block, .. } if *cond == guard && then_block.iter().any(|s| matches!(s, Stmt::Store { target: radix_kir::Place::Buffer { .. }, .. }))
    )), "group buffer store must be guarded by thread 0: {body:?}");
    assert!(fold_shapes(&program).is_empty());
    radix_kir::validate(&program, &Target::metal()).expect("group program validates");
    let mut source = Buffer::zeroed(ScalarType::F32, 4);
    for i in 0..4 {
        source
            .write(
                i,
                &Value::F32((i + 1) as f32),
                radix_kir::ir::StorePolicy::Trapping,
            )
            .unwrap();
    }
    let mut memory = Memory::new()
        .with_buffer("b0", source)
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 4))
        .with_extent("b0", 0, 4)
        .with_extent("b1", 0, 4);
    radix_kir_oracle::run(&program, &mut memory).expect("group copy executes");
    for i in 0..4 {
        assert_eq!(
            memory.buffer("b1").unwrap().read(i).unwrap(),
            Value::F32((i + 1) as f32)
        );
    }
}

#[test]
fn group_region_lowering_refuses_a_read_write_buffer() {
    let mut types = TypeTable::new();
    let (mut function, mut signature, context) = group_kernel(&mut types, Vec::new());
    signature.output.access = MirKernelResourceAccess::ReadWrite;
    let cell = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
            MirPlace::local(MirLocalId(2)),
        ))],
    };
    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: cell.clone(),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(cell)),
                ty: signature.output.element_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    });
    let kernel = LaneKernel {
        name: "group_alias",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_group_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group body that reads a tensor it writes".into(),
            class: RefusalClass::NotYet,
        },
    );
}

#[test]
fn a_group_region_with_a_nested_lane_site_is_refused_by_name() {
    // A group plan never carries a nested launch field alongside its folds.
    let refused = LowerError::Unsupported {
        form: "a thread group region containing a nested lane reduction".into(),
        class: RefusalClass::NotYet,
    };
    let full_rank = LowerError::Unsupported {
        form: "a full-rank thread group region containing a nested lane reduction".into(),
        class: RefusalClass::NotYet,
    };
    let mut types = TypeTable::new();
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let (function, signature, context) = nested_site(
        &mut types,
        nested,
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
    );
    let kernel = LaneKernel {
        name: "group_with_site",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    // The plan-level mixture (group flag plus a nested width) is refused first.
    assert_eq!(
        lower_group_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        refused
    );
    // A full-rank group region whose body itself carries the lane site is refused by name
    // instead of being mis-lowered as a fold over the group's coordinate.
    let kernel = LaneKernel {
        name: "group_with_site",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_group_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        full_rank
    );
    assert_eq!(preflight(&kernel, Some(1)).unwrap_err(), full_rank);
}

#[test]
fn group_region_refuses_non_nested_thread_reduction_forms() {
    for form in [MirFilumForm::Grid, MirFilumForm::Declared] {
        let mut types = TypeTable::new();
        let mut site = reduction(MirReduceOp::Sum);
        site.form = form;
        site.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
        let (function, signature, context) = nested_site(
            &mut types,
            site,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
        );
        let kernel = LaneKernel {
            name: "group_with_reduction",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        assert_eq!(
            lower_group_lane_kernel(
                &kernel,
                &Target::cranelift(),
                KernelTier::Default,
                Determinism::Bounded
            )
            .unwrap_err(),
            LowerError::Unsupported {
                form: "a thread group region containing a lane reduction".into(),
                class: RefusalClass::NotYet,
            },
            "form {form:?}"
        );
    }
}

#[test]
fn group_region_refuses_lane_scan_by_name() {
    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let statement = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Scan(radix_mir::MirScanOp {
                    ordered: false,
                    op: MirReduceOp::Sum,
                    total: radix_mir::MirScanTotal::Inclusive,
                    reverse: false,
                    rank: 1,
                    term_ty: ty,
                    result_element_ty: ty,
                    term_captures: 0,
                    group: None,
                }),
                args: vec![],
                return_ty: ty,
            },
        },
        span: Span::default(),
    };
    let (function, signature, context) = group_kernel(&mut types, vec![statement]);
    let kernel = LaneKernel {
        name: "group_with_scan",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        lower_group_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group region containing a nested lane scan".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn cuda_nested_sum_lowers_and_prints_cooperative_fold() {
    let target = Target::nvptx_sm80();
    let program = sum_program_for_target(None, &target);
    assert_eq!(
        first_kernel(&program).domain,
        radix_kir::KernelDomain::CooperativeOuter
    );
    radix_kir::validate(&program, &target).expect("nested CUDA fold validates");
}

#[test]
fn cuda_nested_fault_prints_outer_group_lane() {
    let target = Target::nvptx_sm80();
    let program = lower_sites(
        &[Site {
            args: vec![
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
            ],
            captures: Some(1),
            ..site(MirReduceOp::Sum)
        }],
        1,
        |types| types.intern_index(IndexExpr::Literal(1)),
        |types, element_ty| faulting_integer_division_helper(types, element_ty),
        &target,
    )
    .expect("faulting nested term lowers");
    assert!(block_has_fault(&first_kernel(&program).body));
    assert_eq!(
        first_kernel(&program).domain,
        radix_kir::KernelDomain::CooperativeOuter
    );
    radix_kir::validate(&program, &target).expect("faulting nested term validates");
}

#[test]
fn cuda_nested_hardware_fixtures_parse() {
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    for case in ["c4-nested-reduce-fraction", "c4-nested-reduce-index-fault"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/device")
            .join(case)
            .join("src/main.fab");
        let text = std::fs::read_to_string(path).unwrap();
        let source = text
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
        assert!(parsed.errors.is_empty(), "{case}: {:?}", parsed.errors);
    }
}

fn group_prefix_counted_row_pass_fixture(
    types: &mut TypeTable,
    init_value: i64,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    let word = MirType::semantic(types.intern(Type::Primitive(radix_types::Primitive::Int)));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(radix_types::Primitive::Bool)));
    let (mut function, signature, context) = group_kernel_with_shape(types, Vec::new(), true);
    let f32_ty = signature.output.element_ty;
    let tensor_ty = function.params[0].ty;
    let span = Span::default();
    let val = |kind, ty| MirValue {
        id: MirValueId(0),
        kind,
        ty,
        span,
    };

    let src_local = MirLocalId(0);
    let dst_local = MirLocalId(1);
    let group_x = MirLocalId(2);
    let j_flat = MirLocalId(3);
    function.locals.extend([
        MirLocal {
            id: src_local,
            name: None,
            ty: tensor_ty,
            mutable: false,
            span,
        },
        MirLocal {
            id: dst_local,
            name: None,
            ty: tensor_ty,
            mutable: true,
            span,
        },
        MirLocal {
            id: group_x,
            name: None,
            ty: word,
            mutable: false,
            span,
        },
        MirLocal {
            id: j_flat,
            name: None,
            ty: word,
            mutable: true,
            span,
        },
    ]);

    let base_temp = function.temps.len() as u32;
    let cond_temp = MirTempId(base_temp);
    let row_base = MirTempId(base_temp + 1);
    let cell_temp = MirTempId(base_temp + 2);
    let val_temp = MirTempId(base_temp + 3);
    let stride_temp = MirTempId(base_temp + 4);
    function.temps.extend([
        MirTemp {
            id: cond_temp,
            ty: bool_ty,
            span,
        },
        MirTemp {
            id: row_base,
            ty: word,
            span,
        },
        MirTemp {
            id: cell_temp,
            ty: word,
            span,
        },
        MirTemp {
            id: val_temp,
            ty: f32_ty,
            span,
        },
        MirTemp {
            id: stride_temp,
            ty: word,
            span,
        },
    ]);

    let entry_id = function.blocks[0].id;
    let header_id = MirBlockId(1);
    let body_id = MirBlockId(2);
    let latch_id = MirBlockId(3);
    let done_id = MirBlockId(4);

    function.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(j_flat),
            value: val(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(init_value))),
                word,
            ),
        },
        span,
    });
    function.blocks[0].terminator = MirTerminator {
        kind: MirTerminatorKind::Goto(header_id),
        span,
    };
    function.blocks.extend([
        MirBlock {
            id: header_id,
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(cond_temp),
                    value: val(
                        MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace::local(j_flat)),
                            rhs: MirOperand::Constant(MirConstant::Int(4)),
                        },
                        bool_ty,
                    ),
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(cond_temp),
                    then_block: body_id,
                    else_block: done_id,
                },
                span,
            },
            span,
        },
        MirBlock {
            id: body_id,
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(row_base),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Mul,
                                lhs: MirOperand::Place(MirPlace::local(group_x)),
                                rhs: MirOperand::Constant(MirConstant::Int(4)),
                            },
                            word,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(cell_temp),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Temp(row_base),
                                rhs: MirOperand::Place(MirPlace::local(j_flat)),
                            },
                            word,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(val_temp),
                        value: val(
                            MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(src_local),
                                projections: vec![MirProjection::Index(MirOperand::Temp(
                                    cell_temp,
                                ))],
                            })),
                            f32_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(dst_local),
                            projections: vec![MirProjection::Index(MirOperand::Temp(cell_temp))],
                        },
                        value: val(MirValueKind::Operand(MirOperand::Temp(val_temp)), f32_ty),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(latch_id),
                span,
            },
            span,
        },
        MirBlock {
            id: latch_id,
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(stride_temp),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(j_flat)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            word,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(j_flat),
                        value: val(MirValueKind::Operand(MirOperand::Temp(stride_temp)), word),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(header_id),
                span,
            },
            span,
        },
        MirBlock {
            id: done_id,
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        },
    ]);
    let _ = entry_id;
    (function, signature, context)
}

#[test]
fn group_prefix_counted_row_pass_lowers_to_stmt_for_without_barrier() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_counted_row_pass_fixture(&mut types, 0);

    let program = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_row_pass",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect("strict-prefix counted row pass lowers on Cranelift");

    let kernel = first_kernel(&program);
    let has_counted_for = kernel.body.iter().any(|stmt| {
        fn find_for(stmt: &Stmt) -> bool {
            match stmt {
                Stmt::For { from, step, .. } => *from == Expr::u32(0) && *step == Size::lit(1),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => then_block.iter().any(find_for) || else_block.iter().any(find_for),
                _ => false,
            }
        }
        find_for(stmt)
    });
    assert!(has_counted_for, "expected Stmt::For {{ from: 0, step: 1 }}");
    assert!(
        kernel
            .body
            .iter()
            .all(|stmt| !matches!(stmt, Stmt::Barrier)),
        "strict-prefix Cranelift row pass must not emit Stmt::Barrier"
    );

    let stage = radix_kir_clif::kir::compile_lane_stage(&program, &Target::cranelift(), 0)
        .expect("Cranelift stage compiles");
    let input = [1.0_f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
    let mut output = [0.0_f32; 8];
    let mut inline: Vec<Vec<u8>> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            radix_kir::BindingSource::FaultRecord => vec![0; 16],
            radix_kir::BindingSource::Constants(block) => block
                .pack(|value| match value {
                    radix_kir::ConstantValue::Window(_) => {
                        Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                    }
                    radix_kir::ConstantValue::Extent { axis, .. } => {
                        let extent: u32 = match axis {
                            0 => 2,
                            1 => 4,
                            _ => panic!("unexpected axis {axis}"),
                        };
                        Ok(extent.to_le_bytes().to_vec())
                    }
                    other => panic!("unexpected constant {other:?}"),
                })
                .unwrap(),
            _ => Vec::new(),
        })
        .collect();
    let mut rows = Vec::with_capacity(stage.stage.bindings.len());
    for (i, binding) in stage.stage.bindings.iter().enumerate() {
        match &binding.source {
            radix_kir::BindingSource::Param(param) => match param.name() {
                "b0" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: input.as_ptr().cast(),
                    scratch: std::ptr::null_mut(),
                    len: std::mem::size_of_val(&input),
                    element: 0,
                }),
                "b1" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: output.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(&output),
                    element: std::mem::size_of::<f32>() as u32,
                }),
                other => panic!("unexpected param {other}"),
            },
            _ => rows.push(radix_kir_clif::abi::PackedArgRepr {
                read: inline[i].as_ptr(),
                scratch: inline[i].as_mut_ptr(),
                len: inline[i].len(),
                element: 4,
            }),
        }
    }
    let mut status = [u32::MAX; 4];
    // SAFETY: both tensor buffers remain live and disjoint for the two-workgroup launch.
    unsafe { (stage.entry())(0, 2, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK,
        "status={status:?}"
    );
    assert_eq!(&output[..4], &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(&output[4..], &[10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn group_prefix_nonzero_init_row_pass_is_refused() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_counted_row_pass_fixture(&mut types, 1);

    let error = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_row_pass_nonzero_init",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect_err("non-zero-initialized loop must be refused");
    assert!(
        matches!(
            &error,
            crate::LowerError::Unsupported { form, .. }
                if form == "a prefix thread group body containing a loop that is not a counted row pass"
        ),
        "unexpected error: {error:?}"
    );
}

/// A `[2,4]` strict-prefix group whose body folds its own row first: one ungrouped
/// `thread lane` sum over the suffix `[j]` at the group-owned width, then the
/// counted row pass storing `src[cell] / sum` per cell.
fn group_prefix_row_fold_fixture(
    types: &mut TypeTable,
    lane_width: u32,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    group_prefix_row_fold_fixture_with_coordinates(types, lane_width, true)
}

/// As [`group_prefix_row_fold_fixture`], optionally omitting fold coordinates so
/// the call carries only the source and `nested_call_over` synthesizes the
/// literal suffix axes.
fn group_prefix_row_fold_fixture_with_coordinates(
    types: &mut TypeTable,
    lane_width: u32,
    explicit_coordinates: bool,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    let (mut function, signature, context) = group_prefix_counted_row_pass_fixture(types, 0);
    let f32_ty = signature.output.element_ty;
    let span = Span::default();
    let sum_local = MirLocalId(4);
    function.locals.push(MirLocal {
        id: sum_local,
        name: None,
        ty: f32_ty,
        mutable: false,
        span,
    });
    let mut fold = reduction(MirReduceOp::Sum);
    fold.term_ty = f32_ty;
    fold.lane_width = lane_width;
    let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    if explicit_coordinates {
        fold.coordinates = vec![MirFilumCoordinate {
            local: MirLocalId(5),
            name: None,
        }];
        args.push(MirOperand::Constant(MirConstant::Int(4)));
    }
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(sum_local)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(fold),
                    args,
                    return_ty: f32_ty,
                },
            },
            span,
        },
    );
    // The pass stores `src[cell] / sum`: the fold result feeds the authored pass.
    let body_id = MirBlockId(2);
    let block = function
        .blocks
        .iter_mut()
        .find(|block| block.id == body_id)
        .expect("row body");
    let MirStatementKind::Assign { value, .. } = &mut block.statements[3].kind else {
        panic!("the pass stores its loaded element");
    };
    value.kind = MirValueKind::Binary {
        op: MirBinOp::Div,
        lhs: MirOperand::Temp(MirTempId(3)),
        rhs: MirOperand::Place(MirPlace::local(sum_local)),
    };
    (function, signature, context)
}

fn find_group_fold(stmts: &[Stmt]) -> Option<&radix_kir::Fold> {
    stmts.iter().find_map(|stmt| match stmt {
        Stmt::Fold(fold) => Some(fold),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => find_group_fold(then_block.as_slice())
            .or_else(|| find_group_fold(else_block.as_slice())),
        Stmt::For { body, .. } | Stmt::Loop { body } => find_group_fold(body.as_slice()),
        _ => None,
    })
}

fn run_group_prefix_row_fold_on_cranelift(
    name: &str,
    function: &MirFunction,
    signature: &MirKernelSignature,
    context: &radix_mir::MirValidationContext<'_>,
) {
    let program = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name,
            function,
            signature,
            context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect("a strict-prefix group fold lowers on Cranelift");
    let kernel = first_kernel(&program);
    let fold = find_group_fold(&kernel.body).expect("the group body carries its row fold");
    assert!(
        mentions_group_x(&fold.domain.elem),
        "the fold's element read is offset by the row base `group_x() * lane_total`"
    );
    assert!(
        kernel
            .body
            .iter()
            .all(|stmt| !matches!(stmt, Stmt::Barrier)),
        "a Cranelift group fold emits no barrier"
    );

    let stage = radix_kir_clif::kir::compile_lane_stage(&program, &Target::cranelift(), 0)
        .expect("Cranelift stage compiles");
    let input = [1.0_f32, 1.0, 2.0, 4.0, 2.0, 4.0, 6.0, 8.0];
    let mut output = [0.0_f32; 8];
    let mut inline: Vec<Vec<u8>> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            radix_kir::BindingSource::FaultRecord => vec![0; 16],
            radix_kir::BindingSource::Constants(block) => block
                .pack(|value| match value {
                    radix_kir::ConstantValue::Window(_) => {
                        Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                    }
                    radix_kir::ConstantValue::Extent { axis, .. } => {
                        Ok::<_, String>(if *axis == 0 { 2u32 } else { 4u32 }.to_le_bytes().to_vec())
                    }
                    other => panic!("unexpected constant {other:?}"),
                })
                .unwrap(),
            _ => Vec::new(),
        })
        .collect();
    let mut rows = Vec::with_capacity(stage.stage.bindings.len());
    for (i, binding) in stage.stage.bindings.iter().enumerate() {
        match &binding.source {
            radix_kir::BindingSource::Param(param) => match param.name() {
                "b0" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: input.as_ptr().cast(),
                    scratch: std::ptr::null_mut(),
                    len: std::mem::size_of_val(&input),
                    element: 0,
                }),
                "b1" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: output.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(&output),
                    element: std::mem::size_of::<f32>() as u32,
                }),
                other => panic!("unexpected param {other}"),
            },
            _ => rows.push(radix_kir_clif::abi::PackedArgRepr {
                read: inline[i].as_ptr(),
                scratch: inline[i].as_mut_ptr(),
                len: inline[i].len(),
                element: 4,
            }),
        }
    }
    let mut status = [u32::MAX; 4];
    // SAFETY: both tensor buffers remain live and disjoint for the two-workgroup launch.
    unsafe { (stage.entry())(0, 2, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK,
        "status={status:?}"
    );
    // Row 0 sums to 8 and row 1 to 20: distinct rows, distinct normalized outputs.
    let expected = [0.125, 0.125, 0.25, 0.5, 0.1, 0.2, 0.3, 0.4];
    for (cell, (got, want)) in output.iter().zip(expected).enumerate() {
        assert!((got - want).abs() < 1e-6, "cell {cell}: {got} != {want}");
    }
}

#[test]
fn group_prefix_row_fold_reads_its_own_row_on_cranelift() {
    let mut types = TypeTable::new();
    let (function, signature, context) =
        group_prefix_row_fold_fixture(&mut types, crate::kernel_plan::GRID_REDUCE_WORKGROUP);
    run_group_prefix_row_fold_on_cranelift(
        "group_prefix_row_fold",
        &function,
        &signature,
        &context,
    );
}

#[test]
fn group_prefix_row_fold_coordinate_omitted_literal_suffix_on_cranelift() {
    // A coordinate-omitted fold over literal [2,4] must synthesize the suffix
    // axis instead of refusing in `suffix_domain` before the rank-zero path.
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_row_fold_fixture_with_coordinates(
        &mut types,
        crate::kernel_plan::GRID_REDUCE_WORKGROUP,
        false,
    );
    run_group_prefix_row_fold_on_cranelift(
        "group_prefix_row_fold_omitted",
        &function,
        &signature,
        &context,
    );
}

#[test]
fn group_prefix_row_fold_refuses_wrong_width_and_full_rank() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_row_fold_fixture(&mut types, 128);
    let kernel = LaneKernel {
        name: "group_prefix_row_fold_wrong_width",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let refused = LowerError::Unsupported {
        form: "a thread group fold whose width is not the group's workgroup width".into(),
        class: RefusalClass::NotYet,
    };
    assert_eq!(
        super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
            0,
            1,
        )
        .unwrap_err(),
        refused
    );
    // A full-rank group body still carries no fold.
    let (function, signature, context) = group_prefix_row_fold_fixture(&mut types, 256);
    let kernel = LaneKernel {
        name: "group_prefix_row_fold_full_rank",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&kernel, Some(2)).unwrap_err(),
        LowerError::Unsupported {
            form: "a full-rank thread group region containing a nested lane reduction".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn group_prefix_row_fold_refuses_non_group_source() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_row_fold_fixture(&mut types, 256);
    let kernel = LaneKernel {
        name: "group_prefix_row_fold_other_source",
        function: &function,
        signature: &signature,
        context: &context,
        // Domain is binding 1 (`dst`), while the fold reads binding 0 (`src`).
        domain: Some(1),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&kernel, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold over a tensor that is not the group's source".into(),
            class: RefusalClass::NotYet,
        }
    );
}

#[test]
fn group_prefix_row_fold_domain_skips_non_storage_resources() {
    let mut types = TypeTable::new();
    let (function, mut signature, context) =
        group_prefix_row_fold_fixture(&mut types, crate::kernel_plan::GRID_REDUCE_WORKGROUP);
    // Place a non-storage resource ahead of the storage buffers so `domain`
    // must count only `StorageBuffer` resources in binding order.
    signature.input.binding = 1;
    signature.output.binding = 2;
    signature.extra_inputs.push(MirKernelResource {
        group: 0,
        binding: 0,
        kind: MirKernelResourceKind::RuntimeExtent,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: signature.output.element_ty,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    });
    let valid_kernel = LaneKernel {
        name: "group_prefix_row_fold_non_storage_prefix_valid",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert!(preflight(&valid_kernel, Some(1)).is_ok());

    let wrong_domain_kernel = LaneKernel {
        name: "group_prefix_row_fold_non_storage_prefix_wrong_domain",
        function: &function,
        signature: &signature,
        context: &context,
        // Storage buffer 1 is `dst`, while the fold reads `src` (storage buffer 0).
        domain: Some(1),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&wrong_domain_kernel, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold over a tensor that is not the group's source".into(),
            class: RefusalClass::NotYet,
        }
    );
}

/// A rank-3 `[2,4,2]` strict-prefix group whose body carries one ungrouped
/// suffix fold over axes `[1,2)` with the given literal extent operands.
fn group_prefix_rank3_suffix_fold_fixture(
    types: &mut TypeTable,
    suffix_literals: [i64; 2],
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let two = types.intern_index(IndexExpr::Literal(2));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, four, two]));
    let tensor_ty = MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let mut fold = reduction(MirReduceOp::Sum);
    fold.term_ty = f32_ty;
    fold.lane_width = crate::kernel_plan::GRID_REDUCE_WORKGROUP;
    fold.coordinates = vec![
        MirFilumCoordinate {
            local: MirLocalId(3),
            name: None,
        },
        MirFilumCoordinate {
            local: MirLocalId(4),
            name: None,
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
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
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(2),
                name: None,
                ty: int_ty,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(5),
            name: None,
            ty: f32_ty,
            mutable: false,
            span,
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(5))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(fold),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Int(suffix_literals[0])),
                            MirOperand::Constant(MirConstant::Int(suffix_literals[1])),
                        ],
                        return_ty: f32_ty,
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
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, local, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32_ty,
        element_count: 16,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(2),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: int_ty,
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(types);
    (function, signature, context)
}

#[test]
fn group_prefix_row_fold_refuses_same_product_suffix_permutation() {
    let mut types = TypeTable::new();
    // Source suffix is `[4, 2]` (product 8); the call passes the same-product
    // permutation `[2, 4]`. `suffix_domain` must refuse per dimension, not only
    // by product — `extents_are_the_sources` alone would admit this call.
    let (function, signature, context) = group_prefix_rank3_suffix_fold_fixture(&mut types, [2, 4]);
    let kernel = LaneKernel {
        name: "group_prefix_suffix_permutation",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert_eq!(
        preflight(&kernel, Some(1)).unwrap_err(),
        LowerError::Unsupported {
            form: "a thread group fold whose extents are not its source's".into(),
            class: RefusalClass::NotYet,
        }
    );
    // Matching literals still pass the per-dimension check.
    let (function, signature, context) = group_prefix_rank3_suffix_fold_fixture(&mut types, [4, 2]);
    let matching = LaneKernel {
        name: "group_prefix_suffix_matching",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    assert!(preflight(&matching, Some(1)).is_ok());
}

/// A `[2,4]` strict-prefix group whose body runs a max fold, then a sum fold,
/// then a counted row pass that consumes both: `(src[cell] - max) / sum`.
fn group_prefix_dependent_folds_fixture(
    types: &mut TypeTable,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'_>,
) {
    let (mut function, signature, context) = group_prefix_counted_row_pass_fixture(types, 0);
    let f32_ty = signature.output.element_ty;
    let span = Span::default();
    let max_local = MirLocalId(4);
    let sum_local = MirLocalId(5);
    function.locals.extend([
        MirLocal {
            id: max_local,
            name: None,
            ty: f32_ty,
            mutable: false,
            span,
        },
        MirLocal {
            id: sum_local,
            name: None,
            ty: f32_ty,
            mutable: false,
            span,
        },
    ]);
    let fold_call = |destination, op, coord| {
        let mut fold = reduction(op);
        fold.term_ty = f32_ty;
        fold.lane_width = crate::kernel_plan::GRID_REDUCE_WORKGROUP;
        fold.coordinates = vec![MirFilumCoordinate {
            local: MirLocalId(coord),
            name: None,
        }];
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(destination)),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ThreadReduce(fold),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(4)),
                    ],
                    return_ty: f32_ty,
                },
            },
            span,
        }
    };
    // Authored order: max first, then sum — the pass below consumes both.
    function.blocks[0]
        .statements
        .insert(0, fold_call(max_local, MirReduceOp::Max, 6));
    function.blocks[0]
        .statements
        .insert(1, fold_call(sum_local, MirReduceOp::Sum, 7));
    let centered = MirTempId(5);
    function.temps.push(MirTemp {
        id: centered,
        ty: f32_ty,
        span,
    });
    let body_id = MirBlockId(2);
    let block = function
        .blocks
        .iter_mut()
        .find(|block| block.id == body_id)
        .expect("row body");
    block.statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(centered),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Sub,
                        lhs: MirOperand::Temp(MirTempId(3)),
                        rhs: MirOperand::Place(MirPlace::local(max_local)),
                    },
                    ty: f32_ty,
                    span,
                },
            },
            span,
        },
    );
    let MirStatementKind::Assign { value, .. } = &mut block.statements[4].kind else {
        panic!("the pass stores its normalized cell");
    };
    value.kind = MirValueKind::Binary {
        op: MirBinOp::Div,
        lhs: MirOperand::Temp(centered),
        rhs: MirOperand::Place(MirPlace::local(sum_local)),
    };
    (function, signature, context)
}

#[test]
fn group_prefix_dependent_folds_apply_in_authored_order() {
    let mut types = TypeTable::new();
    let (function, signature, context) = group_prefix_dependent_folds_fixture(&mut types);
    let program = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_dependent_folds",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect("dependent group folds lower on Cranelift");
    let kernel = first_kernel(&program);
    fn collect_fold_ops(stmts: &[Stmt], out: &mut Vec<radix_kir::fold::FoldOp>) {
        for stmt in stmts {
            match stmt {
                Stmt::Fold(fold) => out.push(fold.op),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_fold_ops(then_block, out);
                    collect_fold_ops(else_block, out);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => collect_fold_ops(body, out),
                _ => {}
            }
        }
    }
    let mut ops = Vec::new();
    collect_fold_ops(&kernel.body, &mut ops);
    assert_eq!(
        ops,
        [radix_kir::fold::FoldOp::Max, radix_kir::fold::FoldOp::Sum],
        "both folds apply in authored order"
    );

    let stage = radix_kir_clif::kir::compile_lane_stage(&program, &Target::cranelift(), 0)
        .expect("Cranelift stage compiles");
    // Row 0: [1,1,2,4] → max=4, sum=8, centered/sum = [−3,−3,−2,0]/8
    // Row 1: [2,4,6,8] → max=8, sum=20, centered/sum = [−6,−4,−2,0]/20
    let input = [1.0_f32, 1.0, 2.0, 4.0, 2.0, 4.0, 6.0, 8.0];
    let mut output = [0.0_f32; 8];
    let mut inline: Vec<Vec<u8>> = stage
        .stage
        .bindings
        .iter()
        .map(|binding| match &binding.source {
            radix_kir::BindingSource::FaultRecord => vec![0; 16],
            radix_kir::BindingSource::Constants(block) => block
                .pack(|value| match value {
                    radix_kir::ConstantValue::Window(_) => {
                        Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                    }
                    radix_kir::ConstantValue::Extent { axis, .. } => {
                        Ok::<_, String>(if *axis == 0 { 2u32 } else { 4u32 }.to_le_bytes().to_vec())
                    }
                    other => panic!("unexpected constant {other:?}"),
                })
                .unwrap(),
            _ => Vec::new(),
        })
        .collect();
    let mut rows = Vec::with_capacity(stage.stage.bindings.len());
    for (i, binding) in stage.stage.bindings.iter().enumerate() {
        match &binding.source {
            radix_kir::BindingSource::Param(param) => match param.name() {
                "b0" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: input.as_ptr().cast(),
                    scratch: std::ptr::null_mut(),
                    len: std::mem::size_of_val(&input),
                    element: 0,
                }),
                "b1" => rows.push(radix_kir_clif::abi::PackedArgRepr {
                    read: output.as_ptr().cast(),
                    scratch: output.as_mut_ptr().cast(),
                    len: std::mem::size_of_val(&output),
                    element: std::mem::size_of::<f32>() as u32,
                }),
                other => panic!("unexpected param {other}"),
            },
            _ => rows.push(radix_kir_clif::abi::PackedArgRepr {
                read: inline[i].as_ptr(),
                scratch: inline[i].as_mut_ptr(),
                len: inline[i].len(),
                element: 4,
            }),
        }
    }
    let mut status = [u32::MAX; 4];
    // SAFETY: both tensor buffers remain live and disjoint for the two-workgroup launch.
    unsafe { (stage.entry())(0, 2, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK,
        "status={status:?}"
    );
    let expected = [
        -3.0 / 8.0,
        -3.0 / 8.0,
        -2.0 / 8.0,
        0.0,
        -6.0 / 20.0,
        -4.0 / 20.0,
        -2.0 / 20.0,
        0.0,
    ];
    for (cell, (got, want)) in output.iter().zip(expected).enumerate() {
        assert!((got - want).abs() < 1e-6, "cell {cell}: {got} != {want}");
    }
}

#[test]
fn group_prefix_row_fold_prints_on_metal_and_cuda() {
    let mut types = TypeTable::new();
    let (function, signature, context) =
        group_prefix_row_fold_fixture(&mut types, crate::kernel_plan::GRID_REDUCE_WORKGROUP);
    let kernel = LaneKernel {
        name: "group_prefix_row_fold_gpu",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    // The fixture's pass index is unproven, so at the default tier its bounds
    // check could take a thread out of the strided pass; the unsafe tier
    // drops that check.
    let lower = |target: &Target| {
        super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            target,
            KernelTier::Unsafe,
            Determinism::Bounded,
            0,
            1,
        )
        .expect("a strict-prefix group fold lowers on a GPU")
    };
    let metal = Target::metal();
    let program = lower(&metal);
    radix_kir::validate(&program, &metal).expect("the group fold validates on Metal");
    let cuda = Target::nvptx_sm80();
    let program = lower(&cuda);
    radix_kir::validate(&program, &cuda).expect("the group fold validates on CUDA");
}

#[test]
fn group_prefix_pass_that_can_leave_is_refused_on_a_gpu() {
    let mut types = TypeTable::new();
    let (function, signature, context) =
        group_prefix_row_fold_fixture(&mut types, crate::kernel_plan::GRID_REDUCE_WORKGROUP);
    // The default tier checks the pass's unproven store index, and a faulting
    // thread would be missing at the pass's barrier.
    let error = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_row_fold_gpu",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect_err("an unproven pass index is refused on the device");
    let LowerError::Unsupported { form, class } = &error else {
        panic!("unexpected {error:?}");
    };
    assert_eq!(
        form,
        "a thread group pass whose body can fault, return or break on the device"
    );
    assert_eq!(*class, RefusalClass::NotYet);
}

#[test]
fn group_prefix_pass_that_assigns_its_own_local_lowers_on_a_gpu() {
    let mut types = TypeTable::new();
    let (mut function, signature, context) = group_prefix_counted_row_pass_fixture(&mut types, 0);
    // The pass declares a local of its own: unlike a local of the row body, it
    // is scoped to the pass, so each thread may hold its own cells' value.
    let own_local = MirLocalId(5);
    function.locals.push(MirLocal {
        id: own_local,
        name: None,
        ty: signature.output.element_ty,
        mutable: true,
        span: Span::default(),
    });
    let block = function
        .blocks
        .iter_mut()
        .find(|block| block.id == MirBlockId(2))
        .expect("row body");
    block.statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(own_local),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                    ty: signature.output.element_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
            &LaneKernel {
                name: "group_prefix_row_pass_own_local",
                function: &function,
                signature: &signature,
                context: &context,
                domain: Some(1),
                rank: 2,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            None,
            &target,
            KernelTier::Unsafe,
            Determinism::Bounded,
            0,
            1,
        )
        .expect("a pass assigning its own local lowers on a GPU");
        radix_kir::validate(&program, &target).expect("the pass validates on GPU");
    }
}

#[test]
fn group_prefix_pass_that_reassigns_a_local_is_refused_on_a_gpu() {
    let mut types = TypeTable::new();
    let (mut function, signature, context) = group_prefix_counted_row_pass_fixture(&mut types, 0);
    // The pass reassigns a row local from its own cells. The row declares the
    // local before the pass, as a source `let` does.
    let acc_local = MirLocalId(5);
    function.locals.push(MirLocal {
        id: acc_local,
        name: None,
        ty: signature.output.element_ty,
        mutable: true,
        span: Span::default(),
    });
    let entry_id = function.blocks[0].id;
    function
        .blocks
        .iter_mut()
        .find(|block| block.id == entry_id)
        .expect("row body entry")
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(acc_local),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.0))),
                    ty: signature.output.element_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        });
    let block = function
        .blocks
        .iter_mut()
        .find(|block| block.id == MirBlockId(2))
        .expect("row body");
    block.statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(acc_local),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                    ty: signature.output.element_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    let error = super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_row_pass_reassigns",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::metal(),
        KernelTier::Unsafe,
        Determinism::Bounded,
        0,
        1,
    )
    .expect_err("a pass that reassigns a local is refused on the device");
    let LowerError::Unsupported { form, class } = &error else {
        panic!("unexpected {error:?}");
    };
    assert_eq!(
        form,
        "a thread group pass that reassigns a local of the body on the device"
    );
    assert_eq!(*class, RefusalClass::NotYet);
    // Cranelift keeps the serial pass, so the same body lowers there.
    super::super::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
        &LaneKernel {
            name: "group_prefix_row_pass_reassigns",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        None,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
        0,
        1,
    )
    .expect("the serial pass lowers on Cranelift");
}
