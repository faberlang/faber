//! The statements a grid reduction body may bind, and the extents its call reads.

use super::{alias_chain, binding_slot, conversion_output_cell, extents_are_the_sources};
use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::grid_reduce::GridCombine;
use crate::product_recipe::Slot;
use crate::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
use radix_kir::{Determinism, FoldOp, KernelTier, ScalarType, Target, VarId};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFilumCoordinate,
    MirFilumForm, MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
    MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue,
    MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};
use std::collections::BTreeMap;

fn temp(id: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Temp(MirTempId(id)),
        projections: Vec::new(),
    }
}

fn local(id: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections: Vec::new(),
    }
}

fn reduction_conversion_emission(
    op: MirReduceOp,
    store: bool,
    integer_source: bool,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_id = types.primitive(Primitive::Int);
    let vacuum_id = types.primitive(Primitive::Void);
    let source_id = if integer_source { i32_id } else { f32_id };
    let source = MirType::semantic(source_id);
    let i32 = MirType::semantic(i32_id);
    let i64 = MirType::semantic(i64_id);
    let vacuum = MirType::semantic(vacuum_id);
    let input_shape = types.intern_index(IndexExpr::Literal(5));
    let output_shape = types.intern_index(IndexExpr::Literal(1));
    let input_tensor = MirType::semantic(types.tensor_with_shape(source_id, input_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(i32_id, output_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let input = param(0, input_tensor, MirParamMode::Owned);
    let mut params = vec![input.clone()];
    let mut locals = vec![MirLocal {
        id: input.local,
        name: None,
        ty: input.ty,
        mutable: false,
        span,
    }];
    if store {
        let output = param(1, output_tensor, MirParamMode::MutRef);
        params.push(output.clone());
        locals.push(MirLocal {
            id: output.local,
            name: None,
            ty: output.ty,
            mutable: true,
            span,
        });
    }
    let reduce = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(2),
        term_binder_name: None,
        coordinates: vec![MirFilumCoordinate {
            local: MirLocalId(1),
            name: None,
        }],
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: MirLocalId(2),
        term_ty: source,
        group: None,
    };
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(0))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(reduce),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(5)),
                    MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                ],
                return_ty: i64,
            },
        },
        span,
    }];
    let (conversion_destination, return_ty, temps, terminator) = if store {
        (
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            vacuum,
            Vec::new(),
            MirTerminatorKind::Return(None),
        )
    } else {
        (
            MirPlace::temp(MirTempId(1)),
            i32,
            vec![MirTemp {
                id: MirTempId(1),
                ty: i32,
                span,
            }],
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
        )
    };
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(conversion_destination),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Cast,
                    source_ty: i64,
                    target_ty: i32,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Temp(MirTempId(0))],
                return_ty: i32,
            },
        },
        span,
    });
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64,
            span,
        }]
        .into_iter()
        .chain(temps)
        .collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: terminator,
                span,
            },
            span,
        }],
        return_ty,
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
            param(1, i64, MirParamMode::Owned),
            param(2, source, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: source,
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
        return_ty: source,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, element_count, source_local| {
        radix_mir::MirKernelResource {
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
        }
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            source,
            5,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            i32,
            1,
            store.then_some(MirLocalId(1)),
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: None,
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 4, 1),
        },
        types,
        helper,
    )
}

#[test]
fn grid_operands_follow_i32_arg_conversions_for_returns_and_output_cells() {
    for op in [MirReduceOp::ArgMax, MirReduceOp::ArgMin] {
        for store in [false, true] {
            let (emission, plan, types, helper) = reduction_conversion_emission(op, store, false);
            let context = MirValidationContext::new(&types);
            let functions = [emission.function.clone(), helper];
            let operands = super::grid_operands(&emission, &plan, &functions, &context)
                .unwrap_or_else(|error| panic!("{op:?}, store={store}: {error}"));
            assert_eq!(operands.op, op);
            assert_eq!(operands.out_index, super::OutOperand::Const(0));
            let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::I32)]);
            let spec = super::grid_spec(
                "arg",
                &operands,
                &elems,
                Determinism::Bounded,
                &Target::metal(),
            )
            .unwrap_or_else(|error| panic!("{op:?}, store={store}: {error}"));
            assert_eq!(spec.output_elem, ScalarType::I32);
            for (target, run_determinism) in [
                (Target::metal(), Determinism::Deterministic),
                (Target::cranelift(), Determinism::Bounded),
            ] {
                let programs = super::lower_grid_kernel(
                    "arg",
                    &operands,
                    &elems,
                    &target,
                    KernelTier::Default,
                    run_determinism,
                )
                .unwrap_or_else(|error| panic!("{op:?}, store={store}, {target:?}: {error}"));
                assert_eq!(programs.len(), 1);
                let values = if op == MirReduceOp::ArgMax {
                    [3.0, 1.0, 3.0, 2.0, 3.0]
                } else {
                    [4.0, 2.0, 5.0, 2.0, 9.0]
                };
                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&values))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 1))
                    .with_extent("b0", 0, values.len() as u64);
                run(&programs[0], &mut memory)
                    .unwrap_or_else(|error| panic!("{op:?}, store={store}, {target:?}: {error}"));
                let expected = if op == MirReduceOp::ArgMax { 0 } else { 1 };
                assert_eq!(
                    memory.buffer("b1").unwrap().i32s()[0],
                    expected,
                    "{op:?}, store={store}, {target:?}"
                );
            }
        }
    }
}

#[test]
fn an_integer_source_arg_reduction_lowers_and_runs() {
    for op in [MirReduceOp::ArgMax, MirReduceOp::ArgMin] {
        let (emission, plan, types, helper) = reduction_conversion_emission(op, true, true);
        let context = MirValidationContext::new(&types);
        let functions = [emission.function.clone(), helper];
        let operands = super::grid_operands(&emission, &plan, &functions, &context)
            .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        let elems = BTreeMap::from([(0, ScalarType::I32), (1, ScalarType::I32)]);
        let spec = super::grid_spec(
            "arg",
            &operands,
            &elems,
            Determinism::Bounded,
            &Target::metal(),
        )
        .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(spec.elem, ScalarType::I32);
        assert_eq!(spec.output_elem, ScalarType::I32);
        for (target, run_determinism) in [
            (Target::metal(), Determinism::Deterministic),
            (Target::cranelift(), Determinism::Bounded),
        ] {
            let programs = super::lower_grid_kernel(
                "arg",
                &operands,
                &elems,
                &target,
                KernelTier::Default,
                run_determinism,
            )
            .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error}"));
            assert_eq!(programs.len(), 1);
            let values = [3, 1, 3, 2, 3];
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_i32(&values))
                .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 1))
                .with_extent("b0", 0, values.len() as u64);
            run(&programs[0], &mut memory)
                .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error}"));
            // The first extremum: 3 at index 0 for the maximum, 1 at index 1
            // for the minimum.
            let expected = if op == MirReduceOp::ArgMax { 0 } else { 1 };
            assert_eq!(
                memory.buffer("b1").unwrap().i32s()[0],
                expected,
                "{op:?}, {target:?}"
            );
        }
    }
}

#[test]
fn a_plain_binding_alias_can_be_followed_to_the_reduction_result() {
    let result = temp(3);
    let aliases = BTreeMap::from([
        (Slot::Temp(MirTempId(4)), MirOperand::Temp(MirTempId(5))),
        (Slot::Temp(MirTempId(5)), MirOperand::Temp(MirTempId(3))),
    ]);
    let chain = alias_chain(&MirOperand::Temp(MirTempId(4)), &result, &aliases)
        .expect("the return conversion may pass through plain temp bindings");
    assert_eq!(
        chain,
        [Slot::Temp(MirTempId(4)), Slot::Temp(MirTempId(5))].into()
    );
    assert!(alias_chain(&MirOperand::Temp(MirTempId(8)), &result, &aliases).is_none());
    let cycle = BTreeMap::from([
        (Slot::Temp(MirTempId(4)), MirOperand::Temp(MirTempId(5))),
        (Slot::Temp(MirTempId(5)), MirOperand::Temp(MirTempId(4))),
    ]);
    assert!(alias_chain(&MirOperand::Temp(MirTempId(4)), &result, &cycle).is_none());
}

#[test]
fn a_converted_arg_result_may_write_one_output_cell_directly() {
    let output = Some(MirLocalId(9));
    let cell = |base| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(base)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };
    assert!(conversion_output_cell(&cell(9), output));
    assert!(!conversion_output_cell(&temp(3), output));
    assert!(!conversion_output_cell(&cell(8), output));
    assert!(!conversion_output_cell(&local(9), output));
    let nested = MirPlace {
        projections: vec![
            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
        ],
        ..cell(9)
    };
    assert!(!conversion_output_cell(&nested, output));
    assert!(!conversion_output_cell(&cell(9), None));
}

#[test]
fn a_constant_bound_to_a_temp_or_a_plain_local_is_a_binding() {
    let output = Some(MirLocalId(9));
    assert_eq!(
        binding_slot(&temp(3), output),
        Some(Slot::Temp(MirTempId(3)))
    );
    assert_eq!(
        binding_slot(&local(2), output),
        Some(Slot::Local(MirLocalId(2)))
    );
}

#[test]
fn a_constant_written_into_the_output_is_not_a_binding() {
    let output = Some(MirLocalId(9));
    // The whole output.
    assert_eq!(binding_slot(&local(9), output), None);
    // One element of the output (or of any tensor): real work, never dropped.
    let element = |base: u32| MirPlace {
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(1),
        ))],
        ..local(base)
    };
    assert_eq!(binding_slot(&element(9), output), None);
    assert_eq!(binding_slot(&element(2), output), None);
}

#[test]
fn a_call_extent_must_be_the_sources_own_axis() {
    let mut extents = BTreeMap::new();
    // t0 = extent(source = l1, axis 0); t1 = extent(l1, 1); t2 = extent(l5, 0).
    extents.insert(Slot::Temp(MirTempId(0)), (MirLocalId(1), 0));
    extents.insert(Slot::Temp(MirTempId(1)), (MirLocalId(1), 1));
    extents.insert(Slot::Temp(MirTempId(2)), (MirLocalId(5), 0));
    let read = |id: u32| MirOperand::Temp(MirTempId(id));
    let source = MirLocalId(1);
    let runtime = radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;
    let check = |operands: &[MirOperand]| {
        extents_are_the_sources(operands, &extents, source, 0, operands.len(), runtime)
    };
    assert!(check(&[read(0), read(1)]));
    // The axes swapped.
    assert!(!check(&[read(1), read(0)]));
    // Another tensor's extent.
    assert!(!check(&[read(2), read(1)]));
    // A temp nothing bound.
    assert!(!check(&[read(0), read(7)]));
    // A constant of a run-time shape.
    assert!(!check(&[
        read(0),
        MirOperand::Constant(MirConstant::Int(4))
    ]));
}

#[test]
fn a_literal_shape_passes_its_extents_as_constants_that_give_its_cell_count() {
    let extents = BTreeMap::new();
    let source = MirLocalId(1);
    let constant = |value: i64| MirOperand::Constant(MirConstant::Int(value.into()));
    let check = |operands: &[MirOperand], count: u64| {
        extents_are_the_sources(operands, &extents, source, 0, operands.len(), count)
    };
    assert!(check(&[constant(4), constant(8)], 32));
    assert!(!check(&[constant(4), constant(7)], 32));
    assert!(check(&[constant(0), constant(8)], 0));
    assert!(!check(
        &[constant(4), constant(8)],
        radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    ));
}

#[path = "reduce_tail_test.rs"]
mod reduce_tail_tests;

#[test]
fn only_arg_extrema_accept_a_plain_i32_coordinate_conversion() {
    let mut types = TypeTable::new();
    let int32 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let int64 = MirType::semantic(types.primitive(Primitive::Int));
    let context = radix_mir::MirValidationContext::new(&types);
    let conversion = |target_ty| MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: int64,
            target_ty,
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        args: vec![MirOperand::Temp(MirTempId(0))],
        return_ty: target_ty,
    };
    let i32_conversion = conversion(int32);
    assert!(super::is_i32_arg_conversion(
        radix_mir::MirReduceOp::ArgMax,
        false,
        int64,
        &i32_conversion,
        &context,
    ));
    assert!(super::is_i32_arg_conversion(
        radix_mir::MirReduceOp::ArgMin,
        false,
        int64,
        &i32_conversion,
        &context,
    ));
    assert!(!super::is_i32_arg_conversion(
        radix_mir::MirReduceOp::Max,
        false,
        int64,
        &i32_conversion,
        &context,
    ));
    assert!(!super::is_i32_arg_conversion(
        radix_mir::MirReduceOp::ArgMax,
        false,
        int64,
        &conversion(int64),
        &context,
    ));
}

/// A whole-body `d64` reduction that returns its result: the source is a
/// tensor of `d64` cells, the term is the element itself (`term_ty` is `d64`),
/// and the fold and the output hold the `i64` mantissa.
fn d64_reduction_emission(
    op: MirReduceOp,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    let mut types = TypeTable::new();
    let d64_id = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let i64_id = types.primitive(Primitive::Int);
    let d64 = MirType::semantic(d64_id);
    let i64 = MirType::semantic(i64_id);
    let input_shape = types.intern_index(IndexExpr::Literal(5));
    let input_tensor = MirType::semantic(types.tensor_with_shape(d64_id, input_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let input = param(0, input_tensor, MirParamMode::Owned);
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![input],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: input_tensor,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(temp(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(2),
                            term_binder_name: None,
                            coordinates: vec![MirFilumCoordinate {
                                local: MirLocalId(1),
                                name: None,
                            }],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: Some(0),
                            term_result: MirLocalId(2),
                            term_ty: d64,
                            group: None,
                        }),
                        args: vec![
                            MirOperand::Place(local(0)),
                            MirOperand::Constant(MirConstant::Int(5)),
                            MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                        ],
                        return_ty: i64,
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
        return_ty: i64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    // The identity term: one block returning its element parameter.
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(1, i64, MirParamMode::Owned),
            param(2, d64, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: d64,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(local(2)))),
                span,
            },
            span,
        }],
        return_ty: d64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, element_count, source_local| {
        radix_mir::MirKernelResource {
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
        }
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            d64,
            5,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            i64,
            1,
            None,
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: None,
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 4, 1),
        },
        types,
        helper,
    )
}

/// The operands and spec of a `d64` reduction, with both buffers typed as the
/// `i64` mantissa cells they are stored as.
fn d64_operands(op: MirReduceOp) -> (super::GridOperands, BTreeMap<u32, ScalarType>) {
    let (emission, plan, types, helper) = d64_reduction_emission(op);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let operands = super::grid_operands(&emission, &plan, &functions, &context)
        .unwrap_or_else(|error| panic!("{op:?}: {error}"));
    assert_eq!(operands.value, crate::lane::ReduceValue::D64);
    (
        operands,
        BTreeMap::from([(0, ScalarType::I64), (1, ScalarType::I64)]),
    )
}

#[test]
fn a_d64_grid_product_is_refused_by_name() {
    let (operands, elems) = d64_operands(MirReduceOp::Product);
    let error = super::grid_spec(
        "d64",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            crate::LowerError::NotYet {
                recipe: "a grid product over d64 elements"
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_d64_grid_sum_keeps_the_mantissa_split() {
    let (operands, elems) = d64_operands(MirReduceOp::Sum);
    let spec = super::grid_spec(
        "d64",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .unwrap_or_else(|error| panic!("a d64 sum: {error}"));
    assert_eq!(spec.op, FoldOp::Sum);
    assert_eq!(spec.elem, ScalarType::I64);
    assert_eq!(spec.output_elem, ScalarType::I64);
    assert_eq!(spec.value, crate::lane::ReduceValue::D64);
    assert_eq!(spec.combine, GridCombine::TwoStage);
    assert_eq!(spec.group, None);
}

#[test]
fn d64_grid_sum_uses_two_word_partials_and_a_faulting_final_epilogue() {
    let (operands, elems) = d64_operands(MirReduceOp::Sum);
    let programs = super::lower_grid_kernel(
        "d64",
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("lower a d64 sum on Metal: {error}"));
    let [program] = programs.as_slice() else {
        panic!("a d64 sum has one staged program");
    };
    assert_eq!(program.stages.len(), 2);
    for (name, elem) in [
        ("partials", radix_kir::Type::Scalar(ScalarType::I64)),
        ("partials_lo", radix_kir::Type::Scalar(ScalarType::U64)),
    ] {
        let partial = program
            .scratch
            .iter()
            .find(|scratch| scratch.name == name)
            .unwrap_or_else(|| panic!("missing {name} scratch"));
        assert_eq!(partial.elem, elem, "{name}");
    }
    let radix_kir::StageWork::Kernel(combine) = &program.stages[1].work else {
        panic!("the d64 sum's second stage is a combine kernel");
    };
    assert!(combine.faults_with_scratch(&program.scratch));
}

#[test]
fn a_d64_grid_arg_extremum_is_refused_by_name() {
    for op in [MirReduceOp::ArgMax, MirReduceOp::ArgMin] {
        let (operands, elems) = d64_operands(op);
        let error = super::grid_spec(
            "d64",
            &operands,
            &elems,
            Determinism::Bounded,
            &Target::metal(),
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                crate::LowerError::NotYet {
                    recipe: "an arg reduction over d64 elements"
                }
            ),
            "{op:?}: {error:?}"
        );
    }
}

#[test]
fn d64_grid_extrema_keep_the_mantissa_fold() {
    for (op, fold) in [
        (MirReduceOp::Max, FoldOp::Max),
        (MirReduceOp::Min, FoldOp::Min),
    ] {
        let (operands, elems) = d64_operands(op);
        let spec = super::grid_spec(
            "d64",
            &operands,
            &elems,
            Determinism::Bounded,
            &Target::metal(),
        )
        .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(spec.op, fold);
        assert_eq!(spec.elem, ScalarType::I64);
        assert_eq!(spec.output_elem, ScalarType::I64);
        assert_eq!(spec.value, crate::lane::ReduceValue::D64);
    }
}

#[test]
fn a_grouped_d64_grid_reduction_is_refused_by_name() {
    let group = || {
        Some(ScanGroup {
            axes: vec![KeyAxis {
                min: 0,
                extent: 3,
                coords: vec![VarId(KEY_VAR_BASE)],
                block: Vec::new(),
                value: radix_kir::build::expr::lit_int(ScalarType::I64, 0),
            }],
        })
    };
    let (operands, elems) = d64_operands(MirReduceOp::Sum);
    let mut grouped = operands.clone();
    grouped.group = group();
    let error = super::grid_spec(
        "d64",
        &grouped,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            crate::LowerError::NotYet {
                recipe: "a grouped grid reduction over d64 elements"
            }
        ),
        "{error:?}"
    );
    // The same grouped shape over plain numbers still lowers.
    grouped.group = group();
    grouped.value = crate::lane::ReduceValue::Number;
    super::grid_spec(
        "grouped",
        &grouped,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .unwrap_or_else(|error| panic!("a grouped sum of numbers: {error}"));
}

#[test]
fn grid_spec_selects_last_workgroup_only_for_bounded_ungrouped_gpu() {
    let (emission, plan, types, helper) =
        reduction_conversion_emission(MirReduceOp::ArgMax, true, false);
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let mut operands = super::grid_operands(&emission, &plan, &functions, &context)
        .unwrap_or_else(|error| panic!("operands: {error}"));
    operands.term = None;
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::I32)]);

    let metal_bounded = super::grid_spec(
        "bounded_metal",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .expect("bounded metal spec");
    assert_eq!(metal_bounded.combine, GridCombine::LastWorkgroup);
    // A future per-site contract chooses the defined two-stage combine without
    // changing the run-wide determinism used by the rest of the program.
    operands.ordered = true;
    let ordered = super::grid_spec(
        "ordered_metal",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .expect("ordered bounded metal spec");
    assert_eq!(ordered.combine, GridCombine::TwoStage);
    for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
        let [program] = super::lower_grid_kernel(
            "ordered_metal",
            &operands,
            &elems,
            &Target::metal(),
            tier,
            Determinism::Bounded,
        )
        .expect("lower ordered bounded metal")
        .try_into()
        .expect("one program");
        assert_eq!(program.stages.len(), 2);
        assert_eq!(program.stages[0].name(), "ordered_metal.partials");
        assert_eq!(program.stages[1].name(), "ordered_metal.combine");
    }
    operands.ordered = false;
    let [program] = super::lower_grid_kernel(
        "bounded_metal",
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lower bounded metal")
    .try_into()
    .expect("one program");
    assert_eq!(program.stages.len(), 1);
    assert_eq!(program.stages[0].name(), "bounded_metal.reduce");

    let metal_det = super::grid_spec(
        "det_metal",
        &operands,
        &elems,
        Determinism::Deterministic,
        &Target::metal(),
    )
    .expect("deterministic metal spec");
    assert_eq!(metal_det.combine, GridCombine::TwoStage);
    let [program] = super::lower_grid_kernel(
        "det_metal",
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("lower deterministic metal")
    .try_into()
    .expect("one program");
    assert_eq!(program.stages.len(), 2);
    assert_eq!(program.stages[0].name(), "det_metal.partials");
    assert_eq!(program.stages[1].name(), "det_metal.combine");

    let cpu_bounded = super::grid_spec(
        "bounded_cpu",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::cranelift(),
    )
    .expect("bounded cpu spec");
    assert_eq!(cpu_bounded.combine, GridCombine::TwoStage);
    let [program] = super::lower_grid_kernel(
        "bounded_cpu",
        &operands,
        &elems,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lower bounded cpu")
    .try_into()
    .expect("one program");
    assert_eq!(program.stages.len(), 2);
    assert_eq!(program.stages[0].name(), "bounded_cpu.partials");
    assert_eq!(program.stages[1].name(), "bounded_cpu.combine");

    let (d64_ops, d64_elems) = d64_operands(MirReduceOp::Sum);
    let mut grouped = d64_ops;
    grouped.term = None;
    grouped.value = crate::lane::ReduceValue::Number;
    grouped.group = Some(ScanGroup {
        axes: vec![KeyAxis {
            min: 0,
            extent: 3,
            coords: vec![VarId(KEY_VAR_BASE)],
            block: Vec::new(),
            value: radix_kir::build::expr::lit_int(ScalarType::I64, 0),
        }],
    });
    let grouped_metal = super::grid_spec(
        "grouped_metal",
        &grouped,
        &d64_elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .expect("grouped metal spec");
    assert_eq!(grouped_metal.combine, GridCombine::TwoStage);
    let [program] = super::lower_grid_kernel(
        "grouped_metal",
        &grouped,
        &d64_elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lower grouped metal")
    .try_into()
    .expect("one program");
    assert_eq!(program.stages.len(), 3);
    assert_eq!(program.stages[0].name(), "grouped_metal.init");
    assert_eq!(program.stages[1].name(), "grouped_metal.chunks");
    assert_eq!(program.stages[2].name(), "grouped_metal.combine");
}

/// A returned arg-extremum kernel over a literal 5-per-axis f32 source: the reduce's result is
/// the whole kernel result (`return`), with no store parameter, and the output carries
/// `output_cells` i32 cells. `function_return` selects the kernel's return type and
/// `reduce_payload` the ThreadReduce call's own payload type, both built in the fixture's own
/// type table.
#[derive(Clone, Copy)]
enum ResultPayload {
    /// The rank-matched coordinate tuple, plain or optional.
    CoordinateTuple { optional: bool },
    /// A one-element integer tuple, plain or optional: a coordinate arity mismatch.
    WrongArityTuple { optional: bool },
    /// A plain or optional integer scalar.
    Scalar { optional: bool },
}

fn returned_arg_extremum_emission(
    op: MirReduceOp,
    rank: u8,
    output_cells: u64,
    function_return: ResultPayload,
    reduce_payload: ResultPayload,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_id = types.primitive(Primitive::Int);
    let none = types.primitive(Primitive::None);
    let payload = |types: &mut TypeTable, returned: ResultPayload| match returned {
        ResultPayload::CoordinateTuple { .. } => {
            types.intern(radix_types::Type::Tuple(vec![i32_id, i32_id]))
        }
        ResultPayload::WrongArityTuple { .. } => {
            types.intern(radix_types::Type::Tuple(vec![i32_id]))
        }
        ResultPayload::Scalar { .. } => i32_id,
    };
    let ty = |types: &mut TypeTable, returned: ResultPayload| {
        let payload = payload(types, returned);
        match returned {
            ResultPayload::CoordinateTuple { optional: false }
            | ResultPayload::WrongArityTuple { optional: false }
            | ResultPayload::Scalar { optional: false } => MirType::semantic(payload),
            _ => MirType::semantic(types.intern(radix_types::Type::Union(vec![payload, none]))),
        }
    };
    let function_return = ty(&mut types, function_return);
    let reduce_return = ty(&mut types, reduce_payload);
    let source = MirType::semantic(f32_id);
    let i64 = MirType::semantic(i64_id);
    let span = radix_lexer::Span::default();
    let extent = types.intern_index(IndexExpr::Literal(5));
    let axes: Vec<_> = std::iter::repeat(extent).take(usize::from(rank)).collect();
    let axis = types.intern_index(IndexExpr::Tuple(axes));
    let input_tensor = MirType::semantic(types.tensor_with_shape(f32_id, axis));
    let count = 5_u64.pow(u32::from(rank));
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let input = param(0, input_tensor, MirParamMode::Owned);
    let reduce = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Grid,
        filum_binder: None,
        term_binder: MirLocalId(2),
        term_binder_name: None,
        coordinates: (0..usize::from(rank))
            .map(|axis| MirFilumCoordinate {
                local: MirLocalId(1 + axis as u32),
                name: None,
            })
            .collect(),
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: Some(0),
        term_result: MirLocalId(2),
        term_ty: source,
        group: None,
    };
    let mut call_args = vec![
        MirOperand::Place(local(0)),
        MirOperand::Constant(MirConstant::Int(5)),
    ];
    if rank > 1 {
        call_args.push(MirOperand::Constant(MirConstant::Int(5)));
    }
    call_args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
        1,
    ))));
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![input.clone()],
        locals: vec![MirLocal {
            id: input.local,
            name: None,
            ty: input.ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: reduce_return,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(temp(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(reduce),
                        args: call_args,
                        return_ty: reduce_return,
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
        return_ty: function_return,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    // The term returns its element: one coordinate parameter per axis, then the element.
    let helper_params: Vec<_> = (0..usize::from(rank))
        .map(|axis| param(1 + axis as u32, i64, MirParamMode::Owned))
        .chain(std::iter::once(param(
            1 + u32::from(rank),
            source,
            MirParamMode::Owned,
        )))
        .collect();
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: helper_params,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(local(
                    1 + u32::from(rank),
                )))),
                span,
            },
            span,
        }],
        return_ty: source,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, element_count, source_local| {
        radix_mir::MirKernelResource {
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
        }
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            source,
            count,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            MirType::semantic(i32_id),
            output_cells,
            None,
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank,
            group_shape: None,
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 4, 1),
        },
        types,
        helper,
    )
}

#[test]
fn a_rank2_arg_extremum_stores_row_major_coordinates_and_runs() {
    for op in [MirReduceOp::ArgMax, MirReduceOp::ArgMin] {
        // The plain tuple a FilumReduce call itself produces, and the optional coordinate tuple
        // a public rank-2 arg kernel declares: both spellings take the row-major form.
        for function_return in [
            ResultPayload::CoordinateTuple { optional: false },
            ResultPayload::CoordinateTuple { optional: true },
        ] {
            let reduce_payload = ResultPayload::CoordinateTuple { optional: false };
            let (emission, plan, types, helper) =
                returned_arg_extremum_emission(op, 2, 2, function_return, reduce_payload);
            let context = MirValidationContext::new(&types);
            let functions = [emission.function.clone(), helper];
            let operands = super::grid_operands(&emission, &plan, &functions, &context)
                .unwrap_or_else(|error| panic!("{op:?}: {error}"));
            assert_eq!(
                operands.arg_coords,
                crate::grid_reduce::ArgCoords::RowMajor { rank: 2 }
            );
            assert_eq!(operands.out_index, super::OutOperand::Const(0));
            let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::I32)]);
            let spec = super::grid_spec(
                "arg2",
                &operands,
                &elems,
                Determinism::Bounded,
                &Target::metal(),
            )
            .unwrap_or_else(|error| panic!("{op:?}: {error}"));
            assert_eq!(spec.output_elem, ScalarType::I32);
            // Metal, CUDA (NVPTX), AMD (AMDGCN) and the host all take the same
            // row-major coordinate-store form; only the printer differs.
            for (target, run_determinism) in [
                (Target::metal(), Determinism::Deterministic),
                (Target::nvptx_sm80(), Determinism::Deterministic),
                (Target::amdgcn_gfx942(), Determinism::Deterministic),
                (Target::cranelift(), Determinism::Bounded),
            ] {
                let programs = super::lower_grid_kernel(
                    "arg2",
                    &operands,
                    &elems,
                    &target,
                    KernelTier::Default,
                    run_determinism,
                )
                .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error}"));
                assert_eq!(programs.len(), 1);
                // The 5.0 tie sits at flat indices 1 and 5, that is (0, 1) and (1, 0); the lowest
                // flat winner gives the lowest row-major coordinate. The lone 0.0 minimum is (1, 1).
                let mut values = vec![1.0_f32; 25];
                values[1] = 5.0;
                values[5] = 5.0;
                values[6] = 0.0;
                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&values))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 2))
                    .with_extent("b0", 0, 5)
                    .with_extent("b0", 1, 5);
                run(&programs[0], &mut memory)
                    .unwrap_or_else(|error| panic!("{op:?}, {target:?}: {error}"));
                let expected = if op == MirReduceOp::ArgMax {
                    [0, 1]
                } else {
                    [1, 1]
                };
                assert_eq!(
                    memory.buffer("b1").unwrap().i32s(),
                    &expected[..],
                    "{op:?}, {target:?}"
                );
            }
        }
    }
}

#[test]
fn a_rank2_arg_extremum_refuses_results_its_layout_does_not_carry() {
    // A plain tuple of the wrong arity carries no rank-2 coordinate: refused by name.
    let (emission, plan, types, helper) = returned_arg_extremum_emission(
        MirReduceOp::ArgMax,
        2,
        1,
        ResultPayload::WrongArityTuple { optional: false },
        ResultPayload::WrongArityTuple { optional: false },
    );
    let context = MirValidationContext::new(&types);
    let error = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), helper],
        &context,
    )
    .expect_err("a wrong-arity tuple result must be refused");
    assert!(
        matches!(&error, crate::LowerError::NotYet { .. }),
        "unexpected refusal: {error}"
    );
    // An optional result whose payload is not a scalar or coordinate tuple is refused under the
    // result layout's own issue.
    let (emission, plan, types, helper) = returned_arg_extremum_emission(
        MirReduceOp::ArgMax,
        2,
        1,
        ResultPayload::WrongArityTuple { optional: true },
        ResultPayload::WrongArityTuple { optional: false },
    );
    let context = MirValidationContext::new(&types);
    let error = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), helper],
        &context,
    )
    .expect_err("an optional non-coordinate tuple result must be refused");
    assert!(
        error.to_string().contains("mir_optional_result_not_scalar"),
        "unexpected refusal: {error}"
    );
    // A rank-2 arg extremum cannot carry a scalar (optional or not): its winner is a pair.
    let (emission, plan, types, helper) = returned_arg_extremum_emission(
        MirReduceOp::ArgMax,
        2,
        1,
        ResultPayload::Scalar { optional: true },
        ResultPayload::Scalar { optional: false },
    );
    let context = MirValidationContext::new(&types);
    let error = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), helper],
        &context,
    )
    .expect_err("a rank-2 arg extremum with a scalar result must be refused");
    assert!(
        matches!(&error, crate::LowerError::NotYet { .. }),
        "unexpected refusal: {error}"
    );
}

/// The term shape of a boolean quantifier emission: the identity helper (the
/// fold runs over the source's own boolean cells), a boolean predicate helper
/// over an `f32` source (the `is finite` shape), or a helper returning an
/// `f32` constant (a non-boolean term).
#[derive(Clone, Copy)]
enum BoolTerm {
    Identity,
    Predicate,
    Float,
}

/// The emission of a whole-grid boolean quantifier over a `tensor<bool, [5]>`
/// source (or a `tensor<f32, [5]>` one for the predicate term) whose kernel
/// returns the scalar result, with the named term helper.
fn boolean_quantifier_emission(
    op: MirReduceOp,
    term: BoolTerm,
) -> (KernelEmission, CollectionKernelPlan, TypeTable, MirFunction) {
    let mut types = TypeTable::new();
    let bool_id = types.primitive(Primitive::Bool);
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i64_id = types.primitive(Primitive::Int);
    let b = MirType::semantic(bool_id);
    let i64 = MirType::semantic(i64_id);
    let input_shape = types.intern_index(IndexExpr::Literal(5));
    let input_id = match term {
        BoolTerm::Predicate => f32_id,
        BoolTerm::Identity | BoolTerm::Float => bool_id,
    };
    let input_tensor = MirType::semantic(types.tensor_with_shape(input_id, input_shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty, mode| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode,
        span,
    };
    let input = param(0, input_tensor, MirParamMode::Owned);
    let kernel = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![input],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: input_tensor,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: b,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(temp(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(2),
                            term_binder_name: None,
                            coordinates: vec![MirFilumCoordinate {
                                local: MirLocalId(1),
                                name: None,
                            }],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: Some(0),
                            term_result: MirLocalId(2),
                            term_ty: match term {
                                BoolTerm::Identity | BoolTerm::Predicate => b,
                                BoolTerm::Float => MirType::semantic(f32_id),
                            },
                            group: None,
                        }),
                        args: vec![
                            MirOperand::Place(local(0)),
                            MirOperand::Constant(MirConstant::Int(5)),
                            MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                        ],
                        return_ty: b,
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
        return_ty: b,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    // The term helper: one coordinate, then the element. The identity returns
    // its element; the predicate binds a boolean constant and returns it; the
    // float term binds a float constant.
    let (helper_temps, helper_statements, helper_return_ty, helper_result) = match term {
        BoolTerm::Identity => (Vec::new(), Vec::new(), b, MirOperand::Place(local(2))),
        BoolTerm::Predicate => (
            vec![MirTemp {
                id: MirTempId(0),
                ty: b,
                span,
            }],
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: temp(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                        ty: b,
                        span,
                    },
                },
                span,
            }],
            b,
            MirOperand::Temp(MirTempId(0)),
        ),
        BoolTerm::Float => (
            vec![MirTemp {
                id: MirTempId(0),
                ty: MirType::semantic(f32_id),
                span,
            }],
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: temp(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.5))),
                        ty: MirType::semantic(f32_id),
                        span,
                    },
                },
                span,
            }],
            MirType::semantic(f32_id),
            MirOperand::Temp(MirTempId(0)),
        ),
    };
    let element_ty = match term {
        BoolTerm::Predicate => MirType::semantic(f32_id),
        BoolTerm::Identity | BoolTerm::Float => b,
    };
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(1, i64, MirParamMode::Owned),
            param(2, element_ty, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: element_ty,
                mutable: false,
                span,
            },
        ],
        temps: helper_temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: helper_statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(helper_result)),
                span,
            },
            span,
        }],
        return_ty: helper_return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, element_count, source_local| {
        radix_mir::MirKernelResource {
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
        }
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            MirType::semantic(input_id),
            5,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            b,
            1,
            None,
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 1,
            group_shape: None,
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(op, 1, 1),
        },
        types,
        helper,
    )
}

/// The operands of a boolean quantifier emission over boolean cells.
fn boolean_quantifier_operands(
    op: MirReduceOp,
    term: BoolTerm,
) -> (Result<super::GridOperands, crate::LowerError>, TypeTable) {
    let (emission, plan, types, helper) = boolean_quantifier_emission(op, term);
    let context = MirValidationContext::new(&types);
    let operands = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), helper],
        &context,
    );
    (operands, types)
}

#[test]
fn a_grid_all_or_any_lowers_to_the_boolean_fold() {
    for (op, fold) in [
        (MirReduceOp::All, FoldOp::All),
        (MirReduceOp::Any, FoldOp::Any),
    ] {
        let (operands, _) = boolean_quantifier_operands(op, BoolTerm::Identity);
        let operands = operands.unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert!(operands.term.is_none(), "{op:?}: the identity folds itself");
        let elems = BTreeMap::from([(0, ScalarType::Bool), (1, ScalarType::Bool)]);
        let spec = super::grid_spec(
            "allany",
            &operands,
            &elems,
            Determinism::Bounded,
            &Target::cranelift(),
        )
        .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(spec.op, fold);
        assert_eq!(spec.elem, ScalarType::Bool);
        assert_eq!(spec.output_elem, ScalarType::Bool);
        assert!(spec.term.is_none());
        // The quantifier keeps the two-stage combine on a bounded GPU: the
        // single pass's boolean scratch and atomics are not implemented.
        assert_eq!(spec.combine, GridCombine::TwoStage);
    }
}

#[test]
fn a_grid_all_or_any_over_a_numeric_source_folds_its_boolean_term() {
    for (op, fold) in [
        (MirReduceOp::All, FoldOp::All),
        (MirReduceOp::Any, FoldOp::Any),
    ] {
        let (operands, _) = boolean_quantifier_operands(op, BoolTerm::Predicate);
        let operands = operands.unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert!(operands.term.is_some(), "{op:?}: the predicate computes");
        let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::Bool)]);
        let spec = super::grid_spec(
            "allany",
            &operands,
            &elems,
            Determinism::Bounded,
            &Target::cranelift(),
        )
        .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(spec.op, fold);
        assert_eq!(spec.elem, ScalarType::F32);
        assert_eq!(spec.output_elem, ScalarType::Bool);
        assert!(spec.term.is_some());
        assert_eq!(spec.combine, GridCombine::TwoStage);
    }
}

#[test]
fn a_grouped_grid_all_or_any_is_refused_by_name() {
    for op in [MirReduceOp::All, MirReduceOp::Any] {
        let (mut emission, mut plan, types, helper) =
            boolean_quantifier_emission(op, BoolTerm::Identity);
        let b = MirType::semantic(types.primitive(Primitive::Bool));
        let CollectionKernelPlan::GridReduce { group_shape, .. } = &mut plan else {
            unreachable!("the fixture's plan is a grid reduction")
        };
        *group_shape = Some(vec![3]);
        let MirStatementKind::RuntimeCall { call, .. } =
            &mut emission.function.blocks[0].statements[0].kind
        else {
            unreachable!("the fixture's one statement is the reduction call")
        };
        let MirIntrinsic::ThreadReduce(filum) = &mut call.intrinsic else {
            unreachable!("the fixture's call is a reduction")
        };
        filum.group = Some(MirFilumGroupOp {
            dimensions: vec![3],
            result_element_ty: b,
            keys: Vec::new(),
        });
        let context = MirValidationContext::new(&types);
        let error = super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), helper],
            &context,
        )
        .expect_err("a grouped grid all or any must be refused");
        assert!(
            matches!(
                error,
                crate::LowerError::NotYet {
                    recipe: "a grouped grid all or any",
                }
            ),
            "{op:?}: {error:?}"
        );
    }
}

#[test]
fn a_grid_all_or_any_with_a_non_boolean_term_is_refused_by_name() {
    for op in [MirReduceOp::All, MirReduceOp::Any] {
        let (operands, _) = boolean_quantifier_operands(op, BoolTerm::Float);
        let error = operands.expect_err("a non-boolean term must be refused");
        assert!(
            matches!(
                error,
                crate::LowerError::NotYet {
                    recipe: "a grid all or any whose term is not boolean",
                }
            ),
            "{op:?}: {error:?}"
        );
    }
}

#[test]
fn a_grid_all_or_any_over_non_boolean_elements_is_refused_by_name() {
    let (operands, _) = boolean_quantifier_operands(MirReduceOp::All, BoolTerm::Identity);
    let operands = operands.expect("the identity quantifier lowers");
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::Bool)]);
    let error = super::grid_spec(
        "allany",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::cranelift(),
    )
    .expect_err("a quantifier over non-boolean elements must be refused");
    assert!(
        matches!(
            error,
            crate::LowerError::NotYet {
                recipe: "a grid all or any over non-boolean elements",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_boolean_grid_reduction_stored_to_a_non_boolean_cell_is_refused_by_name() {
    let (operands, _) = boolean_quantifier_operands(MirReduceOp::All, BoolTerm::Identity);
    let operands = operands.expect("the identity quantifier lowers");
    let elems = BTreeMap::from([(0, ScalarType::Bool), (1, ScalarType::I64)]);
    let error = super::grid_spec(
        "allany",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::cranelift(),
    )
    .expect_err("a boolean fold into a non-boolean cell must be refused");
    assert!(
        matches!(
            error,
            crate::LowerError::NotYet {
                recipe: "a boolean grid reduction stored to a non-boolean cell",
            }
        ),
        "{error:?}"
    );
}

#[test]
fn a_boolean_grid_reduction_lowers_and_prints_on_metal() {
    let (operands, _) = boolean_quantifier_operands(MirReduceOp::All, BoolTerm::Identity);
    let operands = operands.expect("the identity quantifier lowers");
    let elems = BTreeMap::from([(0, ScalarType::Bool), (1, ScalarType::Bool)]);
    let spec = super::grid_spec(
        "allany",
        &operands,
        &elems,
        Determinism::Bounded,
        &Target::metal(),
    )
    .unwrap_or_else(|error| panic!("a boolean grid fold lowers on Metal: {error}"));
    assert_eq!(spec.op, FoldOp::All);
    assert_eq!(spec.elem, ScalarType::Bool);
    assert_eq!(spec.output_elem, ScalarType::Bool);
    // The quantifier keeps the two-stage combine: its boolean partials fold
    // with the quantifier's own law.
    assert_eq!(spec.combine, GridCombine::TwoStage);
    let [program] = super::lower_grid_kernel(
        "allany",
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("lower a boolean grid fold on Metal: {error}"))
    .try_into()
    .expect("one staged program");
    assert_eq!(program.stages.len(), 2);
    assert_eq!(program.stages[0].name(), "allany.partials");
    assert_eq!(program.stages[1].name(), "allany.combine");
    let partials = program
        .scratch
        .iter()
        .find(|scratch| scratch.name == "partials")
        .unwrap_or_else(|| panic!("missing partials scratch"));
    assert_eq!(partials.elem, radix_kir::Type::Scalar(ScalarType::Bool));
}

#[test]
fn source_extent_selection_checks_offset_count_and_identity() {
    let mut extents = BTreeMap::new();
    extents.insert(Slot::Temp(MirTempId(0)), (MirLocalId(1), 0));
    extents.insert(Slot::Temp(MirTempId(1)), (MirLocalId(1), 1));
    extents.insert(Slot::Temp(MirTempId(2)), (MirLocalId(1), 2));
    extents.insert(Slot::Temp(MirTempId(3)), (MirLocalId(2), 1));
    let read = |id| MirOperand::Temp(MirTempId(id));
    let check = |operands: &[MirOperand], base, n| {
        extents_are_the_sources(
            operands,
            &extents,
            MirLocalId(1),
            base,
            n,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        )
    };
    assert!(check(&[read(1), read(2)], 1, 2));
    assert!(!check(&[read(0), read(1)], 1, 2));
    assert!(!check(&[read(3), read(2)], 1, 2));
    assert!(!check(&[read(1)], 1, 2));
    assert!(!check(&[read(1), read(2)], u32::MAX, 2));
}

#[test]
fn a_literal_product_cannot_rescue_an_overflowing_axis_range() {
    let extents = BTreeMap::new();
    let source = MirLocalId(1);
    let constant = |value: i64| MirOperand::Constant(MirConstant::Int(value));
    let check = |operands: &[MirOperand], base: u32, count: u64| {
        extents_are_the_sources(operands, &extents, source, base, operands.len(), count)
    };
    // The constants multiply to `count`, but the second axis overflows `u32`.
    assert!(!check(&[constant(4), constant(8)], u32::MAX, 32));
    // The same operands at a representable base still describe the source.
    assert!(check(&[constant(4), constant(8)], 1, 32));
}

#[test]
fn an_unrepresentable_literal_extent_is_not_the_source_shape() {
    let extents = BTreeMap::new();
    let source = MirLocalId(1);
    let constant = |value: i64| MirOperand::Constant(MirConstant::Int(value));
    let check = |operands: &[MirOperand], count: u64| {
        extents_are_the_sources(operands, &extents, source, 0, operands.len(), count)
    };
    // A negative extent is not a cell count.
    assert!(!check(&[constant(-4), constant(8)], 32));
    // The product overflows `u64`, so no count can match it.
    assert!(!check(&[constant(i64::MAX), constant(i64::MAX)], 1));
}

#[test]
fn metal_float_grid_sum_lowers_through_parallel_multi_workgroup_pipeline() {
    let (mut emission, plan, types, helper) =
        reduction_conversion_emission(MirReduceOp::Sum, true, false);
    let f32_ty = helper.return_ty;
    emission.function.temps[0].ty = f32_ty;
    let block = &mut emission.function.blocks[0];
    let MirStatementKind::RuntimeCall { call, .. } = &mut block.statements[0].kind else {
        panic!("reduction")
    };
    call.return_ty = f32_ty;
    block.statements[1].kind = MirStatementKind::Assign {
        place: MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        },
        value: MirValue {
            id: MirValueId(1),
            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
            ty: f32_ty,
            span: radix_lexer::Span::default(),
        },
    };
    let context = MirValidationContext::new(&types);
    let functions = [emission.function.clone(), helper];
    let operands = super::grid_operands(&emission, &plan, &functions, &context).unwrap();
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    let target = Target::metal();
    let mut values = vec![1.0; 2048];
    values[0] = 1.0e8;
    values[2047] = -1.0e8;
    let want = radix_kir::fold::defined_grid_fold(
        FoldOp::Sum,
        &values,
        crate::grid_reduce::GRID_FOLD_PARTIALS,
        8,
    )
    .unwrap();
    assert_eq!(want, 2032.0);

    for (determinism, expected_stages) in
        [(Determinism::Bounded, 1), (Determinism::Deterministic, 2)]
    {
        let [program] = super::lower_grid_kernel(
            "sum",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            determinism,
        )
        .unwrap()
        .try_into()
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(program.stages.len(), expected_stages, "{determinism:?}");
        for stage in &program.stages {
            let kernel = stage.kernel().expect("kernel stage");
            for stmt in &kernel.body {
                if let radix_kir::ir::Stmt::Fold(fold) = stmt {
                    assert!(
                        matches!(
                            fold.order,
                            radix_kir::fold::FoldOrder::Defined {
                                partials: crate::grid_reduce::GRID_FOLD_PARTIALS,
                                ..
                            }
                        ),
                        "expected parallel 256-partial fold on Metal, got {:?}",
                        fold.order
                    );
                }
            }
        }
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&values))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
            .with_extent("b0", 0, 2048);
        run(&program, &mut memory).unwrap();
        assert_eq!(
            memory.buffer("b1").unwrap().f32s()[0].to_bits(),
            want.to_bits(),
            "{determinism:?}"
        );
    }
}

#[test]
fn coordinate_key_recognizes_only_an_exact_copy_of_the_returned_axis() {
    let (_, _, _, mut key) = reduction_conversion_emission(MirReduceOp::Sum, false, true);
    let ty = key.return_ty;
    let span = key.span;
    assert_eq!(super::coordinate_key_axis(&key), Some(1));
    let copy = MirStatement {
        kind: MirStatementKind::Assign {
            place: temp(0),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(local(2))),
                ty,
                span,
            },
        },
        span,
    };
    key.temps.push(MirTemp {
        id: MirTempId(0),
        ty,
        span,
    });
    key.blocks[0].statements.push(copy.clone());
    // The assignment must be the only statement and its temp must be returned.
    assert_eq!(super::coordinate_key_axis(&key), None);
    key.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
    assert_eq!(super::coordinate_key_axis(&key), Some(1));
    key.blocks[0].statements.push(copy);
    assert_eq!(super::coordinate_key_axis(&key), None);
    key.blocks[0].statements.pop();
    key.temps[0].ty = key.params[0].ty;
    assert_eq!(super::coordinate_key_axis(&key), None);
    key.temps[0].ty = ty;
    let MirStatementKind::Assign { value, .. } = &mut key.blocks[0].statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0)));
    assert_eq!(super::coordinate_key_axis(&key), None);
}

#[test]
fn quotient_key_follows_only_an_exact_same_typed_coordinate_copy() {
    let (_, _, _, base) = reduction_conversion_emission(MirReduceOp::Sum, false, true);
    let ty = base.params[1].ty;
    let other_ty = base.params[0].ty;
    let span = base.span;
    let make_fn =
        |statements: Vec<MirStatement>, temps: Vec<MirTemp>, returned: MirOperand| -> MirFunction {
            let mut func = base.clone();
            func.params = vec![base.params[1].clone()];
            func.params[0].local = MirLocalId(0);
            func.return_ty = ty;
            func.temps = temps;
            func.blocks = vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(returned)),
                    span,
                },
                span,
            }];
            func
        };
    let assign_stmt = |id: u32, dest: MirPlace, kind: MirValueKind, val_ty: MirType| MirStatement {
        kind: MirStatementKind::Assign {
            place: dest,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty: val_ty,
                span,
            },
        },
        span,
    };
    let copy_stmt = |dest: MirPlace, src: MirOperand, val_ty: MirType| {
        assign_stmt(0, dest, MirValueKind::Operand(src), val_ty)
    };
    let div_stmt = |lhs: MirOperand, divisor: i64| {
        assign_stmt(
            1,
            temp(1),
            MirValueKind::Binary {
                op: radix_mir::MirBinOp::Div,
                lhs,
                rhs: MirOperand::Constant(MirConstant::Int(divisor)),
            },
            ty,
        )
    };
    let t0 = MirTemp {
        id: MirTempId(0),
        ty,
        span,
    };
    let t1 = MirTemp {
        id: MirTempId(1),
        ty,
        span,
    };

    // Direct coordinate read remains accepted when bounded.
    let direct = make_fn(
        vec![div_stmt(MirOperand::Place(local(0)), 3)],
        vec![t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&direct, 1, Some(&[6]), 2), Some((0, 3)));
    assert_eq!(super::quotient_key(&direct, 1, Some(&[6]), 1), None);

    // Single exact same-typed identity copy into temp is accepted when bounded.
    let copied = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            div_stmt(MirOperand::Temp(MirTempId(0)), 3),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&copied, 1, Some(&[6]), 2), Some((0, 3)));
    // Out-of-bounds quotient stays refused even with an exact copy.
    assert_eq!(super::quotient_key(&copied, 1, Some(&[6]), 1), None);
    let copied_unbounded = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            div_stmt(MirOperand::Temp(MirTempId(0)), 2),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(
        super::quotient_key(&copied_unbounded, 1, Some(&[6]), 2),
        None
    );

    // Two copies before division stay refused.
    let double_copy = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            copy_stmt(temp(2), MirOperand::Temp(MirTempId(0)), ty),
            div_stmt(MirOperand::Temp(MirTempId(2)), 3),
        ],
        vec![
            t0.clone(),
            t1.clone(),
            MirTemp {
                id: MirTempId(2),
                ty,
                span,
            },
        ],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&double_copy, 1, Some(&[6]), 2), None);

    // Mismatched temp slot type or value type stays refused.
    let bad_slot_ty = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            div_stmt(MirOperand::Temp(MirTempId(0)), 3),
        ],
        vec![
            MirTemp {
                id: MirTempId(0),
                ty: other_ty,
                span,
            },
            t1.clone(),
        ],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&bad_slot_ty, 1, Some(&[6]), 2), None);

    let bad_val_ty = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), other_ty),
            div_stmt(MirOperand::Temp(MirTempId(0)), 3),
        ],
        vec![
            MirTemp {
                id: MirTempId(0),
                ty: other_ty,
                span,
            },
            t1.clone(),
        ],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&bad_val_ty, 1, Some(&[6]), 2), None);

    // Copy from a constant or copy into a local stays refused.
    let const_copy = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Constant(MirConstant::Int(0)), ty),
            div_stmt(MirOperand::Temp(MirTempId(0)), 3),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&const_copy, 1, Some(&[6]), 2), None);

    let local_copy = make_fn(
        vec![
            copy_stmt(local(1), MirOperand::Place(local(0)), ty),
            div_stmt(MirOperand::Place(local(1)), 3),
        ],
        vec![t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&local_copy, 1, Some(&[6]), 2), None);

    // Extraneous copy not read by the division stays refused.
    let unrelated_copy = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            div_stmt(MirOperand::Place(local(0)), 3),
        ],
        vec![t0, t1],
        MirOperand::Temp(MirTempId(1)),
    );
    assert_eq!(super::quotient_key(&unrelated_copy, 1, Some(&[6]), 2), None);
}

#[test]
fn remainder_key_follows_only_an_exact_same_typed_coordinate_copy() {
    let (_, _, _, base) = reduction_conversion_emission(MirReduceOp::Sum, false, true);
    let ty = base.params[1].ty;
    let other_ty = base.params[0].ty;
    let span = base.span;
    let make_fn =
        |statements: Vec<MirStatement>, temps: Vec<MirTemp>, returned: MirOperand| -> MirFunction {
            let mut func = base.clone();
            func.params = vec![base.params[1].clone()];
            func.params[0].local = MirLocalId(0);
            func.return_ty = ty;
            func.temps = temps;
            func.blocks = vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(returned)),
                    span,
                },
                span,
            }];
            func
        };
    let assign_stmt = |id: u32, dest: MirPlace, kind: MirValueKind, val_ty: MirType| MirStatement {
        kind: MirStatementKind::Assign {
            place: dest,
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty: val_ty,
                span,
            },
        },
        span,
    };
    let copy_stmt = |dest: MirPlace, src: MirOperand, val_ty: MirType| {
        assign_stmt(0, dest, MirValueKind::Operand(src), val_ty)
    };
    let mod_stmt = |lhs: MirOperand, modulus: i64| {
        assign_stmt(
            1,
            temp(1),
            MirValueKind::Binary {
                op: radix_mir::MirBinOp::Mod,
                lhs,
                rhs: MirOperand::Constant(MirConstant::Int(modulus)),
            },
            ty,
        )
    };
    let add_stmt = |lhs: MirOperand, offset: i64| {
        assign_stmt(
            2,
            temp(2),
            MirValueKind::Binary {
                op: radix_mir::MirBinOp::Add,
                lhs,
                rhs: MirOperand::Constant(MirConstant::Int(offset)),
            },
            ty,
        )
    };
    let t0 = MirTemp {
        id: MirTempId(0),
        ty,
        span,
    };
    let t1 = MirTemp {
        id: MirTempId(1),
        ty,
        span,
    };
    let t2 = MirTemp {
        id: MirTempId(2),
        ty,
        span,
    };

    // Direct remainder remains accepted.
    let direct = make_fn(
        vec![mod_stmt(MirOperand::Place(local(0)), 2)],
        vec![t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    let key = crate::scan::remainder_key(&direct, 1);
    assert_eq!(
        key.as_ref().map(|k| (k.axis, k.modulus, k.offset)),
        Some((0, 2, 0))
    );

    // Single exact same-typed identity copy before Mod is accepted.
    let copied = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            mod_stmt(MirOperand::Temp(MirTempId(0)), 2),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    let key = crate::scan::remainder_key(&copied, 1);
    assert_eq!(
        key.as_ref().map(|k| (k.axis, k.modulus, k.offset)),
        Some((0, 2, 0))
    );

    // Single exact same-typed identity copy before Mod + offset is recognized.
    let copied_offset = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            mod_stmt(MirOperand::Temp(MirTempId(0)), 2),
            add_stmt(MirOperand::Temp(MirTempId(1)), 1),
        ],
        vec![t0.clone(), t1.clone(), t2],
        MirOperand::Temp(MirTempId(2)),
    );
    let key = crate::scan::remainder_key(&copied_offset, 1);
    assert_eq!(
        key.as_ref().map(|k| (k.axis, k.modulus, k.offset)),
        Some((0, 2, 1))
    );

    // Mismatched temp type, extraneous copy, constant copy, double mod, or zero modulus stay refused.
    let bad_slot_ty = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            mod_stmt(MirOperand::Temp(MirTempId(0)), 2),
        ],
        vec![
            MirTemp {
                id: MirTempId(0),
                ty: other_ty,
                span,
            },
            t1.clone(),
        ],
        MirOperand::Temp(MirTempId(1)),
    );
    assert!(crate::scan::remainder_key(&bad_slot_ty, 1).is_none());

    let unrelated_copy = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            mod_stmt(MirOperand::Place(local(0)), 2),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert!(crate::scan::remainder_key(&unrelated_copy, 1).is_none());

    let const_copy = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Constant(MirConstant::Int(0)), ty),
            mod_stmt(MirOperand::Temp(MirTempId(0)), 2),
        ],
        vec![t0.clone(), t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert!(crate::scan::remainder_key(&const_copy, 1).is_none());

    let double_mod = make_fn(
        vec![
            mod_stmt(MirOperand::Place(local(0)), 3),
            mod_stmt(MirOperand::Temp(MirTempId(1)), 2),
        ],
        vec![t1.clone()],
        MirOperand::Temp(MirTempId(1)),
    );
    assert!(crate::scan::remainder_key(&double_mod, 1).is_none());

    let zero_mod = make_fn(
        vec![
            copy_stmt(temp(0), MirOperand::Place(local(0)), ty),
            mod_stmt(MirOperand::Temp(MirTempId(0)), 0),
        ],
        vec![t0, t1],
        MirOperand::Temp(MirTempId(1)),
    );
    assert!(crate::scan::remainder_key(&zero_mod, 1).is_none());
}

#[test]
fn retained_prefix_proves_only_exact_nonempty_contiguous_rows() {
    let (emission, plan, types, mut first, _) = grouped_coordinate_key_emission(2);
    let MirStatementKind::Assign { value, .. } = &mut first.blocks[0].statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(local(1)));
    let context = MirValidationContext::new(&types);
    let operands = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), first.clone()],
        &context,
    )
    .unwrap();
    assert_eq!(
        operands.retained_prefix,
        Some(super::RetainedPrefix {
            dims: vec![2, 3],
            retained: 1,
            rows: 2,
            width: 3
        })
    );

    let MirStatementKind::RuntimeCall { call, .. } =
        &emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic else {
        unreachable!()
    };
    let mut group = reduce.group.clone().unwrap();
    let keys = vec![MirOperand::Constant(MirConstant::Function(first.id))];
    assert!(super::retained_prefix(&[2, 3], &group, &keys, &[first.clone()]).is_some());
    for dims in [
        vec![0, 3],
        vec![2, 0],
        vec![2, u64::MAX],
        vec![3, 3],
        vec![2],
    ] {
        assert!(
            super::retained_prefix(&dims, &group, &keys, &[first.clone()]).is_none(),
            "{dims:?}"
        );
    }
    group.dimensions[0] = 3;
    assert!(super::retained_prefix(&[2, 3], &group, &keys, &[first.clone()]).is_none());
    group.dimensions[0] = 2;
    group.keys[0].captures = 1;
    assert!(super::retained_prefix(&[2, 3], &group, &keys, &[first.clone()]).is_none());
    group.keys[0].captures = 0;
    let mut second = first.clone();
    let MirStatementKind::Assign { value, .. } = &mut second.blocks[0].statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(local(2)));
    assert!(super::retained_prefix(&[2, 3], &group, &keys, &[second.clone()]).is_none());
    second.id = MirFunctionId(2);
    let mut computed = first.clone();
    let extra = computed.blocks[0].statements[0].clone();
    computed.blocks[0].statements.push(extra);
    assert!(super::retained_prefix(&[2, 3], &group, &keys, &[computed]).is_none());
    first.params.push(first.params[0].clone());
    second.params.push(second.params[0].clone());
    let proof = super::retained_prefix(&[2, 3, 4], &group, &keys, &[first.clone()]).unwrap();
    assert_eq!((proof.rows, proof.width), (2, 12));
    group.dimensions.push(3);
    group.keys.push(group.keys[0].clone());
    let two_keys = vec![
        keys[0].clone(),
        MirOperand::Constant(MirConstant::Function(second.id)),
    ];
    let proof = super::retained_prefix(
        &[2, 3, 4],
        &group,
        &two_keys,
        &[first.clone(), second.clone()],
    )
    .unwrap();
    assert_eq!((proof.rows, proof.width), (6, 4));
    group.dimensions = vec![u64::MAX, 3];
    assert!(
        super::retained_prefix(
            &[u64::MAX, 3, 4],
            &group,
            &two_keys,
            &[first.clone(), second.clone()]
        )
        .is_none()
    );
    group.dimensions = vec![2, 3];
    assert!(
        super::retained_prefix(
            &[2, 3, 4],
            &group,
            &[two_keys[1].clone(), two_keys[0].clone()],
            &[first.clone(), second]
        )
        .is_none()
    );
    assert!(
        super::retained_prefix(
            &[2, 3, 4],
            &group,
            &[two_keys[0].clone(), two_keys[0].clone()],
            &[first]
        )
        .is_none()
    );
}

/// A 2D grouped grid sum whose key helper takes the two coordinate params and
/// returns the second coordinate through one identity copy into a temp.
fn grouped_coordinate_key_emission(
    bucket_extent: u64,
) -> (
    KernelEmission,
    CollectionKernelPlan,
    TypeTable,
    MirFunction,
    MirType,
) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_id = types.primitive(Primitive::Int);
    let f32_ty = MirType::semantic(f32_id);
    let i32_ty = MirType::semantic(i32_id);
    let i64 = MirType::semantic(i64_id);
    let d0 = types.intern_index(IndexExpr::Literal(2));
    let d1 = types.intern_index(IndexExpr::Literal(3));
    let input_shape = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    let output_shape = types.intern_index(IndexExpr::Literal(bucket_extent));
    let input_tensor = MirType::semantic(types.tensor_with_shape(f32_id, input_shape));
    let output_tensor = MirType::semantic(types.tensor_with_shape(f32_id, output_shape));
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
        params: vec![param(0, input_tensor, MirParamMode::Owned)],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: input_tensor,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: output_tensor,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(temp(0)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op: MirReduceOp::Sum,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(3),
                            term_binder_name: None,
                            coordinates: vec![
                                MirFilumCoordinate {
                                    local: MirLocalId(1),
                                    name: None,
                                },
                                MirFilumCoordinate {
                                    local: MirLocalId(2),
                                    name: None,
                                },
                            ],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: None,
                            term_result: MirLocalId(3),
                            term_ty: f32_ty,
                            group: Some(MirFilumGroupOp {
                                dimensions: vec![bucket_extent],
                                result_element_ty: f32_ty,
                                keys: vec![radix_mir::MirFilumGroupKey {
                                    captures: 0,
                                    key_ty: i64,
                                }],
                            }),
                        }),
                        args: vec![
                            MirOperand::Place(local(0)),
                            MirOperand::Constant(MirConstant::Int(2)),
                            MirOperand::Constant(MirConstant::Int(3)),
                            MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                        ],
                        return_ty: output_tensor,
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
        return_ty: output_tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let key = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            param(1, i64, MirParamMode::Owned),
            param(2, i64, MirParamMode::Owned),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: i64,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: i64,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: temp(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(local(2))),
                        ty: i64,
                        span,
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
        return_ty: i64,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, element_count, source_local| {
        radix_mir::MirKernelResource {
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
        }
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            f32_ty,
            6,
            Some(MirLocalId(0)),
        ),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            f32_ty,
            bucket_extent,
            None,
        ),
        extra_inputs: Vec::new(),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (
        KernelEmission {
            function: kernel,
            signature,
            types: None,
        },
        CollectionKernelPlan::GridReduce {
            source_resource: Some(0),
            virtual_extents: None,
            result_presence: None,
            rank: 2,
            group_shape: Some(vec![bucket_extent]),
            workgroup: 256,
            partials_cap: 1024,
            partial_layout: crate::kernel_plan::GridReducePartialLayout::for_op(
                MirReduceOp::Sum,
                4,
                2,
            ),
        },
        types,
        key,
        i32_ty,
    )
}

#[test]
fn grouped_grid_reduction_follows_an_identity_coordinate_copy() {
    let assert_refused = |label: &str, result: Result<super::GridOperands, crate::LowerError>| {
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("{label}: expected refusal"),
        };
        assert!(
            matches!(
                error,
                crate::LowerError::NotYet {
                    recipe: "a grouped grid reduction whose key is not proven to land in its bucket",
                }
            ),
            "{label}: {error:?}"
        );
    };

    // Concrete axis 1 extent (3) fits bucket extent 3: accepted with coords[1].
    let (emission, plan, types, key, i32_ty) = grouped_coordinate_key_emission(3);
    let context = MirValidationContext::new(&types);
    let operands = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), key.clone()],
        &context,
    )
    .unwrap_or_else(|error| panic!("fitting bucket extent: {error}"));
    let group = operands.group.expect("grouped operands");
    assert_eq!(group.axes.len(), 1);
    let axis = &group.axes[0];
    assert_eq!(axis.min, 0);
    assert_eq!(axis.extent, 3);
    assert!(axis.block.is_empty());
    assert_eq!(
        axis.coords,
        vec![VarId(KEY_VAR_BASE), VarId(KEY_VAR_BASE + 1)]
    );
    assert_eq!(
        axis.value,
        radix_kir::build::expr::convert(radix_kir::ir::Expr::Var(axis.coords[1]), ScalarType::I64)
    );

    // Concrete axis 1 extent (3) exceeds bucket extent 2: refused.
    let (narrow_emission, narrow_plan, narrow_types, narrow_key, _) =
        grouped_coordinate_key_emission(2);
    let narrow_context = MirValidationContext::new(&narrow_types);
    assert_refused(
        "bucket narrower than source axis",
        super::grid_operands(
            &narrow_emission,
            &narrow_plan,
            &[narrow_emission.function.clone(), narrow_key],
            &narrow_context,
        ),
    );

    // Projected destination place: refused.
    let mut projected = key.clone();
    let MirStatementKind::Assign { place, .. } = &mut projected.blocks[0].statements[0].kind else {
        unreachable!()
    };
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        )));
    assert_refused(
        "projected destination place",
        super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), projected],
            &context,
        ),
    );

    // Non-temp destination place: refused.
    let mut non_temp = key.clone();
    non_temp.locals.push(MirLocal {
        id: MirLocalId(3),
        name: None,
        ty: key.return_ty,
        mutable: true,
        span: key.span,
    });
    let MirStatementKind::Assign { place, .. } = &mut non_temp.blocks[0].statements[0].kind else {
        unreachable!()
    };
    *place = local(3);
    assert_refused(
        "non-temp destination place",
        super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), non_temp],
            &context,
        ),
    );

    // Value type differs from return_ty (even when temp slot matches value.ty): refused.
    let mut mismatched_value = key.clone();
    mismatched_value.temps[0].ty = i32_ty;
    let MirStatementKind::Assign { value, .. } = &mut mismatched_value.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    value.ty = i32_ty;
    assert_refused(
        "value.ty != return_ty",
        super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), mismatched_value],
            &context,
        ),
    );

    // Coordinate param type differs from return_ty (copy/temp/value still match return_ty): refused.
    let mut mismatched_param = key;
    mismatched_param.params[1].ty = i32_ty;
    mismatched_param.locals[1].ty = i32_ty;
    assert_refused(
        "coordinate param ty != return_ty",
        super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), mismatched_param],
            &context,
        ),
    );
}

#[test]
fn computed_grouped_sum_preserves_coordinate_proof_and_existing_refusals() {
    let (mut emission, plan, types, key, _) = grouped_coordinate_key_emission(3);
    let span = emission.function.span;
    let f32_ty = emission.signature.input.element_ty;
    let i64_ty = key.return_ty;
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let term_helper = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![param(0, i64_ty), param(1, i64_ty), param(2, f32_ty)],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: f32_ty,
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
                kind: MirStatementKind::Assign {
                    place: temp(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Mul,
                            lhs: MirOperand::Place(local(2)),
                            rhs: MirOperand::Place(local(2)),
                        },
                        ty: f32_ty,
                        span,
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
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.term_captures = Some(0);
    call.args.insert(
        3,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
    );

    let context = MirValidationContext::new(&types);
    let functions = vec![emission.function.clone(), key.clone(), term_helper.clone()];
    let operands = super::grid_operands(&emission, &plan, &functions, &context)
        .unwrap_or_else(|error| panic!("returned computed sum coordinate key: {error}"));
    assert!(operands.term.is_some());
    assert!(!operands.cpu_only_group_key);
    assert!(!operands.cpu_only_group_copy);
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    for target in [Target::cranelift(), Target::metal()] {
        let [program] = super::lower_grid_kernel(
            "sum_squares",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", target.id))
        .try_into()
        .unwrap();
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));
    }

    // A returned prefix key admits the row stage; losing that proof keeps the
    // existing staged program. Both are validated on the qualified targets.
    let (mut row_emission, row_plan, row_types, mut row_key, _) =
        grouped_coordinate_key_emission(2);
    let MirStatementKind::Assign { value, .. } = &mut row_key.blocks[0].statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(local(1)));
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut row_emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.term_captures = Some(0);
    call.args.insert(
        3,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
    );
    let row_context = MirValidationContext::new(&row_types);
    let row_functions = vec![row_emission.function.clone(), row_key, term_helper.clone()];
    let row_operands =
        super::grid_operands(&row_emission, &row_plan, &row_functions, &row_context).unwrap();
    assert!(row_operands.retained_prefix.is_some());
    for target in [Target::cranelift(), Target::metal()] {
        let lower = |operands: &super::GridOperands| {
            super::lower_grid_kernel(
                "row_sum",
                operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap()
            .remove(0)
        };
        let program = lower(&row_operands);
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(program.stages.len(), 1);
        assert_eq!(program.stages[0].name(), "row_sum.rows");
        assert!(program.scratch.is_empty());
        let mut staged = row_operands.clone();
        staged.retained_prefix = None;
        let program = lower(&staged);
        radix_kir::validate(&program, &target).unwrap();
        assert_eq!(program.stages.len(), 3);
        assert_eq!(program.stages[1].name(), "row_sum.chunks");
    }

    // Quotient key remains refused for computed sums.
    let mut quot_key = key.clone();
    let MirStatementKind::Assign { value, .. } = &mut quot_key.blocks[0].statements[0].kind else {
        unreachable!()
    };
    value.kind = MirValueKind::Binary {
        op: radix_mir::MirBinOp::Div,
        lhs: MirOperand::Place(local(2)),
        rhs: MirOperand::Constant(MirConstant::Int(1)),
    };
    assert!(matches!(
        super::grid_operands(
            &emission,
            &plan,
            &[emission.function.clone(), quot_key, term_helper.clone()],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grouped grid reduction whose key is not proven to land in its bucket",
        })
    ));

    // Product with a coordinate key remains refused.
    let mut prod_emission = emission.clone();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut prod_emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.op = MirReduceOp::Product;
    assert!(matches!(
        super::grid_operands(
            &prod_emission,
            &plan,
            &[
                prod_emission.function.clone(),
                key.clone(),
                term_helper.clone()
            ],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grouped grid reduction whose key is not proven to land in its bucket",
        })
    ));

    // Copy-into with a computed term remains refused for coordinate keys.
    let mut copy_emission = emission.clone();
    let output_ty = copy_emission.function.return_ty;
    copy_emission.function.params.push(MirParam {
        local: MirLocalId(9),
        name: None,
        ty: output_ty,
        mode: MirParamMode::MutRef,
        span,
    });
    copy_emission.function.locals.push(MirLocal {
        id: MirLocalId(9),
        name: None,
        ty: output_ty,
        mutable: true,
        span,
    });
    copy_emission.signature.output.source_local = Some(MirLocalId(9));
    copy_emission.function.blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Assign {
                place: local(9),
                value: MirValue {
                    id: MirValueId(1),
                    kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                    ty: output_ty,
                    span,
                },
            },
            span,
        });
    copy_emission.function.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    assert!(matches!(
        super::grid_operands(
            &copy_emission,
            &plan,
            &[copy_emission.function.clone(), key, term_helper],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grouped grid reduction whose key is not proven to land in its bucket",
        })
    ));
}

#[test]
fn grouped_sum_binds_read_only_scalar_captures_without_staging_and_refuses_others() {
    let (mut emission, plan, types, key, _) = grouped_coordinate_key_emission(3);
    let span = emission.function.span;
    let f32_ty = emission.signature.input.element_ty;
    let i64_ty = key.return_ty;
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    emission.function.params.push(param(4, f32_ty));
    emission.function.locals.push(MirLocal {
        id: MirLocalId(4),
        name: None,
        ty: f32_ty,
        mutable: false,
        span,
    });
    emission
        .signature
        .extra_inputs
        .push(radix_mir::MirKernelResource {
            group: 0,
            binding: 2,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: f32_ty,
            element_count: 1,
            source_local: Some(MirLocalId(4)),
            source_name: Some("b2".to_owned()),
            reduced_projection: None,
            class_origin: None,
        });
    let term_helper = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![
            param(0, f32_ty),
            param(1, i64_ty),
            param(2, i64_ty),
            param(3, f32_ty),
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: f32_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: i64_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: f32_ty,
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
                kind: MirStatementKind::Assign {
                    place: temp(0),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Sub,
                            lhs: MirOperand::Place(local(3)),
                            rhs: MirOperand::Place(local(0)),
                        },
                        ty: f32_ty,
                        span,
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
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.term_captures = Some(1);
    call.args.insert(3, MirOperand::Place(local(4)));
    call.args.insert(
        4,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
    );

    let context = MirValidationContext::new(&types);
    let functions = vec![emission.function.clone(), key.clone(), term_helper.clone()];
    let operands = super::grid_operands(&emission, &plan, &functions, &context)
        .unwrap_or_else(|error| panic!("grouped sum scalar capture: {error}"));
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);
    for target in [Target::cranelift(), Target::metal()] {
        let [program] = super::lower_grid_kernel(
            "shifted_sum",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", target.id))
        .try_into()
        .unwrap();
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));
        assert!(
            program.scratch.iter().all(|s| s.name != "terms"),
            "{}: scalar capture must not allocate terms scratch",
            target.id
        );
        assert_eq!(program.stages.len(), 3, "{}: no extra dispatch", target.id);
        let chunks = program.stages[1].kernel().expect("chunks kernel");
        let scalar_binds = chunks
            .params
            .iter()
            .filter(|p| matches!(p, radix_kir::Param::Scalar { name, .. } if name == "b2"))
            .count();
        assert_eq!(
            scalar_binds, 1,
            "{}: scalar bound once to chunks",
            target.id
        );
    }

    // Non-sum grouped reductions with scalar captures remain refused.
    let mut prod = emission.clone();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut prod.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.op = MirReduceOp::Product;
    assert!(matches!(
        super::grid_operands(
            &prod,
            &plan,
            &[prod.function.clone(), key.clone(), term_helper.clone()],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grouped grid reduction whose term captures",
        })
    ));

    // Ordered grouped sums with scalar captures remain refused.
    let mut ordered = emission.clone();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut ordered.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.ordered = true;
    assert!(matches!(
        super::grid_operands(
            &ordered,
            &plan,
            &[ordered.function.clone(), key, term_helper],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grouped grid reduction whose term captures",
        })
    ));
}

#[test]
fn grouped_sum_binds_read_only_tensor_captures_with_dedup_and_fault_staging() {
    let (mut emission, plan, mut types, key, _) = grouped_coordinate_key_emission(3);
    let span = emission.function.span;
    let f32_ty = emission.signature.input.element_ty;
    let f32_id = f32_ty.semantic_id();
    let i64_ty = key.return_ty;
    let q_shape = types.intern_index(IndexExpr::Literal(3));
    let q_tensor = MirType::semantic(types.tensor_with_shape(f32_id, q_shape));
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    emission.function.params.push(param(4, q_tensor));
    emission.function.locals.push(MirLocal {
        id: MirLocalId(4),
        name: None,
        ty: q_tensor,
        mutable: false,
        span,
    });
    emission
        .signature
        .extra_inputs
        .push(radix_mir::MirKernelResource {
            group: 0,
            binding: 2,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: f32_ty,
            element_count: 3,
            source_local: Some(MirLocalId(4)),
            source_name: Some("b2".to_owned()),
            reduced_projection: None,
            class_origin: None,
        });
    let build_term = |proven: bool| {
        let proj = if proven {
            MirProjection::ProvenIndex(MirOperand::Place(local(3)))
        } else {
            MirProjection::Index(MirOperand::Place(local(3)))
        };
        let q_place = |l| MirPlace {
            base: MirPlaceBase::Local(MirLocalId(l)),
            projections: vec![proj.clone()],
        };
        // Captures the same tensor twice (locals 0 and 1) to verify deduplication.
        MirFunction {
            id: MirFunctionId(2),
            source: None,
            name: None,
            params: vec![
                param(0, q_tensor),
                param(1, q_tensor),
                param(2, i64_ty),
                param(3, i64_ty),
                param(4, f32_ty),
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: q_tensor,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: q_tensor,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: i64_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(3),
                    name: None,
                    ty: i64_ty,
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
            temps: vec![
                MirTemp {
                    id: MirTempId(0),
                    ty: f32_ty,
                    span,
                },
                MirTemp {
                    id: MirTempId(1),
                    ty: f32_ty,
                    span,
                },
            ],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: temp(0),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Binary {
                                    op: radix_mir::MirBinOp::Sub,
                                    lhs: MirOperand::Place(local(4)),
                                    rhs: MirOperand::Place(q_place(0)),
                                },
                                ty: f32_ty,
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: temp(1),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Binary {
                                    op: radix_mir::MirBinOp::Add,
                                    lhs: MirOperand::Temp(MirTempId(0)),
                                    rhs: MirOperand::Place(q_place(1)),
                                },
                                ty: f32_ty,
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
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
        }
    };
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut emission.function.blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::ThreadReduce(reduce) = &mut call.intrinsic else {
        unreachable!()
    };
    reduce.term_captures = Some(2);
    call.args.insert(3, MirOperand::Place(local(4)));
    call.args.insert(4, MirOperand::Place(local(4)));
    call.args.insert(
        5,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
    );

    let context = MirValidationContext::new(&types);
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
    ]);

    // Proven direct read: no input-sized `terms` scratch, 3 stages, deduplicated buffer bind.
    let proven_term = build_term(true);
    let operands = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), key.clone(), proven_term.clone()],
        &context,
    )
    .unwrap_or_else(|error| panic!("proven tensor capture: {error}"));
    for target in [Target::cranelift(), Target::metal()] {
        let [program] = super::lower_grid_kernel(
            "distances_proven",
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", target.id))
        .try_into()
        .unwrap();
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));
        assert!(
            program.scratch.iter().all(|s| s.name != "terms"),
            "{}: proven direct read must not allocate terms scratch",
            target.id
        );
        assert_eq!(program.stages.len(), 3, "{}: 3 stages", target.id);
        let chunks = program.stages[1].kernel().expect("chunks kernel");
        let q_binds = chunks
            .params
            .iter()
            .filter(|p| matches!(p, radix_kir::Param::Buffer { name, .. } if name == "b2"))
            .count();
        assert_eq!(q_binds, 1, "{}: repeated tensor bound once", target.id);
    }

    // Unproven read: emits element-indexed `.terms` stage to preserve lowest-faulting-element.
    let checked_term = build_term(false);
    let checked_operands = super::grid_operands(
        &emission,
        &plan,
        &[emission.function.clone(), key.clone(), checked_term],
        &context,
    )
    .unwrap_or_else(|error| panic!("checked tensor capture: {error}"));
    for target in [Target::cranelift(), Target::metal()] {
        let [program] = super::lower_grid_kernel(
            "distances_checked",
            &checked_operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: {error}", target.id))
        .try_into()
        .unwrap();
        radix_kir::validate(&program, &target)
            .unwrap_or_else(|error| panic!("{}: invalid KIR: {error:?}", target.id));
        assert_eq!(
            program.stages.len(),
            4,
            "{}: checked term stages element-indexed .terms first",
            target.id
        );
        let terms_stage = program.stages[0].kernel().expect("terms kernel");
        let q_binds = terms_stage
            .params
            .iter()
            .filter(|p| matches!(p, radix_kir::Param::Buffer { name, .. } if name == "b2"))
            .count();
        assert_eq!(
            q_binds, 1,
            "{}: repeated tensor bound once in .terms",
            target.id
        );
    }

    // Writable tensor capture remains explicitly refused by name.
    let mut writable = emission;
    writable.signature.extra_inputs[0].access = MirKernelResourceAccess::ReadWrite;
    assert!(matches!(
        super::grid_operands(
            &writable,
            &plan,
            &[writable.function.clone(), key, proven_term],
            &context,
        ),
        Err(crate::LowerError::NotYet {
            recipe: "a grid reduction term capturing a tensor the kernel writes",
        })
    ));
}
