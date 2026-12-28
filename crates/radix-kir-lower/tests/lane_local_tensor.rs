//! Lane-local tensor aggregates (`mut tensor<T, [M]>`) lower to KIR
//! `PrivateArray`s and `Place::Private` loads and stores on the CPU route,
//! while non-constant shapes and read array aggregates are refused cleanly.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{Body, Types, int, mir, temp};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_kir_lower::LowerError;
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_kir_oracle::{Buffer, Memory};
use radix_lexer::Span;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirInterner, MirIntrinsic,
    MirKernelBuiltin, MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirTerminator,
    MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, Primitive};

const LANES: u64 = 64;
const ACC_LEN: u64 = 3;

const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;
const ACC: u32 = 3;

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn build_local_tensor_kernel(
    acc_shape: IndexExpr,
    read_array_temp: bool,
) -> (Types, MirFunction, MirKernelSignature) {
    let mut types = Types::new();
    let int_ty = types.int();
    let input_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let output_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let acc_axis = types.table.intern_index(acc_shape);
    let input_tensor = types.table.tensor_with_shape(int_ty, input_axis);
    let output_tensor = types.table.tensor_with_shape(int_ty, output_axis);
    let acc_tensor = types.table.tensor_with_shape(int_ty, acc_axis);

    let mut body = Body::new();
    body.locals.push(MirLocal {
        id: MirLocalId(ACC),
        name: None,
        ty: mir(acc_tensor),
        mutable: true,
        span: Span::default(),
    });

    // t0 = Construct(Tensor, [])
    let t_vacua = body.temp(acc_tensor);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_vacua)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Tensor,
            ty: mir(acc_tensor),
            fields: MirAggregateFields::Ordered(Vec::new()),
        },
    }));

    // t1 = 10 (fill value)
    let t_fill = body.temp(int_ty);
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::temp(MirTempId(t_fill)),
        value: MirValue {
            id: MirValueId(100),
            kind: MirValueKind::Operand(int(10)),
            ty: mir(int_ty),
            span: Span::default(),
        },
    }));

    // t2 = Construct(Array, [t_fill]) — dead shape-list temp unless read_array_temp is true
    let list_cap = types.table.intern_index(IndexExpr::Literal(1));
    let list_ty = types.table.intern(radix_types::Type::BoundedArray {
        element: int_ty,
        capacity: list_cap,
    });
    let t_arr = body.temp(list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_arr)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(list_ty),
            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(temp(t_fill))]),
        },
    }));

    if read_array_temp {
        body.statements.push(stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(ACC)),
            value: MirValue {
                id: MirValueId(101),
                kind: MirValueKind::Operand(temp(t_arr)),
                ty: mir(list_ty),
                span: Span::default(),
            },
        }));
    }

    // t3 = TensorFill(t_vacua, t_fill)
    let t_filled = body.temp(acc_tensor);
    body.statements.push(stmt(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(MirTempId(t_filled))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            args: vec![temp(t_vacua), temp(t_fill)],
            return_ty: mir(acc_tensor),
        },
    }));

    // ACC = t_filled
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::local(MirLocalId(ACC)),
        value: MirValue {
            id: MirValueId(102),
            kind: MirValueKind::Operand(temp(t_filled)),
            ty: mir(acc_tensor),
            span: Span::default(),
        },
    }));

    // ACC[1] <- input[lane] + 5
    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let input_cell = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
    });
    let t_val = body.temp(int_ty);
    body.binary(
        MirPlace::temp(MirTempId(t_val)),
        int_ty,
        radix_mir::MirBinOp::Add,
        input_cell,
        int(5),
    );
    let idx_one = MirOperand::Constant(MirConstant::Int(1));
    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(ACC)),
            projections: vec![MirProjection::ProvenIndex(idx_one.clone())],
        },
        int_ty,
        temp(t_val),
    );

    // output[lane] <- ACC[0] + ACC[1]  (should be 10 + (input[lane] + 5))
    let acc0 = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(ACC)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    });
    let acc1 = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(ACC)),
        projections: vec![MirProjection::ProvenIndex(idx_one)],
    });
    let t_sum = body.temp(int_ty);
    body.binary(
        MirPlace::temp(MirTempId(t_sum)),
        int_ty,
        radix_mir::MirBinOp::Add,
        acc0,
        acc1,
    );
    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        int_ty,
        temp(t_sum),
    );

    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, input_tensor),
            param(OUTPUT, output_tensor),
            param(LANE, int_ty),
        ],
        locals: body.locals,
        temps: body.temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements,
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
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local: u32| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(int_ty),
        element_count: LANES,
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
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(int_ty),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: LANES,
            y: 1,
            z: 1,
        },
    };
    (types, function, signature)
}

fn lower_with(acc_shape: IndexExpr, read_array_temp: bool) -> Result<Program, LowerError> {
    let (types, function, signature) = build_local_tensor_kernel(acc_shape, read_array_temp);
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "local_tensor",
        function: &function,
        signature: &signature,
        domain: Some(0),
        rank: 1,
        recoverable: &[],
        nested_workgroup: None,
        functions: &[],
        checked_slots: &[],
        context: &context,
    };
    lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
}

#[test]
fn lane_local_tensor_lowers_validates_and_runs_on_oracle() {
    let program =
        lower_with(IndexExpr::Literal(ACC_LEN), false).expect("lane-local tensor lowers to KIR");
    radix_kir::validate(&program, &Target::cranelift()).expect("KIR validates");
    let kernel = program.stages[0].kernel().expect("kernel stage");
    assert_eq!(kernel.private.len(), 1);
    assert_eq!(kernel.private[0].len, Size::lit(ACC_LEN));
    assert_eq!(
        kernel.private[0].elem,
        radix_kir::types::Type::Scalar(ScalarType::I64)
    );

    let input_bytes: Vec<u8> = (1i64..=64).flat_map(i64::to_le_bytes).collect();
    let mut memory = Memory::new();
    memory.buffers.insert(
        "b0".into(),
        Buffer::from_bytes(ScalarType::I64, input_bytes),
    );
    memory
        .buffers
        .insert("b1".into(), Buffer::zeroed(ScalarType::I64, LANES as usize));
    let outcome = radix_kir_oracle::run(&program, &mut memory)
        .expect("oracle executes lane-local tensor kernel");
    assert!(outcome.fault.is_none());
    let out = memory.buffers.get("b1").expect("output buffer");
    let got: Vec<i64> = out
        .bytes()
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();
    let expected: Vec<i64> = (1i64..=64).map(|x| 10 + x + 5).collect();
    assert_eq!(got, expected);
}

#[test]
fn lane_local_tensor_refuses_non_constant_shape() {
    let err = lower_with(IndexExpr::Unspecified, false)
        .expect_err("non-constant lane-local tensor shape must be refused");
    assert!(
        err.to_string().contains("non-constant shape"),
        "unexpected error: {err}"
    );
}

#[test]
fn lane_local_tensor_refuses_read_of_array_aggregate() {
    let err = lower_with(IndexExpr::Literal(ACC_LEN), true)
        .expect_err("reading an array aggregate temp must be refused");
    assert!(
        err.to_string().contains("an array aggregate construction"),
        "unexpected error: {err}"
    );
}

/// A kernel whose `mut list<i64, [1]>` local (an unbounded `list<i64>` when
/// `bounded` is false) is initialized from a computed runtime value: the
/// aggregate's element operand is a temporary, never a compile-time constant.
fn build_bounded_list_kernel(bounded: bool) -> (Types, MirFunction, MirKernelSignature) {
    let mut types = Types::new();
    let int_ty = types.int();
    let input_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let input_tensor = types.table.tensor_with_shape(int_ty, input_axis);
    let output_tensor = types.table.tensor_with_shape(int_ty, input_axis);
    let capacity = types.table.intern_index(IndexExpr::Literal(1));
    let list_ty = types.table.intern(if bounded {
        radix_types::Type::BoundedArray {
            element: int_ty,
            capacity,
        }
    } else {
        radix_types::Type::Array(int_ty)
    });

    let mut body = Body::new();
    body.locals.push(MirLocal {
        id: MirLocalId(ACC),
        name: None,
        ty: mir(list_ty),
        mutable: true,
        span: Span::default(),
    });

    // t0 = input[lane] + 5 (a runtime value, MirValueId(100))
    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let input_cell = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(INPUT)),
        projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
    });
    let t_val = body.temp(int_ty);
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::temp(MirTempId(t_val)),
        value: MirValue {
            id: MirValueId(100),
            kind: MirValueKind::Binary {
                op: radix_mir::MirBinOp::Add,
                lhs: input_cell,
                rhs: int(5),
            },
            ty: mir(int_ty),
            span: Span::default(),
        },
    }));

    // t1 = Construct(Array, [t0]) — runtime element operand
    let t_arr = body.temp(list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_arr)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(list_ty),
            fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(temp(t_val))]),
        },
    }));

    // The aggregate captures its operand before the source temporary changes.
    body.copy(MirPlace::temp(MirTempId(t_val)), int_ty, int(99));

    // ACC = t1 — the whole-array assign spills the operand into ACC's array
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::local(MirLocalId(ACC)),
        value: MirValue {
            id: MirValueId(101),
            kind: MirValueKind::Operand(temp(t_arr)),
            ty: mir(list_ty),
            span: Span::default(),
        },
    }));

    // output[lane] <- ACC[0]
    let acc0 = MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(ACC)),
        projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    });
    let t_read = body.temp(int_ty);
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::temp(MirTempId(t_read)),
        value: MirValue {
            id: MirValueId(102),
            kind: MirValueKind::Operand(acc0),
            ty: mir(int_ty),
            span: Span::default(),
        },
    }));
    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        int_ty,
        temp(t_read),
    );

    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            param(INPUT, input_tensor),
            param(OUTPUT, output_tensor),
            param(LANE, int_ty),
        ],
        locals: body.locals,
        temps: body.temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements,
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
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local: u32| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(int_ty),
        element_count: LANES,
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
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(int_ty),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: LANES,
            y: 1,
            z: 1,
        },
    };
    (types, function, signature)
}

fn lower_bounded_list(bounded: bool) -> Result<Program, LowerError> {
    let (types, function, signature) = build_bounded_list_kernel(bounded);
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "bounded_list_init",
        function: &function,
        signature: &signature,
        domain: Some(0),
        rank: 1,
        recoverable: &[],
        nested_workgroup: None,
        functions: &[],
        checked_slots: &[],
        context: &context,
    };
    lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
}

#[test]
fn bounded_list_spills_runtime_elements_into_lane_stack_array() {
    let program = lower_bounded_list(true).expect("a bounded list with runtime elements lowers");
    radix_kir::validate(&program, &Target::cranelift()).expect("KIR validates");
    let kernel = program.stages[0].kernel().expect("kernel stage");
    assert_eq!(kernel.private.len(), 1, "the spilled list owns one array");
    assert_eq!(kernel.private[0].len, Size::lit(1));

    let input_bytes: Vec<u8> = (1i64..=64).flat_map(i64::to_le_bytes).collect();
    let mut memory = Memory::new();
    memory.buffers.insert(
        "b0".into(),
        Buffer::from_bytes(ScalarType::I64, input_bytes),
    );
    memory
        .buffers
        .insert("b1".into(), Buffer::zeroed(ScalarType::I64, LANES as usize));
    let outcome = radix_kir_oracle::run(&program, &mut memory)
        .expect("oracle executes the spilled bounded list");
    assert!(outcome.fault.is_none());
    let out = memory.buffers.get("b1").expect("output buffer");
    let got: Vec<i64> = out
        .bytes()
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();
    let expected: Vec<i64> = (1i64..=64).map(|x| x + 5).collect();
    assert_eq!(got, expected, "each lane reads its own spilled element");
}

#[test]
fn unbounded_list_runtime_init_stays_refused() {
    let err = lower_bounded_list(false)
        .expect_err("an unbounded list with runtime elements has no lane storage");
    assert!(
        err.to_string().contains("an array aggregate construction"),
        "unexpected error: {err}"
    );
}
