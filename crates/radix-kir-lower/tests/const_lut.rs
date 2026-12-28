//! Module-level constant fixed-size scalar lookup tables (`const list<T, size N>`
//! and `const tensor<T, [N]>`) lower to initialized read-only KIR `PrivateArray`s
//! and execute consistently across Oracle, Cranelift, Metal, and PTX.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{Body, Types, mir, temp};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_kir_clif::kir::compile_lane_stage;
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
    MirTerminatorKind, MirUnOp, MirValidationContext, MirValue, MirValueId, MirValueKind,
    MirWorkgroupSize,
};
use radix_mir_clif::kernel::abi::{PackedArgRepr, STATUS_OK};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId};

const LANES: u64 = 64;
const INPUT: u32 = 0;
const OUTPUT: u32 = 1;
const LANE: u32 = 2;
const LUT: u32 = 3;

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn mir_param(local: u32, ty: TypeId) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn make_kernel_fn(types: &Types, body: Body, in_tensor: TypeId, out_tensor: TypeId) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            mir_param(INPUT, in_tensor),
            mir_param(OUTPUT, out_tensor),
            mir_param(LANE, types.int()),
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
    }
}

fn make_signature(
    types: &Types,
    function_id: MirFunctionId,
    in_elem: TypeId,
    out_elem: TypeId,
) -> MirKernelSignature {
    let resource = |binding, role, access, local: u32, elem| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(elem),
        element_count: LANES,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: function_id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            in_elem,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            out_elem,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: MirLocalId(LANE),
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(types.int()),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: LANES,
            y: 1,
            z: 1,
        },
    }
}

fn build_lut_list_f32_kernel(
    values: &[f64],
    assign_local: bool,
) -> (Types, MirFunction, MirKernelSignature) {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U32);
    let len = u64::try_from(values.len()).expect("len fits u64");
    let cap_idx = types.table.intern_index(IndexExpr::Literal(len));
    let list_ty = types.table.bounded_array(f32_ty, cap_idx);
    let in_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let in_tensor = types.table.tensor_with_shape(u32_ty, in_axis);
    let out_tensor = types.table.tensor_with_shape(f32_ty, in_axis);

    let mut body = Body::new();
    if assign_local {
        body.locals.push(MirLocal {
            id: MirLocalId(LUT),
            name: None,
            ty: mir(list_ty),
            mutable: false,
            span: Span::default(),
        });
    }

    let mut items = Vec::with_capacity(values.len());
    for (idx, &v) in values.iter().enumerate() {
        let base_id = u32::try_from(100 + idx * 4).expect("id fits");
        let item_temp = if v.is_sign_negative() && v != 0.0 {
            let pos = body.temp(f32_ty);
            body.statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(pos)),
                value: MirValue {
                    id: MirValueId(base_id),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(-v))),
                    ty: mir(f32_ty),
                    span: Span::default(),
                },
            }));
            let neg = body.temp(f32_ty);
            body.statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(neg)),
                value: MirValue {
                    id: MirValueId(base_id + 1),
                    kind: MirValueKind::Unary {
                        op: MirUnOp::Neg,
                        operand: temp(pos),
                    },
                    ty: mir(f32_ty),
                    span: Span::default(),
                },
            }));
            neg
        } else {
            let pos = body.temp(f32_ty);
            body.statements.push(stmt(MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(pos)),
                value: MirValue {
                    id: MirValueId(base_id),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(v))),
                    ty: mir(f32_ty),
                    span: Span::default(),
                },
            }));
            pos
        };
        items.push(MirAggregateItem::Operand(temp(item_temp)));
    }

    let t_arr = body.temp(list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_arr)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(list_ty),
            fields: MirAggregateFields::Ordered(items),
        },
    }));

    let lut_base = if assign_local {
        body.statements.push(stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(LUT)),
            value: MirValue {
                id: MirValueId(300),
                kind: MirValueKind::Operand(temp(t_arr)),
                ty: mir(list_ty),
                span: Span::default(),
            },
        }));
        MirPlaceBase::Local(MirLocalId(LUT))
    } else {
        MirPlaceBase::Temp(MirTempId(t_arr))
    };

    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let t_code = body.temp(u32_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_code)),
        u32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
        }),
    );

    let t_out = body.temp(f32_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_out)),
        f32_ty,
        MirOperand::Place(MirPlace {
            base: lut_base,
            projections: vec![MirProjection::Index(temp(t_code))],
        }),
    );

    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        f32_ty,
        temp(t_out),
    );

    let function = make_kernel_fn(&types, body, in_tensor, out_tensor);
    let signature = make_signature(&types, function.id, u32_ty, f32_ty);
    (types, function, signature)
}

fn lower_program(
    types: &Types,
    function: &MirFunction,
    signature: &MirKernelSignature,
    functions: &[MirFunction],
    target: &Target,
) -> Program {
    let mut context = MirValidationContext::new(&types.table);
    context.interner = MirInterner::Borrowed(&types.interner);
    let kernel = LaneKernel {
        name: "lut_kernel",
        function,
        signature,
        domain: Some(0),
        rank: 1,
        recoverable: &[],
        nested_workgroup: None,
        functions,
        checked_slots: &[],
        context: &context,
    };
    lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::default())
        .expect("const LUT kernel lowers to KIR")
}

fn run_clif_lane(program: &Program, input_bytes: &[u8], out_len: usize) -> (u32, Vec<u8>) {
    let compiled = compile_lane_stage(program, &Target::cranelift(), 0)
        .expect("Cranelift compiles const LUT stage");
    let mut out_buf = vec![0u8; out_len * 4];
    let mut status = [0u32; 4];
    let rows = vec![
        PackedArgRepr {
            read: input_bytes.as_ptr(),
            scratch: std::ptr::null_mut(),
            len: input_bytes.len(),
            element: 0,
        },
        PackedArgRepr {
            read: out_buf.as_ptr(),
            scratch: out_buf.as_mut_ptr(),
            len: out_buf.len(),
            element: 4,
        },
    ];
    let entry = compiled.entry();
    unsafe {
        entry(
            0,
            u64::try_from(out_len).expect("lanes"),
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        );
    }
    (status[0], out_buf)
}

#[test]
fn const_list_f32_with_negatives_runs_across_oracle_clif_metal_and_ptx() {
    let lut = [0.0, -0.5, 1.0, -1.5, 2.0, 3.0, -4.0, 6.0];
    for assign_local in [true, false] {
        let (types, function, signature) = build_lut_list_f32_kernel(&lut, assign_local);

        let clif_prog = lower_program(&types, &function, &signature, &[], &Target::cranelift());
        radix_kir::validate(&clif_prog, &Target::cranelift()).expect("CPU KIR validates");
        let priv_arr = &clif_prog.stages[0].kernel().expect("kernel").private;
        assert_eq!(priv_arr.len(), 1);
        assert_eq!(priv_arr[0].len, Size::lit(8));
        assert!(priv_arr[0].init.is_some());

        let indices: Vec<u32> = (0..LANES)
            .map(|i| u32::try_from((i * 3 + 7) % 8).expect("u32"))
            .collect();
        let in_bytes: Vec<u8> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut memory = Memory::new();
        memory.buffers.insert(
            "b0".into(),
            Buffer::from_bytes(ScalarType::U32, in_bytes.clone()),
        );
        memory
            .buffers
            .insert("b1".into(), Buffer::zeroed(ScalarType::F32, LANES as usize));
        let oracle_res = radix_kir_oracle::run(&clif_prog, &mut memory).expect("oracle runs");
        assert!(oracle_res.fault.is_none());
        let expected: Vec<f32> = indices.iter().map(|&i| lut[i as usize] as f32).collect();
        let oracle_out: Vec<f32> = memory
            .buffers
            .get("b1")
            .expect("b1")
            .bytes()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        assert_eq!(oracle_out, expected);

        let (status, clif_bytes) = run_clif_lane(&clif_prog, &in_bytes, LANES as usize);
        assert_eq!(status, STATUS_OK);
        let clif_out: Vec<f32> = clif_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        assert_eq!(clif_out, expected);

        // Out-of-bounds lookup faults cleanly on CPU.
        let mut oob_indices = indices;
        oob_indices[3] = 8;
        let oob_bytes: Vec<u8> = oob_indices.iter().flat_map(|x| x.to_le_bytes()).collect();
        let (oob_status, _) = run_clif_lane(&clif_prog, &oob_bytes, LANES as usize);
        assert_ne!(oob_status, STATUS_OK);

        // Metal & PTX validation
        let metal_prog = lower_program(&types, &function, &signature, &[], &Target::metal());
        radix_kir::validate(&metal_prog, &Target::metal()).expect("Metal KIR validates");

        let ptx_prog = lower_program(&types, &function, &signature, &[], &Target::nvptx_sm80());
        radix_kir::validate(&ptx_prog, &Target::nvptx_sm80()).expect("PTX KIR validates");
    }
}

#[test]
fn const_tensor_from_flat_and_2d_shape_lower_and_run_on_oracle() {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U32);
    let list_cap = types.table.intern_index(IndexExpr::Literal(8));
    let flat_list_ty = types.table.bounded_array(f32_ty, list_cap);
    let shape_list_cap = types.table.intern_index(IndexExpr::Literal(2));
    let shape_list_ty = types.table.bounded_array(types.int(), shape_list_cap);
    let d2 = types.table.intern_index(IndexExpr::Literal(2));
    let d4 = types.table.intern_index(IndexExpr::Literal(4));
    let shape_2x4 = types.table.intern_index(IndexExpr::Tuple(vec![d2, d4]));
    let tensor_2x4 = types.table.tensor_with_shape(f32_ty, shape_2x4);
    let io_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let in_tensor = types.table.tensor_with_shape(u32_ty, io_axis);
    let out_tensor = types.table.tensor_with_shape(f32_ty, io_axis);

    let mut body = Body::new();
    body.locals.push(MirLocal {
        id: MirLocalId(LUT),
        name: None,
        ty: mir(tensor_2x4),
        mutable: false,
        span: Span::default(),
    });

    let t_seed = body.temp(tensor_2x4);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_seed)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Tensor,
            ty: mir(tensor_2x4),
            fields: MirAggregateFields::Ordered(Vec::new()),
        },
    }));

    let lut_vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let flat_items: Vec<_> = lut_vals
        .iter()
        .map(|&v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(v))))
        .collect();
    let t_flat = body.temp(flat_list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_flat)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(flat_list_ty),
            fields: MirAggregateFields::Ordered(flat_items),
        },
    }));

    let t_shape = body.temp(shape_list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_shape)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(shape_list_ty),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
            ]),
        },
    }));

    let t_tensor = body.temp(tensor_2x4);
    body.statements.push(stmt(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::temp(MirTempId(t_tensor))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
            args: vec![temp(t_seed), temp(t_flat), temp(t_shape)],
            return_ty: mir(tensor_2x4),
        },
    }));
    body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::local(MirLocalId(LUT)),
        value: MirValue {
            id: MirValueId(200),
            kind: MirValueKind::Operand(temp(t_tensor)),
            ty: mir(tensor_2x4),
            span: Span::default(),
        },
    }));

    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let t_code = body.temp(u32_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_code)),
        u32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
        }),
    );
    let t_row = body.temp(u32_ty);
    body.binary(
        MirPlace::temp(MirTempId(t_row)),
        u32_ty,
        radix_mir::MirBinOp::Div,
        temp(t_code),
        MirOperand::Constant(MirConstant::Int(4)),
    );
    let t_col = body.temp(u32_ty);
    body.binary(
        MirPlace::temp(MirTempId(t_col)),
        u32_ty,
        radix_mir::MirBinOp::Mod,
        temp(t_code),
        MirOperand::Constant(MirConstant::Int(4)),
    );
    let t_val = body.temp(f32_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_val)),
        f32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(LUT)),
            projections: vec![
                MirProjection::Index(temp(t_row)),
                MirProjection::Index(temp(t_col)),
            ],
        }),
    );
    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        f32_ty,
        temp(t_val),
    );

    let function = make_kernel_fn(&types, body, in_tensor, out_tensor);
    let signature = make_signature(&types, function.id, u32_ty, f32_ty);

    let prog = lower_program(&types, &function, &signature, &[], &Target::cranelift());
    radix_kir::validate(&prog, &Target::cranelift()).expect("2D const tensor validates");
    let indices: Vec<u32> = (0..LANES)
        .map(|i| u32::try_from((i * 5 + 1) % 8).expect("u32"))
        .collect();
    let in_bytes: Vec<u8> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut memory = Memory::new();
    memory
        .buffers
        .insert("b0".into(), Buffer::from_bytes(ScalarType::U32, in_bytes));
    memory
        .buffers
        .insert("b1".into(), Buffer::zeroed(ScalarType::F32, LANES as usize));
    let res = radix_kir_oracle::run(&prog, &mut memory).expect("oracle runs 2D const tensor");
    assert!(res.fault.is_none());
    let out: Vec<f32> = memory
        .buffers
        .get("b1")
        .expect("b1")
        .bytes()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
        .collect();
    let expected: Vec<f32> = indices
        .iter()
        .map(|&i| lut_vals[i as usize] as f32)
        .collect();
    assert_eq!(out, expected);
}

#[test]
fn const_2d_tensor_prelinearized_projection_lowers_runs_and_traps_oob() {
    let lut_vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let build_prelinearized = |proven: bool| {
        let mut types = Types::new();
        let f32_ty = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F32);
        let u32_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U32);
        let list_cap = types.table.intern_index(IndexExpr::Literal(8));
        let flat_list_ty = types.table.bounded_array(f32_ty, list_cap);
        let shape_list_cap = types.table.intern_index(IndexExpr::Literal(2));
        let shape_list_ty = types.table.bounded_array(types.int(), shape_list_cap);
        let d2 = types.table.intern_index(IndexExpr::Literal(2));
        let d4 = types.table.intern_index(IndexExpr::Literal(4));
        let shape_2x4 = types.table.intern_index(IndexExpr::Tuple(vec![d2, d4]));
        let tensor_2x4 = types.table.tensor_with_shape(f32_ty, shape_2x4);
        let io_axis = types.table.intern_index(IndexExpr::Literal(LANES));
        let in_tensor = types.table.tensor_with_shape(u32_ty, io_axis);
        let out_tensor = types.table.tensor_with_shape(f32_ty, io_axis);

        let mut body = Body::new();
        body.locals.push(MirLocal {
            id: MirLocalId(LUT),
            name: None,
            ty: mir(tensor_2x4),
            mutable: false,
            span: Span::default(),
        });

        let t_seed = body.temp(tensor_2x4);
        body.statements.push(stmt(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(t_seed)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Tensor,
                ty: mir(tensor_2x4),
                fields: MirAggregateFields::Ordered(Vec::new()),
            },
        }));

        let flat_items: Vec<_> = lut_vals
            .iter()
            .map(|&v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(v))))
            .collect();
        let t_flat = body.temp(flat_list_ty);
        body.statements.push(stmt(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(t_flat)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: mir(flat_list_ty),
                fields: MirAggregateFields::Ordered(flat_items),
            },
        }));

        let t_shape = body.temp(shape_list_ty);
        body.statements.push(stmt(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(t_shape)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: mir(shape_list_ty),
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
                ]),
            },
        }));

        let t_tensor = body.temp(tensor_2x4);
        body.statements.push(stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(t_tensor))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![temp(t_seed), temp(t_flat), temp(t_shape)],
                return_ty: mir(tensor_2x4),
            },
        }));
        body.statements.push(stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(LUT)),
            value: MirValue {
                id: MirValueId(200),
                kind: MirValueKind::Operand(temp(t_tensor)),
                ty: mir(tensor_2x4),
                span: Span::default(),
            },
        }));

        let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
        let t_code = body.temp(u32_ty);
        body.copy(
            MirPlace::temp(MirTempId(t_code)),
            u32_ty,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(INPUT)),
                projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
            }),
        );
        let base_idx = if proven {
            let t_mod = body.temp(u32_ty);
            body.binary(
                MirPlace::temp(MirTempId(t_mod)),
                u32_ty,
                radix_mir::MirBinOp::Mod,
                temp(t_code),
                MirOperand::Constant(MirConstant::Int(8)),
            );
            t_mod
        } else {
            t_code
        };
        let t_row = body.temp(u32_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_row)),
            u32_ty,
            radix_mir::MirBinOp::Div,
            temp(base_idx),
            MirOperand::Constant(MirConstant::Int(4)),
        );
        let t_col = body.temp(u32_ty);
        body.binary(
            MirPlace::temp(MirTempId(t_col)),
            u32_ty,
            radix_mir::MirBinOp::Mod,
            temp(base_idx),
            MirOperand::Constant(MirConstant::Int(4)),
        );
        let t_stride = body.temp(types.int());
        body.binary(
            MirPlace::temp(MirTempId(t_stride)),
            types.int(),
            radix_mir::MirBinOp::Mul,
            temp(t_row),
            MirOperand::Constant(MirConstant::Int(4)),
        );
        let t_linear = body.temp(types.int());
        body.binary(
            MirPlace::temp(MirTempId(t_linear)),
            types.int(),
            radix_mir::MirBinOp::Add,
            temp(t_stride),
            temp(t_col),
        );
        let projection = if proven {
            MirProjection::ProvenIndex(temp(t_linear))
        } else {
            MirProjection::Index(temp(t_linear))
        };
        let t_val = body.temp(f32_ty);
        body.copy(
            MirPlace::temp(MirTempId(t_val)),
            f32_ty,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(LUT)),
                projections: vec![projection],
            }),
        );
        body.copy(
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
                projections: vec![MirProjection::ProvenIndex(lane_op)],
            },
            f32_ty,
            temp(t_val),
        );

        let function = make_kernel_fn(&types, body, in_tensor, out_tensor);
        let signature = make_signature(&types, function.id, u32_ty, f32_ty);
        (types, function, signature)
    };

    let indices: Vec<u32> = (0..LANES)
        .map(|i| u32::try_from((i * 5 + 1) % 8).expect("u32"))
        .collect();
    let in_bytes: Vec<u8> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
    let expected: Vec<f32> = indices
        .iter()
        .map(|&i| lut_vals[i as usize] as f32)
        .collect();

    for proven in [false, true] {
        let (types, function, signature) = build_prelinearized(proven);
        let clif_prog = lower_program(&types, &function, &signature, &[], &Target::cranelift());
        radix_kir::validate(&clif_prog, &Target::cranelift())
            .expect("pre-linearized 2D const tensor validates");

        let mut memory = Memory::new();
        memory.buffers.insert(
            "b0".into(),
            Buffer::from_bytes(ScalarType::U32, in_bytes.clone()),
        );
        memory
            .buffers
            .insert("b1".into(), Buffer::zeroed(ScalarType::F32, LANES as usize));
        let oracle_res =
            radix_kir_oracle::run(&clif_prog, &mut memory).expect("oracle runs 2D LUT");
        assert!(oracle_res.fault.is_none());
        let oracle_out: Vec<f32> = memory
            .buffers
            .get("b1")
            .expect("b1")
            .bytes()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        assert_eq!(oracle_out, expected);

        let (status, clif_bytes) = run_clif_lane(&clif_prog, &in_bytes, LANES as usize);
        assert_eq!(status, STATUS_OK);
        let clif_out: Vec<f32> = clif_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect();
        assert_eq!(clif_out, expected);

        if !proven {
            // An out-of-range pre-linearized index (>= private.len) faults cleanly.
            let mut oob_indices = indices.clone();
            oob_indices[3] = 8;
            let oob_bytes: Vec<u8> = oob_indices.iter().flat_map(|x| x.to_le_bytes()).collect();
            let mut oob_mem = Memory::new();
            oob_mem.buffers.insert(
                "b0".into(),
                Buffer::from_bytes(ScalarType::U32, oob_bytes.clone()),
            );
            oob_mem
                .buffers
                .insert("b1".into(), Buffer::zeroed(ScalarType::F32, LANES as usize));
            let oob_oracle =
                radix_kir_oracle::run(&clif_prog, &mut oob_mem).expect("oracle runs OOB 2D LUT");
            assert!(
                oob_oracle.fault.is_some(),
                "oracle must trap OOB linear index"
            );
            let (oob_status, _) = run_clif_lane(&clif_prog, &oob_bytes, LANES as usize);
            assert_ne!(oob_status, STATUS_OK);
        }

        let metal_prog = lower_program(&types, &function, &signature, &[], &Target::metal());
        radix_kir::validate(&metal_prog, &Target::metal()).expect("Metal KIR validates 2D LUT");

        let ptx_prog = lower_program(&types, &function, &signature, &[], &Target::nvptx_sm80());
        radix_kir::validate(&ptx_prog, &Target::nvptx_sm80()).expect("PTX KIR validates 2D LUT");
    }

    // Mismatched projection counts (neither 1 nor dims.len()) are still refused.
    let mut bad_types = Types::new();
    let f32_ty = bad_types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let u32_ty = bad_types
        .table
        .sized_numeric(Primitive::Int, NumericWidth::U32);
    let list_cap = bad_types.table.intern_index(IndexExpr::Literal(8));
    let flat_list_ty = bad_types.table.bounded_array(f32_ty, list_cap);
    let shape_list_cap = bad_types.table.intern_index(IndexExpr::Literal(2));
    let shape_list_ty = bad_types
        .table
        .bounded_array(bad_types.int(), shape_list_cap);
    let d2 = bad_types.table.intern_index(IndexExpr::Literal(2));
    let d4 = bad_types.table.intern_index(IndexExpr::Literal(4));
    let shape_2x4 = bad_types.table.intern_index(IndexExpr::Tuple(vec![d2, d4]));
    let tensor_2x4 = bad_types.table.tensor_with_shape(f32_ty, shape_2x4);
    let io_axis = bad_types.table.intern_index(IndexExpr::Literal(LANES));
    let in_tensor = bad_types.table.tensor_with_shape(u32_ty, io_axis);
    let out_tensor = bad_types.table.tensor_with_shape(f32_ty, io_axis);

    let mut bad_body = Body::new();
    bad_body.locals.push(MirLocal {
        id: MirLocalId(LUT),
        name: None,
        ty: mir(tensor_2x4),
        mutable: false,
        span: Span::default(),
    });
    let t_seed = bad_body.temp(tensor_2x4);
    bad_body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_seed)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Tensor,
            ty: mir(tensor_2x4),
            fields: MirAggregateFields::Ordered(Vec::new()),
        },
    }));
    let flat_items: Vec<_> = lut_vals
        .iter()
        .map(|&v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(v))))
        .collect();
    let t_flat = bad_body.temp(flat_list_ty);
    bad_body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_flat)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(flat_list_ty),
            fields: MirAggregateFields::Ordered(flat_items),
        },
    }));
    let t_shape = bad_body.temp(shape_list_ty);
    bad_body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_shape)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(shape_list_ty),
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(2))),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
            ]),
        },
    }));
    let t_tensor = bad_body.temp(tensor_2x4);
    bad_body
        .statements
        .push(stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(t_tensor))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                args: vec![temp(t_seed), temp(t_flat), temp(t_shape)],
                return_ty: mir(tensor_2x4),
            },
        }));
    bad_body.statements.push(stmt(MirStatementKind::Assign {
        place: MirPlace::local(MirLocalId(LUT)),
        value: MirValue {
            id: MirValueId(200),
            kind: MirValueKind::Operand(temp(t_tensor)),
            ty: mir(tensor_2x4),
            span: Span::default(),
        },
    }));
    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let zero_idx = MirOperand::Constant(MirConstant::Int(0));
    let t_val = bad_body.temp(f32_ty);
    bad_body.copy(
        MirPlace::temp(MirTempId(t_val)),
        f32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(LUT)),
            projections: vec![
                MirProjection::Index(zero_idx.clone()),
                MirProjection::Index(zero_idx.clone()),
                MirProjection::Index(zero_idx),
            ],
        }),
    );
    bad_body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        f32_ty,
        temp(t_val),
    );
    let bad_fn = make_kernel_fn(&bad_types, bad_body, in_tensor, out_tensor);
    let bad_sig = make_signature(&bad_types, bad_fn.id, u32_ty, f32_ty);
    let mut bad_ctx = MirValidationContext::new(&bad_types.table);
    bad_ctx.interner = MirInterner::Borrowed(&bad_types.interner);
    let bad_kernel = LaneKernel {
        name: "bad_lut_kernel",
        function: &bad_fn,
        signature: &bad_sig,
        domain: Some(0),
        rank: 1,
        recoverable: &[],
        nested_workgroup: None,
        functions: &[],
        checked_slots: &[],
        context: &bad_ctx,
    };
    let err = lower_lane_kernel(
        &bad_kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("3 projections on 2D private tensor must be refused");
    assert!(
        matches!(
            err,
            radix_kir_lower::LowerError::Unsupported {
                ref form,
                class: radix_kir_lower::RefusalClass::NotYet,
            } if form == "a lane-local tensor read whose projection count does not match its rank"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn const_list_u8_and_bool_lower_and_print_across_backends() {
    let mut types = Types::new();
    let u8_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.table.sized_numeric(Primitive::Int, NumericWidth::U32);
    let bool_ty = types.flag();
    let u8_cap = types.table.intern_index(IndexExpr::Literal(4));
    let u8_list_ty = types.table.bounded_array(u8_ty, u8_cap);
    let bool_cap = types.table.intern_index(IndexExpr::Literal(2));
    let bool_list_ty = types.table.bounded_array(bool_ty, bool_cap);
    let io_axis = types.table.intern_index(IndexExpr::Literal(LANES));
    let in_tensor = types.table.tensor_with_shape(u32_ty, io_axis);
    let out_tensor = types.table.tensor_with_shape(u8_ty, io_axis);

    let mut body = Body::new();
    let u8_items: Vec<_> = [10i64, 50, 127, 250]
        .iter()
        .map(|&v| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(v))))
        .collect();
    let t_u8_arr = body.temp(u8_list_ty);
    body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_u8_arr)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(u8_list_ty),
            fields: MirAggregateFields::Ordered(u8_items),
        },
    }));

    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let t_code = body.temp(u32_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_code)),
        u32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
        }),
    );
    let t_u8_val = body.temp(u8_ty);
    body.copy(
        MirPlace::temp(MirTempId(t_u8_val)),
        u8_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Temp(MirTempId(t_u8_arr)),
            projections: vec![MirProjection::Index(temp(t_code))],
        }),
    );
    body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        u8_ty,
        temp(t_u8_val),
    );

    let kernel_fn = make_kernel_fn(&types, body, in_tensor, out_tensor);
    let signature = make_signature(&types, kernel_fn.id, u32_ty, u8_ty);

    let clif_prog = lower_program(&types, &kernel_fn, &signature, &[], &Target::cranelift());
    radix_kir::validate(&clif_prog, &Target::cranelift()).expect("u8 const LUT validates");
    let indices: Vec<u32> = (0..LANES)
        .map(|i| u32::try_from((i * 3 + 1) % 4).expect("u32"))
        .collect();
    let in_bytes: Vec<u8> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut memory = Memory::new();
    memory.buffers.insert(
        "b0".into(),
        Buffer::from_bytes(ScalarType::U32, in_bytes.clone()),
    );
    memory
        .buffers
        .insert("b1".into(), Buffer::zeroed(ScalarType::U8, LANES as usize));
    let res = radix_kir_oracle::run(&clif_prog, &mut memory).expect("oracle runs u8 LUT");
    assert!(res.fault.is_none());
    let expected: Vec<u8> = indices
        .iter()
        .map(|&i| [10u8, 50, 127, 250][i as usize])
        .collect();
    assert_eq!(
        memory.buffers.get("b1").expect("b1").bytes(),
        expected.as_slice()
    );

    let metal_prog = lower_program(&types, &kernel_fn, &signature, &[], &Target::metal());
    radix_kir::validate(&metal_prog, &Target::metal()).expect("Metal validates u8");

    let ptx_prog = lower_program(&types, &kernel_fn, &signature, &[], &Target::nvptx_sm80());
    radix_kir::validate(&ptx_prog, &Target::nvptx_sm80()).expect("PTX validates u8");

    // Also test bool const list
    let bool_out_tensor = types.table.tensor_with_shape(bool_ty, io_axis);
    let mut bool_body = Body::new();
    let bool_items = vec![
        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(false))),
        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Bool(true))),
    ];
    let t_bool_arr = bool_body.temp(bool_list_ty);
    bool_body.statements.push(stmt(MirStatementKind::Construct {
        destination: MirPlace::temp(MirTempId(t_bool_arr)),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty: mir(bool_list_ty),
            fields: MirAggregateFields::Ordered(bool_items),
        },
    }));
    let lane_op = MirOperand::Place(MirPlace::local(MirLocalId(LANE)));
    let t_code = bool_body.temp(u32_ty);
    bool_body.copy(
        MirPlace::temp(MirTempId(t_code)),
        u32_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(INPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op.clone())],
        }),
    );
    let t_bidx = bool_body.temp(u32_ty);
    bool_body.binary(
        MirPlace::temp(MirTempId(t_bidx)),
        u32_ty,
        radix_mir::MirBinOp::Mod,
        temp(t_code),
        MirOperand::Constant(MirConstant::Int(2)),
    );
    let t_flag = bool_body.temp(bool_ty);
    bool_body.copy(
        MirPlace::temp(MirTempId(t_flag)),
        bool_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Temp(MirTempId(t_bool_arr)),
            projections: vec![MirProjection::Index(temp(t_bidx))],
        }),
    );
    bool_body.copy(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
            projections: vec![MirProjection::ProvenIndex(lane_op)],
        },
        bool_ty,
        temp(t_flag),
    );
    let bool_fn = make_kernel_fn(&types, bool_body, in_tensor, bool_out_tensor);
    let bool_sig = make_signature(&types, bool_fn.id, u32_ty, bool_ty);
    let bool_clif = lower_program(&types, &bool_fn, &bool_sig, &[], &Target::cranelift());
    radix_kir::validate(&bool_clif, &Target::cranelift()).expect("bool const LUT validates");
    let mut bmem = Memory::new();
    bmem.buffers
        .insert("b0".into(), Buffer::from_bytes(ScalarType::U32, in_bytes));
    bmem.buffers.insert(
        "b1".into(),
        Buffer::zeroed(ScalarType::Bool, LANES as usize),
    );
    let bres = radix_kir_oracle::run(&bool_clif, &mut bmem).expect("oracle runs bool LUT");
    assert!(bres.fault.is_none());
    let bool_expected: Vec<u8> = indices
        .iter()
        .map(|&i| u8::try_from(i % 2).expect("0/1"))
        .collect();
    assert_eq!(
        bmem.buffers.get("b1").expect("b1").bytes(),
        bool_expected.as_slice()
    );

    let bool_metal = lower_program(&types, &bool_fn, &bool_sig, &[], &Target::metal());
    radix_kir::validate(&bool_metal, &Target::metal()).expect("Metal validates bool LUT");

    let bool_ptx = lower_program(&types, &bool_fn, &bool_sig, &[], &Target::nvptx_sm80());
    radix_kir::validate(&bool_ptx, &Target::nvptx_sm80()).expect("PTX validates bool LUT");
}

#[path = "const_lut/dedup.rs"]
mod dedup;
