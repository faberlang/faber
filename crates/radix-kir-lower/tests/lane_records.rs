//! User lane-kernel lowering for read-only packable record-element tensor
//! views (`tensor<Struct, [...]>`): layout resolution, little-endian
//! `PackedLoad` field decodes (scalar + bounded-array fields), bound record
//! views (`let b ← blocks[[i]]`, including copies and `f16` local reads),
//! bounded-array bounds faults, oracle evaluation, multi-backend
//! validation/printing (CLIF JIT, Metal, NVPTX, AMDGCN), and fail-closed
//! refusals for `mut`, non-packable, nested, and unsupported record forms.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::{Body, Types, mir, temp};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_kir::types::ElemType;
use radix_kir::{Determinism, FAULT_FATAL_BOUNDS, KernelTier, Param, Program, ScalarType, Target};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run};
use radix_lexer::{Span, Symbol};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner,
    MirKernelBuiltin, MirKernelBuiltinInput, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId};

const BLOCK_DEF: DefId = DefId(910);
const BAD_INNER_DEF: DefId = DefId(911);

const PARAM_IN: u32 = 0;
const PARAM_OUT: u32 = 1;
const PARAM_IDX: u32 = 2;

struct StructSchema {
    def: DefId,
    fields: Vec<(Symbol, TypeId)>,
}

fn tensor_1d(types: &mut Types, elem: TypeId, dim: IndexExpr) -> TypeId {
    let shape = types.table.intern_index(dim);
    types.table.tensor_with_shape(elem, shape)
}

fn f16_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F16)
}

fn bf16_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::BF16)
}

fn f32_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32)
}

fn f64_ty(types: &mut Types) -> TypeId {
    types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F64)
}

fn d64_ty(types: &mut Types) -> TypeId {
    types.table.sized_numeric(Primitive::Int, NumericWidth::D64)
}

fn bounded_array(types: &mut Types, elem: TypeId, cap: u64) -> TypeId {
    let cap = types.table.intern_index(IndexExpr::Literal(cap));
    types.table.bounded_array(elem, cap)
}

fn struct_ty(types: &mut Types, def: DefId) -> TypeId {
    types.table.intern(Type::Struct(def))
}

fn build_context<'a>(types: &'a Types, schemas: &[StructSchema]) -> MirValidationContext<'a> {
    let mut ctx = MirValidationContext::new(&types.table);
    ctx.interner = MirInterner::Borrowed(&types.interner);
    for schema in schemas {
        let map: FxHashMap<Symbol, MirType> = schema
            .fields
            .iter()
            .map(|(sym, ty)| (*sym, mir(*ty)))
            .collect();
        let order: Vec<Symbol> = schema.fields.iter().map(|(sym, _)| *sym).collect();
        ctx.struct_fields.insert(schema.def, map);
        ctx.struct_field_order.insert(schema.def, order);
    }
    ctx
}

fn make_param(local: u32, ty: TypeId) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn make_resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    local: u32,
    element_ty: TypeId,
    count: u64,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element_ty),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

fn make_function(params: Vec<MirParam>, body: &Body, return_ty: TypeId) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: body.locals.clone(),
        temps: body.temps.clone(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body.statements.clone(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: mir(return_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn assert_prints_and_jits(program_fn: impl Fn(&Target) -> Program) {
    let metal = Target::metal();
    let metal_program = program_fn(&metal);
    radix_kir::validate(&metal_program, &metal)
        .unwrap_or_else(|error| panic!("{} validates record kernel: {error:?}", metal.id));

    let nvptx = Target::nvptx_sm80();
    let ptx_program = program_fn(&nvptx);
    radix_kir::validate(&ptx_program, &nvptx)
        .unwrap_or_else(|error| panic!("{} validates record kernel: {error:?}", nvptx.id));

    let amdgcn = Target::amdgcn_gfx942();
    let llvm_program = program_fn(&amdgcn);
    radix_kir::validate(&llvm_program, &amdgcn)
        .unwrap_or_else(|error| panic!("{} validates record kernel: {error:?}", amdgcn.id));

    let clif = Target::cranelift();
    let clif_program = program_fn(&clif);
    radix_kir_clif::kir::compile_lane_stage(&clif_program, &clif, 0)
        .unwrap_or_else(|error| panic!("clif jits record kernel: {error}"));
}

fn field_place(base: MirPlaceBase, projections: Vec<MirProjection>) -> MirPlace {
    MirPlace { base, projections }
}

/// Exact IEEE-754 binary16 encoding for normal/zero finite test values.
fn f16_bits(v: f32) -> [u8; 2] {
    if v == 0.0 {
        return ((v.to_bits() >> 16) as u16 & 0x8000).to_le_bytes();
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = ((bits >> 13) & 0x3ff) as u16;
    assert!((1..31).contains(&exp), "non-normal test value {v}");
    (sign | ((exp as u16) << 10) | mant).to_le_bytes()
}

fn bf16_bits(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

#[test]
fn q8_record_tensor_reads_f16_and_i8_array_on_oracle_and_backends() {
    let mut types = Types::new();
    let sym_scale = types.interner.intern("scale");
    let sym_quants = types.interner.intern("quants");
    let f16 = f16_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i8_t = types.sized(NumericWidth::I8);
    let quants_t = bounded_array(&mut types, i8_t, 4);
    let block_t = struct_ty(&mut types, BLOCK_DEF);
    let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(64));
    let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(64));
    let void_t = types.table.primitive(Primitive::Void);
    let i64_t = types.int();

    // Build two modes over the same 6-byte struct:
    // direct indexing `blocks[i].scale` + bound view `let b = blocks[i]; b.quants[0..4]`.
    let build = |use_view: bool, target: &Target| -> Program {
        let mut body = Body::new();
        let lane = MirLocalId(10);
        body.locals.push(MirLocal {
            id: lane,
            name: None,
            ty: mir(i64_t),
            mutable: false,
            span: Span::default(),
        });
        let view_local = MirLocalId(11);
        if use_view {
            body.locals.push(MirLocal {
                id: view_local,
                name: None,
                ty: mir(block_t),
                mutable: true,
                span: Span::default(),
            });
            body.copy(
                MirPlace::local(view_local),
                block_t,
                MirOperand::Place(field_place(
                    MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                    vec![MirProjection::ProvenIndex(MirOperand::Place(
                        MirPlace::local(lane),
                    ))],
                )),
            );
        }

        let read_scale = if use_view {
            field_place(
                MirPlaceBase::Local(view_local),
                vec![MirProjection::Field(sym_scale)],
            )
        } else {
            field_place(
                MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                vec![
                    MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane))),
                    MirProjection::Field(sym_scale),
                ],
            )
        };
        let t_scale = body.temp(f32_t);
        body.store_convert(
            MirPlace::temp(MirTempId(t_scale)),
            MirOperand::Place(read_scale),
            f16,
            f32_t,
        );

        let mut sum_acc: Option<u32> = None;
        for k in 0_i64..4 {
            let q_place = if use_view {
                field_place(
                    MirPlaceBase::Local(view_local),
                    vec![
                        MirProjection::Field(sym_quants),
                        MirProjection::Index(MirOperand::Constant(MirConstant::Int(k))),
                    ],
                )
            } else {
                field_place(
                    MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                    vec![
                        MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane))),
                        MirProjection::Field(sym_quants),
                        MirProjection::Index(MirOperand::Constant(MirConstant::Int(k))),
                    ],
                )
            };
            let t_q = body.temp(f32_t);
            body.store_convert(
                MirPlace::temp(MirTempId(t_q)),
                MirOperand::Place(q_place),
                i8_t,
                f32_t,
            );
            sum_acc = Some(match sum_acc {
                None => t_q,
                Some(prev) => {
                    let next = body.temp(f32_t);
                    body.binary(
                        MirPlace::temp(MirTempId(next)),
                        f32_t,
                        MirBinOp::Add,
                        temp(prev),
                        temp(t_q),
                    );
                    next
                }
            });
        }
        let sum_temp = sum_acc.expect("at least one element");
        let out_cell = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(PARAM_OUT)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                MirPlace::local(lane),
            ))],
        };
        body.binary(
            out_cell,
            f32_t,
            MirBinOp::Mul,
            temp(t_scale),
            temp(sum_temp),
        );

        let function = make_function(
            vec![
                make_param(PARAM_IN, in_tensor),
                make_param(PARAM_OUT, out_tensor),
            ],
            &body,
            void_t,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                PARAM_IN,
                block_t,
                64,
            ),
            extra_inputs: Vec::new(),
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                PARAM_OUT,
                f32_t,
                64,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: vec![MirKernelBuiltinInput {
                local: lane,
                source_name: None,
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: mir(i64_t),
            }],
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[StructSchema {
                def: BLOCK_DEF,
                fields: vec![(sym_scale, f16), (sym_quants, quants_t)],
            }],
        );
        let kernel = LaneKernel {
            name: "q8_decode",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
            .expect("q8 record kernel lowers")
    };

    let base_rows: [(f32, [i8; 4]); 4] = [
        (1.5, [2, -1, 3, 4]),
        (-0.5, [-2, 4, 6, -3]),
        (0.25, [-128, 127, 1, 0]),
        (2.0, [-10, -20, 15, 25]),
    ];
    let mut raw = Vec::with_capacity(64 * 6);
    let mut expected = Vec::with_capacity(64);
    for lane in 0..64 {
        let (scale, quants) = base_rows[lane % base_rows.len()];
        raw.extend_from_slice(&f16_bits(scale));
        for q in quants {
            raw.push(q as u8);
        }
        let sum: f32 = quants.iter().map(|q| f32::from(*q)).sum();
        expected.push(scale * sum);
    }

    for use_view in [false, true] {
        let program = build(use_view, &Target::cranelift());
        assert!(matches!(
            program.stages[0].params()[0],
            Param::Buffer {
                elem: ElemType::Packed(_),
                ..
            }
        ));
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw.clone()))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 64));
        let result = run(&program, &mut memory).expect("oracle run");
        assert!(
            result.fault.is_none(),
            "unexpected fault: {:?}",
            result.fault
        );
        let got: Vec<f32> = (0..64)
            .map(|i| match memory.buffers["b1"].read(i).expect("read out") {
                Value::F32(v) => v,
                other => panic!("expected f32, got {other:?}"),
            })
            .collect();
        assert_eq!(got, expected, "use_view={use_view}");
        assert_prints_and_jits(|target| build(use_view, target));
    }
}

#[test]
fn all_scalar_field_kinds_decode_exact_little_endian_values() {
    let mut types = Types::new();
    let f_f16 = types.interner.intern("f_f16");
    let f_bf16 = types.interner.intern("f_bf16");
    let f_f32 = types.interner.intern("f_f32");
    let f_i8 = types.interner.intern("f_i8");
    let f_u8 = types.interner.intern("f_u8");
    let f_i16 = types.interner.intern("f_i16");
    let f_u16 = types.interner.intern("f_u16");
    let f_i32 = types.interner.intern("f_i32");
    let f_u32 = types.interner.intern("f_u32");
    let f_i64 = types.interner.intern("f_i64");
    let f_u64 = types.interner.intern("f_u64");
    let f_d64 = types.interner.intern("f_d64");
    let f_arr = types.interner.intern("f_arr");

    let t_f16 = f16_ty(&mut types);
    let t_bf16 = bf16_ty(&mut types);
    let t_f32 = f32_ty(&mut types);
    let t_i8 = types.sized(NumericWidth::I8);
    let t_u8 = types.sized(NumericWidth::U8);
    let t_i16 = types.sized(NumericWidth::I16);
    let t_u16 = types.sized(NumericWidth::U16);
    let t_i32 = types.sized(NumericWidth::I32);
    let t_u32 = types.sized(NumericWidth::U32);
    let t_i64 = types.sized(NumericWidth::I64);
    let t_u64 = types.sized(NumericWidth::U64);
    let t_d64 = d64_ty(&mut types);
    let t_arr = bounded_array(&mut types, t_u8, 3);
    let rec_t = struct_ty(&mut types, BLOCK_DEF);

    let in_tensor = tensor_1d(&mut types, rec_t, IndexExpr::Literal(2));
    let out_i64 = tensor_1d(&mut types, t_i64, IndexExpr::Literal(8));
    let out_u64 = tensor_1d(&mut types, t_u64, IndexExpr::Literal(2));
    let out_f32 = tensor_1d(&mut types, t_f32, IndexExpr::Literal(4));
    let out_d64 = tensor_1d(&mut types, t_d64, IndexExpr::Literal(2));
    let void_t = types.table.primitive(Primitive::Void);

    let schema = vec![
        (f_f16, t_f16),
        (f_bf16, t_bf16),
        (f_f32, t_f32),
        (f_i8, t_i8),
        (f_u8, t_u8),
        (f_i16, t_i16),
        (f_u16, t_u16),
        (f_i32, t_i32),
        (f_u32, t_u32),
        (f_i64, t_i64),
        (f_u64, t_u64),
        (f_d64, t_d64),
        (f_arr, t_arr),
    ];
    let context = build_context(
        &types,
        &[StructSchema {
            def: BLOCK_DEF,
            fields: schema.clone(),
        }],
    );
    let layout = radix_mir::resolve_struct_layout(mir(rec_t), &context)
        .expect("all-scalar struct is packable");

    // Read row 1 in single-lane kernel so non-zero element stride is also exercised.
    let mut body = Body::new();
    let row = MirLocalId(10);
    body.locals.push(MirLocal {
        id: row,
        name: None,
        ty: mir(rec_t),
        mutable: false,
        span: Span::default(),
    });
    body.copy(
        MirPlace::local(row),
        rec_t,
        MirOperand::Place(field_place(
            MirPlaceBase::Local(MirLocalId(0)),
            vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(1),
            ))],
        )),
    );
    let rf = |sym: Symbol| {
        MirOperand::Place(field_place(
            MirPlaceBase::Local(row),
            vec![MirProjection::Field(sym)],
        ))
    };
    let out_at = |param: u32, idx: i64| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(param)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(idx),
        ))],
    };

    // Outputs in b1 (i64): [i8, u8, i16, u16, i32, u32, i64, arr[2]]
    body.copy(out_at(1, 0), t_i64, rf(f_i8));
    body.copy(out_at(1, 1), t_i64, rf(f_u8));
    body.copy(out_at(1, 2), t_i64, rf(f_i16));
    body.copy(out_at(1, 3), t_i64, rf(f_u16));
    body.copy(out_at(1, 4), t_i64, rf(f_i32));
    body.copy(out_at(1, 5), t_i64, rf(f_u32));
    body.copy(out_at(1, 6), t_i64, rf(f_i64));
    body.copy(
        out_at(1, 7),
        t_i64,
        MirOperand::Place(field_place(
            MirPlaceBase::Local(row),
            vec![
                MirProjection::Field(f_arr),
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(2))),
            ],
        )),
    );
    // b2 (u64): [u64, 0]
    body.copy(out_at(2, 0), t_u64, rf(f_u64));
    // b3 (f32): [f16->f32, bf16->f32, f32, 0]
    body.store_convert(out_at(3, 0), rf(f_f16), t_f16, t_f32);
    body.store_convert(out_at(3, 1), rf(f_bf16), t_bf16, t_f32);
    body.copy(out_at(3, 2), t_f32, rf(f_f32));
    // b4 (d64): [d64, 0]
    body.copy(out_at(4, 0), t_d64, rf(f_d64));

    let function = make_function(
        vec![
            make_param(0, in_tensor),
            make_param(1, out_i64),
            make_param(2, out_u64),
            make_param(3, out_f32),
            make_param(4, out_d64),
        ],
        &body,
        void_t,
    );
    let signature = MirKernelSignature {
        function: function.id,
        input: make_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            0,
            rec_t,
            2,
        ),
        extra_inputs: Vec::new(),
        output: make_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            1,
            t_i64,
            8,
        ),
        extra_outputs: vec![
            make_resource(
                2,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                2,
                t_u64,
                2,
            ),
            make_resource(
                3,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                3,
                t_f32,
                4,
            ),
            make_resource(
                4,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                4,
                t_d64,
                2,
            ),
        ],
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };

    let lower = |target: &Target| {
        let kernel = LaneKernel {
            name: "all_scalars",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("all scalar fields lower")
    };

    let stride = layout.size as usize;
    let mut raw = vec![0_u8; stride * 2];
    let write_bytes = |buf: &mut [u8], sym: Symbol, val: &[u8]| {
        let off = layout
            .fields
            .iter()
            .find(|f| f.name == sym)
            .expect("field in layout")
            .offset as usize;
        buf[stride + off..stride + off + val.len()].copy_from_slice(val);
    };
    write_bytes(&mut raw, f_f16, &f16_bits(-1.25));
    write_bytes(&mut raw, f_bf16, &bf16_bits(2.5));
    write_bytes(&mut raw, f_f32, &(-3.75_f32).to_le_bytes());
    write_bytes(&mut raw, f_i8, &[(-128_i8) as u8]);
    write_bytes(&mut raw, f_u8, &[255_u8]);
    write_bytes(&mut raw, f_i16, &(-32_768_i16).to_le_bytes());
    write_bytes(&mut raw, f_u16, &[0xff, 0xff]);
    write_bytes(&mut raw, f_i32, &i32::MIN.to_le_bytes());
    write_bytes(&mut raw, f_u32, &u32::MAX.to_le_bytes());
    let i64_val = i64::MIN + 7;
    let u64_val = u64::MAX - 5;
    let d64_mantissa = -123_456_789_i64;
    write_bytes(&mut raw, f_i64, &i64_val.to_le_bytes());
    write_bytes(&mut raw, f_u64, &u64_val.to_le_bytes());
    write_bytes(&mut raw, f_d64, &d64_mantissa.to_le_bytes());
    write_bytes(&mut raw, f_arr, &[11, 22, 249]);

    let program = lower(&Target::cranelift());
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw))
        .with_buffer("b1", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("b2", Buffer::zeroed(ScalarType::U64, 2))
        .with_buffer("b3", Buffer::zeroed(ScalarType::F32, 4))
        .with_buffer("b4", Buffer::zeroed(ScalarType::I64, 2));
    let result = run(&program, &mut memory).expect("oracle run");
    assert!(
        result.fault.is_none(),
        "unexpected fault: {:?}",
        result.fault
    );

    let read_int = |buf: &str, idx: i128| match memory.buffers[buf].read(idx).expect("read") {
        Value::Int(v) => v,
        other => panic!("expected signed in {buf}[{idx}], got {other:?}"),
    };
    let read_f32 = |buf: &str, idx: i128| match memory.buffers[buf].read(idx).expect("read") {
        Value::F32(v) => v,
        other => panic!("expected f32 in {buf}[{idx}], got {other:?}"),
    };
    assert_eq!(read_int("b1", 0), -128);
    assert_eq!(read_int("b1", 1), 255);
    assert_eq!(read_int("b1", 2), -32_768);
    assert_eq!(read_int("b1", 3), 65_535);
    assert_eq!(read_int("b1", 4), i128::from(i32::MIN));
    assert_eq!(read_int("b1", 5), i128::from(u32::MAX));
    assert_eq!(read_int("b1", 6), i128::from(i64_val));
    assert_eq!(read_int("b1", 7), 249);
    assert_eq!(read_int("b2", 0), i128::from(u64_val));
    assert_eq!(read_f32("b3", 0), -1.25);
    assert_eq!(read_f32("b3", 1), 2.5);
    assert_eq!(read_f32("b3", 2), -3.75);
    assert_eq!(read_int("b4", 0), i128::from(d64_mantissa));

    assert_prints_and_jits(lower);
}

#[test]
fn runtime_shaped_view_copy_and_f16_local_lower_and_execute() {
    let mut types = Types::new();
    let sym_scale = types.interner.intern("scale");
    let sym_vals = types.interner.intern("vals");
    let f16 = f16_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let u8_t = types.sized(NumericWidth::U8);
    let vals_t = bounded_array(&mut types, u8_t, 3);
    let block_t = struct_ty(&mut types, BLOCK_DEF);
    let n_sym = types.interner.intern("n");
    let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Param(n_sym));
    let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Param(n_sym));
    let void_t = types.table.primitive(Primitive::Void);
    let i64_t = types.int();

    let mut body = Body::new();
    let lane = MirLocalId(10);
    let b1 = MirLocalId(11);
    let b2 = MirLocalId(12);
    let s_local = MirLocalId(13);
    body.locals.extend([
        MirLocal {
            id: lane,
            name: None,
            ty: mir(i64_t),
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: b1,
            name: None,
            ty: mir(block_t),
            mutable: true,
            span: Span::default(),
        },
        MirLocal {
            id: b2,
            name: None,
            ty: mir(block_t),
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: s_local,
            name: None,
            ty: mir(f16),
            mutable: false,
            span: Span::default(),
        },
    ]);
    // b1 = b0[lane]; b2 = b1; s_local = b2.scale; out[lane] = (s_local as f32) + (b2.vals[2] as f32)
    body.copy(
        MirPlace::local(b1),
        block_t,
        MirOperand::Place(field_place(
            MirPlaceBase::Local(MirLocalId(PARAM_IN)),
            vec![MirProjection::ProvenIndex(MirOperand::Place(
                MirPlace::local(lane),
            ))],
        )),
    );
    body.copy(
        MirPlace::local(b2),
        block_t,
        MirOperand::Place(MirPlace::local(b1)),
    );
    body.copy(
        MirPlace::local(s_local),
        f16,
        MirOperand::Place(field_place(
            MirPlaceBase::Local(b2),
            vec![MirProjection::Field(sym_scale)],
        )),
    );
    let t_s = body.temp(f32_t);
    body.store_convert(
        MirPlace::temp(MirTempId(t_s)),
        MirOperand::Place(MirPlace::local(s_local)),
        f16,
        f32_t,
    );
    let t_v = body.temp(f32_t);
    body.store_convert(
        MirPlace::temp(MirTempId(t_v)),
        MirOperand::Place(field_place(
            MirPlaceBase::Local(b2),
            vec![
                MirProjection::Field(sym_vals),
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(2))),
            ],
        )),
        u8_t,
        f32_t,
    );
    body.binary(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(PARAM_OUT)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                MirPlace::local(lane),
            ))],
        },
        f32_t,
        MirBinOp::Add,
        temp(t_s),
        temp(t_v),
    );

    let function = make_function(
        vec![
            make_param(PARAM_IN, in_tensor),
            make_param(PARAM_OUT, out_tensor),
        ],
        &body,
        void_t,
    );
    let signature = MirKernelSignature {
        function: function.id,
        input: make_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            PARAM_IN,
            block_t,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        ),
        extra_inputs: Vec::new(),
        output: make_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            PARAM_OUT,
            f32_t,
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: lane,
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(i64_t),
        }],
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = build_context(
        &types,
        &[StructSchema {
            def: BLOCK_DEF,
            fields: vec![(sym_scale, f16), (sym_vals, vals_t)],
        }],
    );

    let lower = |target: &Target| {
        let kernel = LaneKernel {
            name: "runtime_record_view",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 1,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
            .expect("runtime-shaped record view lowers")
    };

    // Stride for f16 (align 2, size 2) + [u8; 3] (align 1, size 3) = 5 -> rounded to align 2 = 6 bytes.
    let mut raw = Vec::with_capacity(64 * 6);
    let mut expected = Vec::with_capacity(64);
    let seeds = [(1.5_f32, 200_u8), (-2.0_f32, 7_u8), (0.5_f32, 255_u8)];
    for lane in 0..64 {
        let (s, v2) = seeds[lane % seeds.len()];
        raw.extend_from_slice(&f16_bits(s));
        raw.extend_from_slice(&[0, 0, v2, 0]);
        expected.push(s + f32::from(v2));
    }
    let program = lower(&Target::cranelift());
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 64))
        .with_extent("b0", 0, 64)
        .with_extent("b1", 0, 64);
    let result = run(&program, &mut memory).expect("oracle run");
    assert!(
        result.fault.is_none(),
        "unexpected fault: {:?}",
        result.fault
    );
    let got: Vec<f32> = (0..64)
        .map(|i| match memory.buffers["b1"].read(i).expect("read") {
            Value::F32(v) => v,
            other => panic!("expected f32, got {other:?}"),
        })
        .collect();
    assert_eq!(got, expected);
    assert_prints_and_jits(lower);
}

#[test]
fn out_of_bounds_fixed_array_index_faults_with_fatal_bounds() {
    let mut types = Types::new();
    let sym_scale = types.interner.intern("scale");
    let sym_quants = types.interner.intern("quants");
    let f16 = f16_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i8_t = types.sized(NumericWidth::I8);
    let quants_t = bounded_array(&mut types, i8_t, 4);
    let block_t = struct_ty(&mut types, BLOCK_DEF);
    let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(2));
    let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(2));
    let idx_t = types.sized(NumericWidth::I32);
    let void_t = types.table.primitive(Primitive::Void);

    let mut body = Body::new();
    body.store_convert(
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(PARAM_OUT)),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        },
        MirOperand::Place(field_place(
            MirPlaceBase::Local(MirLocalId(PARAM_IN)),
            vec![
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                MirProjection::Field(sym_quants),
                MirProjection::Index(MirOperand::Place(MirPlace::local(MirLocalId(PARAM_IDX)))),
            ],
        )),
        i8_t,
        f32_t,
    );
    let function = make_function(
        vec![
            make_param(PARAM_IN, in_tensor),
            make_param(PARAM_OUT, out_tensor),
            make_param(PARAM_IDX, idx_t),
        ],
        &body,
        void_t,
    );
    let signature = MirKernelSignature {
        function: function.id,
        input: make_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            PARAM_IN,
            block_t,
            2,
        ),
        extra_inputs: vec![make_resource(
            2,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            PARAM_IDX,
            idx_t,
            1,
        )],
        output: make_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            PARAM_OUT,
            f32_t,
            2,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = build_context(
        &types,
        &[StructSchema {
            def: BLOCK_DEF,
            fields: vec![(sym_scale, f16), (sym_quants, quants_t)],
        }],
    );
    let kernel = LaneKernel {
        name: "bounds_check",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let program = radix_kir_lower::lane::lower_single_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("lowers");

    let raw = [0_u8; 12];
    for bad in [-1_i128, 4_i128] {
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw.to_vec()))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 2))
            .with_scalar("b2", Value::Int(bad));
        let result = run(&program, &mut memory).expect("oracle stops with fault");
        assert!(
            matches!(
                result.fault.as_ref().map(|f| &f.kind),
                Some(FaultKind::Explicit {
                    code: FAULT_FATAL_BOUNDS,
                    ..
                })
            ),
            "expected FAULT_FATAL_BOUNDS for k={bad}, got {:?}",
            result.fault
        );
    }

    let mut raw_ok = [0_u8; 12];
    raw_ok[5] = 42;
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw_ok.to_vec()))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 2))
        .with_scalar("b2", Value::Int(3));
    let result = run(&program, &mut memory).expect("in-bounds ok");
    assert!(result.fault.is_none());
    assert_eq!(memory.buffers["b1"].read(0).unwrap(), Value::F32(42.0));
}

#[test]
fn non_packable_mut_nested_and_unsupported_records_fail_closed() {
    let mut types = Types::new();
    let sym_x = types.interner.intern("x");
    let sym_scale = types.interner.intern("scale");
    let f16 = f16_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let f64_t = f64_ty(&mut types);
    let bool_t = types.flag();
    let void_t = types.table.primitive(Primitive::Void);
    let block_t = struct_ty(&mut types, BLOCK_DEF);
    let bad_t = struct_ty(&mut types, BAD_INNER_DEF);

    // 1. mut tensor<Block, [4]>
    {
        let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(4));
        let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(4));
        let body = Body::new();
        let function = make_function(
            vec![make_param(0, in_tensor), make_param(1, out_tensor)],
            &body,
            void_t,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::ReadWrite,
                0,
                block_t,
                4,
            ),
            extra_inputs: Vec::new(),
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                1,
                f32_t,
                4,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[StructSchema {
                def: BLOCK_DEF,
                fields: vec![(sym_scale, f16)],
            }],
        );
        let kernel = LaneKernel {
            name: "mut_record",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let err = radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("mut record-element tensor"),
            "{err}"
        );
    }

    // 2. Non-packable structs (`bool`, `f64`, nested struct) fail closed by name.
    // A nested struct field resolves since the layout recursion landed, so its
    // refusal moved from the resolver to the record-element walk: a nested
    // record field is still refused by name.
    for (label, fields, wanted) in [
        (
            "bool",
            vec![(sym_x, bool_t)],
            "non-packable record tensor element",
        ),
        (
            "f64",
            vec![(sym_x, f64_t)],
            "non-packable record tensor element",
        ),
        (
            "nested",
            vec![(sym_x, bad_t)],
            "a nested record field `x` in a record-element tensor",
        ),
    ] {
        let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(4));
        let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(4));
        let body = Body::new();
        let function = make_function(
            vec![make_param(0, in_tensor), make_param(1, out_tensor)],
            &body,
            void_t,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                0,
                block_t,
                4,
            ),
            extra_inputs: Vec::new(),
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                1,
                f32_t,
                4,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[
                StructSchema {
                    def: BLOCK_DEF,
                    fields,
                },
                StructSchema {
                    def: BAD_INNER_DEF,
                    fields: vec![(sym_scale, f32_t)],
                },
            ],
        );
        let kernel = LaneKernel {
            name: "bad_struct",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let err = radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err();
        assert!(err.to_string().contains(wanted), "{label}: {err}");
    }

    // 3. WGSL rejects f16 record tensors by name without float-from-bits.
    {
        let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(4));
        let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(4));
        let body = Body::new();
        let function = make_function(
            vec![make_param(0, in_tensor), make_param(1, out_tensor)],
            &body,
            void_t,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                0,
                block_t,
                4,
            ),
            extra_inputs: Vec::new(),
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                1,
                f32_t,
                4,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[StructSchema {
                def: BLOCK_DEF,
                fields: vec![(sym_scale, f16)],
            }],
        );
        let kernel = LaneKernel {
            name: "wgsl_f16",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let err = radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            &Target::wgsl(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("float-from-bits"),
            "wgsl refusal: {err}"
        );
    }

    // 4. Storing into a record view field fails closed by name.
    {
        let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(4));
        let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(4));
        let mut body = Body::new();
        let view_local = MirLocalId(11);
        body.locals.push(MirLocal {
            id: view_local,
            name: None,
            ty: mir(block_t),
            mutable: true,
            span: Span::default(),
        });
        body.copy(
            MirPlace::local(view_local),
            block_t,
            MirOperand::Place(field_place(
                MirPlaceBase::Local(MirLocalId(0)),
                vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            )),
        );
        body.copy(
            field_place(
                MirPlaceBase::Local(view_local),
                vec![MirProjection::Field(sym_scale)],
            ),
            f32_t,
            MirOperand::Constant(MirConstant::Float(1.0)),
        );
        let function = make_function(
            vec![make_param(0, in_tensor), make_param(1, out_tensor)],
            &body,
            void_t,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                0,
                block_t,
                4,
            ),
            extra_inputs: Vec::new(),
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                1,
                f32_t,
                4,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[StructSchema {
                def: BLOCK_DEF,
                fields: vec![(sym_scale, f32_t)],
            }],
        );
        let kernel = LaneKernel {
            name: "write_view",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let err = radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("read-only record tensor view"),
            "store refusal: {err}"
        );
    }
}

#[path = "lane_records/alignment_test.rs"]
mod alignment_test;

#[path = "lane_records/q8_0_32_test.rs"]
mod q8_0_32_test;
