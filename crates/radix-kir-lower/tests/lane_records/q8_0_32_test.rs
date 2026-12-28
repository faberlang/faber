use super::*;

/// GGML `Q8_0` is a 34-byte block: an `f16` scale at offset 0 and `i8 qs[32]`
/// at offset 2. A record-element tensor with that exact shape must decode
/// through a non-power-of-two 34-byte element stride and a 32-element bounded
/// array, on the oracle and on every printing backend. The existing record
/// tests stop at capacity 4, so this pins the real block size.
#[test]
fn q8_0_32_field_layout_decodes_on_oracle_and_backends() {
    let mut types = Types::new();
    let sym_scale = types.interner.intern("scale");
    let sym_quants = types.interner.intern("quants");
    let f16 = f16_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i8_t = types.sized(NumericWidth::I8);
    let quants_t = bounded_array(&mut types, i8_t, 32);
    let block_t = struct_ty(&mut types, BLOCK_DEF);
    let in_tensor = tensor_1d(&mut types, block_t, IndexExpr::Literal(64));
    let out_tensor = tensor_1d(&mut types, f32_t, IndexExpr::Literal(64));
    let void_t = types.table.primitive(Primitive::Void);
    let i64_t = types.int();
    let context = build_context(
        &types,
        &[StructSchema {
            def: BLOCK_DEF,
            fields: vec![(sym_scale, f16), (sym_quants, quants_t)],
        }],
    );
    let layout = radix_mir::resolve_struct_layout(mir(block_t), &context)
        .expect("q8_0 record element is packable");
    assert_eq!(layout.size, 34, "Q8_0 stride");
    assert_eq!(
        layout
            .fields
            .iter()
            .find(|f| f.name == sym_quants)
            .unwrap()
            .offset,
        2,
        "Q8_0 quants offset"
    );

    let build = |target: &Target| -> Program {
        let mut body = Body::new();
        let lane = MirLocalId(10);
        body.locals.push(MirLocal {
            id: lane,
            name: None,
            ty: mir(i64_t),
            mutable: false,
            span: Span::default(),
        });
        let scale = body.temp(f32_t);
        body.store_convert(
            MirPlace::temp(MirTempId(scale)),
            MirOperand::Place(field_place(
                MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                vec![
                    MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane))),
                    MirProjection::Field(sym_scale),
                ],
            )),
            f16,
            f32_t,
        );
        let mut sum: Option<u32> = None;
        for k in 0_i64..32 {
            let q = body.temp(f32_t);
            body.store_convert(
                MirPlace::temp(MirTempId(q)),
                MirOperand::Place(field_place(
                    MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                    vec![
                        MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane))),
                        MirProjection::Field(sym_quants),
                        MirProjection::Index(MirOperand::Constant(MirConstant::Int(k))),
                    ],
                )),
                i8_t,
                f32_t,
            );
            sum = Some(match sum {
                None => q,
                Some(prev) => {
                    let next = body.temp(f32_t);
                    body.binary(
                        MirPlace::temp(MirTempId(next)),
                        f32_t,
                        MirBinOp::Add,
                        temp(prev),
                        temp(q),
                    );
                    next
                }
            });
        }
        let sum = sum.expect("32 elements");
        let out_cell = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(PARAM_OUT)),
            projections: vec![MirProjection::ProvenIndex(MirOperand::Place(
                MirPlace::local(lane),
            ))],
        };
        body.binary(out_cell, f32_t, MirBinOp::Mul, temp(scale), temp(sum));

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
        let kernel = LaneKernel {
            name: "q8_0_decode",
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
            .expect("q8_0 record kernel lowers")
    };

    let rows: [(f32, i8); 4] = [(1.5, 2), (-0.5, -1), (0.25, 4), (2.0, -3)];
    let mut raw = Vec::with_capacity(34 * 64);
    let mut expected = Vec::with_capacity(64);
    for lane in 0..64 {
        let (scale, q) = rows[lane % rows.len()];
        raw.extend_from_slice(&f16_bits(scale));
        for _ in 0..32 {
            raw.push(q as u8);
        }
        expected.push(scale * 32.0 * f32::from(q));
    }

    let program = build(&Target::cranelift());
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(ScalarType::U8, raw))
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
    assert_eq!(got, expected);

    assert_prints_and_jits(build);
}
