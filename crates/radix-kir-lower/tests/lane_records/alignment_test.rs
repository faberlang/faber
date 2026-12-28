use super::*;

#[test]
fn record_scale_alignment_uses_proven_binding_base() {
    for prefix in [52, 64] {
        let mut types = Types::new();
        let pad = types.interner.intern("pad");
        let scale = types.interner.intern("scale");
        let u8_t = types.sized(NumericWidth::U8);
        let pad_t = bounded_array(&mut types, u8_t, prefix);
        let f16 = f16_ty(&mut types);
        let f32_t = f32_ty(&mut types);
        let block = struct_ty(&mut types, BLOCK_DEF);
        let input = tensor_1d(&mut types, block, IndexExpr::Literal(64));
        let output = tensor_1d(&mut types, f32_t, IndexExpr::Literal(64));
        let void = types.table.primitive(Primitive::Void);
        let i64_t = types.int();
        let lane = MirLocalId(10);
        let mut body = Body::new();
        body.locals.push(MirLocal {
            id: lane,
            name: None,
            ty: mir(i64_t),
            mutable: false,
            span: Span::default(),
        });
        body.store_convert(
            field_place(
                MirPlaceBase::Local(MirLocalId(PARAM_OUT)),
                vec![MirProjection::ProvenIndex(MirOperand::Place(
                    MirPlace::local(lane),
                ))],
            ),
            MirOperand::Place(field_place(
                MirPlaceBase::Local(MirLocalId(PARAM_IN)),
                vec![
                    MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane))),
                    MirProjection::Field(scale),
                ],
            )),
            f16,
            f32_t,
        );
        let function = make_function(
            vec![make_param(PARAM_IN, input), make_param(PARAM_OUT, output)],
            &body,
            void,
        );
        let signature = MirKernelSignature {
            function: function.id,
            input: make_resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                PARAM_IN,
                block,
                64,
            ),
            extra_inputs: vec![],
            output: make_resource(
                1,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
                PARAM_OUT,
                f32_t,
                64,
            ),
            extra_outputs: vec![],
            accumulation_buffers: vec![],
            builtin_inputs: vec![MirKernelBuiltinInput {
                local: lane,
                source_name: None,
                builtin: MirKernelBuiltin::GlobalInvocationX,
                ty: mir(i64_t),
            }],
            called_builtins: vec![],
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        };
        let context = build_context(
            &types,
            &[StructSchema {
                def: BLOCK_DEF,
                fields: vec![(pad, pad_t), (scale, f16)],
            }],
        );
        let kernel = LaneKernel {
            name: "scale_alignment",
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
        let target = Target::nvptx_sm80();
        for lower in [
            radix_kir_lower::lane::lower_group_lane_kernel_with_prelaunch_and_buffer_alignment,
            radix_kir_lower::lane::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment,
            radix_kir_lower::lane::lower_single_lane_kernel_with_prelaunch_and_buffer_alignment,
        ] {
            let program = lower(
                &kernel,
                None,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
                16,
            )
            .unwrap();
            let dump = radix_kir::dump::dump(&program);
            assert!(dump.contains("bytes=2, align=2"), "{dump}");
        }
        for (base, aligned) in [(1, false), (16, true)] {
            let program = if base == 1 {
                lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                    .unwrap()
            } else {
                radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                    &kernel,
                    None,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                    base,
                )
                .unwrap()
            };
            let dump = radix_kir::dump::dump(&program);
            assert!(
                dump.contains(if aligned {
                    "bytes=2, align=2"
                } else {
                    "bytes=2, align=1"
                }),
                "{dump}"
            );
            radix_kir::validate(&program, &target).unwrap();
            let metal = Target::metal();
            let metal_program =
                radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                    &kernel,
                    None,
                    &metal,
                    KernelTier::Default,
                    Determinism::Bounded,
                    base,
                )
                .unwrap();
            let metal_dump = radix_kir::dump::dump(&metal_program);
            assert!(
                metal_dump.contains(if aligned {
                    "bytes=2, align=2"
                } else {
                    "bytes=2, align=1"
                }),
                "{metal_dump}"
            );
            radix_kir::validate(&metal_program, &metal).unwrap();
        }
    }
}

#[test]
fn indexed_record_word_load_respects_binding_alignment() {
    let mut types = Types::new();
    let values = types.interner.intern("values");
    let f32_t = f32_ty(&mut types);
    let array = bounded_array(&mut types, f32_t, 64);
    let block = struct_ty(&mut types, BLOCK_DEF);
    let input = tensor_1d(&mut types, block, IndexExpr::Literal(64));
    let output = tensor_1d(&mut types, f32_t, IndexExpr::Literal(64));
    let void = types.table.primitive(Primitive::Void);
    let i64_t = types.int();
    let lane = MirLocalId(10);
    let index = || MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane)));
    let mut body = Body::new();
    body.locals.push(MirLocal {
        id: lane,
        name: None,
        ty: mir(i64_t),
        mutable: false,
        span: Span::default(),
    });
    body.copy(
        field_place(MirPlaceBase::Local(MirLocalId(PARAM_OUT)), vec![index()]),
        f32_t,
        MirOperand::Place(field_place(
            MirPlaceBase::Local(MirLocalId(PARAM_IN)),
            vec![index(), MirProjection::Field(values), index()],
        )),
    );
    let function = make_function(
        vec![make_param(PARAM_IN, input), make_param(PARAM_OUT, output)],
        &body,
        void,
    );
    let signature = MirKernelSignature {
        function: function.id,
        input: make_resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            PARAM_IN,
            block,
            64,
        ),
        extra_inputs: vec![],
        output: make_resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            PARAM_OUT,
            f32_t,
            64,
        ),
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![MirKernelBuiltinInput {
            local: lane,
            source_name: None,
            builtin: MirKernelBuiltin::GlobalInvocationX,
            ty: mir(i64_t),
        }],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = build_context(
        &types,
        &[StructSchema {
            def: BLOCK_DEF,
            fields: vec![(values, array)],
        }],
    );
    let kernel = LaneKernel {
        name: "word_alignment",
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
    let target = Target::nvptx_sm80();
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
        let program = radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
            base,
        )
        .unwrap();
        let dump = radix_kir::dump::dump(&program);
        assert_eq!(dump.contains("bytes=4, align=4"), aligned, "{dump}");
        radix_kir::validate(&program, &target).unwrap();
        let metal = Target::metal();
        let metal_program =
            radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                &kernel,
                None,
                &metal,
                KernelTier::Default,
                Determinism::Bounded,
                base,
            )
            .unwrap();
        let metal_dump = radix_kir::dump::dump(&metal_program);
        assert_eq!(
            metal_dump.contains("bytes=4, align=4"),
            aligned,
            "{metal_dump}"
        );
        radix_kir::validate(&metal_program, &metal).unwrap();
    }
}
