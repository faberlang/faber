use super::*;
use crate::schema::{
    FmirTextCliRootSection, FmirTextCliSection, FmirTextProgramSection, FmirTextRuntimeSection,
    FmirTextSourceIdentity, FmirTextSourcesSection, FmirTextToolchainSection, FmirTextTypesSection,
    PACKAGE_MIR_ARTIFACT_VERSION,
};
use radix_mir::MirProgram;
use radix_types::TypeTable;

fn text_image() -> FmirTextImageFile {
    FmirTextImageFile {
        version: PACKAGE_MIR_ARTIFACT_VERSION,
        target: FMIR_TEXT_TARGET_NAME.to_owned(),
        package_root: ".".to_owned(),
        entry: "main.fab".to_owned(),
        entry_function: "run_entry".to_owned(),
        toolchain: FmirTextToolchainSection {
            device_mode: radix_types::DeviceMode::Explicit,
            faber_cli_version: "0.79.0".to_owned(),
        },
        runtime: FmirTextRuntimeSection {
            requirement: vec!["host:argv".to_owned()],
        },
        sources: FmirTextSourcesSection {
            source: vec![FmirTextSourceIdentity {
                file: "main.fab".to_owned(),
                hash: "fnv64:0000000000000000".to_owned(),
            }],
        },
        cli: Some(FmirTextCliSection {
            root: FmirTextCliRootSection {
                record: "run_entry".to_owned(),
                operand: Vec::new(),
            },
        }),
        exit_code: Some(0),
        types: FmirTextTypesSection {
            table: TypeTable::new().snapshot(),
        },
        interner: vec!["main".to_owned()],
        device_function_metadata: Vec::new(),
        program: FmirTextProgramSection {
            json: "{}".to_owned(),
        },
        device: None,
    }
}

fn binary_image() -> FmirBinaryImageFile {
    FmirBinaryImageFile {
        version: PACKAGE_MIR_ARTIFACT_VERSION,
        target: FMIR_TARGET_NAME.to_owned(),
        package_root: ".".to_owned(),
        entry: "main.fab".to_owned(),
        entry_function: "run_entry".to_owned(),
        toolchain: FmirTextToolchainSection {
            device_mode: radix_types::DeviceMode::Explicit,
            faber_cli_version: "0.79.0".to_owned(),
        },
        runtime: FmirTextRuntimeSection {
            requirement: vec!["host:argv".to_owned()],
        },
        sources: FmirTextSourcesSection {
            source: vec![FmirTextSourceIdentity {
                file: "main.fab".to_owned(),
                hash: "fnv64:0000000000000000".to_owned(),
            }],
        },
        cli: Some(FmirTextCliSection {
            root: FmirTextCliRootSection {
                record: "run_entry".to_owned(),
                operand: Vec::new(),
            },
        }),
        exit_code: Some(0),
        types: FmirTextTypesSection {
            table: TypeTable::new().snapshot(),
        },
        interner: vec!["main".to_owned()],
        device_function_metadata: Vec::new(),
        program: MirProgram::new(),
        device: None,
    }
}

#[test]
fn text_image_round_trips_through_codec() {
    let image = text_image();
    let text = encode_text_image(&image).expect("encode text image");
    let decoded = decode_text_image(&text, "0.79.0").expect("decode text image");
    assert_eq!(decoded.version, PACKAGE_MIR_ARTIFACT_VERSION);
    assert_eq!(decoded.target, FMIR_TEXT_TARGET_NAME);
    assert_eq!(decoded.entry_function, "run_entry");
    assert_eq!(decoded.toolchain.faber_cli_version, "0.79.0");
    assert_eq!(decoded.runtime.requirement, vec!["host:argv"]);
}

#[test]
fn binary_image_round_trips_through_codec() {
    let image = binary_image();
    let bytes = encode_binary_image(&image).expect("encode binary image");
    let decoded = decode_binary_image(&bytes, "0.79.0").expect("decode binary image");
    assert_eq!(decoded.version, PACKAGE_MIR_ARTIFACT_VERSION);
    assert_eq!(decoded.target, FMIR_TARGET_NAME);
    assert_eq!(decoded.entry_function, "run_entry");
}

#[test]
fn wide_integer_provenance_round_trips_through_image_codecs() {
    use radix_types::{NumericWidth, Primitive};
    let mut table = TypeTable::new();
    table.inferred_int(NumericWidth::SignedBits(256));
    for authored in [false, true] {
        if authored {
            table.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
        }
        let mut text = text_image();
        text.types.table = table.snapshot();
        let decoded = decode_text_image(&encode_text_image(&text).unwrap(), "0.79.0").unwrap();
        let mut binary = binary_image();
        binary.types.table = table.snapshot();
        let decoded_binary =
            decode_binary_image(&encode_binary_image(&binary).unwrap(), "0.79.0").unwrap();
        for snapshot in [decoded.types.table, decoded_binary.types.table] {
            assert_eq!(
                TypeTable::from_snapshot(snapshot)
                    .unwrap()
                    .first_authored_over_128_int(),
                table.first_authored_over_128_int()
            );
        }
    }
}

#[test]
fn parameterized_integer_widths_round_trip_through_image_codecs() {
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

    let mut table = TypeTable::new();
    let mut expected = Vec::new();
    for (bits, signed, width) in [
        (2, true, NumericWidth::SignedBits(2)),
        (8, true, NumericWidth::I8),
        (64, true, NumericWidth::I64),
        (1, false, NumericWidth::UnsignedBits(1)),
        (7, false, NumericWidth::UnsignedBits(7)),
        (64, false, NumericWidth::U64),
    ] {
        let index = table.intern_index(IndexExpr::Literal(bits));
        let id = table
            .concrete_parameterized_integer(index, signed)
            .expect("valid extent")
            .expect("concrete extent");
        expected.push((id, Type::SizedNumeric(Primitive::Int, width)));
    }
    let snapshot = table.snapshot();
    let mut text = text_image();
    text.types.table = snapshot.clone();
    let encoded = encode_text_image(&text).expect("encode text image");
    let decoded = decode_text_image(&encoded, "0.79.0").expect("decode text image");
    let mut binary = binary_image();
    binary.types.table = snapshot;
    let bytes = encode_binary_image(&binary).expect("encode binary image");
    let decoded_binary = decode_binary_image(&bytes, "0.79.0").expect("decode binary image");
    for snapshot in [decoded.types.table, decoded_binary.types.table] {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
    }
}

#[test]
fn symbolic_integer_and_bare_primitive_types_round_trip_through_image_codecs() {
    use radix_types::{IndexExpr, Primitive, Type};

    const { assert!(crate::schema::PACKAGE_MIR_ARTIFACT_VERSION >= 18) };

    let mut table = TypeTable::new();
    let width_param = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(77)));
    let sym_signed = table.symbolic_signed(width_param);
    let sym_unsigned = table.symbolic_unsigned(width_param);
    let bare_signed = table.primitive(Primitive::Signed);
    let bare_unsigned = table.primitive(Primitive::Unsigned);
    let bare_decimal = table.primitive(Primitive::Decimal);
    let scale_param = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(78)));
    let sym_decimal = table.symbolic_decimal(width_param, scale_param);
    let dec_currency = table.sized_numeric(
        Primitive::Int,
        radix_types::NumericWidth::decimal_bits(64, 2).expect("valid decimal"),
    );
    let expected = [
        (sym_signed, Type::SymbolicSigned { width: width_param }),
        (sym_unsigned, Type::SymbolicUnsigned { width: width_param }),
        (bare_signed, Type::Primitive(Primitive::Signed)),
        (bare_unsigned, Type::Primitive(Primitive::Unsigned)),
        (bare_decimal, Type::Primitive(Primitive::Decimal)),
        (
            sym_decimal,
            Type::SymbolicDecimal {
                width: width_param,
                scale: scale_param,
            },
        ),
        (
            dec_currency,
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::decimal_bits(64, 2).expect("valid decimal"),
            ),
        ),
    ];

    let snapshot = table.snapshot();
    let mut text = text_image();
    text.types.table = snapshot.clone();
    let encoded = encode_text_image(&text).expect("encode text image");
    let decoded = decode_text_image(&encoded, "0.79.0").expect("decode text image");
    let mut binary = binary_image();
    binary.types.table = snapshot;
    let bytes = encode_binary_image(&binary).expect("encode binary image");
    let decoded_binary = decode_binary_image(&bytes, "0.79.0").expect("decode binary image");
    for snapshot in [decoded.types.table, decoded_binary.types.table] {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
    }
}

#[test]
fn parameterized_and_symbolic_bits_types_round_trip_through_image_codecs() {
    use radix_types::{BitsWidth, IndexExpr, Type, add_index_terms};

    let mut table = TypeTable::new();
    let s = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(71)));
    let e = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(72)));
    let m = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(73)));
    let se = add_index_terms(&mut table, s, e).expect("S + E");
    let sem = add_index_terms(&mut table, se, m).expect("S + E + M");

    let b1 = table.bits(BitsWidth::Width(1));
    let b4 = table.bits(BitsWidth::Width(4));
    let b63 = table.bits(BitsWidth::Width(63));
    let sym_bits = table.symbolic_bits(sem);
    let expected = [
        (b1, Type::Bits(BitsWidth::Width(1))),
        (b4, Type::Bits(BitsWidth::Width(4))),
        (b63, Type::Bits(BitsWidth::Width(63))),
        (sym_bits, Type::SymbolicBits { width: sem }),
    ];

    let snapshot = table.snapshot();
    let mut text = text_image();
    text.types.table = snapshot.clone();
    let encoded = encode_text_image(&text).expect("encode text image");
    let decoded = decode_text_image(&encoded, "0.79.0").expect("decode text image");
    let mut binary = binary_image();
    binary.types.table = snapshot;
    let bytes = encode_binary_image(&binary).expect("encode binary image");
    let decoded_binary = decode_binary_image(&bytes, "0.79.0").expect("decode binary image");
    for snapshot in [decoded.types.table, decoded_binary.types.table] {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
        assert_eq!(restored.first_non_byte_bits(), Some(BitsWidth::Width(1)));
    }
}

#[test]
fn shaped_compare_intrinsic_round_trips_through_image_codecs() {
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
        MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirShapedCompare,
        MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind,
        MirType,
    };
    use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

    let mut table = TypeTable::new();
    let f32_id = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_id = table.primitive(Primitive::Bool);
    let shape = table.intern_index(IndexExpr::Literal(4));
    let tensor_id = table.intern(Type::Tensor(f32_id, shape));
    let f32_ty = MirType::semantic(f32_id);
    let bool_ty = MirType::semantic(bool_id);
    let tensor_ty = MirType::semantic(tensor_id);
    let span = radix_lexer::Span::new(0, 0);

    let compare = MirShapedCompare {
        op: ShapedCompareOp::BelowEq,
        family: ShapedFamily::Tensor,
        broadcast: ShapedCompareBroadcast::ShapeScalar,
        element: f32_ty,
        shape,
    };
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(radix_lexer::Symbol(1)),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(radix_lexer::Symbol(2)),
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(radix_lexer::Symbol(3)),
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(radix_lexer::Symbol(2)),
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(radix_lexer::Symbol(3)),
                ty: f32_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: bool_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                span,
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ShapedCompare(compare.clone()),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: bool_ty,
                    },
                },
            }],
            terminator: MirTerminator {
                span,
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let snapshot = table.snapshot();
    let mut text = text_image();
    text.types.table = snapshot.clone();
    text.program.json = serde_json::to_string(&program).expect("serialize MIR json");
    let encoded = encode_text_image(&text).expect("encode text image");
    let decoded_text = decode_text_image(&encoded, "0.79.0").expect("decode text image");
    let decoded_text_program: MirProgram =
        serde_json::from_str(&decoded_text.program.json).expect("deserialize MIR json");

    let mut binary = binary_image();
    binary.types.table = snapshot;
    binary.program = program;
    let bytes = encode_binary_image(&binary).expect("encode binary image");
    let decoded_binary = decode_binary_image(&bytes, "0.79.0").expect("decode binary image");

    for decoded_program in [decoded_text_program, decoded_binary.program] {
        assert_eq!(decoded_program.functions.len(), 1);
        match &decoded_program.functions[0].blocks[0].statements[0].kind {
            MirStatementKind::RuntimeCall { call, .. } => {
                assert_eq!(call.intrinsic, MirIntrinsic::ShapedCompare(compare.clone()));
            }
            other => panic!("expected RuntimeCall(ShapedCompare), got {other:?}"),
        }
    }
}

#[test]
fn decode_rejects_unsupported_version() {
    // A pre-break version-5 image fails closed under the clean-break
    // ratchet (the image schema now carries the DeviceArtifact packet).
    for version in [5, 8, 9, 10] {
        let mut image = text_image();
        image.version = version;
        let text = encode_text_image(&image).expect("encode text image");
        assert!(matches!(
            decode_text_image(&text, "0.79.0"),
            Err(FmirImageError::VersionMismatch {
                actual,
                expected: PACKAGE_MIR_ARTIFACT_VERSION
            }) if actual == version
        ));
    }
}

#[test]
fn image_codecs_reject_adjacent_schema_versions() {
    for version in [
        PACKAGE_MIR_ARTIFACT_VERSION - 1,
        PACKAGE_MIR_ARTIFACT_VERSION + 1,
    ] {
        let mut text = text_image();
        text.version = version;
        let encoded = encode_text_image(&text).expect("encode text image");
        assert!(matches!(
            decode_text_image(&encoded, "0.79.0"),
            Err(FmirImageError::VersionMismatch { actual, expected: PACKAGE_MIR_ARTIFACT_VERSION }) if actual == version
        ));
        let mut binary = binary_image();
        binary.version = version;
        let bytes = encode_binary_image(&binary).expect("encode binary image");
        assert!(matches!(
            decode_binary_image(&bytes, "0.79.0"),
            Err(FmirImageError::VersionMismatch { actual, expected: PACKAGE_MIR_ARTIFACT_VERSION }) if actual == version
        ));
    }
}

#[test]
fn decode_rejects_wrong_target() {
    let mut image = binary_image();
    image.target = "scena".to_owned();
    let bytes = encode_binary_image(&image).expect("encode binary image");
    assert!(matches!(
        decode_binary_image(&bytes, "0.79.0"),
        Err(FmirImageError::TargetMismatch { found, expected: FMIR_TARGET_NAME }) if found == "scena"
    ));
}

#[test]
fn decode_rejects_mismatched_toolchain() {
    let mut image = text_image();
    image.toolchain.faber_cli_version = "0.78.0".to_owned();
    let text = encode_text_image(&image).expect("encode text image");
    assert!(matches!(
        decode_text_image(&text, "0.79.0"),
        Err(FmirImageError::ToolchainMismatch { found, expected }) if found == "0.78.0" && expected == "0.79.0"
    ));
}

#[test]
fn decode_rejects_garbage_fail_closed() {
    assert!(matches!(
        decode_text_image("not toml at all {{{", "0.79.0"),
        Err(FmirImageError::Parse(_))
    ));
    // Leading byte has the continuation bit set, so the first varint is
    // malformed; neither the pre-scan nor the full decode can read it.
    assert!(matches!(
        decode_binary_image(b"\x80\xff\xfe\xfd", "0.79.0"),
        Err(FmirImageError::Parse(_))
    ));
}

#[test]
fn compilation_modes_round_trip_in_both_image_formats() {
    for mode in [
        radix_types::DeviceMode::Explicit,
        radix_types::DeviceMode::Eligible,
    ] {
        let mut image = text_image();
        image.toolchain.device_mode = mode;
        let encoded = encode_text_image(&image).expect("encode text");
        assert_eq!(
            decode_text_image(&encoded, "0.79.0")
                .expect("decode text")
                .toolchain
                .device_mode,
            mode
        );
        let mut image = binary_image();
        image.toolchain.device_mode = mode;
        let encoded = encode_binary_image(&image).expect("encode binary");
        assert_eq!(
            decode_binary_image(&encoded, "0.79.0")
                .expect("decode binary")
                .toolchain
                .device_mode,
            mode
        );
    }
}

#[test]
fn text_image_requires_known_compilation_mode() {
    let encoded = encode_text_image(&text_image()).expect("encode text");
    for broken in [
        encoded.replace("device_mode = \"explicit\"\n", ""),
        encoded.replace("device_mode = \"explicit\"", "device_mode = \"unknown\""),
    ] {
        assert!(matches!(
            decode_text_image(&broken, "0.79.0"),
            Err(FmirImageError::Parse(..))
        ));
    }
}

#[test]
fn legacy_text_layout_is_rejected_before_new_policy_field_decode() {
    let text = encode_text_image(&text_image())
        .expect("encode image")
        .replace(
            &format!("version = {PACKAGE_MIR_ARTIFACT_VERSION}"),
            "version = 9",
        )
        .replace("device_mode = \"explicit\"\n", "");
    assert!(matches!(
        decode_text_image(&text, "0.79.0"),
        Err(FmirImageError::VersionMismatch {
            actual: 9,
            expected: PACKAGE_MIR_ARTIFACT_VERSION
        })
    ));
}

#[test]
fn legacy_binary_layout_is_rejected_before_policy_field_decode() {
    assert!(matches!(
        decode_binary_image(&[9], "0.79.0"),
        Err(FmirImageError::VersionMismatch {
            actual: 9,
            expected: PACKAGE_MIR_ARTIFACT_VERSION
        })
    ));
}

#[test]
fn a_kernel_call_body_origin_round_trips_through_the_binary_image() {
    use radix_hir::DefId;
    use radix_lexer::Span;
    use radix_mir::device::{
        KernelTier, MirDeviceFunctionMetadata, MirDeviceRole, MirRefusedBackends,
    };
    use radix_mir::{
        MirBlock, MirBlockId, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
        MirKernelShaderStage, MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind,
    };

    let mut image = binary_image();
    let function = |id: u32, source: Option<DefId>, stage: Option<MirKernelShaderStage>| {
        radix_mir::MirFunction {
            id: MirFunctionId(id),
            source,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: stage,
            span: Span::default(),
        }
    };
    image.program = MirProgram {
        functions: vec![
            function(0, Some(DefId(0)), None),
            function(1, None, Some(MirKernelShaderStage::Compute)),
        ],
    };
    image.device_function_metadata = vec![crate::schema::FmirDeviceFunctionMetadata {
        function: MirFunctionId(1),
        metadata: MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity {
                parent: MirFunctionId(0),
                ordinal: 0,
            },
            role: MirDeviceRole::Fragment,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Private,
            origin: MirFunctionOrigin::KernelCallBody,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: KernelTier::Default,
            prelaunch: None,
        },
    }];

    // Missing fields in older text layouts use the non-cooperative lane mode.
    let mut text = serde_json::to_value(image.device_function_metadata[0].metadata).unwrap();
    text.as_object_mut().unwrap().remove("lane_region_mode");
    let decoded: MirDeviceFunctionMetadata = serde_json::from_value(text).unwrap();
    assert_eq!(
        decoded.lane_region_mode,
        radix_mir::device::MirThreadRegionMode::Lane
    );

    for mode in [
        radix_mir::device::MirThreadRegionMode::Lane,
        radix_mir::device::MirThreadRegionMode::Group,
    ] {
        image.device_function_metadata[0].metadata.lane_region_mode = mode;
        let bytes = encode_binary_image(&image).expect("encode image with a call body");
        let decoded = decode_binary_image(&bytes, "0.79.0").expect("decode admits the call body");
        assert_eq!(
            decoded.device_function_metadata[0].metadata.origin,
            MirFunctionOrigin::KernelCallBody
        );
        assert_eq!(
            decoded.device_function_metadata[0]
                .metadata
                .lane_region_mode,
            mode
        );
        assert_eq!(decoded.program, image.program);
    }
}

#[test]
fn a_prelaunch_function_id_round_trips_through_the_binary_image() {
    use radix_hir::DefId;
    use radix_lexer::Span;
    use radix_mir::device::{
        KernelTier, MirDeviceFunctionMetadata, MirDeviceRole, MirRefusedBackends,
    };
    use radix_mir::{
        MirBlock, MirBlockId, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
        MirKernelShaderStage, MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind,
    };

    let mut image = binary_image();
    let function = |id: u32, source: Option<DefId>, stage: Option<MirKernelShaderStage>| {
        radix_mir::MirFunction {
            id: MirFunctionId(id),
            source,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: stage,
            span: Span::default(),
        }
    };
    image.program = MirProgram {
        functions: vec![
            function(0, Some(DefId(0)), None),
            function(1, None, None),
            function(2, None, Some(MirKernelShaderStage::Compute)),
        ],
    };
    image.device_function_metadata = vec![crate::schema::FmirDeviceFunctionMetadata {
        function: MirFunctionId(2),
        metadata: MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity {
                parent: MirFunctionId(0),
                ordinal: 0,
            },
            role: MirDeviceRole::Fragment,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Private,
            origin: MirFunctionOrigin::KernelCallBody,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: KernelTier::Default,
            prelaunch: Some(MirFunctionId(1)),
        },
    }];

    let bytes = encode_binary_image(&image).expect("encode image with a prelaunch guard");
    let decoded = decode_binary_image(&bytes, "0.79.0").expect("decode admits the prelaunch id");
    assert_eq!(
        decoded.device_function_metadata[0].metadata.prelaunch,
        Some(MirFunctionId(1))
    );
    assert_eq!(decoded.program, image.program);
}

#[test]
fn inferred_provenance_admits_every_mode_and_keeps_structure_strict() {
    use radix_hir::DefId;
    use radix_lexer::Span;
    use radix_mir::device::{
        KernelTier, MirDeviceFunctionMetadata, MirDeviceRole, MirRefusedBackends,
    };
    use radix_mir::{
        MirBlock, MirBlockId, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
        MirKernelShaderStage, MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind,
    };

    let mut image = binary_image();
    let function = |id: u32, source: Option<DefId>, stage: Option<MirKernelShaderStage>| {
        radix_mir::MirFunction {
            id: MirFunctionId(id),
            source,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: radix_mir::MirType::semantic(radix_types::TypeId(0)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: stage,
            span: Span::default(),
        }
    };
    image.program = MirProgram {
        functions: vec![
            function(0, Some(DefId(0)), None),
            function(1, None, Some(MirKernelShaderStage::Compute)),
        ],
    };
    image.device_function_metadata = vec![crate::schema::FmirDeviceFunctionMetadata {
        function: MirFunctionId(1),
        metadata: MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity {
                parent: MirFunctionId(0),
                ordinal: 0,
            },
            role: MirDeviceRole::Fragment,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Private,
            origin: MirFunctionOrigin::KernelCallBody,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: KernelTier::Default,
            prelaunch: None,
        },
    }];

    for (origin, role) in [
        (
            MirFunctionOrigin::InferredKernelEntry,
            MirDeviceRole::Kernel,
        ),
        (
            MirFunctionOrigin::InferredKernelHelper,
            MirDeviceRole::Fragment,
        ),
    ] {
        image.device_function_metadata[0].metadata.origin = origin;
        image.device_function_metadata[0].metadata.role = role;
        let admit = |image: &FmirBinaryImageFile| {
            admit_function_metadata(&image.program, &image.device_function_metadata)
        };
        // Verified local helpers are admitted in every device mode, so
        // inferred provenance is no longer an explicit-mode artifact error.
        assert!(admit(&image).is_ok());
        image.device_function_metadata[0].metadata.visibility = MirFunctionVisibility::Public;
        assert!(matches!(
            admit(&image),
            Err(FmirImageError::FunctionMetadataInvalid { detail })
                if detail == "inconsistent provenance for function 1"
        ));
        image.device_function_metadata[0].metadata.visibility = MirFunctionVisibility::Private;
        if origin == MirFunctionOrigin::InferredKernelEntry {
            image.device_function_metadata[0].metadata.role = MirDeviceRole::Fragment;
            assert!(matches!(
                admit(&image),
                Err(FmirImageError::FunctionMetadataInvalid { detail })
                    if detail == "inconsistent provenance for function 1"
            ));
        }
    }
}

#[test]
fn host_lane_launch_round_trips_binary_and_text() {
    use radix_mir::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirHostLaneCaptureMode,
        MirHostLaneLaunch, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
        MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    };
    let table = TypeTable::new();
    let vacuum = MirType::semantic(table.primitive(radix_types::Primitive::Void));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(7),
            captures: vec![
                MirHostLaneCaptureMode::Owned,
                MirHostLaneCaptureMode::Ref,
                MirHostLaneCaptureMode::MutRef,
            ],
            min_parallel_lanes: 17,
        }),
        args: vec![
            MirOperand::Constant(MirConstant::Int(9)),
            MirOperand::Constant(MirConstant::Bool(true)),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Place(MirPlace::local(MirLocalId(3))),
        ],
        return_ty: vacuum,
    };
    let span = radix_lexer::Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: call.clone(),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let mut text = text_image();
    text.program.json = serde_json::to_string(&program).unwrap();
    let decoded_text = decode_text_image(&encode_text_image(&text).unwrap(), "0.79.0").unwrap();
    let text_program: MirProgram = serde_json::from_str(&decoded_text.program.json).unwrap();
    let mut binary = binary_image();
    binary.program = program;
    let binary_program = decode_binary_image(&encode_binary_image(&binary).unwrap(), "0.79.0")
        .unwrap()
        .program;
    for program in [text_program, binary_program] {
        let MirStatementKind::RuntimeCall {
            destination,
            call: decoded,
        } = &program.functions[0].blocks[0].statements[0].kind
        else {
            panic!("missing launch")
        };
        assert!(destination.is_none());
        assert_eq!(decoded, &call);
    }
}

#[test]
fn host_lane_previous_version_rejected_before_binary_payload() {
    assert!(
        matches!(decode_binary_image(&[(PACKAGE_MIR_ARTIFACT_VERSION - 1) as u8], "0.79.0"),
        Err(FmirImageError::VersionMismatch { actual, expected: PACKAGE_MIR_ARTIFACT_VERSION }) if actual == PACKAGE_MIR_ARTIFACT_VERSION - 1)
    );
}

/// The internal axis-permutation carrier survives both image encodings with
/// its checked map intact; decoding re-checks the bijection, so a corrupted
/// map fails closed.
#[test]
fn tensor_permute_round_trips_binary_and_text() {
    use radix_mir::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirOperand,
        MirRuntimeCall, MirStatement, MirStatementKind, MirTensorPermute, MirTerminator,
        MirTerminatorKind, MirType,
    };
    let table = TypeTable::new();
    let vacuum = MirType::semantic(table.primitive(radix_types::Primitive::Void));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorPermute(MirTensorPermute::from_usizes(&[1, 0]).unwrap()),
        args: vec![MirOperand::Constant(MirConstant::Int(9))],
        return_ty: vacuum,
    };
    let span = radix_lexer::Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: call.clone(),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let mut text = text_image();
    text.program.json = serde_json::to_string(&program).unwrap();
    let decoded_text = decode_text_image(&encode_text_image(&text).unwrap(), "0.79.0").unwrap();
    let text_program: MirProgram = serde_json::from_str(&decoded_text.program.json).unwrap();
    let mut binary = binary_image();
    binary.program = program;
    let binary_program = decode_binary_image(&encode_binary_image(&binary).unwrap(), "0.79.0")
        .unwrap()
        .program;
    for program in [text_program, binary_program] {
        let MirStatementKind::RuntimeCall { call: decoded, .. } =
            &program.functions[0].blocks[0].statements[0].kind
        else {
            panic!("missing permute")
        };
        assert_eq!(decoded, &call);
    }

    // Deserialization is checked: a bijection-violating map cannot decode.
    let mut corrupt = text_image();
    let mut value: serde_json::Value = serde_json::from_str(&text.program.json).unwrap();
    value["functions"][0]["blocks"][0]["statements"][0]["kind"]["RuntimeCall"]["call"]["intrinsic"]
        ["TensorPermute"] = serde_json::json!([1, 1]);
    corrupt.program.json = serde_json::to_string(&value).unwrap();
    let decoded_text = decode_text_image(&encode_text_image(&corrupt).unwrap(), "0.79.0").unwrap();
    assert!(serde_json::from_str::<MirProgram>(&decoded_text.program.json).is_err());
}
