//! The source parameterized-float bitcasts and widening through MIR and lane KIR.

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

const SOURCE: &str = r#"
@ kernel
fn copy_e4(float[1, 4, 3] value) → float[1, 4, 3] {
    return value
}
@ public
kernel decode(tensor<u32, [256]> input, mut tensor<u32, [256]> r0, mut tensor<u32, [256]> r1, mut tensor<u32, [256]> r2, mut tensor<u32, [256]> f0, mut tensor<u32, [256]> f1, mut tensor<u32, [256]> f2, mut tensor<u32, [256]> h0, mut tensor<u32, [256]> h1, mut tensor<u32, [256]> h2, mut tensor<u32, [256]> b0, mut tensor<u32, [256]> b1, mut tensor<u32, [256]> b2) → void {
    for from input at [i] thread lane let v {
        let b8 raw ← (v ↦ u8 ⊥ 0) ↦ b8
        let float[0, 8, 0] a ← raw ↦ float[0, 8, 0]
        let float[1, 4, 3] b ← raw ↦ float[1, 4, 3]
        let float[1, 4, 3] b_copy ← copy_e4(b)
        let bits[4] low ← ((v % 16) ↦ unsigned[4] ⊥ 0) ↦ bits[4]
        let float[1, 2, 1] c ← low ↦ float[1, 2, 1]
        r0[[i]] ← (a ↦ b8) ↦ u8 ↦ u32
        r1[[i]] ← (b_copy ↦ b8) ↦ u8 ↦ u32
        r2[[i]] ← (c ↦ bits[4]) ↦ unsigned[4] ↦ u32
        f0[[i]] ← ((a ↦ f32) ↦ b32) ↦ u32
        f1[[i]] ← ((b ↦ f32) ↦ b32) ↦ u32
        f2[[i]] ← ((c ↦ f32) ↦ b32) ↦ u32
        h0[[i]] ← ((a ↦ f16) ↦ b16) ↦ u16 ↦ u32
        h1[[i]] ← ((b ↦ f16) ↦ b16) ↦ u16 ↦ u32
        h2[[i]] ← ((c ↦ f16) ↦ b16) ↦ u16 ↦ u32
        b0[[i]] ← ((a ↦ bf16) ↦ b16) ↦ u16 ↦ u32
        b1[[i]] ← ((b ↦ bf16) ↦ b16) ↦ u16 ↦ u32
        b2[[i]] ← ((c ↦ bf16) ↦ b16) ↦ u16 ↦ u32
    }
}
main {}
"#;
fn lower(
    source: &str,
    target: &radix_kir::Target,
) -> Result<radix_kir::Program, radix_kir_lower::LowerError> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirMetal);
    config.erase_coordinate_ranges = true;
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(program.kernels.len(), 1);
    let unit = &program.kernels[0];
    let emission = &emissions[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan)
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context: lowered.validated.validation(),
        domain: Some(*source_resource),
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    radix_kir_lower::lane::lower_spanned_lane_kernel(
        &kernel,
        target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
}

#[test]
fn source_param_float_bitcasts_and_widening() {
    let target = radix_kir::Target::metal();
    let kir = lower(SOURCE, &target).expect("lane lowering");
    radix_kir::validate(&kir, &target).expect("Metal KIR validates");
    let nvptx = radix_kir::Target::nvptx_sm80();
    let cuda_kir = lower(SOURCE, &nvptx).expect("CUDA lane lowering");
    radix_kir::validate(&cuda_kir, &nvptx).expect("CUDA KIR validates");
    let mut memory = radix_kir_oracle::Memory::new().with_buffer(
        "b0",
        radix_kir_oracle::Buffer::from_u32(&(0..256).collect::<Vec<_>>()),
    );
    for n in 1..=12 {
        memory = memory.with_buffer(
            &format!("b{n}"),
            radix_kir_oracle::Buffer::from_u32(&[0; 256]),
        );
    }
    let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
    assert!(result.fault.is_none(), "{result:?}");
    for i in 0..256usize {
        let values = [ue(i as u32), e4(i as u32), e2((i % 16) as u32)];
        for j in 0..3 {
            assert_eq!(
                memory.buffers[&format!("b{}", 1 + j)].u32s()[i],
                if j == 2 { (i % 16) as u32 } else { i as u32 }
            );
            let bits = memory.buffers[&format!("b{}", 4 + j)].u32s()[i];
            if values[j].is_nan() {
                assert!(f32::from_bits(bits).is_nan());
            } else {
                assert_eq!(bits, values[j].to_bits(), "format {j}, encoding {i}");
            }
            for (base, format) in [
                (7, radix_kir::ir::FloatBits::Half),
                (10, radix_kir::ir::FloatBits::Brain),
            ] {
                let actual = memory.buffers[&format!("b{}", base + j)].u32s()[i];
                let expected = radix_kir::semantics::float_to_bits(values[j], format);
                if values[j].is_nan() {
                    assert!(radix_kir::semantics::float_from_bits(actual, format).is_nan());
                } else {
                    assert_eq!(actual, expected, "format {j}, encoding {i}");
                }
            }
        }
    }
}

fn ue(x: u32) -> f32 {
    if x == 255 {
        f32::NAN
    } else {
        2f32.powi(x as i32 - 127)
    }
}
fn e4(x: u32) -> f32 {
    radix_types::FloatFormat::new(true, 4, 3)
        .unwrap()
        .decode_to_f64(x.into()) as f32
}
fn e2(x: u32) -> f32 {
    radix_types::FloatFormat::new(true, 2, 1)
        .unwrap()
        .decode_to_f64(x.into()) as f32
}

#[test]
fn packed_parameterized_float_inputs_decode_on_all_profiles() {
    let source = r#"
@ public
kernel decode(tensor<float[4, 3], [4]> a, tensor<float[0, 8, 0], [4]> b, mut tensor<u32, [4]> out_a, mut tensor<u32, [4]> out_b) → void {
    for from a at [i] thread lane let x {
        out_a[[i]] ← ((x ↦ f32) ↦ b32) ↦ u32
        out_b[[i]] ← ((b[[i]] ↦ f32) ↦ b32) ↦ u32
    }
}
main {}
"#;
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = lower(source, &target).expect("packed float lowering");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("b0", radix_kir_oracle::Buffer::from_u32(&[0x7f78_8038]))
            .with_buffer("b1", radix_kir_oracle::Buffer::from_u32(&[0xff80_7f00]))
            .with_buffer("b2", radix_kir_oracle::Buffer::from_u32(&[0; 4]))
            .with_buffer("b3", radix_kir_oracle::Buffer::from_u32(&[0; 4]));
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        for (buffer, format, raw) in [
            (
                "b2",
                radix_types::FloatFormat::new(true, 4, 3).unwrap(),
                [0x38, 0x80, 0x78, 0x7f],
            ),
            (
                "b3",
                radix_types::FloatFormat::new(false, 8, 0).unwrap(),
                [0, 0x7f, 0x80, 0xff],
            ),
        ] {
            for (actual, raw) in memory.buffers[buffer].u32s().iter().zip(raw) {
                let expected = format.decode_to_f64(raw) as f32;
                if expected.is_nan() {
                    assert!(f32::from_bits(*actual).is_nan());
                } else {
                    assert_eq!(*actual, expected.to_bits());
                }
            }
        }
    }
}

#[test]
fn parameterized_float_arithmetic_and_literals_are_refused() {
    let target = radix_kir::Target::metal();
    for (replacement, expected) in [
        (
            "let float[1, 4, 3] b ← 1.0",
            "literal assignment to a parameterized float",
        ),
        (
            "let float[1, 4, 3] b ← 1",
            "literal assignment to a parameterized float",
        ),
        (
            "let float[1, 4, 3] b ← raw ↦ float[1, 4, 3]\n        let float[1, 4, 3] neg ← -b\n        f1[[i]] ← ((neg ↦ f32) ↦ b32) ↦ u32",
            "unary operation on a parameterized float",
        ),
        (
            "let float[1, 4, 3] b ← raw ↦ float[1, 4, 3]\n        let float[1, 4, 3] sum ← b + b\n        f1[[i]] ← ((sum ↦ f32) ↦ b32) ↦ u32",
            "binary operation on a parameterized float",
        ),
    ] {
        let source = SOURCE.replace("let float[1, 4, 3] b ← raw ↦ float[1, 4, 3]", replacement);
        let error = lower(&source, &target).unwrap_err();
        assert!(format!("{error:?}").contains(expected), "{error:?}");
    }
}

#[test]
fn f32_narrowing_to_parameterized_floats() {
    let source = r#"
@ public
kernel narrow(tensor<u32, [256]> input, mut tensor<u32, [256]> a, mut tensor<u32, [256]> b, mut tensor<u32, [256]> c) → void {
    for from input at [i] thread lane let raw {
        let f32 value ← (raw ↦ b32) ↦ f32
        let float[4, 3] e4 ← value ↦ float[4, 3]
        let float[1, 2, 1] e2 ← value ↦ float[1, 2, 1]
        let float[0, 8, 0] ue ← value ↦ float[0, 8, 0]
        c[[i]] ← (ue ↦ b8) ↦ u8 ↦ u32
        a[[i]] ← (e4 ↦ b8) ↦ u8 ↦ u32
        b[[i]] ← (e2 ↦ bits[4]) ↦ unsigned[4] ↦ u32
    }
}
main {}
"#;
    let e4 = radix_types::FloatFormat::new(true, 4, 3).unwrap();
    let e2 = radix_types::FloatFormat::new(true, 2, 1).unwrap();
    let ue = radix_types::FloatFormat::new(false, 8, 0).unwrap();
    let mut inputs = vec![
        0,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7f80_0001,
        0xffc0_0000,
        0x7fc0_0001,
        0x0000_0001,
    ];
    // Midpoints and their adjacent f32 values cover ties, subnormals and overflow.
    for code in 1..=0x78 {
        let lo = e4.decode_to_f64(code - 1);
        let hi = if code == 0x78 {
            256.0
        } else {
            e4.decode_to_f64(code)
        };
        let midpoint = ((lo + hi) * 0.5) as f32;
        inputs.push(midpoint.to_bits());
        inputs.push(midpoint.to_bits() + 1);
    }
    inputs.extend([
        0x001f_ffff,
        0x0020_0000,
        0x0040_0000,
        0x7f00_0000,
        0x7f00_0001,
    ]);
    inputs.resize(256, 0);
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = lower(source, &target).expect("narrowing lowering");
        radix_kir::validate(&kir, &target).expect("KIR validates");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("b0", radix_kir_oracle::Buffer::from_u32(&inputs))
            .with_buffer("b1", radix_kir_oracle::Buffer::from_u32(&[0; 256]))
            .with_buffer("b2", radix_kir_oracle::Buffer::from_u32(&[0; 256]))
            .with_buffer("b3", radix_kir_oracle::Buffer::from_u32(&[0; 256]));
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        for (i, bits) in inputs.iter().enumerate() {
            let value = f64::from(f32::from_bits(*bits));
            for (buffer, format) in [("b1", e4), ("b2", e2), ("b3", ue)] {
                assert_eq!(
                    u64::from(memory.buffers[buffer].u32s()[i]),
                    format.encode_f64(value),
                    "{buffer} {bits:08x}"
                );
            }
        }
    }
}

#[test]
fn parameterized_float_cross_format_conversions() {
    let source = r#"
@ public
kernel convert_formats(tensor<u32, [256]> input, mut tensor<u32, [256]> a, mut tensor<u32, [256]> b) → void {
    for from input at [i] thread lane let raw {
        let b8 bits ← (raw ↦ u8 ⊥ 0) ↦ b8
        let float[4, 3] e4 ← bits ↦ float[4, 3]
        let float[0, 8, 0] ue ← bits ↦ float[0, 8, 0]
        let float[0, 8, 0] to_ue ← e4 ↦ float[0, 8, 0]
        let float[4, 3] to_e4 ← ue ↦ float[4, 3]
        a[[i]] ← (to_ue ↦ b8) ↦ u8 ↦ u32
        b[[i]] ← (to_e4 ↦ b8) ↦ u8 ↦ u32
    }
}
main {}
"#;
    let e4 = radix_types::FloatFormat::new(true, 4, 3).unwrap();
    let ue = radix_types::FloatFormat::new(false, 8, 0).unwrap();
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = lower(source, &target).expect("cross-format lowering");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_u32(&(0..256).collect::<Vec<_>>()),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_u32(&[0; 256]))
            .with_buffer("b2", radix_kir_oracle::Buffer::from_u32(&[0; 256]));
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        for raw in 0..256 {
            for (buffer, from, to) in [("b1", e4, ue), ("b2", ue, e4)] {
                assert_eq!(
                    u64::from(memory.buffers[buffer].u32s()[raw as usize]),
                    to.encode_f64(from.decode_to_f64(raw)),
                    "{buffer} {raw}"
                );
            }
        }
    }
}

#[test]
fn parameterized_float_integer_conversions() {
    let source = r#"
@ public
kernel convert_ints(tensor<u32, [256]> input, mut tensor<i32, [256]> a, mut tensor<i32, [256]> b, mut tensor<u32, [256]> c, mut tensor<u32, [256]> d, mut tensor<u32, [256]> e, mut tensor<u32, [256]> f) → void {
    for from input at [i] thread lane let raw {
        let u8 n ← raw ↦ u8 ⊥ 0
        let b8 bits ← n ↦ b8
        let float[4, 3] e4 ← bits ↦ float[4, 3]
        let float[0, 8, 0] ue ← bits ↦ float[0, 8, 0]
        a[[i]] ← e4 ↦ i32 via trunc ⊥ 42
        b[[i]] ← ue ↦ i32 via trunc ⊥ 42
        let float[4, 3] from_n ← n ↦ float[4, 3]
        let float[0, 8, 0] ue_n ← n ↦ float[0, 8, 0]
        c[[i]] ← (from_n ↦ b8) ↦ u8 ↦ u32
        d[[i]] ← (ue_n ↦ b8) ↦ u8 ↦ u32
        let i16 sn ← ((raw ↦ i32 ⊥ 0) * 257 - 32768) ↦ i16 ⊥ 0
        let float[4, 3] e4_sn ← sn ↦ float[4, 3]
        let float[0, 8, 0] ue_sn ← sn ↦ float[0, 8, 0]
        e[[i]] ← (e4_sn ↦ b8) ↦ u8 ↦ u32
        f[[i]] ← (ue_sn ↦ b8) ↦ u8 ↦ u32
    }
}
main {}
"#;
    let e4 = radix_types::FloatFormat::new(true, 4, 3).unwrap();
    let ue = radix_types::FloatFormat::new(false, 8, 0).unwrap();
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = lower(source, &target).expect("integer conversions");
        radix_kir::validate(&kir, &target).expect("KIR validates");
        let mut memory = radix_kir_oracle::Memory::new().with_buffer(
            "b0",
            radix_kir_oracle::Buffer::from_u32(&(0..256).collect::<Vec<_>>()),
        );
        for n in 1..=2 {
            memory = memory.with_buffer(
                &format!("b{n}"),
                radix_kir_oracle::Buffer::from_i32(&[0; 256]),
            );
        }
        for n in 3..=6 {
            memory = memory.with_buffer(
                &format!("b{n}"),
                radix_kir_oracle::Buffer::from_u32(&[0; 256]),
            );
        }
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        for raw in 0..256 {
            for (buffer, format) in [("b1", e4), ("b2", ue)] {
                let value = format.decode_to_f64(raw);
                let expected =
                    if value.is_finite() && value >= i32::MIN as f64 && value < 2147483648.0 {
                        value.trunc() as i32
                    } else {
                        42
                    };
                assert_eq!(
                    memory.buffers[buffer].i32s()[raw as usize],
                    expected,
                    "{buffer} {raw}"
                );
            }
            for (buffer, format) in [("b3", e4), ("b4", ue)] {
                assert_eq!(
                    u64::from(memory.buffers[buffer].u32s()[raw as usize]),
                    format.encode_f64(raw as f64),
                    "{buffer} {raw}"
                );
            }
            for (buffer, format) in [("b5", e4), ("b6", ue)] {
                let signed = raw as i32 * 257 - 32768;
                assert_eq!(
                    u64::from(memory.buffers[buffer].u32s()[raw as usize]),
                    format.encode_f64(f64::from(signed)),
                    "{buffer} {signed}"
                );
            }
        }
    }
}

#[test]
fn parameterized_float_from_32_bit_integers() {
    let source = r#"
@ public
kernel convert_wide(tensor<u32, [256]> input, mut tensor<u32, [256]> a, mut tensor<u32, [256]> b, mut tensor<u32, [256]> c, mut tensor<u32, [256]> d, mut tensor<u32, [256]> e, mut tensor<u32, [256]> f) → void {
    for from input at [i] thread lane let raw {
        let i32 signed ← (raw ↦ b32) ↦ i32
        let float[4, 3] x ← raw ↦ float[4, 3]
        let float[4, 3] y ← signed ↦ float[4, 3]
        let float[1, 2, 1] z ← raw ↦ float[1, 2, 1]
        let float[1, 2, 1] w ← signed ↦ float[1, 2, 1]
        let float[0, 8, 0] u ← raw ↦ float[0, 8, 0]
        let float[0, 8, 0] v ← signed ↦ float[0, 8, 0]
        a[[i]] ← (x ↦ b8) ↦ u8 ↦ u32
        b[[i]] ← (y ↦ b8) ↦ u8 ↦ u32
        c[[i]] ← (z ↦ bits[4]) ↦ unsigned[4] ↦ u32
        d[[i]] ← (w ↦ bits[4]) ↦ unsigned[4] ↦ u32
        e[[i]] ← (u ↦ b8) ↦ u8 ↦ u32
        f[[i]] ← (v ↦ b8) ↦ u8 ↦ u32
    }
}
main {}
"#;
    let mut inputs: Vec<u32> = (0..128).map(|x| x * 3).collect();
    inputs.extend((0..120).map(|x| (-(x as i32 * 3)) as u32));
    inputs.extend([
        i32::MAX as u32,
        i32::MIN as u32,
        u32::MAX,
        16_777_215,
        16_777_216,
        16_777_217,
        0x8000_0001,
        0x7fff_fffe,
    ]);
    let e4 = radix_types::FloatFormat::new(true, 4, 3).unwrap();
    let e2 = radix_types::FloatFormat::new(true, 2, 1).unwrap();
    let ue = radix_types::FloatFormat::new(false, 8, 0).unwrap();
    for target in [
        radix_kir::Target::cranelift(),
        radix_kir::Target::metal(),
        radix_kir::Target::nvptx_sm80(),
    ] {
        let kir = lower(source, &target).expect("32-bit integer conversions");
        radix_kir::validate(&kir, &target).expect("KIR validates");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("b0", radix_kir_oracle::Buffer::from_u32(&inputs));
        for n in 1..=6 {
            memory = memory.with_buffer(
                &format!("b{n}"),
                radix_kir_oracle::Buffer::from_u32(&[0; 256]),
            );
        }
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        for (i, &raw) in inputs.iter().enumerate() {
            for (buffer, format, value) in [
                ("b1", e4, raw as f64),
                ("b2", e4, (raw as i32) as f64),
                ("b3", e2, raw as f64),
                ("b4", e2, (raw as i32) as f64),
                ("b5", ue, raw as f64),
                ("b6", ue, (raw as i32) as f64),
            ] {
                assert_eq!(
                    u64::from(memory.buffers[buffer].u32s()[i]),
                    format.encode_f64(value),
                    "{buffer} {raw}"
                );
            }
        }
    }
}
