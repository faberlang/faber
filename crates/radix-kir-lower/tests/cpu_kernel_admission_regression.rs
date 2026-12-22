//! CPU (`clif-jit`) kernel admission regressions for:
//! - enclosing-scope scalar captures inside scan and grid-reduction bodies
//!   when constant-argument specialization substitutes the captured parameter;
//! - non-float scalar kernel entry returns specialized to a literal;
//! - 2D lane kernels with chained border-guard disjunctions and affine `i64`
//!   coordinate arithmetic (`kernel-heat2d`).

use radix_hir::LibraryRegistry;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, Program, ScalarType, Target};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;

fn lower_all_for_cpu(name: &str, source: &str) -> Vec<(String, Vec<Program>)> {
    lower_all_for_target(name, source, &Target::cranelift())
}

fn lower_all_for_target(name: &str, source: &str, target: &Target) -> Vec<(String, Vec<Program>)> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{name}: parse errors: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "{name}: semantic errors: {:?}",
        analysis.diagnostics
    );
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("{name}: MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap_or_else(|error| panic!("{name}: device program failed: {error:?}"));
    assert!(
        !device_program.kernels.is_empty(),
        "{name}: expected at least one device kernel"
    );

    let mut lowered_kernels = Vec::with_capacity(device_program.kernels.len());
    for (unit, emission) in device_program.kernels.iter().zip(&emissions) {
        let programs = radix_kir_lower::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            unit,
            emission,
            target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{name}: kernel {} refused: {error:?}", unit.entry));
        for program in &programs {
            radix_kir::validate::validate(program, target).unwrap_or_else(|errors| {
                panic!(
                    "{name}: kernel {} validation failed: {errors:?}",
                    unit.entry
                )
            });
            let report = radix_kir::capability::report(program, target);
            if matches!(
                target.kind,
                radix_kir::TargetKind::Metal | radix_kir::TargetKind::Nvptx
            ) {
                assert!(
                    report
                        .needs
                        .iter()
                        .all(|need| need.feature
                            != radix_kir::capability::Feature::WideIntegerCarrier),
                    "{name}: kernel {} requires a wide integer carrier on {}",
                    unit.entry,
                    target.id
                );
            }
            assert!(
                report.is_supported(),
                "{name}: kernel {} refused on {}: {}",
                unit.entry,
                target.id,
                report.render()
            );
            match target.kind {
                radix_kir::TargetKind::Cranelift => {
                    ClifPrinter.print(program, target).unwrap();
                }
                radix_kir::TargetKind::Metal | radix_kir::TargetKind::Nvptx => {
                    radix_kir::validate(program, target).unwrap();
                }
                _ => unreachable!(),
            }
        }
        let symbol = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.id == unit.function)
            .and_then(|f| f.name)
            .map(|sym| lowered.interner.resolve(sym).to_owned())
            .unwrap_or_else(|| unit.entry.clone());
        lowered_kernels.push((symbol, programs));
    }
    lowered_kernels
}

fn read_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn read_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn constant_specialized_scan_capture_lowers_and_runs_on_cpu() {
    let source = r#"
@ public
kernel shifted_prefixes(tf32[4] xs, f32 offset) → tf32[4] {
    return scan via sum from xs at [i] order asc thread lane let value {
        return value + offset
    }
}

main {
    let tf32[4] xs ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tf32[4] out ← shifted_prefixes(xs, 1.0)
}
"#;
    let kernels = lower_all_for_cpu("reduction-outer-locals", source);
    let (_, programs) = kernels
        .iter()
        .find(|(name, _)| name == "shifted_prefixes")
        .expect("shifted_prefixes kernel");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 4))
        .with_extent("b0", 0, 4)
        .with_extent("b2", 0, 4);
    for program in programs {
        let outcome = run(program, &mut memory).expect("oracle runs shifted_prefixes");
        assert_eq!(outcome.fault, None);
    }
    assert_eq!(
        read_f32s(memory.buffer("b2").expect("output buffer").bytes()),
        vec![2.0, 5.0, 9.0, 14.0]
    );
}

#[test]
fn constant_specialized_grouped_scan_capture_lowers_and_runs_on_cpu() {
    let source = r#"
@ public
kernel grouped_prefixes(tf32[8] xs, f32 offset) → tf32[8] {
    return scan via sum from xs at [i] per (i % 2) order asc thread lane let value {
        return value + offset
    }
}

@ public
kernel grouped_prior_suffixes(tf32[8] xs, f32 offset) → tf32[8] {
    return scan via sum total exclusive from xs at [i] per (i % 2) order desc thread lane let value {
        return value + offset
    }
}

main {
    let tf32[8] xs ← [100000000.0, 2.0, 1.0, 3.0, -100000000.0, 4.0, 1.0, 5.0] ↦ tensor<f32, [8]>
    let tf32[8] prefixes ← grouped_prefixes(xs, 0.0)
    let tf32[8] suffixes ← grouped_prior_suffixes(xs, 0.0)
}
"#;
    let kernels = lower_all_for_cpu("exact-grouped-scan", source);
    let input = [100000000.0, 2.0, 1.0, 3.0, -100000000.0, 4.0, 1.0, 5.0];

    let (_, prefixes_programs) = kernels
        .iter()
        .find(|(name, _)| name == "grouped_prefixes")
        .expect("grouped_prefixes kernel");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 8))
        .with_extent("b0", 0, 8)
        .with_extent("b2", 0, 8);
    for program in prefixes_programs {
        let outcome = run(program, &mut memory).expect("oracle runs grouped_prefixes");
        assert_eq!(outcome.fault, None);
    }
    let prefixes = read_f32s(memory.buffer("b2").expect("prefixes buffer").bytes());
    assert_eq!(prefixes[6], 2.0);
    assert_eq!(prefixes[7], 14.0);

    let (_, suffixes_programs) = kernels
        .iter()
        .find(|(name, _)| name == "grouped_prior_suffixes")
        .expect("grouped_prior_suffixes kernel");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 8))
        .with_extent("b0", 0, 8)
        .with_extent("b2", 0, 8);
    for program in suffixes_programs {
        let outcome = run(program, &mut memory).expect("oracle runs grouped_prior_suffixes");
        assert_eq!(outcome.fault, None);
    }
    let suffixes = read_f32s(memory.buffer("b2").expect("suffixes buffer").bytes());
    assert_eq!(suffixes[2], -100000000.0);
    assert_eq!(suffixes[1], 12.0);
}

#[test]
fn constant_specialized_grid_reduce_capture_lowers_and_runs_on_cpu() {
    let source = r#"
@ public
kernel shifted_sum(tf32[4] xs, f32 offset, mut tf32[1] out) → void {
    out[[0]] ← reduce via sum from xs at [i] thread lane let value {
        return value + offset
    }
}

main {
    let tf32[4] xs ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tf32[1] out ← tf32[1] {}
    shifted_sum(xs, 2.0, mut out)
}
"#;
    let kernels = lower_all_for_cpu("grid-reduce-constant-capture", source);
    let (_, programs) = kernels
        .iter()
        .find(|(name, _)| name == "shifted_sum")
        .expect("shifted_sum kernel");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("b0", 0, 4)
        .with_extent("b2", 0, 1);
    for program in programs {
        let outcome = run(program, &mut memory).expect("oracle runs shifted_sum");
        assert_eq!(outcome.fault, None);
    }
    assert_eq!(
        read_f32s(memory.buffer("b2").expect("output buffer").bytes()),
        vec![18.0]
    );
}

#[test]
fn constant_specialized_u32_scalar_entry_return_lowers_and_runs_on_cpu() {
    let source = r#"
@ public
kernel identity(u32 value) → u32 {
    return value
}

main {
    let u32 value ← 4000000000
    let u32 out ← identity(value)
}
"#;
    let kernels = lower_all_for_cpu("u32-scalar-entry-return", source);
    let (_, programs) = kernels
        .iter()
        .find(|(name, _)| name == "identity")
        .expect("identity kernel");
    let mut memory = Memory::new().with_buffer("b1", Buffer::zeroed(ScalarType::U32, 1));
    for program in programs {
        let outcome = run(program, &mut memory).expect("oracle runs identity");
        assert_eq!(outcome.fault, None);
    }
    assert_eq!(
        memory.buffer("b1").expect("output buffer").bytes(),
        &4_000_000_000u32.to_le_bytes()
    );
}

#[test]
fn chained_border_guard_2d_lane_kernel_admits_and_runs_on_cpu() {
    let source = r#"
@ public
kernel initialize<size R, size C>(mut tensor<i32, [R, C]> m) → void {
    for from m at [r, c] thread lane let old {
        if r ≡ 0 or c ≡ 0 or r ≅ R - 1 or c ≅ C - 1 {
            m[[r, c]] ← 0
        }
        else {
            m[[r, c]] ← (7 * r + 11 * c + 3) % 256 ↦ i32 ⊥ 0
        }
    }
}

@ public
kernel step_kernel<size R, size C>(tensor<i32, [R, C]> source, mut tensor<i32, [R, C]> destination) → void {
    for from source at [r, c] thread lane let center {
        if r ≡ 0 or c ≡ 0 or r ≅ R - 1 or c ≅ C - 1 {
            destination[[r, c]] ← 0
        }
        else {
            destination[[r, c]] ← (source[[r - 1, c]] + source[[r + 1, c]] + source[[r, c - 1]] + source[[r, c + 1]] + 4 * center) / 8
        }
    }
}

@ public
kernel total<size R, size C>(tensor<i32, [R, C]> source, mut tensor<i32, [1]> result) → void {
    result[[0]] ← reduce via sum from source at [r, c] thread lane let value {
        return value
    }
}

fn solve<size R, size C>(mut tensor<i32, [R, C]> a, mut tensor<i32, [R, C]> b, mut tensor<i32, [1]> result, signed steps) → void {
    initialize(mut a)
    for exclusive steps let step {
        if step % 2 ≡ 0 {
            step_kernel(a, mut b)
            total(b, mut result)
        }
        else {
            step_kernel(b, mut a)
            total(a, mut result)
        }
    }
}

main {
    let size R ← 4
    let size C ← 4
    mut tensor<i32, [size R, size C]> a ← ti32[size R, size C] {}
    mut tensor<i32, [size R, size C]> b ← ti32[size R, size C] {}
    mut tensor<i32, [1]> result ← ti32[1] {}
    solve(mut a, mut b, mut result, 2)
}
"#;
    let kernels = lower_all_for_cpu("kernel-heat2d", source);
    let (_, init_programs) = kernels
        .iter()
        .find(|(name, _)| name == "initialize")
        .expect("initialize kernel");
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::zeroed(ScalarType::I32, 16))
        .with_extent("b0", 0, 4)
        .with_extent("b0", 1, 4);
    for program in init_programs {
        let outcome = run(program, &mut memory).expect("oracle runs initialize");
        assert_eq!(outcome.fault, None);
    }
    let got = read_i32s(memory.buffer("b0").expect("grid buffer").bytes());
    let mut expected = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            if r == 0 || c == 0 || r == 3 || c == 3 {
                expected.push(0);
            } else {
                expected.push((7 * r + 11 * c + 3) % 256);
            }
        }
    }
    assert_eq!(got, expected);
}

#[test]
fn decomposed_multi_output_subchain_restores_type_table_on_cpu() {
    let source = r#"
@ public
kernel two_stage(tf32[2, 3] x, tf32[2, 3] y) → f32 {
    let tf32[2, 3] a ← x + y
    let tf32[2, 3] b ← x - y
    let tf32[2, 3] s ← a.softmax()
    let tf32[2, 3] sb ← s + b
    return sb.sum()
}

main {
    let tf32[2, 3] x ← [[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]] ↦ tensor<f32, [2, 3]>
    let tf32[2, 3] y ← [[0.5, -0.5, 1.0], [1.0, 0.0, -1.0]] ↦ tensor<f32, [2, 3]>
    let f32 out ← two_stage(x, y)
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "semantic errors: {:?}",
        analysis.diagnostics
    );
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("MIR lowering failed: {errors:?}"));
    let (device_program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap_or_else(|error| panic!("device program failed: {error:?}"));
    let base_type_count = lowered
        .validated
        .validation()
        .types
        .as_table()
        .types()
        .len();
    let has_synthetic_return_ty = emissions.iter().any(|emission| {
        emission.types.is_some()
            && emission.function.return_ty.semantic_id().0 as usize >= base_type_count
    });
    assert!(
        has_synthetic_return_ty,
        "expected a decomposed subchain whose return_ty is interned only in emission.types"
    );
    let target = Target::cranelift();
    for (unit, emission) in device_program.kernels.iter().zip(&emissions) {
        let programs = radix_kir_lower::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            unit,
            emission,
            &target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("kernel {} refused: {error:?}", unit.entry));
        for program in &programs {
            radix_kir::validate::validate(program, &target)
                .unwrap_or_else(|errors| panic!("kernel {} invalid: {errors:?}", unit.entry));
            assert!(
                radix_kir::capability::report(program, &target).is_supported(),
                "kernel {} refused on CPU",
                unit.entry
            );
            ClifPrinter
                .print(program, &target)
                .unwrap_or_else(|error| panic!("kernel {} CLIF print: {error:?}", unit.entry));
        }
    }
}

#[test]
fn guarded_rank_two_checked_sum_admits_cpu() {
    let source = r#"
@ public
kernel read_topm_indices<size P, size M>(tensor<i32, [P, M]> ridx, mut tensor<i32, [P]> rsum) → void {
    for from rsum at [p] thread lane let e {
        mut i32 acc ← 0
        for exclusive M let m {
            let i32 picked ← ridx[[p, m]]
            if picked ≽ 0 {
                acc ← acc + picked
            }
        }
        rsum[[p]] ← acc
    }
}
main {
    mut tensor<i32, [2,3]> idx ← ti32[2,3] {}
    mut tensor<i32, [2]> total ← ti32[2] {}
    read_topm_indices(idx, mut total)
}
"#;
    for width in [3, 4] {
        let source = source.replace("[2,3]", &format!("[2,{width}]"));
        for target in [
            Target::cranelift(),
            Target::metal(),
            Target::metal4(),
            Target::nvptx_sm80(),
        ] {
            let kernels = lower_all_for_target("guarded rank two sum", &source, &target);
            let programs = &kernels
                .iter()
                .find(|(name, _)| name == "read_topm_indices")
                .unwrap()
                .1;
            let mut input = vec![0; 2 * width];
            input[0] = 1;
            input[1] = -1;
            input[width] = 2;
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_i32(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 2))
                .with_extent("b0", 0, 2)
                .with_extent("b0", 1, width as u64)
                .with_extent("b1", 0, 2);
            for program in programs {
                assert_eq!(run(program, &mut memory).unwrap().fault, None);
            }
            assert_eq!(read_i32s(memory.buffer("b1").unwrap().bytes()), vec![1, 2]);
            input[0] = i32::MAX;
            input[1] = 1;
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_i32(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 2))
                .with_extent("b0", 0, 2)
                .with_extent("b0", 1, width as u64)
                .with_extent("b1", 0, 2);
            let fault = programs
                .iter()
                .find_map(|program| run(program, &mut memory).unwrap().fault);
            assert!(matches!(
                fault.unwrap().kind,
                radix_kir_oracle::FaultKind::Explicit {
                    code: radix_kir::FAULT_FATAL_ARITHMETIC,
                    ..
                }
            ));
        }
    }
}

#[test]
fn guarded_rank_two_corpus_sources_lower() {
    for source in [
        include_str!("../../../corpus/behavior/guarded-rank-two-sum/main.fab"),
        include_str!("../../../corpus/behavior/guarded-rank-two-overflow/main.fab"),
    ] {
        let source = source.split_once("+++ faber\n").unwrap().1;
        lower_all_for_cpu("guarded rank two corpus", source);
    }
}
