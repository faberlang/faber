//! End-to-end source -> MIR -> KIR -> Validate -> Oracle/CLIF tests for
//! strict-prefix `thread group` folds with symbolic suffix extents and inline
//! pure multi-statement reduction bodies (`#2751`).

use radix_hir::LibraryRegistry;
use radix_kir::{Determinism, ScalarType, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_oracle::{Buffer, Memory};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

fn with_group_kernel<R>(
    case: &str,
    expected_name: &str,
    expected_group_axes: u8,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
    ) -> R,
) -> R {
    let source = case
        .split_once("+++ faber\n")
        .expect("a `+++ faber` section")
        .1;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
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
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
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
    assert_eq!(device.kernels.len(), 1, "expected one kernel");
    let unit = &device.kernels[0];
    let name = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == unit.function)
        .and_then(|function| function.name)
        .map(|sym| lowered.interner.resolve(sym).to_owned());
    assert_eq!(name.as_deref(), Some(expected_name));
    assert!(
        matches!(
            &unit.plan,
            CollectionKernelPlan::LaneGrid {
                group_outer_axes: Some(axes),
                ..
            } if *axes == expected_group_axes
        ),
        "unexpected kernel plan: {:?}",
        unit.plan
    );
    f(
        &lowered.validated,
        &lowered.device_function_metadata,
        unit,
        &emissions[0],
    )
}

fn read_f32s(memory: &Memory, name: &str, count: usize) -> Vec<f32> {
    let vals = memory.buffer(name).expect("buffer exists").f32s();
    assert_eq!(vals.len(), count);
    vals
}

fn count_folds_and_check_faults(stmts: &[radix_kir::Stmt], folds: &mut usize) {
    for stmt in stmts {
        match stmt {
            radix_kir::Stmt::Fold(_) => *folds += 1,
            radix_kir::Stmt::Fault(_) => {
                panic!("unexpected fault in group fold kernel")
            }
            radix_kir::Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                count_folds_and_check_faults(then_block, folds);
                count_folds_and_check_faults(else_block, folds);
            }
            _ => {}
        }
    }
}

fn assert_fold_clean(program: &radix_kir::Program) {
    assert!(program.scratch.is_empty(), "pure fold allocates no scratch");
    for stage in &program.stages {
        if let Some(kernel) = stage.kernel() {
            let mut fold_count = 0usize;
            count_folds_and_check_faults(&kernel.body, &mut fold_count);
            assert_eq!(fold_count, 1, "expected one workgroup/serial fold");
        }
    }
}

const SYMBOLIC_ONE_AND_TWO_AXIS_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_weighted<size Rows, size Groups, size Wpg>(
    tensor<f32, [Rows, Groups, Wpg]> src,
    tensor<f32, [Groups]> weights,
    mut tensor<f32, [Rows]> dst
) → void {
    for from src at [row] thread group {
        let f32 total ← reduce via sum from src at [g, wg] thread lane let v {
            let f32 w ← weights[[g]]
            let f32 biased ← when wg ≻ 0 then v * w else v
            return biased
        }
        dst[[row]] ← total
    }
}

main {
    let size Rows ← 2
    let size Groups ← 2
    let size Wpg ← 3
    let tensor<f32, [size Rows, size Groups, size Wpg]> src ← tf32[size Rows, size Groups, size Wpg] {}
    let tensor<f32, [size Groups]> ws ← tf32[size Groups] {}
    mut tensor<f32, [size Rows]> dst ← tf32[size Rows] {}
    row_weighted(src, ws, mut dst)
}
"#;

#[test]
fn symbolic_two_axis_group_fold_validates_and_matches_scalar_reference() {
    with_group_kernel(
        SYMBOLIC_ONE_AND_TWO_AXIS_CASE,
        "row_weighted",
        1,
        |validated, metadata, unit, emission| {
            let rows = 2_usize;
            let groups = 2_usize;
            let wpg = 3_usize;
            // src[row, g, wg]
            let src_vals: Vec<f32> = (0..(rows * groups * wpg)).map(|i| (i + 1) as f32).collect();
            let weights_vals = vec![2.0_f32, 3.0_f32];
            let mut expected = vec![0.0_f32; rows];
            for r in 0..rows {
                let mut acc = 0.0_f32;
                for g in 0..groups {
                    for wg in 0..wpg {
                        let v = src_vals[(r * groups + g) * wpg + wg];
                        let biased = if wg > 0 { v * weights_vals[g] } else { v };
                        acc += biased;
                    }
                }
                expected[r] = acc;
            }

            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                assert_eq!(programs.len(), 1);
                let program = &programs[0];
                assert!(program.scratch.is_empty(), "pure fold allocates no scratch");
                radix_kir::validate(program, &target).expect("KIR validates");
                assert_fold_clean(program);

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_f32(&src_vals))
                    .with_extent("b0", 0, rows as u64)
                    .with_extent("b0", 1, groups as u64)
                    .with_extent("b0", 2, wpg as u64)
                    .with_buffer("b1", Buffer::from_f32(&weights_vals))
                    .with_extent("b1", 0, groups as u64)
                    .with_buffer("b2", Buffer::zeroed(ScalarType::F32, rows))
                    .with_extent("b2", 0, rows as u64);
                let run = radix_kir_oracle::run_legalized(program, &target, &mut memory)
                    .unwrap_or_else(|error| panic!("{}: oracle: {error}", target.id));
                assert_eq!(run.fault, None);
                let got = read_f32s(&memory, "b2", rows);
                for (r, (g, w)) in got.iter().zip(&expected).enumerate() {
                    assert!((g - w).abs() < 1e-5, "{}: row {r}: {g} != {w}", target.id);
                }
            }
        },
    );
}

const Q4_GEMV_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel q4_gemv<size Out, size Groups, size Wpg>(
    tensor<u32, [Out, Groups, Wpg]> qweight,
    tensor<f32, [Out, Groups]> scales,
    tensor<f32, [Out, Groups]> biases,
    tensor<f32, [Groups, Wpg, 8]> x,
    mut tensor<f32, [Out]> dst
) → void {
    for from qweight at [row] thread group {
        let f32 acc ← reduce via sum from qweight at [g, wg] thread lane let w {
            let f32 scale ← scales[[row, g]]
            let f32 bias ← biases[[row, g]]
            let b32 bits ← w ↦ b32
            let u32 mask_u32 ← 15
            let b32 mask ← mask_u32 ↦ b32
            let u32 n0 ← ((bits ⇒ 0) ∧ mask) ↦ u32
            let u32 n1 ← ((bits ⇒ 4) ∧ mask) ↦ u32
            let u32 n2 ← ((bits ⇒ 8) ∧ mask) ↦ u32
            let u32 n3 ← ((bits ⇒ 12) ∧ mask) ↦ u32
            let u32 n4 ← ((bits ⇒ 16) ∧ mask) ↦ u32
            let u32 n5 ← ((bits ⇒ 20) ∧ mask) ↦ u32
            let u32 n6 ← ((bits ⇒ 24) ∧ mask) ↦ u32
            let u32 n7 ← ((bits ⇒ 28) ∧ mask) ↦ u32
            mut f32 dot ← 0.0
            dot ← dot + ((n0 ↦ f32) * scale + bias) * x[[g, wg, 0]]
            dot ← dot + ((n1 ↦ f32) * scale + bias) * x[[g, wg, 1]]
            dot ← dot + ((n2 ↦ f32) * scale + bias) * x[[g, wg, 2]]
            dot ← dot + ((n3 ↦ f32) * scale + bias) * x[[g, wg, 3]]
            dot ← dot + ((n4 ↦ f32) * scale + bias) * x[[g, wg, 4]]
            dot ← dot + ((n5 ↦ f32) * scale + bias) * x[[g, wg, 5]]
            dot ← dot + ((n6 ↦ f32) * scale + bias) * x[[g, wg, 6]]
            dot ← dot + ((n7 ↦ f32) * scale + bias) * x[[g, wg, 7]]
            return dot
        }
        dst[[row]] ← acc
    }
}

main {
    let size Out ← 2
    let size Groups ← 2
    let size Wpg ← 2
    let tensor<u32, [size Out, size Groups, size Wpg]> qw ← tu32[size Out, size Groups, size Wpg] {}
    let tensor<f32, [size Out, size Groups]> sc ← tf32[size Out, size Groups] {}
    let tensor<f32, [size Out, size Groups]> bs ← tf32[size Out, size Groups] {}
    let tensor<f32, [size Groups, size Wpg, 8]> xs ← tf32[size Groups, size Wpg, 8] {}
    mut tensor<f32, [size Out]> dst ← tf32[size Out] {}
    q4_gemv(qw, sc, bs, xs, mut dst)
}
"#;

#[test]
fn q4_gemv_symbolic_group_fold_validates_and_matches_scalar_reference() {
    with_group_kernel(
        Q4_GEMV_CASE,
        "q4_gemv",
        1,
        |validated, metadata, unit, emission| {
            let out = 3_usize;
            let groups = 2_usize;
            let wpg = 2_usize;

            let qw_vals: Vec<u32> = (0..(out * groups * wpg))
                .map(|i| 0x7654_3210_u32.wrapping_add((i as u32) * 0x1111_1111) & 0xFFFF_FFFF)
                .collect();
            let scales_vals: Vec<f32> = (0..(out * groups))
                .map(|i| 0.25 * ((i + 1) as f32))
                .collect();
            let biases_vals: Vec<f32> = (0..(out * groups))
                .map(|i| -0.5 + 0.125 * (i as f32))
                .collect();
            let x_vals: Vec<f32> = (0..(groups * wpg * 8))
                .map(|i| 0.1 * ((i as f32) - 5.0))
                .collect();

            let mut expected = vec![0.0_f32; out];
            for row in 0..out {
                let mut acc = 0.0_f32;
                for g in 0..groups {
                    let scale = scales_vals[row * groups + g];
                    let bias = biases_vals[row * groups + g];
                    for wg in 0..wpg {
                        let w = qw_vals[(row * groups + g) * wpg + wg];
                        let mut word_dot = 0.0_f32;
                        for nibble_idx in 0..8 {
                            let q = ((w >> (nibble_idx * 4)) & 0xF) as f32;
                            let xv = x_vals[(g * wpg + wg) * 8 + nibble_idx];
                            word_dot += (q * scale + bias) * xv;
                        }
                        acc += word_dot;
                    }
                }
                expected[row] = acc;
            }

            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                assert_eq!(programs.len(), 1);
                let program = &programs[0];
                radix_kir::validate(program, &target).expect("KIR validates");
                assert_fold_clean(program);

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_u32(&qw_vals))
                    .with_extent("b0", 0, out as u64)
                    .with_extent("b0", 1, groups as u64)
                    .with_extent("b0", 2, wpg as u64)
                    .with_buffer("b1", Buffer::from_f32(&scales_vals))
                    .with_extent("b1", 0, out as u64)
                    .with_extent("b1", 1, groups as u64)
                    .with_buffer("b2", Buffer::from_f32(&biases_vals))
                    .with_extent("b2", 0, out as u64)
                    .with_extent("b2", 1, groups as u64)
                    .with_buffer("b3", Buffer::from_f32(&x_vals))
                    .with_extent("b3", 0, groups as u64)
                    .with_extent("b3", 1, wpg as u64)
                    .with_extent("b3", 2, 8)
                    .with_buffer("b4", Buffer::zeroed(ScalarType::F32, out))
                    .with_extent("b4", 0, out as u64);
                let run = radix_kir_oracle::run_legalized(program, &target, &mut memory)
                    .unwrap_or_else(|error| panic!("{}: oracle: {error}", target.id));
                assert_eq!(run.fault, None);
                let got = read_f32s(&memory, "b4", out);
                for (r, (g, w)) in got.iter().zip(&expected).enumerate() {
                    assert!((g - w).abs() < 1e-4, "{}: row {r}: {g} != {w}", target.id);
                }
            }
        },
    );
}

const LUT_BRANCH_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel lut_branch_fold<size Rows, size Groups, size Wpg>(
    tensor<u32, [Rows, Groups, Wpg]> packed,
    tensor<f32, [Rows, Groups]> scales,
    tensor<f32, [Rows, Groups]> biases,
    tensor<f32, [4]> lut,
    tensor<f32, [Groups, Wpg]> x,
    mut tensor<f32, [Rows]> dst
) → void {
    for from packed at [row] thread group {
        let f32 acc ← reduce via sum from packed at [g, wg] thread lane let w {
            let u32 mask_u32 ← 3
            let b32 mask ← mask_u32 ↦ b32
            let u32 code ← ((w ↦ b32) ∧ mask) ↦ u32
            let u32 c0 ← 0
            let u32 c1 ← 1
            let u32 c2 ← 2
            let f32 l0 ← lut[[0]]
            let f32 l1 ← lut[[1]]
            let f32 l2 ← lut[[2]]
            mut f32 lut_w ← lut[[3]]
            if code ≡ c0 {
                lut_w ← l0
            } elif code ≡ c1 {
                lut_w ← l1
            } elif code ≡ c2 {
                lut_w ← l2
            }
            let f32 s ← scales[[row, g]]
            let f32 b ← biases[[row, g]]
            return (lut_w * s + b) * x[[g, wg]]
        }
        dst[[row]] ← acc
    }
}

main {
    let size Rows ← 2
    let size Groups ← 2
    let size Wpg ← 2
    let tensor<u32, [size Rows, size Groups, size Wpg]> p ← tu32[size Rows, size Groups, size Wpg] {}
    let tensor<f32, [size Rows, size Groups]> sc ← tf32[size Rows, size Groups] {}
    let tensor<f32, [size Rows, size Groups]> bs ← tf32[size Rows, size Groups] {}
    let tensor<f32, [4]> lut ← [0.25, 0.5, 1.0, 2.0] ↦ tensor<f32, [4]>
    let tensor<f32, [size Groups, size Wpg]> xs ← tf32[size Groups, size Wpg] {}
    mut tensor<f32, [size Rows]> dst ← tf32[size Rows] {}
    lut_branch_fold(p, sc, bs, lut, xs, mut dst)
}
"#;

#[test]
fn symbolic_group_fold_if_elif_lut_validates_and_matches_scalar_reference() {
    with_group_kernel(
        LUT_BRANCH_CASE,
        "lut_branch_fold",
        1,
        |validated, metadata, unit, emission| {
            let rows = 2_usize;
            let groups = 2_usize;
            let wpg = 2_usize;
            let lut = [0.25_f32, 0.5, 1.0, 2.0];
            let packed = [0_u32, 1, 2, 3, 7, 6, 5, 4];
            let scales = [1.0_f32, 2.0, 0.5, 1.5];
            let biases = [0.1_f32, -0.2, 0.3, -0.4];
            let x_vals = [1.5_f32, -2.0, 3.0, 0.5];

            let mut expected = vec![0.0_f32; rows];
            for r in 0..rows {
                let mut acc = 0.0_f32;
                for g in 0..groups {
                    let s = scales[r * groups + g];
                    let b = biases[r * groups + g];
                    for wg in 0..wpg {
                        let code = (packed[(r * groups + g) * wpg + wg] & 3) as usize;
                        acc += (lut[code] * s + b) * x_vals[g * wpg + wg];
                    }
                }
                expected[r] = acc;
            }

            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                assert_eq!(programs.len(), 1);
                let program = &programs[0];
                radix_kir::validate(program, &target).expect("KIR validates");
                assert_fold_clean(program);

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_u32(&packed))
                    .with_extent("b0", 0, rows as u64)
                    .with_extent("b0", 1, groups as u64)
                    .with_extent("b0", 2, wpg as u64)
                    .with_buffer("b1", Buffer::from_f32(&scales))
                    .with_extent("b1", 0, rows as u64)
                    .with_extent("b1", 1, groups as u64)
                    .with_buffer("b2", Buffer::from_f32(&biases))
                    .with_extent("b2", 0, rows as u64)
                    .with_extent("b2", 1, groups as u64)
                    .with_buffer("b3", Buffer::from_f32(&lut))
                    .with_extent("b3", 0, 4)
                    .with_buffer("b4", Buffer::from_f32(&x_vals))
                    .with_extent("b4", 0, groups as u64)
                    .with_extent("b4", 1, wpg as u64)
                    .with_buffer("b5", Buffer::zeroed(ScalarType::F32, rows))
                    .with_extent("b5", 0, rows as u64);
                let run = radix_kir_oracle::run_legalized(program, &target, &mut memory)
                    .unwrap_or_else(|error| panic!("{}: oracle: {error}", target.id));
                assert_eq!(run.fault, None);
                let got = read_f32s(&memory, "b5", rows);
                for (r, (g, w)) in got.iter().zip(&expected).enumerate() {
                    assert!((g - w).abs() < 1e-5, "{}: row {r}: {g} != {w}", target.id);
                }
            }
        },
    );
}

const SYMBOLIC_ONE_AXIS_MAX_COALESCE_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel row_max<size Rows, size Cols>(
    tensor<f32, [Rows, Cols]> src,
    mut tensor<f32, [Rows]> dst
) → void {
    for from src at [row] thread group {
        let f32 m ← (reduce via max from src at [j] thread lane let v ∴ v) coalesce (-1.0)
        dst[[row]] ← m
    }
}

main {
    let size Rows ← 2
    let size Cols ← 3
    let tensor<f32, [size Rows, size Cols]> src ← tf32[size Rows, size Cols] {}
    mut tensor<f32, [size Rows]> dst ← tf32[size Rows] {}
    row_max(src, mut dst)
}
"#;

#[test]
fn symbolic_one_axis_max_with_coalesce_runs_across_targets() {
    with_group_kernel(
        SYMBOLIC_ONE_AXIS_MAX_COALESCE_CASE,
        "row_max",
        1,
        |validated, metadata, unit, emission| {
            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                let program = &programs[0];
                radix_kir::validate(program, &target).expect("KIR validates");
                assert_fold_clean(program);

                let mut memory = Memory::new()
                    .with_buffer(
                        "b0",
                        Buffer::from_f32(&[1.0_f32, 5.0, 3.0, -4.0, -2.0, -9.0]),
                    )
                    .with_extent("b0", 0, 2)
                    .with_extent("b0", 1, 3)
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 2))
                    .with_extent("b1", 0, 2);
                let run =
                    radix_kir_oracle::run_legalized(program, &target, &mut memory).expect("oracle");
                assert_eq!(run.fault, None);
                assert_eq!(read_f32s(&memory, "b1", 2), vec![5.0, -2.0]);
            }
        },
    );
}

const Q4_GEMV_BF16_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel q4_gemv_bf16<size Out, size Groups, size Wpg>(
    tensor<u32, [Out, Groups, Wpg]> weight,
    tensor<bf16, [Out, Groups]> scales,
    tensor<bf16, [Out, Groups]> biases,
    tensor<f32, [Groups, Wpg, 8]> x,
    mut tensor<f32, [Out]> y
) → void {
    for from weight at [row] thread group {
        y[[row]] ← reduce via sum from weight at [g, wg] thread lane let w {
            let f32 s ← scales[[row, g]] ↦ f32
            let f32 b ← biases[[row, g]] ↦ f32
            let b32 bits ← w ↦ b32
            let u32 mask_u32 ← 15
            let b32 mask ← mask_u32 ↦ b32
            let u32 n0 ← ((bits ⇒ 0) ∧ mask) ↦ u32
            let u32 n1 ← ((bits ⇒ 4) ∧ mask) ↦ u32
            let u32 n2 ← ((bits ⇒ 8) ∧ mask) ↦ u32
            let u32 n3 ← ((bits ⇒ 12) ∧ mask) ↦ u32
            let u32 n4 ← ((bits ⇒ 16) ∧ mask) ↦ u32
            let u32 n5 ← ((bits ⇒ 20) ∧ mask) ↦ u32
            let u32 n6 ← ((bits ⇒ 24) ∧ mask) ↦ u32
            let u32 n7 ← ((bits ⇒ 28) ∧ mask) ↦ u32
            mut f32 dot ← 0.0
            dot ← dot + ((n0 ↦ f32) * s + b) * x[[g, wg, 0]]
            dot ← dot + ((n1 ↦ f32) * s + b) * x[[g, wg, 1]]
            dot ← dot + ((n2 ↦ f32) * s + b) * x[[g, wg, 2]]
            dot ← dot + ((n3 ↦ f32) * s + b) * x[[g, wg, 3]]
            dot ← dot + ((n4 ↦ f32) * s + b) * x[[g, wg, 4]]
            dot ← dot + ((n5 ↦ f32) * s + b) * x[[g, wg, 5]]
            dot ← dot + ((n6 ↦ f32) * s + b) * x[[g, wg, 6]]
            dot ← dot + ((n7 ↦ f32) * s + b) * x[[g, wg, 7]]
            return dot
        }
    }
}

main {
    let size Out ← 2
    let size Groups ← 2
    let size Wpg ← 2
    let tensor<u32, [size Out, size Groups, size Wpg]> qw ← tu32[size Out, size Groups, size Wpg] {}
    let tensor<bf16, [size Out, size Groups]> sc ← tensor<bf16, [size Out, size Groups]> {}
    let tensor<bf16, [size Out, size Groups]> bs ← tensor<bf16, [size Out, size Groups]> {}
    let tensor<f32, [size Groups, size Wpg, 8]> xs ← tf32[size Groups, size Wpg, 8] {}
    mut tensor<f32, [size Out]> y ← tf32[size Out] {}
    q4_gemv_bf16(qw, sc, bs, xs, mut y)
}
"#;

#[test]
fn q4_gemv_bf16_symbolic_group_fold_matches_scalar_reference() {
    with_group_kernel(
        Q4_GEMV_BF16_CASE,
        "q4_gemv_bf16",
        1,
        |validated, metadata, unit, emission| {
            let out = 2_usize;
            let groups = 2_usize;
            let wpg = 2_usize;
            let qw_vals = [
                0x0123_4567_u32,
                0x89AB_CDEF,
                0x1357_2468,
                0x0246_1357,
                0x7654_3210,
                0xFEDC_BA98,
                0x1111_2222,
                0x3333_4444,
            ];
            let scales_vals = [0.5_f32, 0.25, 1.0, 0.125];
            let biases_vals = [-0.25_f32, 0.5, -0.125, 0.25];
            let x_vals: Vec<f32> = (0..(groups * wpg * 8))
                .map(|i| 0.25 * ((i as f32) - 4.0))
                .collect();

            let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
                vals.iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            };
            let mut expected = vec![0.0_f32; out];
            for row in 0..out {
                let mut acc = 0.0_f32;
                for g in 0..groups {
                    let s = scales_vals[row * groups + g];
                    let b = biases_vals[row * groups + g];
                    for wg in 0..wpg {
                        let w = qw_vals[(row * groups + g) * wpg + wg];
                        let mut dot = 0.0_f32;
                        for nibble in 0..8 {
                            let q = ((w >> (nibble * 4)) & 0xF) as f32;
                            dot += (q * s + b) * x_vals[(g * wpg + wg) * 8 + nibble];
                        }
                        acc += dot;
                    }
                }
                expected[row] = acc;
            }

            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
                let program = &programs[0];
                radix_kir::validate(program, &target).expect("KIR validates");
                assert_fold_clean(program);

                let mut memory = Memory::new()
                    .with_buffer("b0", Buffer::from_u32(&qw_vals))
                    .with_extent("b0", 0, out as u64)
                    .with_extent("b0", 1, groups as u64)
                    .with_extent("b0", 2, wpg as u64)
                    .with_buffer(
                        "b1",
                        Buffer::from_bytes(ScalarType::Bf16, bf16_bytes(&scales_vals)),
                    )
                    .with_extent("b1", 0, out as u64)
                    .with_extent("b1", 1, groups as u64)
                    .with_buffer(
                        "b2",
                        Buffer::from_bytes(ScalarType::Bf16, bf16_bytes(&biases_vals)),
                    )
                    .with_extent("b2", 0, out as u64)
                    .with_extent("b2", 1, groups as u64)
                    .with_buffer("b3", Buffer::from_f32(&x_vals))
                    .with_extent("b3", 0, groups as u64)
                    .with_extent("b3", 1, wpg as u64)
                    .with_extent("b3", 2, 8)
                    .with_buffer("b4", Buffer::zeroed(ScalarType::F32, out))
                    .with_extent("b4", 0, out as u64);
                let run = radix_kir_oracle::run_legalized(program, &target, &mut memory)
                    .unwrap_or_else(|error| panic!("{}: oracle: {error}", target.id));
                assert_eq!(run.fault, None);
                let got = read_f32s(&memory, "b4", out);
                for (r, (g, w)) in got.iter().zip(&expected).enumerate() {
                    assert!((g - w).abs() < 1e-4, "{}: row {r}: {g} != {w}", target.id);
                }
            }
        },
    );
}

const BRANCH_GUARDED_LOAD_CASE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel branch_guarded_load_fold<size Rows, size Cols>(
    tensor<f32, [Rows, Cols]> src,
    tensor<f32, [4]> weights,
    mut tensor<f32, [Rows]> dst
) → void {
    for from src at [row] thread group {
        let f32 acc ← reduce via sum from src at [j] thread lane let v {
            mut f32 factor ← 1.0
            if j ≺ 4 {
                factor ← weights[[j]]
            }
            return v * factor
        }
        dst[[row]] ← acc
    }
}

main {
    let size Rows ← 2
    let size Cols ← 6
    let tensor<f32, [size Rows, size Cols]> src ← tf32[size Rows, size Cols] {}
    let tensor<f32, [4]> ws ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [size Rows]> dst ← tf32[size Rows] {}
    branch_guarded_load_fold(src, ws, mut dst)
}
"#;

#[test]
fn branch_guarded_load_in_group_fold_is_refused_not_speculated() {
    with_group_kernel(
        BRANCH_GUARDED_LOAD_CASE,
        "branch_guarded_load_fold",
        1,
        |validated, metadata, unit, emission| {
            for target in [Target::metal(), Target::nvptx_sm80(), Target::cranelift()] {
                let err = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    unit,
                    emission,
                    &target,
                    Determinism::Bounded,
                )
                .unwrap_err();
                assert_eq!(
                    err,
                    radix_kir_lower::LowerError::Unsupported {
                        form: "a thread group fold whose term must be staged".into(),
                        class: radix_kir_lower::RefusalClass::NotYet,
                    },
                    "{}: expected refusal for branch-guarded load",
                    target.id
                );
            }
        },
    );
}
