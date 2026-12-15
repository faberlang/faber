//! End-to-end WGSL 64-bit integer capability gate.
//!
//! Core WGSL omits runtime 64-bit integer types, so `--kir-target wgsl` must
//! fail closed on `i64`, `u64`, `wrapping<u64>`, `saturating<i64>`,
//! `saturating<u64>` (both buffer/scalar parameters and local/arithmetic ops)
//! while continuing to admit 32-bit `f32`, `i32`, `u32`, `wrapping<u32>`, and
//! `saturating<i32>` lane kernels.

use radix_hir::LibraryRegistry;
use radix_kir::{Determinism, Target};
use radix_kir_lower::device_program::{DeviceProgramBuildOptions, DeviceProgramLifetime};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target as CodegenTarget;

fn emit_for_target(
    name: &str,
    source: &str,
    target: &Target,
) -> Result<String, radix_kir_lower::profile::DocumentRefusal> {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "{name}: parse failed: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(CodegenTarget::MirClif);
    config.locale_pack = Some(pack);
    let program = parsed.program.as_ref().expect("parsed program");
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(
        analysis.success(),
        "{name}: semantic analysis failed: {:?}",
        analysis.diagnostics
    );
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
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
    let (device_program, _, emissions) =
        radix_kir_lower::device_program::build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions {
                split_recipes: true,
                ..DeviceProgramBuildOptions::default()
            },
            None,
        )
        .unwrap_or_else(|error| panic!("{name}: device program failed: {error:?}"));
    assert!(
        !device_program.kernels.is_empty(),
        "{name}: expected at least one device kernel"
    );
    radix_kir_lower::profile::emit_document(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device_program.kernels,
        &emissions,
        target,
        Determinism::Bounded,
    )
}

#[test]
fn wgsl_refuses_64_bit_integer_tensor_kernels() {
    let cases = [
        (
            "i64_copy",
            r#"
@ public
kernel k(tensor<i64, [2]> a, mut tensor<i64, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<i64, [2]> a ← ti64[2] {}
    mut tensor<i64, [2]> o ← ti64[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "u64_copy",
            r#"
@ public
kernel k(tensor<u64, [2]> a, mut tensor<u64, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<u64, [2]> a ← tu64[2] {}
    mut tensor<u64, [2]> o ← tu64[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "wrapping_u64_add",
            r#"
@ public
kernel k(tensor<wrapping<u64>, [2]> a, mut tensor<wrapping<u64>, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x + 1
    }
}
main {
    let tensor<wrapping<u64>, [2]> a ← tensor<wrapping<u64>, [2]> {}
    mut tensor<wrapping<u64>, [2]> o ← tensor<wrapping<u64>, [2]> {}
    k(a, mut o)
}
"#,
        ),
        (
            "saturating_i64_copy",
            r#"
@ public
kernel k(tensor<saturating<i64>, [2]> a, mut tensor<saturating<i64>, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<saturating<i64>, [2]> a ← tensor<saturating<i64>, [2]> {}
    mut tensor<saturating<i64>, [2]> o ← tensor<saturating<i64>, [2]> {}
    k(a, mut o)
}
"#,
        ),
        (
            "wrapping_i64_copy",
            r#"
@ public
kernel k(tensor<wrapping<i64>, [2]> a, mut tensor<wrapping<i64>, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x + 1
    }
}
main {
    let tensor<wrapping<i64>, [2]> a ← tensor<wrapping<i64>, [2]> {}
    mut tensor<wrapping<i64>, [2]> o ← tensor<wrapping<i64>, [2]> {}
    k(a, mut o)
}
"#,
        ),
        (
            "b64_copy",
            r#"
@ public
kernel k(tensor<b64, [2]> a, mut tensor<b64, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<b64, [2]> a ← tensor<b64, [2]> {}
    mut tensor<b64, [2]> o ← tensor<b64, [2]> {}
    k(a, mut o)
}
"#,
        ),
        (
            "i64_elementwise_whole_tensor",
            r#"
@ public
kernel k(tensor<i64, [2]> a, mut tensor<i64, [2]> o) {
    o ⇇ a
}
main {
    let tensor<i64, [2]> a ← ti64[2] {}
    mut tensor<i64, [2]> o ← ti64[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "saturating_u64_copy",
            r#"
@ public
kernel k(tensor<saturating<u64>, [2]> a, mut tensor<saturating<u64>, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<saturating<u64>, [2]> a ← tensor<saturating<u64>, [2]> {}
    mut tensor<saturating<u64>, [2]> o ← tensor<saturating<u64>, [2]> {}
    k(a, mut o)
}
"#,
        ),
    ];

    for (name, source) in cases {
        let err = emit_for_target(name, source, &Target::wgsl())
            .expect_err(&format!("{name}: wgsl must refuse 64-bit integer kernel"));
        assert!(
            err.reason.contains("Int64") || err.reason.contains("int64"),
            "{name}: expected Int64 refusal on wgsl, got: {}",
            err.reason
        );
        emit_for_target(name, source, &Target::metal())
            .unwrap_or_else(|e| panic!("{name}: metal must admit 64-bit integer kernel: {e:?}"));
        emit_for_target(name, source, &Target::cranelift()).unwrap_or_else(|e| {
            panic!("{name}: cranelift must admit 64-bit integer kernel: {e:?}")
        });
    }
}

#[test]
fn wgsl_refuses_64_bit_integer_scalars_and_body_ops_inside_32_bit_kernels() {
    let cases = [
        (
            "i64_scalar_param",
            r#"
@ public
kernel k(tensor<i32, [2]> a, mut tensor<i32, [2]> o, i64 s) {
    for from a at [i] thread lane let x {
        o[i] ← (s ↦ i32 ⊥ 0) + x
    }
}
main {
    let tensor<i32, [2]> a ← ti32[2] {}
    mut tensor<i32, [2]> o ← ti32[2] {}
    let i64 s ← 3
    k(a, mut o, s)
}
"#,
        ),
        (
            "u64_scalar_param",
            r#"
@ public
kernel k(tensor<u32, [2]> a, mut tensor<u32, [2]> o, u64 s) {
    for from a at [i] thread lane let x {
        o[i] ← (s ↦ u32 ⊥ 0) + x
    }
}
main {
    let tensor<u32, [2]> a ← tu32[2] {}
    mut tensor<u32, [2]> o ← tu32[2] {}
    let u64 s ← 3
    k(a, mut o, s)
}
"#,
        ),
        (
            "wrapping_u64_local_in_f32_kernel",
            r#"
@ public
kernel k(tensor<f32, [2]> a, mut tensor<f32, [2]> o) {
    for from a at [i] thread lane let x {
        let wrapping<u64> w ← 1
        let wrapping<u64> r ← w + 2
        o[i] ← x + (r ↦ f32)
    }
}
main {
    let tensor<f32, [2]> a ← tf32[2] {}
    mut tensor<f32, [2]> o ← tf32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "i64_local_in_i32_kernel",
            r#"
@ public
kernel k(tensor<i32, [2]> a, mut tensor<i32, [2]> o) {
    for from a at [i] thread lane let x {
        let i64 n ← x ↦ i64
        o[i] ← (n + 1) ↦ i32 ⊥ 0
    }
}
main {
    let tensor<i32, [2]> a ← ti32[2] {}
    mut tensor<i32, [2]> o ← ti32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "u64_local_in_u32_kernel",
            r#"
@ public
kernel k(tensor<u32, [2]> a, mut tensor<u32, [2]> o) {
    for from a at [i] thread lane let x {
        let u64 n ← x ↦ u64
        o[i] ← (n + 1) ↦ u32 ⊥ 0
    }
}
main {
    let tensor<u32, [2]> a ← tu32[2] {}
    mut tensor<u32, [2]> o ← tu32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "saturating_u64_local_in_u32_kernel",
            r#"
@ public
kernel k(tensor<u32, [2]> a, mut tensor<u32, [2]> o) {
    for from a at [i] thread lane let x {
        let saturating<u64> n ← x ↦ saturating<u64>
        o[i] ← n ↦ u32 ⊥ 0
    }
}
main {
    let tensor<u32, [2]> a ← tu32[2] {}
    mut tensor<u32, [2]> o ← tu32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "saturating_i64_local_in_i32_kernel",
            r#"
@ public
kernel k(tensor<i32, [2]> a, mut tensor<i32, [2]> o) {
    for from a at [i] thread lane let x {
        let saturating<i64> n ← x ↦ saturating<i64>
        o[i] ← (n + 1) ↦ i32 ⊥ 0
    }
}
main {
    let tensor<i32, [2]> a ← ti32[2] {}
    mut tensor<i32, [2]> o ← ti32[2] {}
    k(a, mut o)
}
"#,
        ),
    ];

    for (name, source) in cases {
        let err = emit_for_target(name, source, &Target::wgsl())
            .expect_err(&format!("{name}: wgsl must refuse 64-bit integer op"));
        assert!(
            err.reason.contains("Int64") || err.reason.contains("int64"),
            "{name}: expected Int64 refusal on wgsl, got: {}",
            err.reason
        );
        emit_for_target(name, source, &Target::metal())
            .unwrap_or_else(|e| panic!("{name}: metal must admit 64-bit integer op: {e:?}"));
    }
}

#[test]
fn wgsl_still_admits_valid_32_bit_lane_kernels() {
    let cases = [
        (
            "f32_copy",
            r#"
@ public
kernel k(tensor<f32, [2]> a, mut tensor<f32, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let tensor<f32, [2]> a ← tf32[2] {}
    mut tensor<f32, [2]> o ← tf32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "i32_add",
            r#"
@ public
kernel k(tensor<i32, [2]> a, mut tensor<i32, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x + 1
    }
}
main {
    let tensor<i32, [2]> a ← ti32[2] {}
    mut tensor<i32, [2]> o ← ti32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "u32_add",
            r#"
@ public
kernel k(tensor<u32, [2]> a, mut tensor<u32, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x + 1
    }
}
main {
    let tensor<u32, [2]> a ← tu32[2] {}
    mut tensor<u32, [2]> o ← tu32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "wrapping_u32_add",
            r#"
@ public
kernel k(tensor<wrapping<u32>, [2]> a, mut tensor<wrapping<u32>, [2]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x + 1
    }
}
main {
    let tensor<wrapping<u32>, [2]> a ← tensor<wrapping<u32>, [2]> {}
    mut tensor<wrapping<u32>, [2]> o ← tensor<wrapping<u32>, [2]> {}
    k(a, mut o)
}
"#,
        ),
        (
            "i32_mutable_loop",
            r#"
@ public
kernel k(tensor<i32, [2]> a, mut tensor<i32, [2]> o) {
    for from a at [i] thread lane let x {
        mut i32 acc ← x
        for exclusive 4 let j {
            acc ← acc + 1
        }
        o[i] ← acc
    }
}
main {
    let tensor<i32, [2]> a ← ti32[2] {}
    mut tensor<i32, [2]> o ← ti32[2] {}
    k(a, mut o)
}
"#,
        ),
        (
            "f32_elementwise_whole_tensor",
            r#"
@ public
kernel k(tensor<f32, [4]> a, mut tensor<f32, [4]> o) {
    o ⇇ a + a
}
main {
    let tensor<f32, [4]> a ← tf32[4] {}
    mut tensor<f32, [4]> o ← tf32[4] {}
    k(a, mut o)
}
"#,
        ),
        (
            "runtime_sized_f32_copy",
            r#"
@ public
kernel k<size N>(tensor<f32, [N]> a, mut tensor<f32, [N]> o) {
    for from a at [i] thread lane let x {
        o[i] ← x
    }
}
main {
    let size N ← 4
    let tensor<f32, [size N]> a ← tf32[size N] {}
    mut tensor<f32, [size N]> o ← tf32[size N] {}
    k(a, mut o)
}
"#,
        ),
    ];

    for (name, source) in cases {
        emit_for_target(name, source, &Target::wgsl())
            .unwrap_or_else(|e| panic!("{name}: wgsl must admit valid 32-bit kernel: {e:?}"));
    }
}
