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

const CASE: &str = include_str!("../../../corpus/device/c4-lane-copy/src/main.fab");

const SHAPE: [usize; 2] = [4, 6];

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .to_owned()
}

/// The `main` head of the case as the CLI declares it: the `c4-lane-copy`
/// command with its two integer operands, bound to `args.rows` and
/// `args.cols`.
const CLI_MAIN_HEAD: &str = "@ cli { name = \"c4-lane-copy\" }\n@ operand { type = int, binding = rows }\n@ operand { type = int, binding = cols }\nmain args args {\n    let signed rows ← args.rows\n    let signed cols ← args.cols\n";

/// The same head with the operands at their `case.toml` values: the harness
/// has no CLI program, so `main` takes no arguments.
fn plain_main_head() -> String {
    format!(
        "main {{\n    let signed rows ← {}\n    let signed cols ← {}\n",
        SHAPE[0], SHAPE[1]
    )
}

/// The `+++ faber` body of the case up to and including `main`'s call of
/// `copy`, rewritten for the single-module lowering harness, which has no
/// Norma import resolver and no CLI program: the import and the CLI head go,
/// `main` binds the case's `-- 4 6` operands as literals, and its block is
/// closed after the call. The host code after the call reads the device
/// tensor with `coalesce zero`, which the harness does not resolve; the
/// kernel and the fixture it reads are untouched.
fn kernel_and_fixture_body(case: &str) -> String {
    let body = console_free_body(case);
    let head = body
        .find(CLI_MAIN_HEAD)
        .unwrap_or_else(|| panic!("`main` is the `c4-lane-copy` command"));
    let body = format!(
        "{}{}{}",
        &body[..head],
        plain_main_head(),
        &body[head + CLI_MAIN_HEAD.len()..]
    );
    let call = "    copy(src, mut dst)\n";
    let end = body
        .find(call)
        .unwrap_or_else(|| panic!("`main` calls `copy`"))
        + call.len();
    body[..end].to_owned() + "}\n"
}

/// Runs `f` on the `main.fab` case `CASE` lowers to: the validated MIR, its
/// interner, the device program's kernel unit and its emission, in the
/// product's own order.
fn with_copy_kernel<R>(
    source: String,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix_lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a radix_kir_lower::KernelUnit,
        &'a radix_kir_lower::KernelEmission,
    ) -> R,
) -> R {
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
    assert_eq!(
        device.kernels.len(),
        1,
        "the package lowers its one lane kernel: {:?}",
        device
            .kernels
            .iter()
            .map(|unit| &unit.entry)
            .collect::<Vec<_>>()
    );
    f(
        &lowered.validated,
        &lowered.interner,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
    )
}

const FILL: &str = r#"@ public
kernel fill<size H>(mut tensor<f32, [H]> dst) → void {
    for from dst at [i] thread lane let v {
        dst[[i]] ← 2.0
    }
}
main {
    let signed n ← 4
    let size H ← n
    mut tensor<f32, [H]> dst ← tf32[H] {}
    fill(mut dst)
}
"#;
const TWO_OUTPUT: &str = r#"@ public
kernel two_output<size H>(tensor<f32, [H]> src, mut tensor<f32, [H]> a, mut tensor<f32, [H]> b) → void {
    for from src at [i] thread lane let v {
        a[[i]] ← v
        b[[i]] ← v
    }
}
main {
    let signed n ← 4
    let size H ← n
    mut tensor<f32, [H]> src ← tf32[H] {}
    mut tensor<f32, [H]> a ← tf32[H] {}
    mut tensor<f32, [H]> b ← tf32[H] {}
    two_output(src, mut a, mut b)
}
"#;

#[test]
fn compiler_documents_match_fixtures() {
    for (name, source, fixture) in [
        (
            "lane-copy",
            kernel_and_fixture_body(CASE),
            include_str!("../../../corpus/norma/kir/fixtures/lane-copy.kir"),
        ),
        (
            "fill",
            FILL.to_owned(),
            include_str!("../../../corpus/norma/kir/fixtures/fill.kir"),
        ),
        (
            "two-output",
            TWO_OUTPUT.to_owned(),
            include_str!("../../../corpus/norma/kir/fixtures/two-output.kir"),
        ),
    ] {
        with_copy_kernel(source, |validated, _, metadata, kernel, emission| {
            let target = radix_kir::Target::metal();
            let document = radix_kir_lower::profile::emit_document(
                validated,
                metadata,
                std::slice::from_ref(kernel),
                std::slice::from_ref(emission),
                &target,
                radix_kir::Determinism::Bounded,
            )
            .unwrap();
            assert_eq!(document, fixture);
            let body = document
                .strip_prefix("+++ toml\n\n+++ sexp kir\n")
                .unwrap()
                .strip_suffix('\n')
                .unwrap();
            let programs = radix_kir::program_codec::decode_programs(body).unwrap();
            assert_eq!(
                radix_kir::program_codec::encode_programs(&programs).unwrap(),
                body
            );
            use radix_kir::param::{Access, Param};
            use radix_kir::program::StageWork;
            use radix_kir::{Determinism, KernelTier, Size};
            assert_eq!(programs.len(), 1);
            let (program, profile) = &programs[0];
            assert_eq!(profile, &target);
            assert_eq!(program.target, target.id);
            assert_eq!(program.name, "k2");
            assert_eq!(program.tier, KernelTier::Default);
            assert_eq!(program.determinism, Determinism::Bounded);
            assert_eq!(program.stages.len(), 1);
            let stage = &program.stages[0];
            let StageWork::Kernel(kernel) = &stage.work else {
                panic!("expected kernel")
            };
            assert_eq!(kernel.name, "k2");
            assert_eq!(kernel.signature, kernel.params);
            let buffers: &[(&str, Access)] = match name {
                "fill" => &[("b0", Access::ReadWrite)],
                "lane-copy" => &[("b0", Access::Read), ("b1", Access::ReadWrite)],
                _ => &[
                    ("b0", Access::Read),
                    ("b1", Access::ReadWrite),
                    ("b2", Access::ReadWrite),
                ],
            };
            let extents: &[(&str, u8)] = match name {
                "fill" => &[("b0", 0)],
                "lane-copy" => &[("b0", 0), ("b0", 1), ("b1", 1), ("b1", 0)],
                _ => &[("b0", 0), ("b1", 0), ("b2", 0)],
            };
            assert_eq!(kernel.params.len(), buffers.len() + extents.len());
            for (param, (expected_name, expected_access)) in kernel.params.iter().zip(buffers) {
                assert!(
                    matches!(param, Param::Buffer { name, access, .. } if name == expected_name && access == expected_access)
                );
            }
            for (param, (buffer, axis)) in kernel.params[buffers.len()..].iter().zip(extents) {
                assert!(
                    matches!(param, Param::Extent { buffer: actual, axis: actual_axis } if actual == buffer && actual_axis == axis)
                );
            }
            assert_eq!(program.extent_map.entries.len(), extents.len());
            for (entry, (buffer, axis)) in program.extent_map.entries.iter().zip(extents) {
                assert_eq!(entry.logical, (buffer.to_string(), *axis));
                assert_eq!(entry.physical, entry.logical);
            }
            let size = if name == "lane-copy" {
                Size::Mul(
                    Box::new(Size::extent("b0", 0)),
                    Box::new(Size::extent("b0", 1)),
                )
            } else {
                Size::extent("b0", 0)
            };
            assert_eq!(
                stage.launch.grid,
                [size.div_ceil(Size::lit(128)), Size::lit(1), Size::lit(1)]
            );
            assert_eq!(
                stage.launch.workgroup,
                [Size::lit(128), Size::lit(1), Size::lit(1)]
            );
        });
    }
}
