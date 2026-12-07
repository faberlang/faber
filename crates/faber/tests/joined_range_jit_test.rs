//! Execute joined range corpus cases through MIR and the CLIF host runtime.

use radix_hir::LibraryRegistry;
use radix_lexer::Interner;
use radix_mir::ValidatedMir;
use radix_mir_clif::abi;
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;
use std::ffi::c_void;
use std::process::Command;

fn with_lowered_case_mode_and_interner<R>(
    source: &str,
    locale: &str,
    device: bool,
    check_capability: bool,
    inspect: impl FnOnce(&ValidatedMir<'_>, &Interner) -> R,
) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "source parse failed: {:?}",
        parsed.errors
    );
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(
        analysis.success(),
        "semantic analysis failed: {:?}",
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
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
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
        .unwrap_or_else(|errors| panic!("aligned range lockstep MIR failed: {errors:?}"));
    let capability = if device {
        radix_mir_clif::capability::classify_with_types_and_device(
            lowered.validated.program(),
            &lowered.validated.validation().types,
            &radix_mir_clif::capability::DeviceRoute::default(),
        )
    } else {
        radix_mir_clif::capability::classify_with_interner(
            lowered.validated.program(),
            &lowered.validated.validation().types,
            &lowered.interner,
        )
    };
    assert!(
        !check_capability || matches!(capability, radix_types::vocabulary::Lowerability::Capable),
        "CLIF capability: {capability:?}"
    );
    inspect(&lowered.validated, &lowered.interner)
}

// The shared lowering helper installs Latin display tokens even for English source.
// These English corpus goldens require the English runtime spellings instead.
unsafe extern "C" fn english_tokens(
    arena: *mut c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
    // SAFETY: the byte slices are static and the arena is provided by the runtime.
    unsafe {
        faber_rt_clif::__faber_clif_v1_set_display_tokens(
            arena.cast(),
            b"true".as_ptr(),
            4,
            b"false".as_ptr(),
            5,
            b"none".as_ptr(),
            4,
            b"tuple".as_ptr(),
            5,
        )
    };
}

#[test]
fn joined_reduction_corpus_executes_in_jit() {
    const CASES: [(&str, bool); 19] = [
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/mir-implied-ranges.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/effectful-loop-bounds.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/effectful-product-worker.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/empty-outer-skips-inner-step.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/mir-implied-lockstep.fab"
            ),
            false,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-empty-primary-step-trap/main.fab"
            ),
            true,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/range-lockstep-folds/main.fab"),
            false,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/range-lockstep-implied/main.fab"),
            false,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/joined-range-tensor-fold/main.fab"),
            false,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/joined-empty-dynamic-steps/main.fab"),
            false,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/joined-inclusive-zero-steps/main.fab"),
            false,
        ),
        (
            include_str!("../../../corpus/behavior/reduction/joined-empty-invalid-step/main.fab"),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-companion-bound-overflow/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-companion-start-overflow/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-companion-step-overflow/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-primary-before-tensor/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-companion-before-tensor/main.fab"
            ),
            true,
        ),
        (
            include_str!(
                "../../../corpus/behavior/reduction/joined-tensor-before-companion-overflow/main.fab"
            ),
            true,
        ),
    ];
    if let Ok(index) = std::env::var("JOINED_CORPUS_JIT_CHILD") {
        let (case, _) = CASES[index.parse::<usize>().unwrap()];
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", true, true, |validated, interner| {
            let mut symbols = faber_rt_clif::runtime_symbols();
            symbols
                .iter_mut()
                .find(|symbol| symbol.0 == abi::SET_DISPLAY_TOKENS.name)
                .unwrap()
                .1 = english_tokens as *const u8;
            let route = radix_mir_clif::capability::DeviceRoute::default();
            let image = radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &route)
                .expect("JIT compilation");
            // Separate libtest's own output from the program's stdout.
            use std::io::Write;
            print!("\n--- joined corpus program stdout ---\n");
            std::io::stdout().flush().unwrap();
            // SAFETY: the image and runtime symbols share the CLIF ABI and remain live for the call.
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), image.incipit()) };
            std::process::exit(status);
        });
        return;
    }
    for (index, (case, traps)) in CASES.iter().enumerate() {
        let output = Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(format!(
                "{}::joined_reduction_corpus_executes_in_jit",
                module_path!().split_once("::").unwrap().1
            ))
            .arg("--nocapture")
            .env("JOINED_CORPUS_JIT_CHILD", index.to_string())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let actual = stdout
            .split_once("\n--- joined corpus program stdout ---\n")
            .expect("program stdout marker")
            .1;
        let expected = case
            .split_once("+++ text stdout\n")
            .expect("corpus stdout")
            .1;
        assert_eq!(actual, expected, "case {index}: {output:?}");
        if *traps {
            assert_eq!(output.status.code(), Some(70), "case {index}: {output:?}");
            let message = case
                .split_once("stderr_contains = \"")
                .unwrap()
                .1
                .split('\"')
                .next()
                .unwrap();
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(message),
                "case {index}: {output:?}"
            );
        } else {
            assert!(output.status.success(), "case {index}: {output:?}");
        }
    }
}
