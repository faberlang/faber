//! Production-pipeline CLIF carrier chains and exact wide fallback.

use radix_hir::LibraryRegistry;
use radix_mir::ValidatedMir;
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, Primitive, QualifiedIdentityTable, ResolvedUseIndex, Type,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;

/// Lower one Faber source through parse, semantic analysis, MIR lowering and validation,
/// hand the validated unit to `inspect`, then require CLIF object emission to accept it.
fn with_lowered_source<R>(
    source: &str,
    inspect: impl FnOnce(&ValidatedMir<'_>, &radix_lexer::Interner) -> R,
) -> R {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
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
        .unwrap_or_else(|errors| panic!("wide range bound MIR failed: {errors:?}"));
    let inspected = inspect(&lowered.validated, &lowered.interner);
    let object = radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
        .unwrap_or_else(|error| panic!("CLIF emission declined: {error:?}"));
    assert!(!object.bytes.is_empty());
    inspected
}

// The cold fallback may reference these imports, but the carrier-sized inputs below
// must never execute any limb helper.
static RUNTIME_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe extern "C" fn unexpected_limb() {
    std::process::abort();
}
#[test]
fn carrier_chain_production_jit_avoids_limb_helpers() {
    let _guard = RUNTIME_LOCK.lock().unwrap();
    let source = r#"
fn chain(signed x) → signed {
    let signed result ← (x * 31 + 7) % 100003
    return result
}
fn dynamic(signed x, signed divisor) → signed {
    let signed result ← (x * 3 + 1) / divisor
    return result
}
fn probe() → signed {
    mut signed x ← 1
    for exclusive 3 {
        x ← (x * 31 + 7) % 100003
    }
    return x
}
fn chain_probe() → signed { return chain(-1) }
fn dynamic_probe() → signed { return dynamic(5, -7) }
main { }
"#;
    with_lowered_source(source, |validated, interner| {
        let types = validated.validation().types.as_table();
        for name in ["chain", "dynamic", "probe"] {
            let f = validated
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
                .unwrap();
            assert!(
                f.temps
                    .iter()
                    .any(|temp| matches!(types.get(temp.ty.semantic_id()),
                Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())),
                "{name} must exercise inferred wide intermediates"
            );
        }
        let mut runtime = faber_rt_clif::runtime_symbols();
        let mut intercepted = 0;
        for (name, address) in &mut runtime {
            if name.starts_with("__faber_clif_v1_wide_limbs_") {
                *address = unexpected_limb as *const u8;
                intercepted += 1;
            }
        }
        assert!(intercepted > 0, "runtime must expose wide limb helpers");
        for (name, expected) in [
            ("probe", 36742),
            ("chain_probe", 99979),
            ("dynamic_probe", -3),
        ] {
            let function = validated
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
                .unwrap();
            let jit = radix_mir_clif::emit_jit_value(validated, interner, &runtime, function.id)
                .expect("production JIT emission");
            let mut output = [0_i64; 2];
            // SAFETY: the runtime owns the arena and the value entry writes two output words.
            let status = unsafe {
                faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                    jit.value_entry()(arena, output.as_mut_ptr())
                })
            };
            assert_eq!(status, 0, "{name}");
            assert_eq!(output[1], expected, "{name}");
        }
    });
}

static LIMB_FROM_I64: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static LIMB_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe extern "C" fn count_limb_from_i64(
    arena: *const std::ffi::c_void,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    LIMB_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the address is taken from the runtime's from_i64 symbol and has this ABI.
    let original: unsafe extern "C" fn(*const std::ffi::c_void, *mut u8, i64, i32, i32, i32) =
        unsafe { std::mem::transmute(*LIMB_FROM_I64.get().unwrap()) };
    // SAFETY: forward the arguments unchanged to the runtime helper.
    unsafe { original(arena, out, value, bits, signed, is_bits) };
}

#[test]
fn carrier_chain_production_jit_preserves_wide_fallback() {
    let _guard = RUNTIME_LOCK.lock().unwrap();
    let source = r#"
fn recover(signed x) → signed {
    let signed result ← (x + 1) - 1
    return result
}
fn ordinary() → signed { return recover(7) }
fn probe() → signed { return recover(9223372036854775807) }
fn authored() → signed {
    let signed[128] value ← 9223372036854775807
    let signed result ← (value + 42) - value
    return result
}
fn walk(signed limit) → signed {
    mut signed result ← 0
    for exclusive limit - 1 { result ← result + 1 }
    return result
}
fn walk_probe() → signed { return walk(3) }
fn walk_wide(signed limit) → signed {
    mut signed result ← 0
    for exclusive (limit + 1) - limit { result ← result + 1 }
    return result
}
fn walk_wide_probe() → signed { return walk_wide(9223372036854775807) }
main { }
"#;
    with_lowered_source(source, |validated, interner| {
        let mut runtime = faber_rt_clif::runtime_symbols();
        let (_, symbol) = runtime
            .iter_mut()
            .find(|(name, _)| *name == radix_mir_clif::abi::WIDE_LIMBS_FROM_I64.name)
            .expect("wide from_i64 runtime symbol");
        LIMB_FROM_I64
            .set(*symbol as usize)
            .expect("runtime symbol installed once");
        *symbol = count_limb_from_i64 as *const u8;
        for (name, expected) in [
            ("ordinary", 7),
            ("probe", i64::MAX),
            ("authored", 42),
            ("walk_probe", 2),
            ("walk_wide_probe", 1),
        ] {
            let function = validated
                .program()
                .functions
                .iter()
                .find(|f| f.name.is_some_and(|n| interner.resolve(n) == name))
                .unwrap();
            let jit =
                radix_mir_clif::emit_jit_value(validated, interner, &runtime, function.id).unwrap();
            let mut output = [0_i64; 2];
            // SAFETY: the runtime owns the arena and the JIT value entry writes two output words.
            let status = unsafe {
                faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                    jit.value_entry()(arena, output.as_mut_ptr())
                })
            };
            assert_eq!(status, 0, "{name}");
            assert_eq!(output[1], expected, "{name}");
            if name == "ordinary" {
                assert_eq!(
                    LIMB_CALLS.load(std::sync::atomic::Ordering::Relaxed),
                    0,
                    "in-range arithmetic must not take the exact wide path"
                );
            }
            if name == "probe" {
                assert!(
                    LIMB_CALLS.load(std::sync::atomic::Ordering::Relaxed) > 0,
                    "overflow must replay the exact wide path"
                );
            }
        }
    });
}
