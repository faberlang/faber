//! MIR lowering, MIR interpreter, and CLIF JIT verification for `.finite()`,
//! `.infinite()`, and `.nan()` on OCP exponent-only parameterized floats
//! (`M == 0`, e.g. `float[0, 8, 0]` / `UE8M0` and signed `float[1, E, 0]`).

use super::*;
use radix_hir::LibraryRegistry;
use radix_mir_clif::abi;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::AnalysisStamp;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;
use radix_types::FloatFormat;

fn with_lowered<T>(source: &str, locale: &str, test: impl FnOnce(LoweredMirUnit<'_>) -> T) -> T {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    };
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("lowered MIR");
    test(lowered)
}

#[derive(Default)]
struct JitProbe {
    printed: Vec<String>,
}

fn unpack_format(packed: i32) -> FloatFormat {
    let raw = packed.cast_unsigned();
    let signed = ((raw >> 16) & 1) != 0;
    let exp_bits = ((raw >> 8) & 0xFF) as u8;
    let mant_bits = (raw & 0xFF) as u8;
    FloatFormat::new(signed, exp_bits, mant_bits).expect("valid packed FloatFormat")
}

extern "C" fn set_tokens(
    _: *mut JitProbe,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

extern "C" fn call_frame(_: *mut JitProbe) {}

extern "C" fn param_float_round(_: *mut JitProbe, value: f64, packed: i32) -> f64 {
    unpack_format(packed).round_f64(value)
}

extern "C" fn param_float_saturating_round(_: *mut JitProbe, value: f64, packed: i32) -> f64 {
    unpack_format(packed).saturating_round_f64(value)
}

extern "C" fn param_float_to_bits(_: *mut JitProbe, value: f64, packed: i32) -> i64 {
    unpack_format(packed).encode_f64(value).cast_signed()
}

extern "C" fn param_float_from_bits(_: *mut JitProbe, pattern: i64, packed: i32) -> f64 {
    unpack_format(packed).decode_to_f64(pattern.cast_unsigned())
}

unsafe extern "C" fn print_bool(probe: *mut JitProbe, _: i32, value: i8) {
    // SAFETY: JIT passes a live `&mut JitProbe`.
    unsafe {
        (*probe)
            .printed
            .push(if value != 0 { "true" } else { "false" }.to_owned());
    }
}

unsafe extern "C" fn print_i64(probe: *mut JitProbe, _: i32, value: i64) {
    // SAFETY: JIT passes a live `&mut JitProbe`.
    unsafe { (*probe).printed.push(value.to_string()) };
}

unsafe extern "C" fn trap(_: *mut JitProbe, ptr: *const u8, len: i64) {
    // SAFETY: trap passes a valid UTF-8 slice from static rodata.
    let text = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
    panic!("unexpected JIT trap: {}", String::from_utf8_lossy(text));
}

unsafe extern "C" fn trap_store(_: *mut JitProbe, value: i64, _: *const u8, _: i64, _: i8) {
    panic!("unexpected JIT store trap for value {value}");
}

unsafe extern "C" fn trap_store_wide(_: *mut JitProbe, _: i64, _: i64, _: *const u8, _: i64, _: i8) {
    panic!("unexpected JIT wide store trap");
}

unsafe extern "C" fn trap_conversion_fault(_: *mut JitProbe, _: *const u8, _: *const u8, _: i8) {
    panic!("unexpected JIT conversion fault");
}

unsafe extern "C" fn trap_float_store(_: *mut JitProbe, value: f64, _: *const u8, _: i64) {
    panic!("unexpected JIT float store trap for value {value}");
}

unsafe extern "C" fn abort_text(_: *mut JitProbe, _: *const u8) {
    panic!("unexpected JIT assertion abort");
}

fn jit_symbols() -> Vec<(&'static str, *const u8)> {
    vec![
        (abi::SET_DISPLAY_TOKENS.name, set_tokens as *const u8),
        (abi::CALL_ENTER.name, call_frame as *const u8),
        (abi::CALL_LEAVE.name, call_frame as *const u8),
        (abi::PARAM_FLOAT_ROUND.name, param_float_round as *const u8),
        (
            abi::PARAM_FLOAT_SATURATING_ROUND.name,
            param_float_saturating_round as *const u8,
        ),
        (abi::PARAM_FLOAT_TO_BITS.name, param_float_to_bits as *const u8),
        (abi::PARAM_FLOAT_FROM_BITS.name, param_float_from_bits as *const u8),
        (abi::PRINT_BOOL.name, print_bool as *const u8),
        (abi::PRINT_I64.name, print_i64 as *const u8),
        (abi::TRAP.name, trap as *const u8),
        (abi::TRAP_CONVERSION.name, trap as *const u8),
        (abi::TRAP_STORE.name, trap_store as *const u8),
        (abi::TRAP_STORE_WIDE.name, trap_store_wide as *const u8),
        (abi::TRAP_FLOAT_STORE.name, trap_float_store as *const u8),
        (abi::TRAP_CONVERSION_FAULT.name, trap_conversion_fault as *const u8),
        (abi::ABORT_TEXT.name, abort_text as *const u8),
    ]
}

fn run_clif_jit(source: &str) -> Vec<String> {
    with_lowered(source, "en", |lowered| {
        let image = radix_mir_clif::emit_jit(&lowered.validated, &lowered.interner, &jit_symbols())
            .expect("CLIF JIT compilation");
        let mut probe = JitProbe::default();
        // SAFETY: entry signature takes the host context pointer and returns i32 exit code.
        let status = unsafe { (image.incipit())((&raw mut probe).cast()) };
        assert_eq!(status, 0, "CLIF JIT exited non-zero");
        probe.printed
    })
}

fn run_both_backends(source: &str) -> Vec<String> {
    with_lowered(source, "en", |lowered| {
        let mut interp_host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(&lowered.validated, &mut interp_host).expect("MIR interpreter run");
        let interp_lines = interp_host.stdout_lines;

        let image = radix_mir_clif::emit_jit(&lowered.validated, &lowered.interner, &jit_symbols())
            .expect("CLIF JIT compilation");
        let mut probe = JitProbe::default();
        // SAFETY: entry signature takes the host context pointer and returns i32 exit code.
        let status = unsafe { (image.incipit())((&raw mut probe).cast()) };
        assert_eq!(status, 0, "CLIF JIT exited non-zero");

        assert_eq!(probe.printed, interp_lines, "CLIF JIT and MIR interpreter disagreed");
        interp_lines
    })
}

#[test]
fn exponent_only_mir_avoids_infinity_literal_and_absolute_call() {
    let source = r"
type Scale = float[0, 8, 0]

fn check_ue8m0(float[0, 8, 0] x) → bool {
    let bool f ← x.finite()
    let bool i ← x.infinite()
    let bool n ← x.nan()
    return f and ¬ i and ¬ n
}

fn check_signed(float[1, 8, 0] x) → bool {
    let bool f ← x.finite()
    let bool i ← x.infinite()
    let bool n ← x.nan()
    return f and ¬ i and ¬ n
}

fn check_alias(Scale x) → bool {
    return x.finite() and ¬ x.infinite() and ¬ x.nan()
}

fn check_policies(saturating<float[0, 8, 0]> s, trapping<float[0, 8, 0]> t) → bool {
    return s.finite() and ¬ s.infinite() and ¬ s.nan() and t.finite() and ¬ t.infinite() and ¬ t.nan()
}

main {}
";
    with_lowered(source, "en", |lowered| {
        let program = lowered.validated.program();
        let mut eq_count = 0usize;
        let mut ne_count = 0usize;
        for function in &program.functions {
            for block in &function.blocks {
                for statement in &block.statements {
                    match &statement.kind {
                        MirStatementKind::RuntimeCall { call, .. } => {
                            assert!(
                                !matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::Absolute)),
                                "exponent-only classification must not lower through Absolute"
                            );
                        }
                        MirStatementKind::Assign { value, .. } => match &value.kind {
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(v))) => {
                                assert!(!v.is_infinite(), "exponent-only classification must not materialize infinity");
                            }
                            MirValueKind::Binary { op: MirBinOp::Eq, .. } => eq_count += 1,
                            MirValueKind::Binary { op: MirBinOp::NotEq, .. } => ne_count += 1,
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(eq_count, 5, "five .finite() calls should lower to Eq");
        assert_eq!(ne_count, 5, "five .nan() calls should lower to NotEq");
    });
}

#[test]
fn ue8m0_all_256_encodings_classify_consistently_on_interpreter_and_clif_jit() {
    let source = r"
main {
    for exclusive 256 let raw {
        let float[0, 8, 0] v ↤ (raw ↦ u8 ⊥ 0) ↦ b8
        print v.finite()
        print v.infinite()
        print v.nan()
    }
}
";
    let lines = run_both_backends(source);
    assert_eq!(lines.len(), 256 * 3);
    for (raw, triple) in lines.chunks_exact(3).enumerate() {
        let expected = if raw == 0xFF {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(triple, expected, "UE8M0 encoding 0x{raw:02x} misclassified");
    }
}

#[test]
fn signed_m0_and_u1m0_all_encodings_classify_consistently_on_interpreter_and_clif_jit() {
    let source = r"
main {
    for exclusive 32 let raw {
        let float[1, 4, 0] v ↤ (raw ↦ unsigned[5] ⊥ 0) ↦ bits[5]
        print v.finite()
        print v.infinite()
        print v.nan()
    }
    for exclusive 2 let raw {
        let float[0, 1, 0] v ↤ (raw ↦ unsigned[1] ⊥ 0) ↦ bits[1]
        print v.finite()
        print v.infinite()
        print v.nan()
    }
}
";
    let lines = run_both_backends(source);
    assert_eq!(lines.len(), (32 + 2) * 3);
    for (raw, triple) in lines[..32 * 3].chunks_exact(3).enumerate() {
        // `float[1, 4, 0]`: bit 4 is sign, bits 0..4 are exponent; exp == 0xF is NaN.
        let expected = if (raw & 0x0F) == 0x0F {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(triple, expected, "float[1, 4, 0] encoding 0x{raw:02x} misclassified");
    }
    for (raw, triple) in lines[32 * 3..].chunks_exact(3).enumerate() {
        let expected = if raw == 1 {
            ["false", "false", "true"]
        } else {
            ["true", "false", "false"]
        };
        assert_eq!(triple, expected, "float[0, 1, 0] encoding {raw} misclassified");
    }
}

#[test]
fn exponent_only_policies_alias_and_single_evaluation_work_on_interpreter_and_clif_jit() {
    let source = r"
type Scale = float[0, 8, 0]

fn bump(mut i32 c, float[0, 8, 0] v) → float[0, 8, 0] {
    c ← c + 1
    return v
}

main {
    let float[0, 8, 0] e_one ↤ (127 ∷ u8) ↦ b8
    let float[0, 8, 0] e_nan ↤ (255 ∷ u8) ↦ b8
    assert (e_one ↦ f32) ≡ 1.0 and (e_one ↦ f32).finite()

    let Scale aliased ↤ (127 ∷ u8) ↦ b8
    let saturating<float[0, 8, 0]> sat_max ← ∞ ↦ saturating<float[0, 8, 0]>
    let trapping<float[0, 8, 0]> trap_one ← 1.0 ↦ trapping<float[0, 8, 0]>

    print e_one.finite()
    print e_one.infinite()
    print e_one.nan()

    print e_nan.finite()
    print e_nan.infinite()
    print e_nan.nan()

    print aliased.finite()
    print aliased.infinite()
    print aliased.nan()

    print sat_max.finite()
    print sat_max.infinite()
    print sat_max.nan()

    print trap_one.finite()
    print trap_one.infinite()
    print trap_one.nan()

    mut i32 calls ← 0
    print bump(mut calls, e_one).finite()
    print bump(mut calls, e_one).infinite()
    print bump(mut calls, e_nan).nan()
    print calls
}
";
    let lines = run_both_backends(source);
    let expected = [
        // e_one
        "true", "false", "false", // e_nan
        "false", "false", "true", // aliased
        "true", "false", "false", // sat_max
        "true", "false", "false", // trap_one
        "true", "false", "false", // single-eval counter
        "true", "false", "true", "3",
    ];
    assert_eq!(lines, expected);

    // Ranged float stores are supported on CLIF JIT (declined by name on the interpreter).
    let ranged_source = r"
main {
    let trapping<float[8, 0], 0 … 128> ranged_signed ← 64.0
    let saturating<float[0, 8, 0], 0.5 … 4.0> ranged_sat ← ∞
    print ranged_signed.finite()
    print ranged_signed.infinite()
    print ranged_signed.nan()
    print ranged_sat.finite()
    print ranged_sat.infinite()
    print ranged_sat.nan()
}
";
    assert_eq!(
        run_clif_jit(ranged_source),
        ["true", "false", "false", "true", "false", "false"]
    );
}

#[test]
fn ue8m0_classification_corpus_case_matches_stdout_golden() {
    let case = include_str!("../../../../corpus/behavior/param-float/ue8m0-classification/main.fab");
    let (faber, expected_stdout) = case
        .split_once("+++ faber\n")
        .expect("faber section")
        .1
        .split_once("\n+++ text stdout\n")
        .expect("stdout section");
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load en pack");
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(faber, &pack));
    assert!(parsed.errors.is_empty(), "corpus parse failed: {:?}", parsed.errors);

    // Run the exact corpus body on the MIR interpreter by replacing `norma:console` output
    // with `print` (stripping the trailing `\n` from each line template).
    let runnable = faber
        .replace("import from \"norma:console\"\n", "")
        .replace("console.out ⇇ ", "print ")
        .replace("\\n\"", "\"");
    let actual_lines = with_lowered(&runnable, "en", |lowered| {
        let mut host = radix_mir_interpreter::BufferHost::default();
        radix_mir_interpreter::run_entry(&lowered.validated, &mut host).expect("corpus interpreter run");
        host.stdout_lines
    });
    let expected_lines: Vec<&str> = expected_stdout.lines().collect();
    assert_eq!(actual_lines, expected_lines);
}

#[test]
fn non_exponent_only_param_floats_preserve_infinity_and_nan_classification() {
    let source = r"
fn check_e4m3(u8 raw) → void {
    let float[4, 3] v ↤ raw ↦ b8
    print v.finite()
    print v.infinite()
    print v.nan()
}

fn check_u5m2(unsigned[7] raw) → void {
    let float[0, 5, 2] v ↤ raw ↦ bits[7]
    print v.finite()
    print v.infinite()
    print v.nan()
}

main {
    # Signed E4M3 (M = 3 >= 1): 0x38 = 1.0, 0x78 = +inf, 0xf8 = -inf, 0x7c = NaN
    check_e4m3(56 ∷ u8)
    check_e4m3(120 ∷ u8)
    check_e4m3(248 ∷ u8)
    check_e4m3(124 ∷ u8)

    # Unsigned E5M2 (M = 2 >= 1): 0x3c = 1.0, 0x7c = +inf, 0x7e = NaN
    check_u5m2(60 ↦ unsigned[7])
    check_u5m2(124 ↦ unsigned[7])
    check_u5m2(126 ↦ unsigned[7])
}
";
    let lines = run_both_backends(source);
    let expected = [
        // E4M3: 1.0, +inf, -inf, NaN
        "true", "false", "false", // +inf
        "false", "true", "false", // -inf
        "false", "true", "false", // NaN
        "false", "false", "true", // U5M2: 1.0, +inf, NaN
        "true", "false", "false", // +inf
        "false", "true", "false", // NaN
        "false", "false", "true",
    ];
    assert_eq!(lines, expected);
}
