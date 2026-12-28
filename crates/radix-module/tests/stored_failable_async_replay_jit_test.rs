//! Live, compact portable HIR, and canonical BFAB replay JIT parity for stored failable async carriers.

use radix_module::codegen::Target;
use radix_module::driver::{AnalyzedModule, Config, Session};
use radix_module::hir::artifact::{load_canonical_snapshot, load_hir_sexp};

const CORPUS_CASE: &str = include_str!("../../../corpus/behavior/async-await/stored-failable-async-ok-err/main.fab");
const REJECT_CASE: &str =
    include_str!("../../../corpus/behavior/async-await/rejects-stored-failable-async-callable-value/main.fab");
const CHILD_ENV: &str = "RADIX_STORED_FAILABLE_ASYNC_REPLAY_CHILD";

fn split_case(case: &str) -> (&str, &str) {
    let (_, after_faber) = case
        .split_once("+++ faber\n")
        .expect("corpus case declares a faber section");
    after_faber
        .split_once("\n+++ text stdout\n")
        .expect("corpus case declares a stdout section")
}

fn analyze_unmodified() -> (tempfile::TempDir, Config, AnalyzedModule) {
    let (body, _) = split_case(CORPUS_CASE);
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, body).expect("write fixture");
    let (config, _) = faber_cli::package::config_with_locale(Target::MirClif, &entry, Some("en"), None)
        .expect("build config with norma");
    let session = Session::new(config.clone());
    let name = entry.to_string_lossy().into_owned();
    let unit = radix_module::program::analyze_prepared_program_name(&session, &name, body)
        .expect("live analysis must succeed");
    (dir, config, unit)
}

fn analyze_probe() -> (Config, AnalyzedModule) {
    let source = r#"
fn fetch_char(ascii[1] value) async → signed ⇥ string {
    if value ≡ 'a' { throw "bad-char" }
    return 14
}

fn char_snapshot(ascii[1] initial) async → signed ⇥ string {
    mut ascii[1] value ← initial
    let _ pending ← fetch_char(value)
    value ← 'b'
    let signed result ↢ pending
    return result
}

fn fetch_ascii(ascii text) async → signed ⇥ string {
    if text ≡ 'bad' { throw "bad-ascii" }
    return 10
}

fn ascii_snapshot(ascii initial) async → signed ⇥ string {
    mut ascii text ← initial
    let _ pending ← fetch_ascii(text)
    text ← 'changed'
    let signed value ↢ pending
    return value
}

fn fetch_number(signed number) async → signed ⇥ string {
    if number ≺ 0 { throw "negative" }
    return number
}

fn number_snapshot(signed initial) async → signed ⇥ string {
    mut signed number ← initial
    let async<signed ⇥ string> pending ← fetch_number(number)
    number ← 99
    let signed value ↢ pending
    return value
}

fn fetch_list(list<signed> values, bool fail) async → signed ⇥ string {
    if fail { throw "list-error" }
    return 17
}

fn inert_ascii_middle(bool fail) async → signed ⇥ string {
    let _ pending ← fetch_list([1, 2], fail)
    let ascii[1] marker ← 'a'
    let signed value ↢ pending
    return value
}

fn probe_async() async → signed {
    mut signed score ← 0
    do {
        let signed ? ↢ char_snapshot('a')
    } catch e {
        if e ≡ "bad-char" { score ← score + 1 }
    }
    do {
        let signed ok ↢ char_snapshot('b')
        if ok ≡ 14 { score ← score + 2 }
    } catch e {}
    do {
        let signed ? ↢ ascii_snapshot('bad')
    } catch e {
        if e ≡ "bad-ascii" { score ← score + 4 }
    }
    do {
        let signed ok ↢ ascii_snapshot('ok')
        if ok ≡ 10 { score ← score + 8 }
    } catch e {}
    do {
        let signed ok ↢ number_snapshot(7)
        if ok ≡ 7 { score ← score + 16 }
    } catch e {}
    do {
        let signed ? ↢ number_snapshot(-1)
    } catch e {
        if e ≡ "negative" { score ← score + 32 }
    }
    do {
        let signed ok ↢ inert_ascii_middle(false)
        if ok ≡ 17 { score ← score + 64 }
    } catch e {}
    do {
        let signed ? ↢ inert_ascii_middle(true)
    } catch e {
        if e ≡ "list-error" { score ← score + 128 }
    }
    return score
}

main async {}
"#;
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root();
    let session = Session::new(config.clone());
    let unit = radix_module::driver::analyze_source(
        &session,
        "probe.fab",
        source,
        radix_module::driver::AnalyzeRequest::default(),
    )
    .expect("probe analysis must succeed");
    (config, unit)
}

fn replay_compact(config: &Config, live: &AnalyzedModule) -> AnalyzedModule {
    let artifact = radix_module::services::prepare_portable_hir_package_artifact("main.fab", live, config, false)
        .expect("prepare portable HIR artifact");
    let compact = radix_hir_fhir::encode_sexp_compact(&artifact).expect("encode compact HIR sexp");
    assert!(!compact.is_empty(), "compact HIR must be non-empty");
    assert!(
        !compact.trim_end_matches('\n').contains('\n'),
        "compact HIR payload must be single-line"
    );
    load_hir_sexp(&compact).expect("replay compact HIR sexp")
}

fn replay_bfab(config: &Config, live: &AnalyzedModule) -> AnalyzedModule {
    let artifact = radix_module::services::prepare_portable_hir_package_artifact("main.fab", live, config, false)
        .expect("prepare portable HIR artifact");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode canonical BFAB");
    let doc = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode canonical BFAB");
    load_canonical_snapshot(doc).expect("replay canonical BFAB snapshot")
}

#[test]
fn stored_failable_async_ok_err_live_matches_corpus_stdout_on_clif_jit() {
    if std::env::var_os(CHILD_ENV).is_some() {
        let (body, _) = split_case(CORPUS_CASE);
        let dir = tempfile::tempdir().expect("tempdir");
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, body).expect("write fixture");
        let analysis =
            faber_cli::package::config_with_locale(Target::MirClif, &entry, Some("en"), None).expect("config");
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }
    let (_, expected_stdout) = split_case(CORPUS_CASE);
    let expected = expected_stdout.trim_end_matches('\n');
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "stored_failable_async_replay_jit_test::stored_failable_async_ok_err_live_matches_corpus_stdout_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD_ENV, "1")
        .output()
        .expect("spawn live child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "live failed: {stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let actual = stdout
        .split_once("running 1 test\n")
        .expect("test harness header")
        .1
        .trim_end_matches('\n');
    assert_eq!(actual, expected, "live stdout mismatch");
}

#[test]
fn stored_failable_async_snapshot_executes_identically_in_live_compact_and_bfab() {
    faber_cli::package::register_clif_runtime();
    let host = radix_module::installed_clif_host_ops().expect("host ops");
    let runtime = radix_module::installed_clif_runtime()
        .expect("runtime")
        .symbols();
    let (config, live) = analyze_probe();
    let compact = replay_compact(&config, &live);
    let bfab = replay_bfab(&config, &live);
    for (mode, unit) in [("live", live), ("compact", compact), ("bfab", bfab)] {
        let lowered = radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        )
        .unwrap_or_else(|errors| panic!("{mode}: MIR lowering failed: {errors:?}"));
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "probe_async")
            })
            .expect("probe_async");
        let image = radix_mir_clif::emit_jit_value(&lowered.validated, &lowered.interner, &runtime, function.id)
            .unwrap_or_else(|error| panic!("{mode}: JIT emission failed: {error:?}"));
        let mut score = 0_i64;
        // SAFETY: image and arena share the registered CLIF runtime.
        unsafe {
            (host.run_with_arena)(Vec::new(), &mut |arena| {
                let mut cell = [0_i64; 2];
                assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0, "{mode} trapped");
                score = cell[1];
            });
        }
        assert_eq!(score, 255, "{mode}: unexpected snapshot bitmask {score:#b}");
    }
}

#[test]
fn stored_failable_async_unmodified_replay_has_no_e1829_or_e1741() {
    let (_dir, config, live) = analyze_unmodified();
    let compact = replay_compact(&config, &live);
    let bfab = replay_bfab(&config, &live);
    for (mode, unit) in [("live", live), ("compact", compact), ("bfab", bfab)] {
        if let Err(errors) = radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        ) {
            for err in &errors {
                assert_ne!(
                    err.issue, "unsupported_mir_lowering_async_value_carrier_not_yet",
                    "{mode}: unexpected E1829: {err:?}"
                );
                assert_ne!(
                    err.issue, "unsupported_mir_lowering_path_that_does_not_resolve_to_a_local_value_not_yet",
                    "{mode}: unexpected unresolved local: {err:?}"
                );
                assert_ne!(
                    err.issue, "unsupported_mir_lowering_package_feature_not_yet",
                    "{mode}: unexpected E1741: {err:?}"
                );
            }
        }
    }
}

#[test]
fn stored_failable_async_callable_value_preserves_e1829_in_live_and_replay() {
    let (_, after_faber) = REJECT_CASE
        .split_once("+++ faber\n")
        .expect("reject case declares a faber section");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_latin_locale()
        .with_dev_locale_root();
    let session = Session::new(config.clone());
    let live = radix_module::program::analyze_prepared_program_name(&session, "reject.fab", after_faber)
        .expect("reject fixture analyzes");
    let compact = replay_compact(&config, &live);
    let bfab = replay_bfab(&config, &live);
    for (mode, unit) in [("live", live), ("compact", compact), ("bfab", bfab)] {
        let errors = radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        )
        .expect_err("stored callable value must stay refused");
        assert!(
            errors
                .iter()
                .any(|error| error.issue == "unsupported_mir_lowering_async_value_carrier_not_yet"),
            "{mode}: expected E1829 issue, got {errors:?}"
        );
    }
}
