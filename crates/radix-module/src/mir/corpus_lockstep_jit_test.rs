#![cfg(feature = "private-tests")]
//! Corpus-level qualification and lowering pins for the lockstep reduction cases.
//!
//! The parse/analyze pin in `radix-hir-faber` proves the cases analyze; this
//! file drives the real module driver over the checked-in corpus sources:
//! analysis carries the authored lockstep head, target qualification rewrites
//! it (the driver's analysis pipeline qualifies for its configured target),
//! and the desugared single-source reduction lowers to validated MIR in both
//! the host-kernel form and the kernel-free form. The MIR lowering backstop
//! (`reducta_lockstep_unsupported`) fires on any surviving lockstep head, so a
//! green lowering proves the rewrite ran on the authored source.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use crate::hir::visit::HirVisitor;
use crate::hir::{HirExpression, HirExpressionKind};
use crate::mir::{KernelLowering, MirLoweringOptions, lower_analyzed_unit};

const EN_CASE: &str = include_str!("../../../../corpus/reference/concept/reducta-lockstep-en/reducta-lockstep-en.fab");
const LA_CASE: &str = include_str!("../../../../corpus/reference/concept/reducta-lockstep-la/reducta-lockstep-la.fab");
const KERNEL_CASE: &str =
    include_str!("../../../../corpus/reference/concept/reducta-lockstep-kernel-en/reducta-lockstep-kernel-en.fab");

/// Count the reductions that still carry a lockstep head.
fn lockstep_count(unit: &AnalyzedModule) -> usize {
    struct Count(usize);
    impl HirVisitor for Count {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind {
                self.0 += usize::from(!lockstep.is_empty());
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut count = Count(0);
    count.visit_program(&unit.hir);
    count.0
}

/// The `+++ faber` body of a case, without any frontmatter.
fn faber_body(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("case has a faber section")
        .1;
    let body = body.split_once("\n+++ ").map_or(body, |(body, _)| body);
    body.to_owned()
}

fn config(target: Target) -> Config {
    Config::default()
        .with_latin_locale()
        .with_dev_locale_root()
        .with_target(target)
}

/// Analyze through the raw semantic pipeline, which does not qualify for any
/// target, so the authored lockstep head survives.
fn raw_analyzed(locale: &str, name: &str, source: &str) -> usize {
    let pack =
        radix_semantic::locale::LocalePack::from_toml_path(radix_semantic::locale::workspace_locale_pack_path(locale))
            .unwrap_or_else(|error| panic!("load {locale} pack: {error:?}"));
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{name} parse errors: {:?}", parsed.errors);
    let program = parsed.program.take().expect("parsed program");
    let mut interner = parsed.interner;
    let mut pass_config = radix_semantic::PassConfig::base();
    pass_config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(&program, &pass_config, &mut interner);
    assert!(analysis.success(), "{name} diagnostics: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("HIR");
    struct Count(usize);
    impl HirVisitor for Count {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind {
                self.0 += usize::from(!lockstep.is_empty());
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut count = Count(0);
    count.visit_program(hir);
    count.0
}

/// The English and Latin positives: the authored sources carry lockstep heads,
/// driver analysis qualifies them for the JIT target (the desugar runs during
/// the analysis pipeline), and the desugared program lowers to validated MIR
/// with the backstop silent.
#[test]
fn corpus_lockstep_en_la_qualify_and_lower() {
    for (locale, name, case) in [
        ("en", "reducta-lockstep-en", EN_CASE),
        ("la", "reducta-lockstep-la", LA_CASE),
    ] {
        let body = faber_body(case);
        let authored = raw_analyzed(locale, name, &body);
        assert!(authored >= 6, "{name}: authored lockstep heads, found {authored}");
        let source = format!("+++\nlocale = \"{locale}\"\n+++\n{body}");
        let session = Session::new(config(Target::MirClif));
        let unit = analyze_source(&session, name, &source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("{name} driver analysis: {errors:?}"));
        assert_eq!(lockstep_count(&unit), 0, "{name}: qualification left a lockstep head");
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{name} desugared lowering: {errors:?}"));
    }
}

/// The host-kernel case: the authored source carries one lockstep head, driver
/// analysis qualifies it for the JIT target, and its sequential kernel meaning
/// lowers to validated MIR in host form.
#[test]
fn corpus_lockstep_kernel_case_qualifies_and_host_lowers() {
    let authored_body = faber_body(KERNEL_CASE);
    let implicit_body = authored_body.replace(" with b at [i] let", " with b let");
    assert_ne!(authored_body, implicit_body, "fixture has an explicit coordinate");
    for body in [&authored_body, &implicit_body] {
        let authored = raw_analyzed("en", "reducta-lockstep-kernel-en", body);
        assert_eq!(authored, 1, "the authored kernel case carries one lockstep head");
        let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
        let session = Session::new(config(Target::MirClif));
        let unit = analyze_source(&session, "reducta-lockstep-kernel-en.fab", &source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("kernel case driver analysis: {errors:?}"));
        assert_eq!(lockstep_count(&unit), 0, "qualification left a lockstep head");
        lower_analyzed_unit(
            unit.application_view(),
            MirLoweringOptions { kernel_lowering: KernelLowering::Host, ..Default::default() },
        )
        .unwrap_or_else(|errors| panic!("the desugared host kernel must lower: {errors:?}"));
    }
}

#[test]
fn corpus_lockstep_cpu_jit_stdout() {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    static PRINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    static LATIN: AtomicBool = AtomicBool::new(false);
    #[repr(C)]
    struct PayloadCell {
        tag: i32,
        bits: i64,
    }
    unsafe extern "C" fn print_opt(_: *const c_void, _: i32, handle: *const PayloadCell, _: i32) {
        // SAFETY: the JIT passes either null or a live optional payload cell.
        let text = match unsafe { handle.as_ref() } {
            None => if LATIN.load(Ordering::Relaxed) { "nihil" } else { "none" }.to_owned(),
            Some(cell) if cell.tag == 0 => cell.bits.to_string(),
            Some(cell) => format!("unexpected tag {}", cell.tag),
        };
        PRINTED.lock().unwrap().push(text);
    }
    unsafe extern "C" fn print_int(_: *const c_void, _: i32, value: i64) {
        PRINTED.lock().unwrap().push(value.to_string());
    }
    unsafe extern "C" fn print_text(_: *const c_void, _: i32, text: *const u8) {
        // SAFETY: CLIF text handles contain an i64 byte count followed by UTF-8 bytes.
        let len = unsafe { text.cast::<i64>().read_unaligned() };
        assert!(len >= 0);
        // SAFETY: the live runtime handle contains the declared number of bytes.
        let bytes = unsafe { std::slice::from_raw_parts(text.add(8), len as usize) };
        PRINTED
            .lock()
            .unwrap()
            .push(std::str::from_utf8(bytes).unwrap().to_owned());
    }
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        match *name {
            "__faber_clif_v1_print_i64" => *address = print_int as *const u8,
            "__faber_clif_v1_print_opt" => *address = print_opt as *const u8,
            "__faber_clif_v1_print_text" => *address = print_text as *const u8,
            _ => {}
        }
    }
    for (name, fixture) in [
        ("en", EN_CASE),
        ("la", LA_CASE),
        (
            "en",
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-nullable-en/reducta-carry-nullable-en.fab"
            ),
        ),
        (
            "la",
            include_str!(
                "../../../../corpus/reference/concept/reducta-carry-nullable-la/reducta-carry-nullable-la.fab"
            ),
        ),
    ] {
        let (source, expected) = fixture
            .split_once("+++ text stdout\n")
            .expect("stdout golden");
        let session = Session::new(
            config(Target::MirClif)
                .with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols.clone()))),
        );
        let result = crate::driver::compile(&session, name, source, crate::driver::ModuleCompileRequest::default());
        assert!(result.success(), "{name} compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("{name}: no JIT image")
        };
        LATIN.store(name == "la", Ordering::Relaxed);
        for _ in 0..2 {
            PRINTED.lock().unwrap().clear();
            let mut status = None;
            // SAFETY: the registered runtime owns the arena for this live image.
            unsafe {
                (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
                    status = Some((output.program.incipit())(arena.cast_mut()));
                });
            }
            assert_eq!(status, Some(0), "{name}: program failed");
            assert_eq!(PRINTED.lock().unwrap().join("\n"), expected.trim(), "{name}: stdout");
        }
    }
}

#[test]
fn sermo_close_reference_case_runs_on_clif_jit() {
    const CHILD: &str = "FABER_SERMO_CLOSE_JIT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["sermo_close_reference_case_runs_on_clif_jit", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .expect("spawn isolated JIT test");
        assert!(
            output.status.success(),
            "JIT child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use std::ffi::c_void;
    use std::sync::Mutex;
    static PRINTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    unsafe extern "C" fn print_int(_: *const c_void, _: i32, value: i64) {
        PRINTED.lock().unwrap().push(value.to_string());
    }
    unsafe extern "C" fn print_bool(_: *const c_void, _: i32, value: i8) {
        PRINTED
            .lock()
            .unwrap()
            .push(if value == 0 { "falsum" } else { "verum" }.to_owned());
    }
    unsafe extern "C" fn print_text(_: *const c_void, _: i32, text: *const u8) {
        // SAFETY: the JIT supplies a live CLIF text handle.
        let len = unsafe { text.cast::<i64>().read_unaligned() } as usize;
        let bytes = unsafe { std::slice::from_raw_parts(text.add(8), len) };
        PRINTED
            .lock()
            .unwrap()
            .push(std::str::from_utf8(bytes).unwrap().to_owned());
    }
    let fixture = include_str!("../../../../corpus/reference/method/sermo/sermo-close.fab");
    let (source, expected) = fixture.split_once("+++ text stdout\n").unwrap();
    let stream =
        include_str!("../../../../corpus/behavior/ad-serve/cursor-handler-interleaves-with-its-consumer/main.fab");
    let (stream, _) = stream.split_once("+++ text stdout\n").unwrap();
    let stream = stream.replace("    nota \"finis\"", "    fac {\n        sit bivalens closed ← s.close()\n        nota closed\n    }\n    cape err { nota err }\n    nota \"finis\"");
    assert!(stream.contains("s.close()"));
    faber_cli::package::register_clif_runtime();
    let mut symbols = crate::installed_clif_runtime().unwrap().symbols();
    for (name, address) in &mut symbols {
        match *name {
            "__faber_clif_v1_print_i64" => *address = print_int as *const u8,
            "__faber_clif_v1_print_bool" => *address = print_bool as *const u8,
            "__faber_clif_v1_print_text" => *address = print_text as *const u8,
            _ => {}
        }
    }
    let session = Session::new(
        config(Target::MirClif).with_clif_engine(crate::ClifEngine::Jit(crate::ClifRuntimeTable::new(symbols))),
    );
    let failing = include_str!("../../../../corpus/behavior/ad-serve/generator-close-error/main.fab");
    let (failing, failing_expected) = failing.split_once("+++ text stdout\n").unwrap();
    for (source, expected) in [
        (source, expected.trim()),
        (stream.as_str(), "produce 0\nconsume 0\nproduce 1\nconsume 1\nverum\nfinis"),
        (failing, failing_expected.trim()),
    ] {
        let result = crate::driver::compile(
            &session,
            "sermo-close.fab",
            source,
            crate::driver::ModuleCompileRequest::default(),
        );
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        PRINTED.lock().unwrap().clear();
        let mut status = None;
        // SAFETY: the installed runtime owns the arena and the image stays live throughout the call.
        unsafe {
            (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0));
        assert_eq!(PRINTED.lock().unwrap().join("\n"), expected);
    }
}
