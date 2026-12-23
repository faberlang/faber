//! In-tree invariants for `modifier/captura/captura.fab` and `modifier/purus/purus.fab`.
//!
//! `--target rust` is served by the external `faber-emit-rust` plugin: the corpus Rust lane runs
//! `faber emit -t rust <case>`, which prepares the case file's canonical `+++ sexp hir` document
//! beside the norma library and hands it to the plugin, which decodes it with
//! `radix_hir_fhir::loaded::load_sexp`. These tests pin the in-tree facts both cases depend on:
//!
//! - both cases prepare cleanly without error or deprecated `@ radix` diagnostics, decode through
//!   `load_sexp` with zero `Type::Error` expressions, and carry the `norma:console` provider unit;
//! - `captura.fab` preserves the capturing closure's capture set (`base` captured by read, neither
//!   shared nor content-mutated), the `capture` qualifier on both the closure and `apply`'s
//!   function parameter, and `pure` on `add_one`;
//! - `purus.fab` preserves `pure` across `accumulate`, `PureCallback`, every closure literal
//!   (including those widened into `PureCallback ∪ none` and `string ∪ (int) pure → int`), and the
//!   narrowed union-of-callable call sites (`opt(5)` and `mixed(3)`), with an empty capture set;
//! - both cases lower through MIR and execute on CPU `clif-jit` with their golden stdout.

use radix_hir::capture::CaptureFacts;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirArgMarker, HirExpression, HirExpressionKind, HirItemKind, HirLocal, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_hir_fhir::{
    CallableDisciplineKeyWire,
    loaded::{LoadedProviderEntry, LoadedUnit},
};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_types::{DefId, FuncSig, Primitive, Type, TypeId, TypeTable};
use std::fs;
use std::path::PathBuf;

const CAPTURE_CASE: &str = "modifier/captura/captura.fab";
const PURE_CASE: &str = "modifier/purus/purus.fab";

fn corpus_case(case: &str) -> (PathBuf, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    (path, source)
}

fn rust_tier_config() -> Config {
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(library_home)
}

fn sexp_hir_section(document: &str) -> &str {
    let start = document
        .match_indices("+++ sexp hir")
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || document[..offset].ends_with('\n'))
        .unwrap_or_else(|| panic!("no `+++ sexp hir` section in:\n{document}"));
    let rest = &document[start..];
    let body = rest
        .strip_prefix("+++ sexp hir")
        .and_then(|after| after.find('\n').map(|newline| &after[newline + 1..]))
        .unwrap_or_else(|| panic!("no body under the `+++ sexp hir` header in:\n{rest}"));
    let end = body.find("\n+++ ").unwrap_or(body.len());
    &body[..end]
}

fn emit_and_load(case: &str) -> LoadedUnit {
    let (path, source) = corpus_case(case);
    let output = emit_portable_hir_document_with_host_float_widen(
        &rust_tier_config().without_locale_root(),
        &path.display().to_string(),
        &source,
        false,
    )
    .unwrap_or_else(|diagnostics| panic!("{case} must emit its HIR document, got {diagnostics:?}"));
    let deprecated: Vec<_> = output
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
        .collect();
    assert!(
        deprecated.is_empty(),
        "{case}: no deprecated `@ radix` advisory may remain, got {deprecated:?}"
    );
    assert!(
        !output.diagnostics.iter().any(Diagnostic::is_error),
        "{case}: no error diagnostic may remain, got {:?}",
        output.diagnostics
    );
    radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap_or_else(|error| {
        panic!("{case}: the plugin's loader must decode its document: {error:?}")
    })
}

fn peel_aliases(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn as_func_sig(types: &TypeTable, ty: TypeId) -> Option<&FuncSig> {
    match types.get(peel_aliases(types, ty)) {
        Type::Func(sig) => Some(sig),
        _ => None,
    }
}

fn is_int(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases(types, ty)),
        Type::Primitive(Primitive::Int)
    )
}

fn is_string(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(peel_aliases(types, ty)),
        Type::Primitive(Primitive::String)
    )
}

struct ModifierFactsVisitor<'a> {
    types: &'a TypeTable,
    error_typed: usize,
    locals: Vec<(DefId, String, TypeId)>,
    closures: Vec<(radix_hir::HirId, TypeId)>,
    calls: Vec<(
        Option<DefId>,
        Option<TypeId>,
        Option<TypeId>,
        Vec<Option<HirArgMarker>>,
    )>,
    sink_intos: usize,
    interner: &'a radix_module::lexer::Interner,
}

impl HirVisitor for ModifierFactsVisitor<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        self.locals.push((
            local.def_id,
            self.interner.resolve(local.name).to_owned(),
            local.ty.expect("typed local"),
        ));
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind {
            self.visit_local(local);
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty
            && matches!(self.types.get(ty), Type::Error)
        {
            self.error_typed += 1;
        }
        match &expr.kind {
            HirExpressionKind::Closure(..) => {
                self.closures
                    .push((expr.id, expr.ty.expect("typed closure")));
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let callee_def = match &callee.kind {
                    HirExpressionKind::Path(def_id) => Some(*def_id),
                    _ => None,
                };
                let markers = args.iter().map(|arg| arg.marker).collect();
                self.calls.push((callee_def, callee.ty, expr.ty, markers));
            }
            HirExpressionKind::SinkInto { .. } => {
                self.sink_intos += 1;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn collect_facts(unit: &LoadedUnit) -> ModifierFactsVisitor<'_> {
    let mut visitor = ModifierFactsVisitor {
        types: &unit.types,
        error_typed: 0,
        locals: Vec::new(),
        closures: Vec::new(),
        calls: Vec::new(),
        sink_intos: 0,
        interner: &unit.interner,
    };
    visitor.visit_program(&unit.artifact.hir);
    visitor
}

#[test]
fn capture_modifier_case_preserves_capture_set_and_qualifiers_in_rust_plugin_input() {
    let unit = emit_and_load(CAPTURE_CASE);
    assert!(
        matches!(
            unit.provider_units.get("norma:console"),
            Some(LoadedProviderEntry::Unit(_))
        ),
        "captura must carry the reconstructed norma:console provider unit"
    );

    let facts = collect_facts(&unit);
    assert_eq!(facts.error_typed, 0, "zero error-typed expressions");
    assert_eq!(facts.sink_intos, 3, "three console.out sink-into writes");

    // `add_one` preserves `pure` and non-capturing signature and settled discipline.
    let add_one = unit
        .artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if unit.interner.resolve(func.name) == "add_one" => {
                Some((item.def_id, func))
            }
            _ => None,
        })
        .expect("add_one function");
    assert!(add_one.1.is_pure, "add_one must stay marked pure");
    assert!(!add_one.1.is_capturing, "add_one must stay non-capturing");
    let add_one_discipline = unit
        .artifact
        .callable_discipline
        .iter()
        .find(|row| row.key == CallableDisciplineKeyWire::Function(add_one.0))
        .expect("add_one callable discipline row");
    assert!(add_one_discipline.authored_pure);
    assert!(add_one_discipline.settled_pure);

    // `apply`'s first parameter retains `(int) capture -> int`.
    let (apply_def, apply) = unit
        .artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if unit.interner.resolve(func.name) == "apply" => {
                Some((item.def_id, func))
            }
            _ => None,
        })
        .expect("apply function");
    let apply_f_sig =
        as_func_sig(&unit.types, apply.params[0].ty).expect("apply parameter f is a function type");
    assert!(
        apply_f_sig.is_capturing && !apply_f_sig.is_pure,
        "apply parameter f must preserve `capture` without `pure`, got {apply_f_sig:?}"
    );
    assert_eq!(apply_f_sig.params.len(), 1);
    assert!(is_int(&unit.types, apply_f_sig.params[0].ty));
    assert!(is_int(&unit.types, apply_f_sig.ret));

    // Entry local `base` is the sole captured local, read-only (never shared or content-mutated).
    let (base_def, _, base_ty) = facts
        .locals
        .iter()
        .find(|(_, name, _)| name == "base")
        .expect("local `base`");
    assert!(is_int(&unit.types, *base_ty));
    let capture_facts = CaptureFacts::for_module(&unit.artifact.hir);
    assert_eq!(
        capture_facts.captured.len(),
        1,
        "only `base` should be captured in captura.fab: {capture_facts:?}"
    );
    assert!(
        capture_facts.captured.contains(base_def),
        "CaptureFacts must report `base` as captured: {capture_facts:?}"
    );
    assert!(
        !capture_facts.shared.contains(base_def),
        "immutable `base` must not require shared-cell storage: {capture_facts:?}"
    );
    assert!(
        !capture_facts.content_mutated.contains(base_def),
        "immutable `base` must not be flagged content_mutated: {capture_facts:?}"
    );
    assert!(capture_facts.rebound_in_closure.is_empty());
    let entry_block = unit.artifact.hir.entry.as_ref().expect("entry block");
    assert_eq!(
        CaptureFacts::for_block(entry_block),
        capture_facts,
        "entry block capture facts must agree with module capture facts"
    );

    let entry_facts = unit
        .artifact
        .function_facts
        .entry
        .as_ref()
        .expect("entry function facts");
    assert!(
        entry_facts.call_edges.contains(&apply_def),
        "entry function_facts must retain call edge to `apply`"
    );

    // Local `f` and its closure initializer both preserve `(int) capture -> int`.
    let (f_def, _, f_ty) = facts
        .locals
        .iter()
        .find(|(_, name, _)| name == "f")
        .expect("local `f`");
    let f_sig = as_func_sig(&unit.types, *f_ty).expect("local f has function type");
    assert!(
        f_sig.is_capturing && !f_sig.is_pure,
        "local f must preserve `capture`, got {f_sig:?}"
    );

    assert_eq!(
        facts.closures.len(),
        1,
        "captura has one closure expression"
    );
    let (closure_id, closure_ty) = facts.closures[0];
    let closure_sig = as_func_sig(&unit.types, closure_ty).expect("closure has function type");
    assert!(
        closure_sig.is_capturing && !closure_sig.is_pure,
        "capturing closure must preserve `capture` without `pure`, got {closure_sig:?}"
    );
    let closure_discipline = unit
        .artifact
        .callable_discipline
        .iter()
        .find(|row| row.key == CallableDisciplineKeyWire::Closure(closure_id))
        .expect("capturing closure callable discipline row");
    assert!(!closure_discipline.authored_pure);
    assert!(!closure_discipline.authored_static);

    // Calls in main: `f(32)` and two calls to `apply` (`apply(f, 9)` and `apply(add_one, 9)`).
    let (_, f_callee_ty, f_call_ret, _) = facts
        .calls
        .iter()
        .find(|(callee_def, _, _, _)| *callee_def == Some(*f_def))
        .expect("direct call `f(32)`");
    let f_call_sig = as_func_sig(&unit.types, f_callee_ty.expect("f callee type"))
        .expect("f call callee has function type");
    assert!(f_call_sig.is_capturing && !f_call_sig.is_pure);
    assert!(is_int(&unit.types, f_call_ret.expect("f(32) return type")));

    let apply_calls: Vec<_> = facts
        .calls
        .iter()
        .filter(|(callee_def, _, _, _)| *callee_def == Some(apply_def))
        .collect();
    assert_eq!(
        apply_calls.len(),
        2,
        "expected both `apply(f, 9)` and `apply(add_one, 9)`"
    );
    for (_, _, ret_ty, _) in apply_calls {
        assert!(is_int(&unit.types, ret_ty.expect("apply call return type")));
    }
}

#[test]
fn pure_modifier_case_preserves_pure_qualifiers_and_union_callable_narrowing_in_rust_plugin_input()
{
    let unit = emit_and_load(PURE_CASE);
    assert!(
        matches!(
            unit.provider_units.get("norma:console"),
            Some(LoadedProviderEntry::Unit(_))
        ),
        "purus must carry the reconstructed norma:console provider unit"
    );

    let facts = collect_facts(&unit);
    assert_eq!(facts.error_typed, 0, "zero error-typed expressions");
    assert_eq!(
        facts.sink_intos, 6,
        "six console.out sink-into sites (including both branches of mixed)"
    );

    // None of the three `pure` closures in `purus.fab` capture outer bindings.
    let capture_facts = CaptureFacts::for_module(&unit.artifact.hir);
    assert!(
        capture_facts.captured.is_empty(),
        "purus closures must not capture locals: {capture_facts:?}"
    );
    let entry_facts = unit
        .artifact
        .function_facts
        .entry
        .as_ref()
        .expect("entry function facts");
    assert!(
        entry_facts.captures.is_empty(),
        "purus entry must record no closure captures: {:?}",
        entry_facts.captures
    );

    // `accumulate(mut int acc, int delta) pure -> int`.
    let accumulate = unit
        .artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func) if unit.interner.resolve(func.name) == "accumulate" => {
                Some((item.def_id, func))
            }
            _ => None,
        })
        .expect("accumulate function");
    assert!(accumulate.1.is_pure);
    assert!(!accumulate.1.is_capturing);
    assert_eq!(accumulate.1.params[0].mode, HirParamMode::Mut);
    let acc_discipline = unit
        .artifact
        .callable_discipline
        .iter()
        .find(|row| row.key == CallableDisciplineKeyWire::Function(accumulate.0))
        .expect("accumulate callable discipline row");
    assert!(acc_discipline.authored_pure && acc_discipline.settled_pure);

    // All three closure expressions (`inc`, `opt`, `mixed`) retain `(int) pure -> int`
    // even when widened into `PureCallback ∪ none` and `string ∪ (int) pure -> int`.
    assert_eq!(
        facts.closures.len(),
        3,
        "purus has three closure expressions"
    );
    for (closure_id, closure_ty) in &facts.closures {
        let sig = as_func_sig(&unit.types, *closure_ty).unwrap_or_else(|| {
            panic!(
                "closure {closure_id:?} must keep its authored FuncSig, got {:?}",
                unit.types.get(*closure_ty)
            )
        });
        assert!(
            sig.is_pure && !sig.is_capturing,
            "closure {closure_id:?} must preserve `pure` without `capture`, got {sig:?}"
        );
        assert_eq!(sig.params.len(), 1);
        assert!(is_int(&unit.types, sig.params[0].ty));
        assert!(is_int(&unit.types, sig.ret));
        let closure_discipline = unit
            .artifact
            .callable_discipline
            .iter()
            .find(|row| row.key == CallableDisciplineKeyWire::Closure(*closure_id))
            .unwrap_or_else(|| panic!("callable discipline row for closure {closure_id:?}"));
        assert!(
            closure_discipline.authored_pure && closure_discipline.settled_pure,
            "closure {closure_id:?} must stay authored and settled pure"
        );
    }

    // Binding types: `inc` is pure, `plain` is plain, `opt` is Option<pure>, `mixed` is Union<string, pure>.
    let local_by_name = |wanted: &str| {
        facts
            .locals
            .iter()
            .find(|(_, name, _)| name == wanted)
            .unwrap_or_else(|| panic!("missing local `{wanted}`"))
    };

    let (_, _, inc_ty) = local_by_name("inc");
    let inc_sig = as_func_sig(&unit.types, *inc_ty).expect("inc is a function type");
    assert!(inc_sig.is_pure && !inc_sig.is_capturing);

    let (_, _, plain_ty) = local_by_name("plain");
    let plain_sig = as_func_sig(&unit.types, *plain_ty).expect("plain is a function type");
    assert!(!plain_sig.is_pure && !plain_sig.is_capturing);

    let (opt_def, _, opt_ty) = local_by_name("opt");
    let Type::Option(opt_inner) = unit.types.get(peel_aliases(&unit.types, *opt_ty)) else {
        panic!(
            "opt must be Option<PureCallback>, got {:?}",
            unit.types.get(*opt_ty)
        );
    };
    let opt_sig = as_func_sig(&unit.types, *opt_inner).expect("opt inner is a function type");
    assert!(opt_sig.is_pure && !opt_sig.is_capturing);

    let (mixed_def, _, mixed_ty) = local_by_name("mixed");
    let Type::Union(members) = unit.types.get(peel_aliases(&unit.types, *mixed_ty)) else {
        panic!(
            "mixed must be a Union type, got {:?}",
            unit.types.get(*mixed_ty)
        );
    };
    assert_eq!(members.len(), 2, "mixed union has string and pure callable");
    assert!(
        members.iter().any(|ty| is_string(&unit.types, *ty)),
        "mixed union must contain string"
    );
    assert!(
        members.iter().any(|ty| {
            as_func_sig(&unit.types, *ty).is_some_and(|sig| sig.is_pure && !sig.is_capturing)
        }),
        "mixed union must contain `(signed) pure -> int`"
    );

    // Narrowed union-of-callable calls: both `opt(5)` and `mixed(3)` carry narrowed
    // `(int) pure -> int` callee types and `int` result types.
    for (name, def_id) in [("opt", *opt_def), ("mixed", *mixed_def)] {
        let (_, callee_ty, result_ty, _) = facts
            .calls
            .iter()
            .find(|(callee_def, _, _, _)| *callee_def == Some(def_id))
            .unwrap_or_else(|| panic!("expected narrowed call to `{name}`"));
        let narrowed_sig = as_func_sig(
            &unit.types,
            callee_ty.expect("narrowed callee expression has type"),
        )
        .unwrap_or_else(|| {
            panic!(
                "narrowed `{name}` callee must be a function type, got {:?}",
                callee_ty.map(|ty| unit.types.get(ty))
            )
        });
        assert!(
            narrowed_sig.is_pure && !narrowed_sig.is_capturing,
            "narrowed `{name}` call must preserve `pure` without `capture`, got {narrowed_sig:?}"
        );
        assert!(
            is_int(&unit.types, result_ty.expect("call has result type")),
            "narrowed `{name}` call must return int"
        );
    }

    // `accumulate(mut x, 5)` retains the explicit `mut` argument marker.
    let (_, _, acc_ret, acc_markers) = facts
        .calls
        .iter()
        .find(|(callee_def, _, _, _)| *callee_def == Some(accumulate.0))
        .expect("call to accumulate");
    assert_eq!(acc_markers, &[Some(HirArgMarker::Mut), None]);
    assert!(is_int(
        &unit.types,
        acc_ret.expect("accumulate call result")
    ));
}

#[cfg(feature = "mir-clif")]
fn clif_config() -> Config {
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    faber_cli::package::register_clif_runtime();
    Config::default()
        .with_target(Target::MirClif)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(library_home)
        .with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime().unwrap().clone(),
        ))
}

#[cfg(feature = "mir-clif")]
fn golden_stdout(source: &str) -> String {
    let (_, rest) = source
        .split_once("+++ text stdout\n")
        .expect("corpus case must have a `+++ text stdout` section");
    let rest = rest.split_once("\n+++ ").map_or(rest, |(head, _)| head);
    format!("{}\n", rest.trim())
}

#[cfg(feature = "mir-clif")]
#[test]
fn modifier_cases_preserve_golden_stdout_on_clif_jit() {
    const CHILD_CASE: &str = "FABER_MODIFIER_CLIF_CHILD";
    if let Ok(case) = std::env::var(CHILD_CASE) {
        use std::io::Write;
        let (path, _) = corpus_case(&case);
        let config = clif_config().without_locale_root();
        let result = crate::emit::compile_package_clif(
            &config,
            &path,
            &crate::test_support::test_mir_seams(),
        );
        let Some(radix_module::Output::ClifJit(image)) = result.output else {
            panic!("{case}: package JIT failed: {:?}", result.diagnostics);
        };
        println!("-- modifier runtime start --");
        std::io::stdout().flush().unwrap();
        let mut status = None;
        // SAFETY: the registered CPU runtime lends its arena for this image's entry call.
        unsafe {
            (radix_module::installed_clif_host_ops()
                .unwrap()
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0), "{case}: entry exited non-zero");
        println!("-- modifier runtime end --");
        return;
    }

    for case in [CAPTURE_CASE, PURE_CASE] {
        let (_, source) = corpus_case(case);
        let expected = golden_stdout(&source);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "analyze::modifier_rust_tier_regressions_test::modifier_cases_preserve_golden_stdout_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD_CASE, case)
            .output()
            .expect("spawn clif-jit child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{case}: child failed:\n{stdout}\n{stderr}"
        );
        let runtime = stdout
            .split_once("-- modifier runtime start --\n")
            .unwrap_or_else(|| panic!("{case}: missing start marker in:\n{stdout}"))
            .1
            .split_once("-- modifier runtime end --\n")
            .unwrap_or_else(|| panic!("{case}: missing end marker in:\n{stdout}"))
            .0;
        assert_eq!(runtime, expected, "{case}: clif-jit stdout mismatch");
        assert!(stderr.is_empty(), "{case}: unexpected stderr: {stderr:?}");
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_reference_assertion_regression() {
    for case in [
        "keyword/adfirma/adfirma.fab",
        "keyword/redde/return-integer.fab",
        "keyword/temporis/temporis.fab",
        "concept/generics/prae.fab",
        "keyword/main/exit-code-255.fab",
    ] {
        let (path, _) = corpus_case(case);
        let result = crate::emit::compile_file_clif(
            &clif_config().without_locale_root(),
            &path,
            &crate::test_support::test_mir_seams(),
            Some(&[]),
        );
        assert!(result.output.is_some(), "{case}: {:?}", result.diagnostics);
    }
    let behavior = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/air-purity/accepts-pure-scalar-air-function/main.fab");
    let result = crate::emit::compile_file_clif(
        &clif_config().without_locale_root(),
        &behavior,
        &crate::test_support::test_mir_seams(),
        Some(&[]),
    );
    assert!(
        result.output.is_some(),
        "{behavior:?}: {:?}",
        result.diagnostics
    );
    let dir = crate::test_support::test_temp_dir("clif-single-file-refusal");
    let path = dir.join("main.fab");
    std::fs::write(&path, "fn probe(tf32[3] x) → tf32[3] { return x.exp2() }\nmain { let tf32[3] x ← tf32[3] {} let tf32[3] y ← probe(x) }\n").unwrap();
    let result = crate::emit::compile_file_clif(
        &clif_config(),
        &path,
        &crate::test_support::test_mir_seams(),
        Some(&[]),
    );
    assert!(result.output.is_none(), "unsupported math must be refused");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code == Some("E1765")
                && d.args.iter().any(|a| a.value.contains("tensor exp2"))),
        "{:?}",
        result.diagnostics
    );
}
