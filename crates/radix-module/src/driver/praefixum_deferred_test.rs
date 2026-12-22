//! `evaluate_deferred`: the package layer's entry to the evaluation of a
//! module whose sites reach an import. The tests inject a stub
//! `ImportedEffects` and a stub runner; assertions are on issues, args and
//! tree shape only.

use super::evaluate_deferred;
use super::tests::{
    arg,
    imported::{IMPORT, analyze_with, is_unevaluated},
    int, static_value,
};
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, ModuleImportContract, Session, analyze_source};
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport, InterfaceStructExport,
    InterfaceStructField, InterfaceTypeSnapshot,
};
use crate::hir::{DefId, HirItemKind};
use crate::semantic::Primitive;
use crate::semantic::passes::comptime::{ImportedCallee, ImportedEffects, ImportedReference};
use crate::semantic::passes::visibility_annotation::VisibilityTier;
use crate::semantic::{SemanticError, SemanticErrorKind};
use radix_diagnostics::{Diagnostic, DiagnosticId};
use radix_lexer::Span;
use radix_mir_values::Value;
use std::collections::BTreeMap;

/// Answers every import reference with one fixed answer, counting asks.
struct Stub {
    answer: ImportedCallee,
    asked: usize,
}

impl Stub {
    fn new(answer: ImportedCallee) -> Self {
        Self { answer, asked: 0 }
    }
}

impl ImportedEffects for Stub {
    fn callee(&mut self, _reference: &ImportedReference) -> ImportedCallee {
        self.asked += 1;
        self.answer.clone()
    }
}

const SOURCE_TAIL: &str = "fixum signatus G = praefixum {\n    redde consts.seven()\n}\n\
                           fixum signatus H = G + 1\n";

fn deferred_unit() -> AnalyzedModule {
    let source = format!("{IMPORT}{SOURCE_TAIL}");
    let unit =
        analyze_with(&source, true).unwrap_or_else(|diagnostics| panic!("deferral is not an error: {diagnostics:?}"));
    assert!(is_unevaluated(&unit, "G"));
    unit
}

fn evaluate_with(
    unit: &mut AnalyzedModule,
    imports: &mut Stub,
    run: &mut dyn FnMut(AnalyzedModule, DefId, Span) -> Result<Value, SemanticError>,
) -> Result<(), Vec<Diagnostic>> {
    evaluate_deferred(unit, "praefixum.fab", "", imports, run)
}

fn expect_single_diagnostic(diagnostics: &[Diagnostic], id: DiagnosticId) -> &Diagnostic {
    assert_eq!(diagnostics.len(), 1, "diagnostics: {diagnostics:?}");
    assert_eq!(diagnostics[0].diagnostic_id, Some(id), "diagnostics: {diagnostics:?}");
    &diagnostics[0]
}

/// A contract whose `consts` namespace exports one genus, `Box`, carrying a
/// single public method `get`. `contract()` in `praefixum_test.rs` is private
/// to `mod imported`, so this file builds its own.
fn box_contract() -> ModuleImportContract {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Box".to_owned(),
            params: Vec::new(),
            fields: vec![InterfaceStructField {
                name: "n".to_owned(),
                ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: crate::syntax::MemberVisibility::Public,
            }],
            methods: vec![InterfaceMethodExport {
                name: "get".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    tensor_edge_policy_requirements: Vec::new(),
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                visibility: crate::syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });
    let exports = BTreeMap::from([("Box".to_owned(), VisibilityTier::Public)]);
    ModuleImportContract {
        namespace_exports: BTreeMap::from([("consts".to_owned(), exports)]),
        file_interfaces: BTreeMap::from([("consts".to_owned(), interface)]),
        ..ModuleImportContract::default()
    }
}

fn analyze_box(source: &str) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_defer_imported_praefixum(),
    );
    analyze_source(
        &session,
        "praefixum.fab",
        source,
        AnalyzeRequest { cli_program: None, contract: box_contract() },
    )
}

/// The body reaches an import only through a method on a genus this module
/// does not declare; the genus literal itself is not an import reference.
fn deferred_method_unit() -> AnalyzedModule {
    let source = format!(
        "{IMPORT}fixum signatus M = praefixum {{\n    sit consts.Box b ← consts.Box {{ n = 7 }}\n    redde b.get()\n}}\n"
    );
    let unit = analyze_box(&source)
        .unwrap_or_else(|diagnostics| panic!("method-only deferral is not an error: {diagnostics:?}"));
    assert!(is_unevaluated(&unit, "M"));
    unit
}

#[test]
fn comptime_method_deferral_method_only_body_defers() {
    let mut unit = deferred_method_unit();
    let mut imports = Stub::new(ImportedCallee::Pure);
    let result = evaluate_with(&mut unit, &mut imports, &mut |_scratch, _function, _span| Ok(Value::Int(7)));
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(imports.asked, 1, "only the method reference is answered");
    assert_eq!(int(&static_value(&unit, "M")), 7);
}

#[test]
fn comptime_method_deferral_unavailable_is_refused() {
    let mut unit = deferred_method_unit();
    let mut imports = Stub::new(ImportedCallee::Unavailable);
    let diagnostics = evaluate_with(&mut unit, &mut imports, &mut |_scratch, _function, _span| {
        panic!("an unavailable site must not run")
    })
    .expect_err("an unavailable import is a build error");
    let diagnostic = expect_single_diagnostic(&diagnostics, DiagnosticId::ComptimeImportUnavailable);
    assert_eq!(arg(diagnostic, "name"), Some("M"));
    assert!(is_unevaluated(&unit, "M"), "a refused site keeps its initializer");
}

#[test]
fn a_returned_value_is_installed_and_dependents_refold() {
    let mut unit = deferred_unit();
    let mut imports = Stub::new(ImportedCallee::Pure);
    let mut seen_scratch = false;
    let result = evaluate_with(&mut unit, &mut imports, &mut |scratch, function, _span| {
        // The scratch holds the synthetic function the runner is told about.
        seen_scratch = scratch
            .hir
            .items
            .iter()
            .any(|item| item.def_id == function && matches!(item.kind, HirItemKind::Function(_)));
        Ok(Value::Int(7))
    });
    assert!(result.is_ok(), "{result:?}");
    assert!(seen_scratch);
    assert_eq!(imports.asked, 1);
    assert_eq!(int(&static_value(&unit, "G")), 7);
    assert_eq!(int(&static_value(&unit, "H")), 8);
}

#[test]
fn a_runner_failure_surfaces_its_issue() {
    let mut unit = deferred_unit();
    let mut imports = Stub::new(ImportedCallee::Pure);
    let diagnostics = evaluate_with(&mut unit, &mut imports, &mut |_scratch, _function, span| {
        Err(
            SemanticError::from_id(DiagnosticId::ComptimeFailed, SemanticErrorKind::PraefixumInvalid, span)
                .with_arg("message", "boom"),
        )
    })
    .expect_err("a failing runner is a build error");
    let diagnostic = expect_single_diagnostic(&diagnostics, DiagnosticId::ComptimeFailed);
    assert_eq!(arg(diagnostic, "name"), Some("G"));
    assert_eq!(arg(diagnostic, "message"), Some("boom"));
    assert!(is_unevaluated(&unit, "G"), "a failed site keeps its initializer");
}

#[test]
fn an_effect_is_forbidden_with_the_imported_hop_in_the_chain() {
    let mut unit = deferred_unit();
    let mut imports =
        Stub::new(ImportedCallee::Effect { effect: "scribe", chain: vec!["seven".to_owned(), "imprimo".to_owned()] });
    let diagnostics = evaluate_with(&mut unit, &mut imports, &mut |_scratch, _function, _span| {
        panic!("a forbidden site must not run")
    })
    .expect_err("an effect is a build error");
    let diagnostic = expect_single_diagnostic(&diagnostics, DiagnosticId::ComptimeForbidden);
    assert_eq!(arg(diagnostic, "name"), Some("G"));
    assert_eq!(arg(diagnostic, "effect"), Some("scribe"));
    assert_eq!(arg(diagnostic, "chain"), Some("G → consts.seven → imprimo"));
}

#[test]
fn comptime_method_deferral_builtin_collection_body_is_unchanged() {
    let unit = analyze_with(
        "fixum signatus K = praefixum {\n    varia lista<signatus> xs ← vacua\n    \
         xs.appende(10)\n    xs.appende(20)\n    redde xs.longitudo()\n}\n",
        true,
    )
    .unwrap_or_else(|diagnostics| panic!("a builtin collection method is not an import: {diagnostics:?}"));
    assert!(!is_unevaluated(&unit, "K"));
    assert_eq!(int(&static_value(&unit, "K")), 2);
}

#[test]
fn an_unavailable_answer_is_refused_by_name_and_never_runs() {
    let mut unit = deferred_unit();
    let mut imports = Stub::new(ImportedCallee::Unavailable);
    let diagnostics = evaluate_with(&mut unit, &mut imports, &mut |_scratch, _function, _span| {
        panic!("an unavailable site must not run")
    })
    .expect_err("an unavailable import is a build error");
    let diagnostic = expect_single_diagnostic(&diagnostics, DiagnosticId::ComptimeImportUnavailable);
    assert_eq!(arg(diagnostic, "name"), Some("G"));
    assert_eq!(arg(diagnostic, "callee"), Some("consts.seven"));
}

fn assert_saturating_store(unit: &AnalyzedModule) {
    let function = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if unit.interner.resolve(f.name) == "use_value" => Some(f),
            _ => None,
        })
        .expect("use_value");
    let statement = &function.body.as_ref().expect("body").statements[0];
    let crate::hir::HirStatementKind::Local(local) = &statement.kind else {
        panic!("expected local: {statement:?}")
    };
    let crate::hir::HirExpressionKind::Conversion {
        target: crate::hir::HirConversionTarget::Type(target),
        implicit: Some(_),
        ..
    } = &local.init.as_ref().expect("initializer").kind
    else {
        panic!("missing saturating store: {local:?}")
    };
    assert!(
        matches!(unit.types.get(*target), radix_types::Type::RangedFloat { policy: radix_types::FloatPolicy::Saturating, lo, hi, hi_inclusive: true, .. } if *lo == 0.0_f64.to_bits() && *hi == 1.0_f64.to_bits())
    );
}

#[test]
fn deferred_imported_float_store_is_checked() {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "computed_float".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Float)),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    let contract = ModuleImportContract {
        namespace_exports: BTreeMap::from([(
            "consts".to_owned(),
            BTreeMap::from([("computed_float".to_owned(), VisibilityTier::Public)]),
        )]),
        file_interfaces: BTreeMap::from([("consts".to_owned(), interface)]),
        ..ModuleImportContract::default()
    };
    let session = Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_defer_imported_praefixum(),
    );
    let source = "import from \"./consts\" let consts\nconst f64 RESULT = comptime { return consts.computed_float() }\nmain { let trapping<f64, 0.0 … 1.0> value ← RESULT }";
    for (value, invalid) in [(2.0, true), (0.5, false)] {
        let mut unit = analyze_source(
            &session,
            "float.fab",
            source,
            AnalyzeRequest { cli_program: None, contract: contract.clone() },
        )
        .unwrap_or_else(|diagnostics| panic!("deferral must succeed: {diagnostics:?}"));
        assert!(is_unevaluated(&unit, "RESULT"));
        let mut imports = Stub::new(ImportedCallee::Pure);
        let mut runs = 0;
        let result = evaluate_deferred(&mut unit, "float.fab", source, &mut imports, &mut |_, _, _| {
            runs += 1;
            Ok(Value::Float(value))
        });
        assert_eq!(imports.asked, 1);
        assert_eq!(runs, 1);
        if invalid {
            let diagnostics = result.expect_err("out-of-range imported float must fail");
            assert!(
                diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::StoreConstantOutOfRange)),
                "{diagnostics:?}"
            );
        } else {
            assert!(result.is_ok(), "valid imported float must succeed: {result:?}");
            assert!(!is_unevaluated(&unit, "RESULT"));
        }
    }
    let source = "import from \"./consts\" let consts\nconst f64 RESULT = comptime { return consts.computed_float() }\nfn use_value() { let saturating<f64, 0.0 … 1.0> value ← RESULT }\nmain {}";
    for value in [2.0, f64::INFINITY, f64::NAN] {
        let mut unit = analyze_source(
            &session,
            "float.fab",
            source,
            AnalyzeRequest { cli_program: None, contract: contract.clone() },
        )
        .expect("deferred saturating store must analyze");
        let mut imports = Stub::new(ImportedCallee::Pure);
        let result = evaluate_deferred(&mut unit, "float.fab", source, &mut imports, &mut |_, _, _| {
            Ok(Value::Float(value))
        });
        if value.is_nan() {
            let diagnostics = result.expect_err("saturating NaN must fail");
            assert!(
                diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::StoreConstantOutOfRange)),
                "{diagnostics:?}"
            );
        } else {
            assert!(result.is_ok(), "saturating store must succeed: {result:?}");
            if value.is_finite() {
                assert!(
                    matches!(static_value(&unit, "RESULT").kind, crate::hir::HirExpressionKind::Literal(crate::hir::HirLiteral::Float(v)) if v == value)
                );
            } else {
                assert!(matches!(
                    static_value(&unit, "RESULT").kind,
                    crate::hir::HirExpressionKind::Literal(crate::hir::HirLiteral::Infinity)
                ));
            }
            assert_saturating_store(&unit);
        }
    }

    let source = "const f64 INF = comptime { let f64 x ← ∞ return x }\nfn use_value() { let saturating<f64, 0.0 … 1.0> value ← INF }\nmain {}";
    let local = analyze_source(&session, "float.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("local infinity must succeed: {diagnostics:?}"));
    assert_saturating_store(&local);
}
