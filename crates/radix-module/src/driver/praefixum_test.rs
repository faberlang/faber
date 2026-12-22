//! Build-time evaluation of `praefixum` statics (DECISIONS design note–design note).
//!
//! Contract: analysis runs each `praefixum { … }` body on the Cranelift JIT in
//! dependency order and replaces the initializer with a literal of the
//! declared type, so no backend sees the body. `mori` and a propagated `⇥`
//! are build errors carrying the message (the evaluation runs in an isolated
//! child, so a trap never ends the compiler); an endless loop hits the
//! wall-clock budget; a closure result has no literal form. Faber re-emission
//! keeps the authored body.
#![cfg(feature = "mir-clif")]

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use crate::hir::{HirArrayElement, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirObjectKey, HirUnOp};
use radix_diagnostics::{Diagnostic, DiagnosticId};

fn analyze(source: &str) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    let session = Session::new(Config::default().with_latin_locale().with_dev_locale_root());
    analyze_source(&session, "praefixum.fab", source, AnalyzeRequest::default())
}

fn analyze_ok(source: &str) -> AnalyzedModule {
    analyze(source).unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"))
}

pub(super) fn static_value(unit: &AnalyzedModule, name: &str) -> HirExpression {
    unit.hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if unit.interner.resolve(konst.name) == name => Some(konst.value.clone()),
            _ => None,
        })
        .expect("static item")
}

pub(super) fn int(expr: &HirExpression) -> i128 {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v)) => i128::from(*v),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => -int(inner),
        other => panic!("expected signed literal, got {other:?}"),
    }
}

fn rejection(source: &str, id: DiagnosticId) -> Diagnostic {
    let diagnostics = match analyze(source) {
        Ok(unit) => panic!("expected {id:?}, analysis succeeded: {:?}", unit.diagnostics),
        Err(diagnostics) => diagnostics,
    };
    diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(id))
        .cloned()
        .unwrap_or_else(|| panic!("expected {id:?} ({}), got {diagnostics:?}", id.code()))
}

pub(super) fn arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> Option<&'a str> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn loop_with_callee_folds_to_int_literal() {
    let unit = analyze_ok(
        "functio quadratum(signatus n) → signatus {\n    redde n * n\n}\n\
         fixum signatus SUMMA = praefixum {\n    varia signatus s ← 0\n    \
         itera ab 1‥4 sit i {\n        s ← s + quadratum(i)\n    }\n    redde s\n}\n\
         incipit {\n    nota SUMMA\n}\n",
    );
    assert_eq!(int(&static_value(&unit, "SUMMA")), 14);
}

#[test]
fn dependent_statics_fold_after_evaluation() {
    let unit = analyze_ok(
        "fixum signatus B = praefixum {\n    redde A * 2\n}\n\
         fixum signatus C = B + 1\n\
         fixum signatus A = praefixum {\n    redde 0 - 3\n}\n",
    );
    assert_eq!(int(&static_value(&unit, "A")), -3);
    assert_eq!(int(&static_value(&unit, "B")), -6);
    assert_eq!(int(&static_value(&unit, "C")), -5);
}

#[test]
fn list_result_is_an_array_literal() {
    let unit = analyze_ok(
        "fixum lista<signatus> L = praefixum {\n    varia lista<signatus> xs ← vacua\n    \
         itera ab 0‥3 sit i {\n        xs.appende(i * 10)\n    }\n    redde xs\n}\n",
    );
    let HirExpressionKind::Array(elements) = static_value(&unit, "L").kind else {
        panic!("expected array literal");
    };
    let values: Vec<i128> = elements
        .iter()
        .map(|element| match element {
            HirArrayElement::Expr(expr) => int(expr),
            HirArrayElement::Spread(_) => panic!("unexpected spread"),
            HirArrayElement::Infer(_) => panic!("unexpected shape hole"),
        })
        .collect();
    assert_eq!(values, [0, 10, 20]);
}

#[test]
fn class_result_is_a_typed_construction_literal() {
    let unit = analyze_ok(
        "genus Punctum {\n    sit signatus x\n    sit signatus y\n}\n\
         fixum Punctum P = praefixum {\n    redde Punctum { x = 2 * 3, y = 0 - 1 }\n}\n",
    );
    let HirExpressionKind::Ascribe { entries: Some(entries), .. } = static_value(&unit, "P").kind else {
        panic!("expected typed construction");
    };
    let fields: Vec<(String, i128)> = entries
        .iter()
        .map(|field| match (&field.key, &field.value) {
            (HirObjectKey::Ident(name), Some(value)) => (unit.interner.resolve(*name).to_owned(), int(value)),
            other => panic!("unexpected entry {other:?}"),
        })
        .collect();
    assert_eq!(fields, [("x".to_owned(), 6), ("y".to_owned(), -1)]);
}

#[test]
fn panic_is_a_build_error_carrying_its_message() {
    let diagnostic = rejection(
        "fixum signatus N = praefixum {\n    si 1 ≡ 1 {\n        mori \"limes excessus\"\n    }\n    redde 1\n}\n",
        DiagnosticId::ComptimeFailed,
    );
    assert_eq!(arg(&diagnostic, "message"), Some("limes excessus"));
    assert_eq!(arg(&diagnostic, "name"), Some("N"));
}

#[test]
fn endless_loop_hits_the_step_limit() {
    let diagnostic = rejection(
        "fixum signatus N = praefixum {\n    varia signatus i ← 0\n    itera ∞ dum verum {\n        i ← i + 1\n    }\n    redde i\n}\n",
        DiagnosticId::ComptimeStepLimit,
    );
    assert_eq!(arg(&diagnostic, "name"), Some("N"));
}

#[test]
fn faber_reemission_keeps_the_authored_body() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_dev_locale_root()
            .with_target(Target::HirFaber),
    );
    let unit = analyze_source(
        &session,
        "praefixum.fab",
        "fixum signatus N = praefixum {\n    redde 2 + 2\n}\n",
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    assert!(matches!(static_value(&unit, "N").kind, HirExpressionKind::Comptime(_)));
}

pub(super) mod imported {
    //! A body that reaches an import never runs in analysis: it is refused
    //! by name, or the whole module is left for the package layer.

    use super::*;
    use crate::driver::ModuleImportContract;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceConstValue, InterfaceTypeSnapshot,
    };
    use crate::semantic::Primitive;
    use crate::semantic::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    pub(in crate::driver::praefixum) const IMPORT: &str = "importa ex \"./consts\"\n";

    fn contract() -> ModuleImportContract {
        let mut interface = FileInterface::new();
        interface.insert(FileExport {
            name: "BASE".to_owned(),
            kind: FileExportKind::Const(
                InterfaceTypeSnapshot::Primitive(Primitive::Int),
                Some(InterfaceConstValue::Int(5)),
            ),
        });
        interface.insert(FileExport {
            name: "seven".to_owned(),
            kind: FileExportKind::Function(InterfaceCallable {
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
            }),
        });
        let exports = ["BASE", "seven"]
            .into_iter()
            .map(|name| (name.to_owned(), VisibilityTier::Public))
            .collect();
        ModuleImportContract {
            namespace_exports: BTreeMap::from([("consts".to_owned(), exports)]),
            file_interfaces: BTreeMap::from([("consts".to_owned(), interface)]),
            ..ModuleImportContract::default()
        }
    }

    pub(in crate::driver::praefixum) fn analyze_with(
        source: &str,
        defer: bool,
    ) -> Result<AnalyzedModule, Vec<Diagnostic>> {
        let mut config = Config::default().with_latin_locale().with_dev_locale_root();
        if defer {
            config = config.with_defer_imported_praefixum();
        }
        let session = Session::new(config);
        analyze_source(
            &session,
            "praefixum.fab",
            source,
            AnalyzeRequest { cli_program: None, contract: contract() },
        )
    }

    fn refusal(source: &str) -> Vec<Diagnostic> {
        match analyze_with(source, false) {
            Ok(_) => panic!("a body reaching an import must be refused"),
            Err(diagnostics) => diagnostics,
        }
    }

    fn refused(source: &str, name: &str, callee: &str) {
        let diagnostics = refusal(source);
        let found: Vec<&Diagnostic> = diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ComptimeImportUnavailable))
            .collect();
        assert_eq!(found.len(), 1, "diagnostics: {diagnostics:?}");
        assert_eq!(arg(found[0], "name"), Some(name));
        assert_eq!(arg(found[0], "callee"), Some(callee));
    }

    pub(in crate::driver::praefixum) fn is_unevaluated(unit: &AnalyzedModule, name: &str) -> bool {
        matches!(static_value(unit, name).kind, HirExpressionKind::Comptime(_))
    }

    #[test]
    fn flag_off_refuses_an_imported_call_by_name() {
        refused(
            &format!("{IMPORT}fixum signatus G = praefixum {{\n    redde consts.seven()\n}}\n"),
            "G",
            "consts.seven",
        );
    }

    #[test]
    fn flag_off_refuses_an_imported_value_by_name() {
        refused(
            &format!("{IMPORT}fixum signatus E = praefixum {{\n    redde consts.BASE + 1\n}}\n"),
            "E",
            "consts.BASE",
        );
    }

    #[test]
    fn flag_off_refuses_a_reference_reached_through_a_local_helper() {
        refused(
            &format!(
                "{IMPORT}functio auxilium() → signatus {{\n    redde consts.seven()\n}}\n\
                 fixum signatus G = praefixum {{\n    redde auxilium()\n}}\n"
            ),
            "G",
            "consts.seven",
        );
    }

    #[test]
    fn flag_off_evaluates_the_sites_that_reach_nothing() {
        let diagnostics = refusal(&format!(
            "{IMPORT}fixum signatus L = praefixum {{\n    redde 2 + 3\n}}\n\
             fixum signatus G = praefixum {{\n    redde consts.seven()\n}}\n"
        ));
        let ids: Vec<_> = diagnostics.iter().filter_map(|d| d.diagnostic_id).collect();
        assert_eq!(ids, [DiagnosticId::ComptimeImportUnavailable], "diagnostics: {diagnostics:?}");
    }

    #[test]
    fn flag_on_leaves_every_initializer_unevaluated() {
        let unit = analyze_with(
            &format!(
                "{IMPORT}fixum signatus L = praefixum {{\n    redde 2 + 3\n}}\n\
                 fixum signatus G = praefixum {{\n    redde consts.seven()\n}}\n"
            ),
            true,
        )
        .unwrap_or_else(|diagnostics| panic!("deferral is not an error: {diagnostics:?}"));
        assert!(is_unevaluated(&unit, "G"));
        assert!(is_unevaluated(&unit, "L"), "a module defers all its sites or none");
    }

    #[test]
    fn local_only_comptime_evaluates_in_both_modes() {
        let source = format!("{IMPORT}fixum signatus L = praefixum {{\n    redde 2 + 3\n}}\n");
        for defer in [false, true] {
            let unit = analyze_with(&source, defer).unwrap_or_else(|diagnostics| panic!("{diagnostics:?}"));
            assert_eq!(int(&static_value(&unit, "L")), 5, "defer = {defer}");
        }
    }

    #[test]
    fn rational_keys_order_by_exact_value() {
        use super::super::literal::map_key_order;
        use handroll::{Magnus, Rational};
        use radix_mir_values::value::MapKey;
        use std::cmp::Ordering;

        fn key(numerator: &str, denominator: &str) -> MapKey {
            MapKey::Rational(
                Rational::new(
                    Magnus::parse_decimal(numerator).unwrap(),
                    Magnus::parse_decimal(denominator).unwrap(),
                )
                .unwrap(),
            )
        }

        assert_eq!(map_key_order(&key("1", "2"), &key("2", "4")), Ordering::Equal);
        assert_eq!(map_key_order(&key("1", "2"), &key("2", "3")), Ordering::Less);
        assert_eq!(map_key_order(&key("2", "3"), &key("1", "2")), Ordering::Greater);
        assert_eq!(map_key_order(&key("-3", "2"), &key("-1", "2")), Ordering::Less);
        assert_eq!(map_key_order(&key("0", "1"), &key("-1", "99")), Ordering::Greater);
        let big = "123456789012345678901234567891";
        assert_eq!(
            map_key_order(&key(big, "2"), &key("123456789012345678901234567890", "2")),
            Ordering::Greater
        );
        assert_eq!(map_key_order(&key("7", "1"), &MapKey::Int(7)), Ordering::Greater);
        assert_eq!(
            map_key_order(&key("1", "2"), &MapKey::Tuple(vec![key("1", "2")])),
            Ordering::Greater
        );
    }
}
