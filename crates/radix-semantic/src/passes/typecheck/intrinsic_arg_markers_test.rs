//! Regression tests for call-site access markers on compiler-owned intrinsic methods.

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{PassConfig, SemanticError};
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirArgMarker, HirExpressionKind, HirStatementKind};
use radix_target::Target;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn error_ids(result: &AnalyzedFixture) -> Vec<DiagnosticId> {
    result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .filter_map(|diag| diag.diagnostic_id)
        .collect()
}

fn assert_ok_en(source: &str) -> AnalyzedFixture {
    let result = analyze_en(source);
    let errors: Vec<&SemanticError> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .collect();
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
    result
}

#[test]
fn intrinsic_copy_arg_normalizes_to_marked_expression() {
    let result = assert_ok_en(
        "main {\n\
            mut list<signed> orig ← [1, 2]\n\
            mut list<list<signed>> box1 ← []\n\
            mut list<list<signed>> rows ← [orig]\n\
            mut queue<list<signed>> q ← empty\n\
            mut stack<list<signed>> s ← empty\n\
            mut map<string, list<signed>> m ← empty\n\
            box1.append(copy orig)\n\
            box1.insert(0, copy orig) ⊥ pass\n\
            box1.extend(copy rows)\n\
            q.append(copy orig)\n\
            s.append(copy orig)\n\
            m.put(\"k\", copy orig)\n\
        }\n",
    );
    let hir = result.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    let mut marked_calls = 0usize;
    for stmt in &entry.statements {
        let expr = match &stmt.kind {
            HirStatementKind::Expr(expr) => expr,
            _ => continue,
        };
        let call = match &expr.kind {
            HirExpressionKind::CallDefault { body, .. } => body.expr.as_deref(),
            _ => Some(expr),
        };
        let Some(HirExpressionKind::MethodCall(_, _, _, args, _)) = call.map(|e| &e.kind) else {
            continue;
        };
        let copied = args.last().expect("intrinsic call has argument");
        assert_eq!(
            copied.marker, None,
            "intrinsic copy marker should normalize onto arg.expr"
        );
        assert!(
            matches!(
                copied.expr.kind,
                HirExpressionKind::Marked {
                    marker: HirArgMarker::Copy,
                    ..
                }
            ),
            "expected Marked(Copy) arg.expr, got: {:?}",
            copied.expr.kind
        );
        marked_calls += 1;
    }
    assert_eq!(marked_calls, 6);
}

#[test]
fn intrinsic_copy_on_scalar_is_rejected() {
    let result = analyze_en(
        "main {\n\
            mut list<signed> xs ← []\n\
            xs.append(copy 42)\n\
        }\n",
    );
    assert_eq!(error_ids(&result), vec![DiagnosticId::ScalarAccessMarker]);
}

#[test]
fn intrinsic_mut_arg_marker_is_rejected() {
    let cases = [
        "main {\n\
            mut list<signed> orig ← [1, 2]\n\
            mut list<list<signed>> dst ← []\n\
            dst.append(mut orig)\n\
        }\n",
        "main {\n\
            mut list<signed> orig ← [1, 2]\n\
            mut list<list<signed>> dst ← []\n\
            dst.insert(0, mut orig) ⊥ pass\n\
        }\n",
        "main {\n\
            mut list<list<signed>> rows ← [[1]]\n\
            mut list<list<signed>> dst ← []\n\
            dst.extend(mut rows)\n\
        }\n",
        "main {\n\
            mut list<signed> orig ← [1, 2]\n\
            mut map<string, list<signed>> m ← empty\n\
            m.put(\"k\", mut orig)\n\
        }\n",
        "main {\n\
            mut list<signed> xs ← []\n\
            xs.append(mut 42)\n\
        }\n",
    ];
    for source in cases {
        let result = analyze_en(source);
        assert_eq!(
            error_ids(&result),
            vec![DiagnosticId::CallMarkerOnReadOnly],
            "expected CallMarkerOnReadOnly for:\n{source}"
        );
        let err = result
            .diagnostics
            .iter()
            .find(|diag| diag.diagnostic_id == Some(DiagnosticId::CallMarkerOnReadOnly))
            .expect("CallMarkerOnReadOnly diagnostic");
        let arg = |name: &str| {
            err.args
                .iter()
                .find(|arg| arg.name == name)
                .map(|arg| arg.value.as_str())
        };
        assert_eq!(arg("expected"), Some("none"));
        assert_eq!(arg("found"), Some("mut"));
    }
}

#[test]
fn intrinsic_copy_in_static_function_is_rejected() {
    let result = analyze_en(
        "fn bad(mut list<list<signed>> dst, list<signed> orig) static → void {\n\
            dst.append(copy orig)\n\
        }\n\
        main {\n\
            mut list<list<signed>> dst ← []\n\
            let list<signed> orig ← [1]\n\
            bad(mut dst, orig)\n\
        }\n",
    );
    assert!(
        error_ids(&result).contains(&DiagnosticId::StaticAllocationForbidden),
        "expected StaticAllocationForbidden, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn intrinsic_own_arg_still_kills_local_binding() {
    let result = analyze_en(
        "main {\n\
            mut list<signed> orig ← [1, 2]\n\
            mut list<list<signed>> box1 ← []\n\
            box1.append(own orig)\n\
            orig.append(3)\n\
        }\n",
    );
    assert_eq!(error_ids(&result), vec![DiagnosticId::UseAfterOwn]);
}

#[test]
fn ref_source_copy_peels_access_marker_for_extend_and_bounded_views() {
    let _ = assert_ok_en(
        "fn copy_from_ref(ref list<signed> r) → list<signed> {\n\
            mut list<signed> dst ← []\n\
            dst.extend(r)\n\
            dst.extend(copy r)\n\
            dst.extend(copy [])\n\
            return dst\n\
        }\n\
        fn copy_bounded_view() → list<list<signed, [2]>> {\n\
            mut list<signed, [2]> buf ← [1, 2]\n\
            ref list<signed, [2]> view ← buf\n\
            mut list<list<signed, [2]>> out ← []\n\
            out.append(copy view)\n\
            return out\n\
        }\n\
        main {\n\
            let list<signed> seed ← [1, 2]\n\
            let list<signed> ? ← copy_from_ref(seed)\n\
            let list<list<signed, [2]>> ? ← copy_bounded_view()\n\
        }\n",
    );
}
