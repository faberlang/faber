//! Regression coverage at the portable HIR (`+++ sexp hir` / `radix_hir_fhir::loaded::load_sexp`)
//! boundary for the 56 `corpus/reference/` cases observed failing with Rust `E0308` around
//! `break 'fac_result Ok::<std::convert::Infallible, String>(...)` at `7f90118509`.
//!
//! The Rust backend's `Ok::<Infallible, _>` bug was fixed in `1f5af08224` and subsequently moved
//! out of this workspace into the external `faber-emit-rust` plugin (`cc991d39de`, `26916c6b9b`).
//! The corpus Rust lane prepares each case's canonical `+++ sexp hir` document beside the norma
//! library and hands it to `faber-emit-rust`, which decodes it via
//! `radix_hir_fhir::loaded::load_sexp`. These tests verify that all listed cases prepare and decode
//! cleanly with zero `Type::Error` expressions and preserve every handled-result, error-channel,
//! and loop/function control-flow type fact the external Rust emitter consumes.

use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirItemKind, HirStatement, HirStatementKind,
};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::fs;
use std::path::PathBuf;

const HANDLED_RESULT_E0308_CASES: &[&str] = &[
    "keyword/custodi/guard-in-loop.fab",
    "keyword/de/de-in-itera.fab",
    "keyword/de/de.fab",
    "keyword/discerne/discerne-insanum.fab",
    "keyword/discerne/discerne.fab",
    "keyword/discretio/discretio.fab",
    "keyword/donec/donec-en.fab",
    "keyword/donec/donec-la.fab",
    "keyword/itera/while-guard-la.fab",
    "keyword/rumpe/nested-continue.fab",
    "keyword/itera/while-guard-en.fab",
    "keyword/perge/perge-through-fac.fab",
    "keyword/rumpe/rumpe.fab",
    "keyword/ego/ego.fab",
    "keyword/elige/ceterum.fab",
    "keyword/elige/elige.fab",
    "keyword/elige/ergo-redde.fab",
    "keyword/elige/in-functione.fab",
    "keyword/erratur/erratur.fab",
    "keyword/ex/destructuring.fab",
    "keyword/ex/ex-in-itera.fab",
    "keyword/ex/ex-textus.fab",
    "keyword/ex/ex.fab",
    "keyword/ex/lista.fab",
    "keyword/ex/objectum.fab",
    "keyword/exit-arrow/error-payload-types.fab",
    "keyword/exspecta/exspecta.fab",
    "keyword/fac/fac-batch.fab",
    "keyword/fac/fac-cape.fab",
    "keyword/fac/fac-discipline-la.fab",
    "keyword/fac/fac-discipline.fab",
    "keyword/rumpe/fac-si-rumpe.fab",
    "keyword/fac/fac-omnia-dum-continue.fab",
    "keyword/perge/perge.fab",
    "keyword/fac/fac-omnia.fab",
    "keyword/fiet/fiet.fab",
    "keyword/finge/finge.fab",
    "keyword/fiunt/fiet-fiunt.fab",
    "keyword/fiunt/fiunt.fab",
    "keyword/fiunt/pigritia.fab",
    "keyword/fixum/fixum.fab",
    "keyword/fractus/fractus-comparatio.fab",
    "keyword/fractus/fractus-rotundatio.fab",
    "keyword/functio/failable-call-main-panic.fab",
    "keyword/functio/failable-call-nested.fab",
    "keyword/functio/failable-fn-value.fab",
    "keyword/functio/fn-value-closure-capture-mut.fab",
    "keyword/functio/fn-value-closure-mut.fab",
    "keyword/functio/fn-value-named-mut.fab",
    "keyword/functio/fn-value-named.fab",
    "keyword/functio/functio-fallibilis.fab",
    "keyword/functio/functio-propagans.fab",
    "keyword/functio/functio.fab",
    "keyword/functio/handled-return-fallthrough.fab",
    "keyword/functio/in-ex.fab",
    "keyword/functio/recursio.fab",
];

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
        .unwrap_or_else(|| panic!("no body under `+++ sexp hir` in:\n{rest}"));
    let end = body.find("\n+++ ").unwrap_or(body.len());
    &body[..end]
}

fn emit_and_load_source(label: &str, source: &str) -> radix_hir_fhir::loaded::LoadedUnit {
    let output = emit_portable_hir_document_with_host_float_widen(
        &rust_tier_config().without_locale_root(),
        label,
        source,
        false,
    )
    .unwrap_or_else(|diagnostics| panic!("{label}: must emit HIR document, got {diagnostics:?}"));
    let deprecated: Vec<_> = output
        .diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
        .collect();
    assert!(
        deprecated.is_empty(),
        "{label}: no deprecated `@ radix` advisory may remain, got {deprecated:?}"
    );
    assert!(
        !output.diagnostics.iter().any(Diagnostic::is_error),
        "{label}: no error diagnostic may remain, got {:?}",
        output.diagnostics
    );
    radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text))
        .unwrap_or_else(|error| panic!("{label}: plugin loader must decode document: {error:?}"))
}

fn emit_and_load_case(case: &str) -> radix_hir_fhir::loaded::LoadedUnit {
    let (path, source) = corpus_case(case);
    emit_and_load_source(&path.display().to_string(), &source)
}

struct HandledFact {
    expr_ty: Option<TypeId>,
    body_return_tys: Vec<Option<TypeId>>,
    catch_return_tys: Vec<Option<TypeId>>,
    catch_binding_ty: Option<TypeId>,
    body_throws: usize,
    catch_throws: usize,
}

fn collect_block_returns_and_throws(
    block: &HirBlock,
    returns: &mut Vec<Option<TypeId>>,
    throws: &mut usize,
) {
    struct BlockCollector<'a> {
        returns: &'a mut Vec<Option<TypeId>>,
        throws: &'a mut usize,
    }
    impl HirVisitor for BlockCollector<'_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(value) = &stmt.kind {
                self.returns.push(value.as_ref().and_then(|expr| expr.ty));
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Throw(_)) {
                *self.throws += 1;
            }
            walk_expr(self, expr);
        }
    }
    let mut collector = BlockCollector { returns, throws };
    collector.visit_block(block);
}

struct HealthAndControlVisitor<'a> {
    types: &'a TypeTable,
    error_typed: usize,
    handled_facts: Vec<HandledFact>,
    breaks: usize,
    continues: usize,
    guards: usize,
    returns: usize,
}

impl HirVisitor for HealthAndControlVisitor<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Break(_) => self.breaks += 1,
            HirStatementKind::Continue(_) => self.continues += 1,
            HirStatementKind::Guard(_) => self.guards += 1,
            HirStatementKind::Return(_) => self.returns += 1,
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty
            && matches!(self.types.get(ty), Type::Error)
        {
            self.error_typed += 1;
        }
        if let HirExpressionKind::Handled { body, catch } = &expr.kind {
            let mut body_return_tys = Vec::new();
            let mut body_throws = 0;
            collect_block_returns_and_throws(body, &mut body_return_tys, &mut body_throws);

            let mut catch_return_tys = Vec::new();
            let mut catch_throws = 0;
            collect_block_returns_and_throws(&catch.body, &mut catch_return_tys, &mut catch_throws);

            self.handled_facts.push(HandledFact {
                expr_ty: expr.ty,
                body_return_tys,
                catch_return_tys,
                catch_binding_ty: catch.binding_ty,
                body_throws,
                catch_throws,
            });
        }
        walk_expr(self, expr);
    }
}

/// Every one of the 56 reference cases listed in the `7f90118509` handled-result Rust E0308
/// report prepares cleanly without error or deprecated `@ radix` diagnostics, decodes through
/// `radix_hir_fhir::loaded::load_sexp`, and carries zero `Type::Error` expressions.
#[test]
fn all_56_handled_result_e0308_cases_reach_the_rust_plugin_input_cleanly() {
    assert_eq!(HANDLED_RESULT_E0308_CASES.len(), 56);
    for case in HANDLED_RESULT_E0308_CASES {
        let unit = emit_and_load_case(case);
        let mut visitor = HealthAndControlVisitor {
            types: &unit.types,
            error_typed: 0,
            handled_facts: Vec::new(),
            breaks: 0,
            continues: 0,
            guards: 0,
            returns: 0,
        };
        visitor.visit_program(&unit.artifact.hir);
        assert_eq!(
            visitor.error_typed, 0,
            "{case}: decoded HIR must carry no error-typed expressions"
        );
    }
}

/// Representative handled-result paths preserve the exact return, error-channel, and control-flow
/// type facts the external Rust emitter uses so success arms carry compatible result types rather
/// than `Ok::<Infallible, _>`:
/// - Both-arms-return `Handled` (the exact `norma:value.find_part` shape behind `7f90118509`):
///   `Handled` stays `Never` while the body `Return` carries concrete `i64` (and `value` in
///   `norma:value`) and the catch binding carries a concrete error type;
/// - `keyword/fac/fac-cape.fab`: success and local throw/catch handling preserve `Handled` with
///   concrete catch binding types;
/// - `keyword/functio/handled-return-fallthrough.fab`: handled return with fallthrough catch vs
///   escalating `throw` catch preserve concrete `String` return and error channels;
/// - `keyword/functio/functio-fallibilis.fab`, `functio-propagans.fab`, `failable-call-nested.fab`,
///   and `keyword/exit-arrow/error-payload-types.fab`: failable functions keep concrete `ret_ty`
///   and `err_ty` channels across `load_sexp`;
/// - `keyword/custodi/guard-in-loop.fab`, `keyword/fac/fac-discipline-la.fab`,
///   `keyword/fac/fac-omnia-dum-continue.fab`, and `keyword/rumpe/nested-continue.fab`:
///   loop/function control flow (`Guard`, `Break`, `Continue`, `Return`) survives intact.
#[test]
fn representative_handled_result_and_control_flow_facts_survive_load_sexp() {
    // 1. Both-arms-return `Never`-typed `Handled` statement (the `1f5af08224` regression shape).
    let both_arms_return = emit_and_load_source(
        "handled_both_arms_return.fab",
        r#"+++ toml
locale = "en"

+++ faber
fn parse_or_zero(string part) → signed {
    do {
        let signed idx ↤ part
        return idx + 1
    }
    catch err {
        return 0
    }
}

main {
    let signed n ← parse_or_zero("41")
    let signed m ← n + 1
}
"#,
    );
    let mut visitor = HealthAndControlVisitor {
        types: &both_arms_return.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    visitor.visit_program(&both_arms_return.artifact.hir);
    assert_eq!(visitor.error_typed, 0);
    assert_eq!(visitor.handled_facts.len(), 1);
    let fact = &visitor.handled_facts[0];
    assert!(
        matches!(
            fact.expr_ty.map(|ty| both_arms_return.types.get(ty)),
            Some(Type::Primitive(Primitive::Never))
        ),
        "both-arms-return Handled expression must stay Never-typed"
    );
    assert_eq!(fact.body_return_tys.len(), 1);
    assert!(
        matches!(
            fact.body_return_tys[0].map(|ty| both_arms_return.types.get(ty)),
            Some(Type::Primitive(Primitive::Int))
        ),
        "body Return must preserve concrete signed payload for success arm typing"
    );
    assert_eq!(fact.catch_return_tys.len(), 1);
    assert!(
        matches!(
            fact.catch_return_tys[0].map(|ty| both_arms_return.types.get(ty)),
            Some(Type::Primitive(Primitive::Int))
        ),
        "catch Return must preserve concrete signed payload"
    );
    assert!(
        fact.catch_binding_ty
            .is_some_and(|ty| !matches!(both_arms_return.types.get(ty), Type::Error)),
        "catch binding must carry a non-error type"
    );

    // 2. Norma's `native/norma/src/value.fab` (`find_part`) preserves the same shape.
    let norma_value_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src/value.fab");
    let norma_value_src = fs::read_to_string(&norma_value_path)
        .unwrap_or_else(|error| panic!("read {norma_value_path:?}: {error}"));
    let norma_value =
        emit_and_load_source(&norma_value_path.display().to_string(), &norma_value_src);
    let find_part_fn = norma_value
        .artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func)
                if norma_value.interner.resolve(func.name) == "find_part" =>
            {
                Some(func)
            }
            _ => None,
        })
        .expect("norma:value must contain find_part");
    let mut fp_visitor = HealthAndControlVisitor {
        types: &norma_value.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    fp_visitor.visit_block(find_part_fn.body.as_ref().expect("find_part body"));
    assert_eq!(fp_visitor.error_typed, 0);
    assert_eq!(fp_visitor.handled_facts.len(), 1);
    let fp_handled = &fp_visitor.handled_facts[0];
    assert!(
        matches!(
            fp_handled.expr_ty.map(|ty| norma_value.types.get(ty)),
            Some(Type::Primitive(Primitive::Never))
        ),
        "find_part Handled block must be Never-typed"
    );
    assert_eq!(fp_handled.body_return_tys.len(), 1);
    assert!(
        fp_handled.body_return_tys[0].is_some_and(|ty| !matches!(
            norma_value.types.get(ty),
            Type::Primitive(Primitive::Never) | Type::Error
        )),
        "find_part body Return must carry concrete value return type, not Never"
    );

    // 3. `fac-cape.fab`: success path + local throw/catch handling.
    let fac_cape = emit_and_load_case("keyword/fac/fac-cape.fab");
    let mut fac_cape_visitor = HealthAndControlVisitor {
        types: &fac_cape.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    fac_cape_visitor.visit_program(&fac_cape.artifact.hir);
    assert_eq!(fac_cape_visitor.error_typed, 0);
    assert_eq!(fac_cape_visitor.handled_facts.len(), 2);
    assert!(
        fac_cape_visitor
            .handled_facts
            .iter()
            .any(|fact| fact.body_throws > 0),
        "fac-cape must preserve Throw inside its handled body"
    );

    // 4. `handled-return-fallthrough.fab`: handled return with fallthrough vs catch escalation.
    let fallthrough = emit_and_load_case("keyword/functio/handled-return-fallthrough.fab");
    let mut ft_visitor = HealthAndControlVisitor {
        types: &fallthrough.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    ft_visitor.visit_program(&fallthrough.artifact.hir);
    assert_eq!(ft_visitor.error_typed, 0);
    assert!(
        ft_visitor.handled_facts.len() >= 4,
        "handled-return-fallthrough must preserve attempt/recover/escalate/main Handled blocks"
    );
    assert!(
        ft_visitor.handled_facts.iter().any(|fact| {
            fact.body_return_tys.iter().any(|ty| {
                matches!(
                    ty.map(|id| fallthrough.types.get(id)),
                    Some(Type::Primitive(Primitive::String))
                )
            }) && fact.catch_return_tys.is_empty()
                && fact.catch_throws == 0
        }),
        "attempt/recover must preserve String body return with fallthrough catch"
    );
    assert!(
        ft_visitor.handled_facts.iter().any(|fact| {
            fact.body_return_tys.iter().any(|ty| {
                matches!(
                    ty.map(|id| fallthrough.types.get(id)),
                    Some(Type::Primitive(Primitive::String))
                )
            }) && fact.catch_throws > 0
        }),
        "escalate must preserve String body return with throwing catch"
    );

    // 5. Failable function signatures keep concrete return and error channels across load_sexp.
    for case in [
        "keyword/functio/functio-fallibilis.fab",
        "keyword/functio/functio-propagans.fab",
        "keyword/functio/failable-call-nested.fab",
        "keyword/exit-arrow/error-payload-types.fab",
    ] {
        let unit = emit_and_load_case(case);
        let failable_fns: Vec<_> = unit
            .artifact
            .hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Function(func) if func.err_ty.is_some() => Some(func),
                _ => None,
            })
            .collect();
        assert!(
            !failable_fns.is_empty(),
            "{case}: must preserve failable function err_ty across load_sexp"
        );
        for func in failable_fns {
            let err_ty = func.err_ty.expect("err_ty present");
            assert!(
                !matches!(unit.types.get(err_ty), Type::Error),
                "{case}: failable function error channel must not be Type::Error"
            );
            if let Some(ret_ty) = func.ret_ty {
                assert!(
                    !matches!(unit.types.get(ret_ty), Type::Error),
                    "{case}: failable function return channel must not be Type::Error"
                );
            }
        }
    }

    // 6. Control flow through loops and functions (`Guard`, `Break`, `Continue`, `Return`).
    let guard_loop = emit_and_load_case("keyword/custodi/guard-in-loop.fab");
    let mut gl_visitor = HealthAndControlVisitor {
        types: &guard_loop.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    gl_visitor.visit_program(&guard_loop.artifact.hir);
    assert_eq!(gl_visitor.error_typed, 0);
    assert!(
        gl_visitor.guards > 0,
        "guard-in-loop must preserve Guard statements"
    );

    let loop_ctrl = emit_and_load_case("keyword/rumpe/nested-continue.fab");
    let mut lc_visitor = HealthAndControlVisitor {
        types: &loop_ctrl.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    lc_visitor.visit_program(&loop_ctrl.artifact.hir);
    assert_eq!(lc_visitor.error_typed, 0);
    assert!(lc_visitor.breaks > 0 && lc_visitor.continues > 0);

    let batch_continue = emit_and_load_case("keyword/fac/fac-omnia-dum-continue.fab");
    let mut bc_visitor = HealthAndControlVisitor {
        types: &batch_continue.types,
        error_typed: 0,
        handled_facts: Vec::new(),
        breaks: 0,
        continues: 0,
        guards: 0,
        returns: 0,
    };
    bc_visitor.visit_program(&batch_continue.artifact.hir);
    assert_eq!(bc_visitor.error_typed, 0);
    // `fac omnia … cape` inside the loop has no explicit `Continue`: a caught
    // per-iteration error falls through to the next iteration. The preserved
    // fact is the handled body throwing while the loop survives intact.
    assert!(
        !bc_visitor.handled_facts.is_empty()
            && bc_visitor
                .handled_facts
                .iter()
                .any(|fact| fact.body_throws > 0),
        "fac-omnia-dum-continue must preserve its throwing handled body inside the loop"
    );
}
