//! The six Rust reference regressions reach the Rust emitter's input. `--target rust` is served by
//! the external `faber-emit-rust` plugin: the corpus Rust lane runs `faber emit -t rust <case>`,
//! which prepares the case file's canonical `+++ sexp hir` document beside the norma library and
//! hands it to the plugin, which decodes it with `radix_hir_fhir::loaded::load_sexp`. This drives
//! the six tracked case files through that preparation and decode, so a plugin refusal is
//! attributable to the plugin's own lowering and not to this tier.

use super::{AnalysisSeams, analyze_package, preflight_external_emitter};
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use radix_hir::capture::CaptureFacts;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::Config;
use radix_module::driver::LocalePackLoader;
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};
use radix_types::{Type, TypeId, TypeTable};
use std::fs;
use std::path::{Path, PathBuf};

/// A tracked corpus case file and its path, read whole (its `+++ toml`, LaTeX, `+++ faber`
/// and stdout sections), as the corpus Rust lane hands it to `faber emit -t rust`.
fn corpus_case(case: &str) -> (PathBuf, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    (path, source)
}

/// The corpus configuration for `faber emit -t rust <case>`: the workspace `en` locale pack and
/// the repository norma library, targeting the HIR tier the plugin decodes.
fn rust_tier_config() -> Config {
    let library_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let english =
        LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
            .expect("workspace `en` locale pack");
    Config::default()
        .with_target(Target::HirFhir)
        .with_resolved_locale_pack(english)
        .with_locale_pack_loader(LocalePackLoader::new(|locale_id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(locale_id))
                .map_err(|error| error.to_string())
        }))
        .with_library_home(library_home)
}

/// The `+++ sexp hir` section of an emitted document, as the plugin extracts it before
/// `load_sexp`: from that header up to the next `+++ ` header or the end of the text.
fn sexp_hir_section(document: &str) -> &str {
    let start = document
        .match_indices("+++ sexp hir")
        .map(|(offset, _)| offset)
        .find(|&offset| offset == 0 || document[..offset].ends_with('\n'))
        .unwrap_or_else(|| panic!("no `+++ sexp hir` section in:\n{document}"));
    let rest = &document[start..];
    // The loader takes the form itself; the `+++ sexp hir sha256:…` header line
    // stays with the plugin's section extraction.
    let body = rest
        .strip_prefix("+++ sexp hir")
        .and_then(|after| after.find('\n').map(|newline| &after[newline + 1..]))
        .unwrap_or_else(|| panic!("no body under the `+++ sexp hir` header in:\n{rest}"));
    let end = body.find("\n+++ ").unwrap_or(body.len());
    &body[..end]
}

/// What `faber emit -t rust <case>` does with one tracked case: its canonical `+++ sexp hir`
/// document, or the diagnostics it refuses with.
fn emit(case: &str) -> Result<radix_module::services::PortableHirOutput, Vec<Diagnostic>> {
    let (path, source) = corpus_case(case);
    emit_portable_hir_document_with_host_float_widen(
        &rust_tier_config().without_locale_root(),
        &path.display().to_string(),
        &source,
        false,
    )
}

#[test]
fn rust_warning_reference_cases_reach_plugin_input() {
    fn locale(_: &Path, _: Option<&str>) -> Result<Option<LocalePack>, Box<Diagnostic>> {
        Ok(None) // The config already supplies the English pack.
    }
    fn manifest(_: &PackageSpec) -> Result<(), Box<Diagnostic>> {
        Ok(())
    }
    fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
        Ok(LibraryResolver::new(config.library_home.as_ref().unwrap()))
    }
    let seams = AnalysisSeams {
        locale_loader: locale,
        manifest_validator: manifest,
        resolver_for_package: resolver,
    };
    for (case, expected) in [
        (
            "concept/bits-param/bits-param-body.fab",
            Some(DiagnosticId::WarnUnusedVariable001),
        ),
        (
            "concept/range-head-sugar-en/optional-first-f32.fab",
            Some(DiagnosticId::WarnUnusedVariable001),
        ),
        ("concept/range-head-sugar-en/optional-f32-record.fab", None),
        (
            "concept/range-head-sugar-en/optional-reduction-cells.fab",
            None,
        ),
    ] {
        let (path, _) = corpus_case(case);
        let package = analyze_package(&rust_tier_config(), &path, &seams)
            .unwrap_or_else(|diagnostics| panic!("{case}: package analysis: {diagnostics:?}"));
        preflight_external_emitter(&package, "rust", "faber-emit-rust")
            .unwrap_or_else(|diagnostic| panic!("{case}: Rust preflight: {diagnostic:?}"));
        let output = emit(case)
            .unwrap_or_else(|diagnostics| panic!("{case}: HIR emission: {diagnostics:?}"));
        if let Some(expected) = expected {
            assert!(
                output.diagnostics.iter().any(|diagnostic| {
                    diagnostic.diagnostic_id == Some(expected) && !diagnostic.is_error()
                }),
                "{case}: expected warning {expected:?}, got {:?}",
                output.diagnostics
            );
        } else {
            assert!(
                output.diagnostics.iter().all(|diagnostic| {
                    diagnostic.diagnostic_id != Some(DiagnosticId::WarnEmptyMarkerShadowing021)
                }),
                "{case}: must not emit W0037 unconditionally, got {:?}",
                output.diagnostics
            );
        }
        assert!(
            !output.diagnostics.iter().any(Diagnostic::is_error),
            "{case}: retained errors: {:?}",
            output.diagnostics
        );
        radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text))
            .unwrap_or_else(|error| panic!("{case}: HIR decode: {error:?}"));
    }
}

#[test]
fn rust_warning_reference_cases_reject_genuine_errors() {
    let diagnostics = emit_portable_hir_document_with_host_float_widen(
        &rust_tier_config().without_locale_root(),
        "invalid.fab",
        "main { let signed x ← missing_name\n print x\n }\n",
        false,
    )
    .expect_err("an unresolved name must prevent HIR emission");
    assert!(
        diagnostics.iter().any(Diagnostic::is_error),
        "{diagnostics:?}"
    );
}

/// The six cases: each document must prepare without any deprecated `@ radix` advisory or
/// error diagnostic, and decode through the plugin's own loader. What the plugin makes of it is
/// the plugin's own lowering.
#[test]
fn rust_reference_regressions_reach_the_rust_plugin_input() {
    for case in [
        "keyword/clausura/capture-mut-argument-i32.fab",
        // The plugin lowers the value closure as `Rc::new(move || ..)` and stores into
        // the captured `mut` loop binder (`E0594`); the store is in the closure body
        // this tier hands over.
        "keyword/clausura/capture-mut-binder.fab",
        "operator-group/conversion/tensor.fab",
        // The plugin reads `.magnitudines()` of an optional tensor argument
        // (`E0599`); the argument's optional type is in the document.
        "type/tensor-runtime-shape/optional-tensor-boundary.fab",
        // The plugin has no carrier for the widened exact product (`E1765`).
        "operator-group/modulus-u64/wrapping-product-wide-neighbor.fab",
        // Accepted here: its exit-70 `range step must be positive` is the generated
        // program's own range preflight, downstream of this tier.
        "concept/range-head-sugar-en/invalid-literal-first-step.fab",
    ] {
        let output = emit(case).unwrap_or_else(|diagnostics| {
            panic!("{case} must emit its HIR document, got {diagnostics:?}")
        });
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
        // Decoding through the plugin's own loader is the contract this tier owes it.
        radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap_or_else(|error| {
            panic!("{case}: the plugin's loader must decode its document: {error:?}")
        });
    }
}

/// The plugin reads `CaptureFacts` off the HIR it loads from the `+++ sexp hir` document.
/// `CaptureFacts::rebound_in_closure` is the fact that tells it a captured `mut` loop binder
/// is rebound inside the closure, so that its `std::rc::Rc::new(move ..)` value closure needs a
/// closure-private cell instead of a store into the moved binder (`E0594`). The fact is computed
/// from the rebuilt HIR, so the document must carry the binder's `mut` and the loop's depth.
#[test]
fn mutable_loop_binder_capture_fact_survives_the_plugin_input() {
    let case = "keyword/clausura/capture-mut-binder.fab";
    let output = emit(case).unwrap_or_else(|diagnostics| {
        panic!("{case} must emit its HIR document, got {diagnostics:?}")
    });
    let unit =
        radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap_or_else(|error| {
            panic!("{case}: the plugin's loader must decode its document: {error:?}")
        });
    let facts = CaptureFacts::for_module(&unit.artifact.hir);
    assert!(
        !facts.rebound_in_closure.is_empty(),
        "{case}: the document must keep the `mut` loop binder the closure rebinds"
    );
}

/// The integer width the plugin's `exact_int` lowering reads off an expression: the numerus
/// width of its HIR result type, when the expression carries one.
fn integer_width(types: &TypeTable, expr: &HirExpression) -> Option<NumericWidth> {
    expr.ty.and_then(|ty| numerus_integer_width(types, ty))
}

/// The typed facts the plugin reads off the loaded HIR for the other two open lowerings: call
/// arguments typed as an optional tensor, and the operand and result widths of each product.
struct PluginTypeFacts<'a> {
    types: &'a TypeTable,
    /// Result types of call arguments whose HIR type is `Option` of a tensor.
    optional_tensor_arguments: Vec<TypeId>,
    /// `(result, left operand, right operand)` integer widths of every `*` expression.
    products: Vec<(
        Option<NumericWidth>,
        Option<NumericWidth>,
        Option<NumericWidth>,
    )>,
}

impl HirVisitor for PluginTypeFacts<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Call(_, _, args, _) => {
                for argument in args {
                    let Some(ty) = argument.expr.ty else {
                        continue;
                    };
                    if let Type::Option(inner) = self.types.get(ty)
                        && matches!(self.types.get(*inner), Type::Tensor(..))
                    {
                        self.optional_tensor_arguments.push(ty);
                    }
                }
            }
            HirExpressionKind::Binary(HirBinOp::Mul, left, right) => self.products.push((
                integer_width(self.types, expr),
                integer_width(self.types, left),
                integer_width(self.types, right),
            )),
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The plugin lowers a call-argument axis extent as `{tuple}.{argument}.magnitudines()`
/// without looking at the argument's type (`E0599` on `Option<Tensor<f32>>`), and refuses a
/// product whose result width has no carrier (`E1765`) although `runtime/rust` has `mul_wide`.
/// Both decisions read the HIR this tier hands over, so the document must type the optional
/// tensor arguments of `check(..)` as `Option` of a tensor, and type `a * b` as an unsigned
/// 128-bit product over `u64` operands.
#[test]
fn optional_argument_and_wide_product_types_survive_the_plugin_input() {
    let facts_of = |case: &str| {
        let output = emit(case).unwrap_or_else(|diagnostics| {
            panic!("{case} must emit its HIR document, got {diagnostics:?}")
        });
        let unit = radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text))
            .unwrap_or_else(|error| {
                panic!("{case}: the plugin's loader must decode its document: {error:?}")
            });
        let mut facts = PluginTypeFacts {
            types: &unit.types,
            optional_tensor_arguments: Vec::new(),
            products: Vec::new(),
        };
        facts.visit_program(&unit.artifact.hir);
        (facts.optional_tensor_arguments, facts.products)
    };

    let (optional_tensor_arguments, _) =
        facts_of("type/tensor-runtime-shape/optional-tensor-boundary.fab");
    assert!(
        !optional_tensor_arguments.is_empty(),
        "the document must type the optional tensor arguments the plugin reads shapes from"
    );

    let (_, products) = facts_of("operator-group/modulus-u64/wrapping-product-wide-neighbor.fab");
    assert!(
        products.iter().any(|&(result, left, right)| {
            result == Some(NumericWidth::UnsignedBits(128))
                && left == Some(NumericWidth::U64)
                && right == Some(NumericWidth::U64)
        }),
        "the document must type the widened `u64 * u64` product as `u128`; got {:?}",
        products
    );
}

/// Pins the source-shaped facts consumed by the external Rust emitter.
#[test]
fn range_and_alias_runtime_regression_hir_facts() {
    use radix_hir::{HirLocal, HirStatementKind};

    struct Facts<'a> {
        source: &'a str,
        ranges: usize,
        implied: usize,
        body_locals: usize,
        bound_calls: usize,
    }
    impl Facts<'_> {
        fn range(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Range {
                start,
                end,
                step,
                implied_start,
                ..
            } = &expr.kind
            {
                self.ranges += 1;
                // Synthetic zero has an empty span; an authored zero does not.
                assert_eq!(*implied_start, start.span.start == start.span.end);
                self.implied += usize::from(*implied_start);
                assert!(start.span.start <= end.span.start);
                if let Some(step) = step {
                    assert!(end.span.start <= step.span.start);
                }
                for bound in [Some(start.as_ref()), Some(end.as_ref()), step.as_deref()]
                    .into_iter()
                    .flatten()
                {
                    let text = &self.source[bound.span.start as usize..bound.span.end as usize];
                    let mut calls = Calls::default();
                    calls.visit_expr(bound);
                    assert_eq!(calls.0, text.matches('(').count(), "bound {text}");
                    self.bound_calls += calls.0;
                }
            }
        }
    }
    #[derive(Default)]
    struct Calls(usize);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Call(..)) {
                self.0 += 1;
            }
            walk_expr(self, expr);
        }
    }
    impl HirVisitor for Facts<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For { iter, .. } => self.range(iter),
                HirExpressionKind::ForLockstep { sources, .. } => {
                    for source in sources {
                        self.range(source);
                    }
                }
                HirExpressionKind::ForRange { ranges, .. } => {
                    for range in ranges {
                        self.range(range);
                    }
                }
                HirExpressionKind::Reduction {
                    source,
                    prelude,
                    body,
                    ..
                } => {
                    self.range(source);
                    if let Some(body) = body {
                        self.body_locals += body
                            .statements
                            .iter()
                            .filter(|s| matches!(s.kind, HirStatementKind::Local(_)))
                            .count();
                        // These cases have no source-binder conversion prelude.
                        assert!(prelude.is_empty());
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    for case in [
        "concept/range-head-sugar-en/bodyless-first-boundaries.fab",
        "concept/range-head-sugar-en/effectful-reduction-bounds.fab",
        "concept/range-head-sugar-en/optional-body-locals.fab",
        "concept/range-head-sugar-en/range-head-sugar-en.fab",
        "concept/reducta-range-sugar-en/first-entry.fab",
    ] {
        let (_, text) = corpus_case(case);
        let source = text
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let output = emit(case).unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
        let unit = radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap();
        let mut facts = Facts {
            source,
            ranges: 0,
            implied: 0,
            body_locals: 0,
            bound_calls: 0,
        };
        facts.visit_program(&unit.artifact.hir);
        assert!(facts.ranges > 0 && facts.implied > 0, "{case}");
        if case.contains("optional-body-locals") {
            assert_eq!(facts.body_locals, 5);
        }
        if case.contains("effectful-reduction-bounds") || case.contains("first-entry") {
            assert!(facts.bound_calls >= 10, "{case}");
        }
    }

    // An unmarked local initialized from a place carries no special copy node.
    // Check both the list baseline and the two class place forms.
    for (case, expected) in [
        ("concept/mutabilitas/alias-on-bind.fab", 1),
        ("concept/mutabilitas/genus-alias-on-bind.fab", 2),
    ] {
        let output = emit(case).unwrap_or_else(|errors| panic!("{case}: {errors:?}"));
        let unit = radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&output.text)).unwrap();
        struct Aliases<'a> {
            types: &'a TypeTable,
            count: usize,
            class: bool,
        }
        impl HirVisitor for Aliases<'_> {
            fn visit_local(&mut self, local: &HirLocal) {
                if let Some(init) = &local.init {
                    if matches!(
                        init.kind,
                        HirExpressionKind::Path(_) | HirExpressionKind::Field(..)
                    ) {
                        assert!(local.mutable);
                        assert_eq!(local.ty, init.ty);
                        assert!(local.ty.is_some());
                        let (marker, ty) = self.types.peel_access_marker(local.ty.unwrap());
                        assert!(
                            marker.is_none(),
                            "unmarked bind must not acquire an access marker"
                        );
                        if self.class {
                            assert!(matches!(self.types.get(ty), Type::Struct(_)));
                        } else {
                            assert!(matches!(self.types.get(ty), Type::Array(_)));
                        }
                        self.count += 1;
                    }
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut aliases = Aliases {
            types: &unit.types,
            count: 0,
            class: expected == 2,
        };
        aliases.visit_program(&unit.artifact.hir);
        assert_eq!(aliases.count, expected, "{case}");
    }
}

#[test]
fn generated_console_sink_loads_in_source_order() {
    let dir = std::env::temp_dir().join(format!("hir-console-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("main.fab");
    fs::write(&path, "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"first\"\n    console.out ⇇ \"second\"\n}\n").unwrap();
    let config = rust_tier_config();
    let seams = crate::test_support::test_mir_seams();
    let package = analyze_package(&config, &path, &seams.analysis)
        .unwrap_or_else(|diagnostics| panic!("package analysis: {diagnostics:?}"));
    let node = package
        .nodes
        .values()
        .find(|node| node.path == path)
        .expect("entry node");
    let document = radix_module::services::encode_portable_hir_package_document(
        "main.fab",
        &node.analysis,
        &config,
        false,
    )
    .expect("encode package HIR");
    let unit =
        radix_hir_fhir::loaded::load_sexp(sexp_hir_section(&document)).expect("load package HIR");
    // The shared fixture projects the generated root unit without the large provider graph.
    let fixture = radix_hir_fhir::loaded::load_sexp(include_str!(
        "../../../corpus/norma/hir/envelope/console.fhir"
    ))
    .expect("load generated root fixture");
    for unit in [&unit, &fixture] {
        let radix_hir::HirItemKind::Import(import) = &unit.artifact.hir.items[0].kind else {
            panic!("import")
        };
        let entry = unit.artifact.hir.entry.as_ref().expect("entry");
        assert_eq!(entry.statements.len(), 2);
        for (index, (statement, expected)) in
            entry.statements.iter().zip(["first", "second"]).enumerate()
        {
            assert_eq!(statement.id.0, [1, 6][index]);
            let radix_hir::HirStatementKind::Expr(expression) = &statement.kind else {
                panic!("expression statement")
            };
            assert_eq!(expression.id.0, [2, 7][index]);
            assert_eq!(expression.ty.unwrap().0, 5);
            let HirExpressionKind::SinkInto { sink, item } = &expression.kind else {
                panic!("sink write")
            };
            assert_eq!(sink.id.0, [3, 8][index]);
            assert_eq!(sink.ty.unwrap().0, 33);
            let HirExpressionKind::Field(base, field) = &sink.kind else {
                panic!("sink field")
            };
            assert_eq!(unit.interner.resolve(*field), "out");
            assert_eq!(base.id.0, [4, 9][index]);
            assert!(
                matches!(base.kind, HirExpressionKind::Path(id) if id == import.items[0].def_id)
            );
            assert_eq!(item.id.0, [5, 10][index]);
            assert_eq!(item.ty.unwrap().0, 0);
            let HirExpressionKind::Literal(radix_hir::HirLiteral::String(text)) = item.kind else {
                panic!("string")
            };
            assert_eq!(unit.interner.resolve(text), expected);
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
