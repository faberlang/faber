//! The 56 Rust reference cases observed failing with E0308 at `898992279c` reach the Rust
//! emitter's input with their typed facts intact. `--target rust` is served by the external
//! `faber-emit-rust` plugin: the corpus Rust lane prepares each case's canonical `+++ sexp hir`
//! document beside the norma library and hands it to the plugin, which decodes it with
//! `radix_hir_fhir::loaded::load_sexp`.

use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_types::{Primitive, Type, TypeTable};
use std::fs;
use std::path::PathBuf;

const E0308_OBSERVED_CASES: &[&str] = &[
    "conversio/d64-short-circuit-conversion/short-circuit-conversio.fab",
    "conversio/d64/conversio-edges.fab",
    "conversio/d64/conversio_channel.fab",
    "conversio/finite/finite-nan.fab",
    "conversio/instans/instans-valor-carrier.fab",
    "conversio/instans/instans.fab",
    "conversio/json/genus-decode-float-tag.fab",
    "conversio/json/genus-decode-missing-nested.fab",
    "feature/name-hole/name-hole.fab",
    "feature/name-hole/variant-payload.fab",
    "feature/recursive-types/expressio-arbor.fab",
    "identifier/latin-keyword-name.fab",
    "kernel/bracket-range-slice-lane-read.fab",
    "kernel/concrete-class-field-kernel-call.fab",
    "kernel/device-legal-helper.fab",
    "kernel/f64-cpu/f64-cpu.fab",
    "kernel/float-generic-kernel/float-generic-kernel.fab",
    "kernel/float-to-int-floor/float-to-int-floor.fab",
    "kernel/floor-to-float/floor-to-float.fab",
    "kernel/host-helper-effect.fab",
    "kernel/lane-local-tensor/lane-local-tensor.fab",
    "kernel/middle-dot/glyph-gemv-bf16-proof.fab",
    "kernel/middle-dot/glyph-matmul-bf16-proof.fab",
    "kernel/mixed-numeric-generic-kernel/mixed-numeric-generic-kernel.fab",
    "kernel/mixed-width-join.fab",
    "kernel/multi-statement-reduction-mse/main.fab",
    "kernel/multi-statement-reduction-mse/multi-statement-reduction-mse.fab",
    "kernel/offset-row-write.fab",
    "kernel/optional-tensor-generic-class.fab",
    "kernel/optional-tensor-generic-param.fab",
    "kernel/ranged-apud-proven-index.fab",
    "kernel/ranged-stencil-halo.fab",
    "kernel/signed-generic-kernel/signed-generic-kernel.fab",
    "kernel/size-generic-class-field-kernel-call.fab",
    "kernel/size-generic-reduction/size-generic-reduction.fab",
    "kernel/stepped-size-generics/stepped-size-generics.fab",
    "kernel/transfer/copy-whole-tensor.fab",
    "kernel/transpose/elementwise-edge.fab",
    "kernel/transpose/fused-edge.fab",
    "kernel/transpose/product-followed.fab",
    "kernel/transpose/scalar-edge.fab",
    "kernel/transpose/shared-inputs.fab",
    "kernel/transpose/tile-boundaries.fab",
    "kernel/unsigned-generic-kernel/unsigned-generic-kernel.fab",
    "kernel/wrapping-u32-lane-hash.fab",
    "keyword/ab/ab.fab",
    "keyword/adfirma/adfirma-abort.fab",
    "keyword/ante/ante.fab",
    "keyword/ante/range-words.fab",
    "keyword/ante/range-words.la.fab",
    "keyword/apud/lockstep-at-index.fab",
    "keyword/bivalens/primitiva.fab",
    "keyword/cape/cape.fab",
    "keyword/cape/panic-in-do.fab",
    "keyword/cape/receptio.fab",
    "keyword/cape/repro.fab",
];

/// Read a tracked `corpus/reference/` case whole, as the corpus Rust lane hands it to
/// `faber emit -t rust`.
fn corpus_case(case: &str) -> (PathBuf, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference")
        .join(case);
    let source = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    (path, source)
}

/// Configuration for preparing the portable HIR document beside the workspace library and locale
/// packs so each case's own `locale` frontmatter (`en` or `la`) selects its surface pack.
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

/// Extract the `+++ sexp hir` section body as the external plugin does before `load_sexp`.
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

fn emit_and_load(case: &str) -> radix_hir_fhir::loaded::LoadedUnit {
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

struct TypeHealthVisitor<'a> {
    types: &'a TypeTable,
    error_typed: usize,
    never_handled: usize,
    typed_conversions: usize,
}

impl HirVisitor for TypeHealthVisitor<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            if matches!(self.types.get(ty), Type::Error) {
                self.error_typed += 1;
            }
            if matches!(expr.kind, HirExpressionKind::Handled { .. })
                && matches!(self.types.get(ty), Type::Primitive(Primitive::Never))
            {
                self.never_handled += 1;
            }
            if matches!(expr.kind, HirExpressionKind::Conversion { .. })
                && !matches!(self.types.get(ty), Type::Error)
            {
                self.typed_conversions += 1;
            }
        }
        walk_expr(self, expr);
    }
}

/// Every one of the 56 cases listed from the `898992279c` Rust E0308 sweep prepares cleanly
/// without error or deprecated `@ radix` diagnostics, decodes through `load_sexp`, and carries
/// zero `Type::Error` expressions.
#[test]
fn all_56_e0308_cases_reach_the_rust_plugin_input_cleanly() {
    assert_eq!(E0308_OBSERVED_CASES.len(), 56);
    for case in E0308_OBSERVED_CASES {
        let unit = emit_and_load(case);
        let mut visitor = TypeHealthVisitor {
            types: &unit.types,
            error_typed: 0,
            never_handled: 0,
            typed_conversions: 0,
        };
        visitor.visit_program(&unit.artifact.hir);
        assert_eq!(
            visitor.error_typed, 0,
            "{case}: decoded HIR must carry no error-typed expressions"
        );
    }
}

/// Representative typed facts across the distinct constructs in the 56-case set survive the
/// `+++ sexp hir` round-trip into `radix_hir_fhir::loaded::LoadedUnit`:
/// - `keyword/cape/receptio.fab`: `Never`-typed `Handled` recovery arms (the diverging-body
///   handled-return shape behind the `898992279c` `Ok::<Infallible, _>` E0308 sweep);
/// - `kernel/optional-tensor-generic-param.fab` and `kernel/optional-tensor-generic-class.fab`:
///   optional tensor parameter and field types remain `Option<Tensor<..>>`;
/// - `conversio/d64-short-circuit-conversion/short-circuit-conversio.fab` and
///   `conversio/instans/instans.fab`: conversion expressions retain concrete target types;
/// - `identifier/latin-keyword-name.fab`: carries the `norma:console` provider unit cleanly.
#[test]
fn representative_e0308_type_facts_survive_the_rust_plugin_input() {
    let receptio = emit_and_load("keyword/cape/receptio.fab");
    let mut receptio_visitor = TypeHealthVisitor {
        types: &receptio.types,
        error_typed: 0,
        never_handled: 0,
        typed_conversions: 0,
    };
    receptio_visitor.visit_program(&receptio.artifact.hir);
    assert_eq!(receptio_visitor.error_typed, 0);
    assert!(
        receptio_visitor.never_handled >= 3,
        "receptio must preserve its Never-typed Handled recovery arms, got {}",
        receptio_visitor.never_handled
    );

    let opt_param = emit_and_load("kernel/optional-tensor-generic-param.fab");
    let has_optional_tensor_param = opt_param.artifact.hir.items.iter().any(|item| {
        let HirItemKind::Function(func) = &item.kind else {
            return false;
        };
        func.params.iter().any(|param| {
            matches!(
                opt_param.types.get(param.ty),
                Type::Option(inner) if matches!(opt_param.types.get(*inner), Type::Tensor(..))
            )
        })
    });
    assert!(
        has_optional_tensor_param,
        "optional-tensor-generic-param must preserve its Option<Tensor<..>> parameter type"
    );

    let opt_class = emit_and_load("kernel/optional-tensor-generic-class.fab");
    let has_optional_tensor_field = opt_class.artifact.hir.items.iter().any(|item| {
        let HirItemKind::Struct(def) = &item.kind else {
            return false;
        };
        def.fields.iter().any(|field| {
            let is_tensor = match opt_class.types.get(field.ty) {
                Type::Tensor(..) => field.sponte,
                Type::Option(inner) => matches!(opt_class.types.get(*inner), Type::Tensor(..)),
                _ => false,
            };
            is_tensor
        })
    });
    assert!(
        has_optional_tensor_field,
        "optional-tensor-generic-class must preserve its voluntary/optional tensor field"
    );

    for case in [
        "conversio/d64-short-circuit-conversion/short-circuit-conversio.fab",
        "conversio/instans/instans.fab",
    ] {
        let unit = emit_and_load(case);
        let mut visitor = TypeHealthVisitor {
            types: &unit.types,
            error_typed: 0,
            never_handled: 0,
            typed_conversions: 0,
        };
        visitor.visit_program(&unit.artifact.hir);
        assert_eq!(visitor.error_typed, 0, "{case}: zero error-typed exprs");
        assert!(
            visitor.typed_conversions > 0,
            "{case}: must preserve typed conversion expressions"
        );
    }

    let latin_kw = emit_and_load("identifier/latin-keyword-name.fab");
    assert!(
        latin_kw.provider_units.contains_key("norma:console"),
        "latin-keyword-name must carry the norma:console provider unit"
    );
}
