//! The Rust plugin receives these inf reference cases through portable HIR.
use super::{AnalysisSeams, analyze_package, preflight_external_emitter};
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral};
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{Config, LocalePackLoader};
use radix_module::locale::LocalePack;
use radix_module::services::emit_portable_hir_document_with_host_float_widen;
use radix_types::{Primitive, Type, TypeId};
use std::path::{Path, PathBuf};

fn locale(_: &Path, _: Option<&str>) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
        .map(Some)
        .map_err(|e| Box::new(Diagnostic::error(e.to_string())))
}
fn manifest(_: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}
fn resolver(config: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::new(config.library_home.as_ref().unwrap()))
}

#[derive(Default)]
struct Literals {
    big: bool,
    shift: bool,
}
impl HirVisitor for Literals {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::BigInt(value))
                if value.as_ref() == "18446744073709551616" =>
            {
                self.big = true
            }
            HirExpressionKind::Binary(HirBinOp::Shl, left, right)
                if matches!(left.kind, HirExpressionKind::Literal(HirLiteral::Int(2)))
                    && matches!(right.kind, HirExpressionKind::Literal(HirLiteral::Int(100))) =>
            {
                self.shift = true;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[test]
fn inf_reference_cases_reach_rust_plugin_input() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_locale_pack_loader(LocalePackLoader::new(|id| {
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(id))
                .map_err(|e| e.to_string())
        }))
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    let seams = AnalysisSeams {
        locale_loader: locale,
        manifest_validator: manifest,
        resolver_for_package: resolver,
    };
    for case in [
        "literal/numerus/hex-u64.fab",
        "method/sum/sum-widths.fab",
        "operator-group/conversion/conversio-lista-inf.fab",
        "operator-group/inf-conversio/inf-conversio.fab",
        "operator-group/inf-est/inf-est.fab",
        "operator-group/inf-json/inf-json.fab",
        "operator-group/inf-nul/inf-nul.fab",
        "operator-group/inf-valor/inf-valor.fab",
        "operator-group/range/ranged-sugar-inf.fab",
    ] {
        let path = root.join(case);
        let source = std::fs::read_to_string(&path).unwrap();
        let package =
            analyze_package(&config, &path, &seams).unwrap_or_else(|e| panic!("{case}: {e:?}"));
        assert!(
            preflight_external_emitter(&package, "rust", "faber-emit-rust").is_ok(),
            "{case}"
        );
        assert!(
            preflight_external_emitter(&package, "c", "faber-emit-c").is_err(),
            "{case}"
        );
        let output = emit_portable_hir_document_with_host_float_widen(
            &config.clone().without_locale_root(),
            &path.display().to_string(),
            &source,
            false,
        )
        .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        assert!(
            !output.diagnostics.iter().any(|d| d.is_error()
                || d.code == Some("E1765")
                || d.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)),
            "{case}: {:?}",
            output.diagnostics
        );
        let rest = output
            .text
            .split_once("+++ sexp hir")
            .expect("HIR section")
            .1;
        let body = rest
            .split_once('\n')
            .expect("HIR body")
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        let unit =
            radix_hir_fhir::loaded::load_sexp(body).unwrap_or_else(|e| panic!("{case}: {e:?}"));
        assert!((0..unit.types.type_count()).any(|i| matches!(unit.types.get(TypeId(i as u32)), Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded())), "{case}");
        let mut literals = Literals::default();
        literals.visit_program(&unit.artifact.hir);
        if case.contains("inf-valor") {
            assert!(literals.big, "{case}");
        }
        if case.contains("sum-widths") {
            assert!(literals.shift, "{case}: 2 ⇐ 100 must survive");
        }
    }
}
