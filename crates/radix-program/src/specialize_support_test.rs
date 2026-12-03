//! Post-specialization widening on the package path: the helper-demand filter runs here too, so a
//! proven helper called plainly from the entry is host code even when the package path's gates
//! re-run widening for freshly materialized numeric instances.

use std::collections::BTreeMap;

use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};
use radix_module::hir::visit::HirVisitor;
use radix_module::hir::{HirExpression, HirExpressionKind, HirItemKind};
use radix_module::semantic::passes::air_specialize::AirSpecializationReport;
use radix_types::DeviceMode;

use super::run_numeric_concrete_gates;

#[test]
fn a_host_only_proven_helper_widens_on_the_package_path() {
    let source = "functio catena(f32 a, f32 b) → f32 {\n    redde a + b - a\n}\n\n\
        incipit {\n    sit f32 a ← 16777216.0 + 0.0\n    sit f32 unus ← 1.0 + 0.0\n    \
        nota catena(a, unus)\n}\n";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    let mut analysis = analyze_source(
        &session,
        "specialize.fab",
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                namespace_exports: BTreeMap::new(),
                file_interfaces: BTreeMap::new(),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("analysis must succeed");
    let mut errors = Vec::new();
    run_numeric_concrete_gates(
        std::path::Path::new("specialize.fab"),
        &mut analysis,
        &AirSpecializationReport::default(),
        DeviceMode::Explicit,
        false,
        None,
        &mut errors,
    );
    assert!(
        errors.is_empty(),
        "gates must not reject the module: {errors:?}"
    );
    let (def_id, function) = analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function)
                if analysis.interner.resolve(function.name) == "catena" =>
            {
                Some((item.def_id, function.as_ref()))
            }
            _ => None,
        })
        .expect("helper survives the gates");
    assert!(
        analysis
            .kernel_eligibility
            .eligible_helpers()
            .contains(&def_id),
        "the helper must be proven eligible, or widening would skip it for the wrong reason"
    );
    #[derive(Default)]
    struct Counts {
        f64_binary: usize,
        f32_stores: usize,
    }
    struct Count<'a> {
        types: &'a radix_module::semantic::TypeTable,
        counts: Counts,
    }
    impl HirVisitor for Count<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Binary(..) => {
                    if expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                        == Some(radix_types::NumericWidth::F64)
                    {
                        self.counts.f64_binary += 1;
                    }
                }
                HirExpressionKind::Conversion { .. } => {
                    if expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                        == Some(radix_types::NumericWidth::F32)
                    {
                        self.counts.f32_stores += 1;
                    }
                }
                _ => {}
            }
            radix_module::hir::visit::walk_expr(self, expr);
        }
    }
    let mut count = Count {
        types: &analysis.types,
        counts: Counts::default(),
    };
    count.visit_function(function);
    assert_eq!(count.counts.f64_binary, 2, "both + and - compute in f64");
    assert_eq!(count.counts.f32_stores, 1, "single rounding store to f32");
}
