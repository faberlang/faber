//! Lower the authored float type marker into the HIR float constraint.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_hir::{HirItemKind, HirTypeParamConstraint};
use radix_syntax::GenericParamKind;

#[test]
fn float_marker_lowers_to_float_constraint_without_changing_parameter_kind() {
    let mut config = PassConfig::base();
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let corpus = include_str!("../../../../corpus/reference/concept/float-param/float-param.fab");
    let source = corpus
        .split_once("+++ faber\n")
        .expect("corpus Faber section")
        .1
        .split_once("\n+++ text stdout")
        .expect("corpus stdout section")
        .0;
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function HIR item");
    };
    assert_eq!(function.type_params[0].kind, GenericParamKind::Typus);
    assert_eq!(
        function.type_params[0].constraint,
        HirTypeParamConstraint::Float
    );
}
