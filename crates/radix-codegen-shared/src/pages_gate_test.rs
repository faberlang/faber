use super::reject_pages_type;
use radix_target::Target;
use radix_types::{IndexExpr, TypeTable};

#[test]
fn empty_table_passes_every_target() {
    let types = TypeTable::new();
    assert!(reject_pages_type(&types, Target::HirFaber).is_ok());
    assert!(reject_pages_type(&types, Target::HirRust).is_ok());
    assert!(reject_pages_type(&types, Target::MirClif).is_ok());
}

#[test]
fn authored_pages_admitted_on_supported_targets_and_rejected_elsewhere() {
    let mut types = TypeTable::new();
    let count = types.intern_index(IndexExpr::Literal(4));
    let _p4 = types.pages(count);

    for target in [
        Target::HirFaber,
        Target::HirRust,
        Target::MirClif,
        Target::HirTypeScript,
        Target::HirPython,
    ] {
        assert!(reject_pages_type(&types, target).is_ok());
    }

    for target in [
        Target::HirC,
        Target::HirGo,
        Target::HirSwift,
        Target::MirWasm,
        Target::MirStepper,
        Target::HirFhir,
    ] {
        let err = reject_pages_type(&types, target).expect_err("target must reject pages");
        assert!(err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "pages_type_unsupported_on_target_not_yet"
        }));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "pages[4]")
        );
    }
}
