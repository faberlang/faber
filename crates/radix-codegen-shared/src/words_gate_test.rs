use super::reject_words_type;
use radix_target::Target;
use radix_types::{IndexExpr, TypeTable};

#[test]
fn empty_table_passes_every_target() {
    let types = TypeTable::new();
    assert!(reject_words_type(&types, Target::HirFaber).is_ok());
    assert!(reject_words_type(&types, Target::HirRust).is_ok());
    assert!(reject_words_type(&types, Target::MirClif).is_ok());
}

#[test]
fn authored_words_admitted_on_faber_rust_and_clif_and_rejected_elsewhere() {
    let mut types = TypeTable::new();
    let count = types.intern_index(IndexExpr::Literal(4));
    let _w4 = types.words(count);

    assert!(reject_words_type(&types, Target::HirFaber).is_ok());
    assert!(reject_words_type(&types, Target::HirRust).is_ok());
    assert!(reject_words_type(&types, Target::MirClif).is_ok());

    for target in [
        Target::HirC,
        Target::HirGo,
        Target::HirTypeScript,
        Target::MirStepper,
        Target::HirFhir,
    ] {
        let err = reject_words_type(&types, target).expect_err("target must reject words");
        assert!(err.args.iter().any(|arg| {
            arg.name == "issue" && arg.value == "words_type_unsupported_on_target_not_yet"
        }));
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == "w4")
        );
    }
}
