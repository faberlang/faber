//! Ledger admission is target-specific, even for unused interned types.

use radix_codegen_shared::reject_ledger_type;
use radix_target::Target;
use radix_types::{Primitive, Type, TypeTable};

#[test]
fn ordered_carrier_targets_admit_ledger_types() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    types.intern(Type::Ledger(text, number));
    for target in [Target::HirFaber, Target::MirStepper, Target::MirClif] {
        assert!(reject_ledger_type(&types, target).is_ok(), "{target:?}");
    }
}

#[test]
fn other_targets_keep_the_structured_ledger_refusal() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::Textus);
    let number = types.primitive(Primitive::Numerus);
    types.intern(Type::Ledger(text, number));
    for target in [
        Target::HirRust,
        Target::HirGo,
        Target::HirTypeScript,
        Target::HirSwift,
        Target::MirLlvm,
    ] {
        let error = reject_ledger_type(&types, target).expect_err("target lacks a ledger carrier");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "ledger_type_unsupported_on_target")
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == format!("{target:?}"))
        );
    }
}
