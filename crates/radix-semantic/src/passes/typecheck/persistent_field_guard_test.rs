//! A diverging guard narrows an immutable field of an immutable binding for
//! the rest of the enclosing block (operator ruling, option b): `si g.nomen
//! est nihil { <leave> }`, `requirit g.nomen non est nihil iace …` and `reice
//! g.nomen est nihil iace …` all leave `g.nomen` non-optional afterwards.
//! Read-only intrinsics preserve the fact; arbitrary/mutating calls, stores
//! into the root, loops whose bodies can write, and enclosing block exit end
//! it. Mutable roots and `varia` fields stay rejected; a guard that can fall
//! through narrows nothing after it.
//!
//! Fixtures use the latin spellings; the unit-test harness compiles bare
//! source without the en-locale lex pack.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

fn genus() -> String {
    "genus G {\n    sit textus ∪ nihil nomen\n}\n\n".to_string()
}

fn genus_with_two_fields() -> String {
    "genus G {\n    sit textus ∪ nihil nomen\n    sit textus signum\n}\n\n".to_string()
}

fn genus_with_path() -> String {
    "genus Interior {\n    sit textus ∪ nihil vis\n}\n\ngenus G {\n    sit Interior intus\n}\n\n"
        .to_string()
}

#[test]
fn return_guard_narrows_immutable_field() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn ergo_return_guard_narrows_immutable_field() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus {{\n    si g.nomen ⊨ nihil ergo redde 0\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn throw_guard_narrows_immutable_field() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus ⇥ textus {{\n    si g.nomen ⊨ nihil {{\n        iace \"nihil\"\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn require_guard_narrows_immutable_field() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus ⇥ textus {{\n    requirit g.nomen ⊭ nihil iace \"nihil\"\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn reject_guard_narrows_immutable_field() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus ⇥ textus {{\n    reice g.nomen ⊨ nihil iace \"nihil\"\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn continue_guard_narrows_immutable_field_in_loop_body() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g, lista<textus> xs) → signatus {{\n    varia signatus total ← 0\n    itera ex xs sit x {{\n        si g.nomen ⊨ nihil {{ perge }}\n        total ← total + g.nomen.longitudo()\n    }}\n    redde total\n}}",
        genus()
    ));
}

#[test]
fn diverging_or_guard_narrows_the_immutable_field_for_the_rest() {
    // `si a aut g.nomen est nihil { <leave> }`: the fallthrough proves both
    // disjuncts false, so `g.nomen` stays narrowed after the statement.
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g, bivalens a) → signatus {{\n    si a aut g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn null_equality_guard_narrows_immutable_field() {
    // `si g.nomen ≡ nulla { <leave> }` is the null probe spelled as value
    // equality: its fallthrough arms the same persistent field fact.
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus {{\n    si g.nomen ≡ nulla {{\n        redde 0\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn nested_field_path_guard_narrows_the_leaf() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus {{\n    si g.intus.vis ⊨ nihil {{\n        redde 0\n    }}\n\n    redde g.intus.vis.longitudo()\n}}",
        genus_with_path()
    ));
}

#[test]
fn guard_that_can_fall_through_does_not_narrow_immutable_field() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus {{\n    varia signatus n ← 0\n\n    si g.nomen ⊨ nihil {{ n ← 1 }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn positive_guard_fallthrough_does_not_narrow() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus {{\n    si g.nomen ⊭ nihil {{\n        redde g.nomen.longitudo()\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn mutable_field_stays_rejected_after_guard() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "genus G {{\n    varia textus ∪ nihil nomen\n}}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn mutable_root_stays_rejected_after_guard() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus {{\n    varia G p ← copy g\n\n    si p.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    redde p.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn closure_body_does_not_inherit_the_guarded_fact() {
    // The closure runs when it is called, which may be after a call that ends
    // the fact, so its body is checked without the guarded narrowing.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    sit () → signatus h ← functio () → signatus {{\n        redde g.nomen.longitudo()\n    }}\n\n    redde h()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn call_between_guard_and_read_ends_narrowing() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{\n    redde 1\n}}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    varia signatus n ← occupata()\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn read_only_call_between_guard_and_read_keeps_narrowing() {
    // prior work: read-only intrinsics cannot mutate an immutable field path,
    // so persistent immutable-field narrowings survive across them.
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    varia signatus n ← g.signum.longitudo()\n\n    redde g.nomen.longitudo() + n\n}}",
        genus_with_two_fields()
    ));
}

#[test]
fn mutating_intrinsic_between_guard_and_read_ends_narrowing() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g, varia lista<signatus> xs) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    xs.appende(1)\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn field_store_into_root_ends_narrowing() {
    // The store itself is refused (`sit` field); the invalidation still runs,
    // so the later read loses the guarded narrowing.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    g.nomen ← nulla\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn loop_body_call_ends_narrowing() {
    // The body can write before the next iteration reads the fact, so the
    // loop entry ends it; a read after the loop no longer narrows.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{\n    redde 1\n}}\n\nfunctio f(G g, lista<signatus> xs) → signatus {{\n    varia signatus total ← 0\n\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    itera ex xs sit x {{\n        total ← occupata()\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn loop_body_without_calls_keeps_narrowing() {
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g, lista<signatus> xs) → signatus {{\n    varia signatus total ← 0\n\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    itera ex xs sit x {{\n        total ← total + x\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn block_exit_ends_the_guarded_fact() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g, bivalens c) → signatus {{\n    si c {{\n        si g.nomen ⊨ nihil {{\n            redde 0\n        }}\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn caught_throw_guard_mirrors_the_binding_rule() {
    // A `cape` that itself leaves keeps the fallthrough post-dominated, so the
    // guarded field fact stays armed for the continuation, exactly as the
    // binding fact does on the same `block_diverges` decision.
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g) → signatus ⇥ textus {{\n    si g.nomen ⊨ nihil {{\n        iace \"nihil\"\n    }} cape e {{\n        redde 0\n    }}\n\n    redde g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn call_in_the_else_branch_ends_narrowing() {
    // The else edge proves the field non-none, but a call inside that branch
    // ends the fact for the continuation: the branch-exit cleanup must not
    // resurrect an armed fact the branch body killed.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{\n    redde 1\n}}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }} secus {{\n        varia signatus n ← occupata()\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn call_in_a_nested_block_ends_narrowing() {
    // A call inside an ordinary nested block ends the fact for the code after
    // that block: an armed fact killed inside stays dead at block exit.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{\n    redde 1\n}}\n\nfunctio f(G g, bivalens c) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    si c {{\n        varia signatus n ← occupata()\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn call_in_a_do_block_ends_narrowing() {
    // A `fac` block statement goes through the ordinary block checker: a call
    // inside it ends the armed fact for the code after the block, so the
    // block-exit cleanup must keep kills made inside.
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{\n    redde 1\n}}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }}\n\n    fac {{\n        varia signatus n ← occupata()\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn imported_struct_let_field_guard_narrows_after_return() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceStructExport, InterfaceStructField,
        InterfaceTypeSnapshot,
    };
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Box".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Box".to_owned(),
            params: Vec::new(),
            fields: vec![InterfaceStructField {
                name: "nomen".to_owned(),
                ty: InterfaceTypeSnapshot::Option(Box::new(InterfaceTypeSnapshot::Primitive(
                    crate::Primitive::String,
                ))),
                optional: false,
                required: true,
                default: None,
                modifier: Some(radix_syntax::FieldModifier::Let),
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    let public_box = |key: &str| {
        (
            key.to_owned(),
            BTreeMap::from([(
                "Box".to_owned(),
                crate::passes::visibility_annotation::VisibilityTier::Public,
            )]),
        )
    };
    let fixture = crate::test_support::analyze_source_with_import_contract_la(
        concat!(
            "importa ex \"./box\" fixum Box\n",
            "functio f(Box b) → signatus {\n",
            "    si b.nomen ⊨ nihil {\n",
            "        redde 0\n",
            "    }\n",
            "\n",
            "    redde b.nomen.longitudo()\n",
            "}\n"
        ),
        BTreeMap::from([public_box("box"), public_box("./box")]),
        BTreeMap::from([("./box".to_owned(), interface)]),
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
}

#[test]
fn caught_throw_that_falls_through_does_not_narrow_field() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g) → signatus ⇥ textus {{\n    si g.nomen ⊨ nihil {{\n        iace \"nihil\"\n    }} cape e {{\n        varia signatus n ← 1\n    }}\n\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn call_in_else_ends_narrowing_inside_else() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → signatus {{ redde 1 }}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil {{\n        redde 0\n    }} secus {{\n        varia signatus n ← occupata()\n        redde g.nomen.longitudo()\n    }}\n    redde 0\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn call_after_probe_in_guard_does_not_arm_field_fact() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio occupata() → bivalens {{ redde falsum }}\n\nfunctio f(G g) → signatus {{\n    si g.nomen ⊨ nihil aut occupata() {{\n        redde 0\n    }}\n    redde g.nomen.longitudo()\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn read_only_call_in_loop_keeps_narrowing() {
    // prior work: a loop body whose only call is a read-only intrinsic does
    // not invalidate an immutable-field narrowing before the first iteration.
    test_support::assert_accepts_la(&format!(
        "{}functio f(G g, lista<signatus> xs) → signatus {{\n    si g.nomen ⊨ nihil {{ redde 0 }}\n    varia signatus total ← 0\n    itera ex xs sit x {{\n        total ← total + g.nomen.longitudo()\n    }}\n    redde total + g.nomen.longitudo()\n}}",
        genus()
    ));
}

#[test]
fn mutating_intrinsic_in_loop_ends_narrowing_before_first_iteration() {
    test_support::assert_rejects_with_id_la(
        &format!(
            "{}functio f(G g, varia lista<signatus> xs) → signatus {{\n    si g.nomen ⊨ nihil {{ redde 0 }}\n    itera ex xs sit x {{\n        varia signatus n ← g.nomen.longitudo()\n        xs.appende(x)\n    }}\n    redde 0\n}}",
            genus()
        ),
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}
