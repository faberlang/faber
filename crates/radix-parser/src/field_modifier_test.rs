#![cfg(feature = "private-tests")]
//! Genus field modifiers (DECISIONS design note, design note).
//!
//! A `genus` field may lead with exactly one of `sit` (read-only per
//! instance), `varia` (writable per instance) or `fixum` (en `const`, the
//! type-level compile-time constant). The modifier is recorded on the field.
//! `fixum sit` and `fixum varia` (and any other pairing) are rejected. A
//! missing modifier is a named error (D5c tightening); `discretio` shared
//! fields keep today's form (fork F7 held). The retired `generis` (en
//! `static`) word is `static_member_retired`; a constant without `=` or with
//! the run-time arrow is named too.

use crate::ParseErrorKind;
use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, has_arg, parse_ok_la, parse_program_la,
    symbol_name,
};
use radix_syntax::{ClassMemberKind, FieldModifier, StmtKind};

fn field_modifiers(source: &str) -> Vec<Option<FieldModifier>> {
    let result = parse_ok_la(source);
    let program = result.program.expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class declaration");
    };
    class
        .members
        .iter()
        .filter_map(|member| match &member.kind {
            ClassMemberKind::Field(field) => Some(field.modifier),
            ClassMemberKind::ConstSize { .. } => None,
            ClassMemberKind::Method(_) => None,
        })
        .collect()
}

#[test]
fn field_records_each_modifier() {
    let modifiers = field_modifiers(
        "genus Punctum {\n    sit signatus x\n    varia signatus y\n    fixum signatus Z = 3\n}\n",
    );
    assert_eq!(
        modifiers,
        vec![
            Some(FieldModifier::Let),
            Some(FieldModifier::Mut),
            Some(FieldModifier::Const),
        ]
    );
}

#[test]
fn modifier_keeps_sponte_and_default() {
    let modifiers = field_modifiers(
        "genus Punctum {\n    varia signatus x sponte\n    sit textus nomen = \"a\"\n}\n",
    );
    assert_eq!(
        modifiers,
        vec![Some(FieldModifier::Mut), Some(FieldModifier::Let)]
    );
}

#[test]
fn fixum_with_another_modifier_is_rejected() {
    for source in [
        "genus Punctum {\n    fixum sit signatus Z = 3\n}\n",
        "genus Punctum {\n    fixum varia signatus Z = 3\n}\n",
        "genus Punctum {\n    sit varia signatus x\n}\n",
        "genus Punctum {\n    varia fixum signatus x = 1\n}\n",
    ] {
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Id(radix_diagnostics::DiagnosticId::FieldModifierRepeated),
        );
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Kind(ParseErrorKind::DeclarationInvalid),
        );
    }
}

#[test]
fn unmarked_genus_field_is_rejected() {
    for source in [
        "genus Punctum {\n    signatus x\n}\n",
        "genus Punctum {\n    varia signatus x\n    signatus y = 0\n}\n",
        "genus Punctum {\n    @ privata\n    textus nomen sponte\n}\n",
    ] {
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Id(radix_diagnostics::DiagnosticId::FieldModifierMissing),
        );
        assert_parse_error_matches_la(
            source,
            ParseExpectation::Kind(ParseErrorKind::DeclarationInvalid),
        );
    }
}

#[test]
fn discretio_shared_field_stays_unmarked() {
    // Fork F7 held: union shared fields keep today's form.
    let result = parse_ok_la(
        "discretio Forma {\n    @ publica\n    textus nomen\n    Circulus { signatus r }\n}\n",
    );
    assert!(result.program.is_some());
}

fn issue_count(source: &str, id: radix_diagnostics::DiagnosticId) -> usize {
    parse_program_la(source)
        .errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(id))
        .count()
}

#[test]
fn interface_assoc_size_declarations_preserve_names_and_methods() {
    let source =
        "implendum Forma { fixum magnitudo N functio lege() → signatus fixum magnitudo M }";
    let parsed = parse_ok_la(source);
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.sizes.len(), 2);
    assert_eq!(parsed.interner.resolve(interface.sizes[0].name.name), "N");
    assert_eq!(parsed.interner.resolve(interface.sizes[1].name.name), "M");
    assert_eq!(interface.methods.len(), 1);
    for size in &interface.sizes {
        let text = &source[size.span.start as usize..size.span.end as usize];
        assert!(text.starts_with("fixum magnitudo "), "{text}");
    }
}

#[test]
fn interface_assoc_size_retains_annotations_and_trivia() {
    let source = "implendum Forma {\n    # width\n    @ publica\n    fixum magnitudo N\n    functio lege()\n}";
    let parsed = parse_ok_la(source);
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.sizes.len(), 1);
    assert_eq!(interface.sizes[0].annotations.len(), 1);
    assert!(interface.sizes[0].leading_trivia.iter().any(|trivia| matches!(
        trivia,
        radix_syntax::Trivia::CommentLine(comment) if parsed.interner.resolve(comment.text) == " width"
    )));
    assert_eq!(interface.methods.len(), 1);
}

#[test]
fn interface_assoc_size_initializer_recovery_preserves_following_declaration() {
    let source = "implendum Forma { fixum magnitudo N = 3 fixum magnitudo M functio lege() }";
    let parsed = parse_program_la(source);
    assert_eq!(parsed.errors.len(), 1);
    assert!(crate::test_support::has_id(
        &parsed.errors[0],
        radix_diagnostics::DiagnosticId::InterfaceAssocSizeInitializer
    ));
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.sizes.len(), 2);
    assert_eq!(parsed.interner.resolve(interface.sizes[0].name.name), "N");
    assert_eq!(parsed.interner.resolve(interface.sizes[1].name.name), "M");
    assert_eq!(interface.methods.len(), 1);
}

#[test]
fn interface_assoc_size_initializer_is_refused() {
    let source = "implendum Forma { fixum magnitudo N = 3 functio lege() → signatus }";
    assert_eq!(
        issue_count(
            source,
            radix_diagnostics::DiagnosticId::InterfaceAssocSizeInitializer
        ),
        1
    );
    assert_eq!(parse_program_la(source).errors.len(), 1);
    let parsed = parse_program_la(source);
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.methods.len(), 1);
    // The refused row is still recorded so recovery keeps the declaration.
    assert_eq!(interface.sizes.len(), 1);
    assert_parse_error_matches_la(
        source,
        ParseExpectation::Kind(ParseErrorKind::DeclarationInvalid),
    );
    // A class constant remains governed by its own initializer rule.
    assert_eq!(
        issue_count(
            "genus Forma { fixum signatus N = 3 }",
            radix_diagnostics::DiagnosticId::InterfaceAssocSizeInitializer,
        ),
        0
    );
    assert!(
        parse_program_la("implendum Forma { functio lege() → signatus }")
            .errors
            .is_empty()
    );
}

#[test]
fn interface_assoc_size_rows_parse_bodyless() {
    let source =
        "implendum Forma { fixum magnitudo N fixum magnitudo M functio lege() → signatus }";
    let parsed = parse_program_la(source);
    assert!(parsed.errors.is_empty());
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.methods.len(), 1);
    let names: Vec<&str> = interface
        .sizes
        .iter()
        .map(|size| symbol_name(&parsed, size.name.name))
        .collect();
    assert_eq!(names, vec!["N", "M"]);
}

#[test]
fn interface_assoc_size_row_keeps_source_order_and_span() {
    // Rows keep source order and their own spans; an initializer is refused
    // while the row still parses, so a recovered row is not a silent loss.
    let source = "implendum Forma {\n    fixum magnitudo N\n    functio lege() → signatus\n}";
    let parsed = parse_program_la(source);
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.sizes.len(), 1);
    assert_eq!(symbol_name(&parsed, interface.sizes[0].name.name), "N");
    assert!(interface.sizes[0].span.start < interface.methods[0].span.start);
}

#[test]
fn const_member_without_initializer_is_named() {
    let source = "genus Punctum {\n    fixum signatus Z\n    varia signatus y\n}\n";
    assert_eq!(
        issue_count(
            source,
            radix_diagnostics::DiagnosticId::ConstMemberRequiresInitializer
        ),
        1
    );
    assert_eq!(parse_program_la(source).errors.len(), 1);
}

#[test]
fn const_member_with_the_run_time_arrow_is_named() {
    let source = "genus Punctum {\n    fixum signatus Z ← 3\n    varia signatus y\n}\n";
    assert_eq!(
        issue_count(
            source,
            radix_diagnostics::DiagnosticId::ConstMemberAssignInitializer
        ),
        1
    );
    assert_eq!(
        issue_count(
            source,
            radix_diagnostics::DiagnosticId::ConstMemberRequiresInitializer
        ),
        0
    );
    assert_eq!(parse_program_la(source).errors.len(), 1);
}

#[test]
fn retired_static_member_is_named_and_read_as_the_constant() {
    let source = "genus Punctum {\n    generis signatus Z = 3\n    varia signatus y\n}\n";
    let result = parse_program_la(source);
    assert_eq!(
        issue_count(source, radix_diagnostics::DiagnosticId::StaticMemberRetired),
        1
    );
    assert!(
        result.errors.iter().any(|err| crate::test_support::has_id(
            err,
            radix_diagnostics::DiagnosticId::StaticMemberRetired
        ) && has_arg(err, "keyword", "generis")),
        "{:?}",
        result.errors
    );
    // Read as the constant: no further complaint about the member itself.
    assert_eq!(result.errors.len(), 1, "{:?}", result.errors);
    let program = result.program.expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class declaration");
    };
    let ClassMemberKind::Field(field) = &class.members[0].kind else {
        panic!("expected a field");
    };
    assert_eq!(field.modifier, Some(FieldModifier::Const));
}

#[test]
fn const_member_with_a_default_expression_is_accepted() {
    let _ = parse_ok_la("genus Punctum {\n    fixum signatus Z = 3 * 4\n    varia signatus y\n}\n");
}

#[test]
fn sponte_on_generic_typed_fields_is_accepted() {
    let result = parse_ok_la(
        "genus Box<T> {\n    varia T val sponte\n    varia lista<T> items sponte\n    sit Box<T> next sponte\n}\n",
    );
    let program = result.program.expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class declaration");
    };
    let sponte_flags: Vec<bool> = class
        .members
        .iter()
        .filter_map(|member| match &member.kind {
            ClassMemberKind::Field(field) => Some(field.sponte),
            ClassMemberKind::ConstSize { .. } => None,
            ClassMemberKind::Method(_) => None,
        })
        .collect();
    assert_eq!(sponte_flags, vec![true, true, true]);
}

#[test]
fn interface_assoc_size_arrow_initializer_is_refused() {
    let source = "implendum Forma { fixum magnitudo N ← 3 functio lege() → signatus }";
    let parsed = parse_program_la(source);
    assert_eq!(
        issue_count(
            source,
            radix_diagnostics::DiagnosticId::InterfaceAssocSizeInitializer
        ),
        1
    );
    assert_eq!(parsed.errors.len(), 1);
    let StmtKind::Interface(interface) = &parsed.program.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected interface");
    };
    assert_eq!(interface.methods.len(), 1);
    // The refused row is still recorded so recovery keeps the declaration.
    assert_eq!(interface.sizes.len(), 1);
}

#[test]
fn class_const_size_supply_parses_literal_and_forwarded_initializers() {
    let source = "genus Tabula<magnitudo M> implet Forma {\n    fixum magnitudo N = M\n    varia signatus pondus\n}\n\ngenus Arca implet Forma {\n    fixum magnitudo CAP = 8\n}";
    let parsed = parse_ok_la(source);
    let StmtKind::Class(tabula) = &parsed.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected class");
    };
    let ClassMemberKind::ConstSize { name, init } = &tabula.members[0].kind else {
        panic!(
            "expected const size supply, got {:?}",
            tabula.members[0].kind
        );
    };
    assert_eq!(parsed.interner.resolve(name.name), "N");
    assert!(init.is_some());
    let StmtKind::Class(arca) = &parsed.program.as_ref().unwrap().statements[1].kind else {
        panic!("expected second class");
    };
    let ClassMemberKind::ConstSize { name, .. } = &arca.members[0].kind else {
        panic!("expected const size supply");
    };
    assert_eq!(parsed.interner.resolve(name.name), "CAP");
}

#[test]
fn class_const_size_supply_requires_an_equal_initializer() {
    let missing = "genus Tabula implet Forma {\n    fixum magnitudo N\n}";
    assert_eq!(
        issue_count(
            missing,
            radix_diagnostics::DiagnosticId::ConstMemberRequiresInitializer
        ),
        1
    );
    let arrow = "genus Tabula implet Forma {\n    fixum magnitudo N ← 3\n}";
    assert_eq!(
        issue_count(
            arrow,
            radix_diagnostics::DiagnosticId::ConstMemberAssignInitializer
        ),
        1
    );
    // An ordinary const field keeps its own diagnostics: the size form does
    // not claim `fixum signatus CAP = 1`.
    let plain = "genus Arca {\n    fixum signatus CAP = 1\n}";
    assert_eq!(
        issue_count(
            plain,
            radix_diagnostics::DiagnosticId::ConstMemberRequiresInitializer
        ),
        0
    );
}

#[test]
fn colon_typed_params_and_fields_diagnose_and_recover() {
    let params_src =
        "functio saluta(nomen: textus, altus: bivalens) → textus {\n    redde nomen\n}";
    let parsed = parse_program_la(params_src);
    let ids: Vec<_> = parsed
        .errors
        .iter()
        .filter_map(|e| e.diagnostic_id)
        .collect();
    assert_eq!(
        ids,
        vec![
            radix_diagnostics::DiagnosticId::ParameterNameColonType,
            radix_diagnostics::DiagnosticId::ParameterNameColonType,
        ]
    );
    assert!(parsed.program.is_some());

    let field_src = "genus Punctum {\n    sit x: signatus\n}";
    let parsed_field = parse_program_la(field_src);
    let field_ids: Vec<_> = parsed_field
        .errors
        .iter()
        .filter_map(|e| e.diagnostic_id)
        .collect();
    assert_eq!(
        field_ids,
        vec![radix_diagnostics::DiagnosticId::ParameterNameColonType]
    );
}

/// The corpus fixture `colon-field-separator/genus-field-colon-init-rejected` marks its field, so
/// the refusal is the colon after the name: nothing else is reported, the `:` is blamed, and
/// the same field with `=` is a default.
#[test]
fn marked_field_with_colon_initializer_is_refused_at_the_colon() {
    let source = include_str!(
        "../../../corpus/behavior/colon-field-separator/genus-field-colon-init-rejected/main.fab"
    )
    .split_once("+++ faber\n")
    .unwrap()
    .1;
    let parsed = parse_program_la(source);
    let ids: Vec<_> = parsed
        .errors
        .iter()
        .filter_map(|err| err.diagnostic_id)
        .collect();
    assert_eq!(ids, vec![radix_diagnostics::DiagnosticId::ExpectedTypeName]);
    assert_eq!(
        parsed.errors[0].span,
        crate::test_support::span_for(source, ":"),
        "the colon is the refused token"
    );
    assert!(
        parse_program_la(&source.replace(':', "="))
            .errors
            .is_empty(),
        "the same field with `=` is an accepted default"
    );
}

#[test]
fn non_const_field_arrow_default_diagnoses_and_recovers() {
    let source = "genus Cursor {\n    varia signatus pos ← 0\n    sit textus src\n}";
    let parsed = parse_program_la(source);
    let ids: Vec<_> = parsed
        .errors
        .iter()
        .filter_map(|e| e.diagnostic_id)
        .collect();
    assert_eq!(
        ids,
        vec![radix_diagnostics::DiagnosticId::FieldDefaultAssignInitializer]
    );
}

#[test]
fn repeated_let_or_mut_in_case_bindings_diagnoses_and_recovers() {
    let source = "discerne expr {\n    casu Add sit l, sit r {\n        redde l\n    }\n    casu Sub varia a, varia b {\n        redde a\n    }\n}";
    let parsed = parse_program_la(source);
    let ids: Vec<_> = parsed
        .errors
        .iter()
        .filter_map(|e| e.diagnostic_id)
        .collect();
    assert_eq!(
        ids,
        vec![
            radix_diagnostics::DiagnosticId::PatternBinderRepeatedIntroducer,
            radix_diagnostics::DiagnosticId::PatternBinderRepeatedIntroducer,
        ]
    );
    assert!(parsed.program.is_some());
}
