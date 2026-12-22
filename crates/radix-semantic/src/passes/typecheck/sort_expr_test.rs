//! Typecheck laws for the sort expression (prior work, rulings O1 to O5).

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id(result: &crate::SemanticResult, id: DiagnosticId) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?} ({}), got: {:?}",
        id.code(),
        result.diagnostics
    );
}

#[test]
fn sort_ref_on_a_list_or_a_set_is_refused_by_name() {
    rejects_with_id(
        &compile(
            "functio f(lista<signatus> xs) {\n    sit lista<signatus> a ← ordinata via ascendens de xs\n}\n",
        ),
        DiagnosticId::SortRefRequiresMap,
    );
    rejects_with_id(
        &compile(
            "functio f(copia<signatus> s) {\n    sit lista<signatus> a ← ordinata via ascendens de s\n}\n",
        ),
        DiagnosticId::SortRefRequiresMap,
    );
}

fn accepts(result: &crate::SemanticResult) {
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

const PERSONA: &str = "genus Persona {\n    varia textus nomen\n    varia signatus aetas\n}\n";

#[test]
fn sort_unordered_elements_and_keys_are_refused_by_name() {
    rejects_with_id(
        &compile(
            "functio f(lista<lista<signatus>> xs) {\n    sit lista<lista<signatus>> a ← ordinata via ascendens ex xs\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(
            "functio f(lista<iuncta<signatus, signatus>> xs) {\n    sit lista<iuncta<signatus, signatus>> a ← ordinata via ascendens ex xs\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(
            "functio f(lista<lista<signatus>> xs) {\n    sit lista<lista<signatus>> a ← ordinata via ascendens ex xs sit p {\n        redde p\n    }\n}\n",
        ),
        DiagnosticId::SortKeyUnordered,
    );
}

#[test]
fn sort_selector_accepts_bracket_tuple_keys_recursively() {
    accepts(&compile(&format!(
        "{PERSONA}\nfunctio f(lista<Persona> ps) → lista<Persona> {{\n    sit lista<Persona> a ← ordinata via ascendens ex ps sit p {{\n        redde [p.nomen, p.aetas]\n    }}\n    sit lista<Persona> b ← ordinata via descendens ex ps sit p {{\n        redde [[p.aetas, p.nomen], p.nomen]\n    }}\n    sit lista<Persona> c ← ordinata via ascendens ex ps sit p {{\n        redde [p.aetas]\n    }}\n    redde a\n}}\n"
    )));
}

#[test]
fn sort_selector_refuses_empty_struct_and_spread_tuple_keys() {
    for body in [
        "redde []",
        "redde [p]",
        "redde [[p.aetas, p]]",
        "redde [p.aetas, sparge ns]",
    ] {
        let source = format!(
            "{PERSONA}\nfunctio f(lista<Persona> ps, lista<signatus> ns) → lista<Persona> {{\n    sit lista<Persona> a ← ordinata via ascendens ex ps sit p {{\n        {body}\n    }}\n    redde a\n}}\n"
        );
        rejects_with_id(&compile(&source), DiagnosticId::SortKeyUnordered);
    }
}
