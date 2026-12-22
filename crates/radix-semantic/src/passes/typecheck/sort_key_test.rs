//! Typecheck probes for the `ordina` key selector (design note) and the retired keyed
//! `ordinata(key)` copy form.

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(result: &crate::SemanticResult) {
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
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

const PERSONA: &str = r"
genus Persona {
    varia textus nomen
    varia signatus aetas
    varia bivalens activa
}

";

fn with_persona(body: &str) -> String {
    format!(
        "{PERSONA}\nincipit {{\n    sit lista<Persona> ps ← [Persona {{ nomen = \"b\", aetas = 2, activa = verum }}]\n{body}\n}}\n"
    )
}

#[test]
fn ordering_text_key_is_retired_by_name() {
    rejects_with_id(
        &compile(&with_persona(
            "    sit lista<Persona> o ← ps.ordinata(functio (Persona p) ∴ p.nomen)\n    nota o.longitudo()",
        )),
        DiagnosticId::SortedKeyRetired,
    );
}

#[test]
fn ordering_numeric_key_is_retired_by_name() {
    rejects_with_id(
        &compile(&with_persona(
            "    sit lista<Persona> o ← ps.ordinata(functio (Persona p) ∴ p.aetas)\n    nota o.longitudo()",
        )),
        DiagnosticId::SortedKeyRetired,
    );
}

#[test]
fn ordering_key_retirement_is_the_only_diagnostic() {
    let result = compile(&with_persona(
        "    sit lista<Persona> o ← ps.ordinata(functio (Persona p) ∴ p.aetas)\n    sit signatus ? ← o.longitudo()",
    ));
    assert_eq!(
        result.diagnostics.len(),
        1,
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn sort_key_sorts_mutable_receiver_in_place() {
    accepts(&compile(&with_persona(
        "    varia lista<Persona> m ← copy ps\n    m.ordina(functio (Persona p) ∴ p.nomen)\n    nota m.longitudo()",
    )));
}

#[test]
fn sort_record_key_rejects() {
    rejects_with_id(
        &compile(&with_persona(
            "    varia lista<Persona> m ← copy ps\n    m.ordina(functio (Persona p) ∴ p)\n    nota m.longitudo()",
        )),
        DiagnosticId::OrdinaKeyNotOrdered,
    );
}

#[test]
fn nested_list_sort_and_sorted_without_key_are_refused_by_name() {
    rejects_with_id(
        &compile(
            "incipit {\n    varia lista<lista<signatus>> xss ← [[2, 1], [1]]\n    xss.ordina()\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(
            "incipit {\n    sit lista<lista<signatus>> xss ← [[2, 1], [1]]\n    sit lista<lista<signatus>> o ← xss.ordinata()\n    nota o.longitudo()\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(&with_persona(
            "    varia lista<Persona> m ← copy ps\n    m.ordina()",
        )),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(&with_persona(
            "    sit lista<Persona> o ← ps.ordinata()\n    nota o.longitudo()",
        )),
        DiagnosticId::SortSourceUnordered,
    );
}

#[test]
fn orderable_list_sort_and_sorted_still_accept() {
    accepts(&compile(
        "incipit {\n    varia lista<signatus> xs ← [3, 1, 2]\n    xs.ordina()\n    sit lista<signatus> ys ← xs.ordinata()\n    varia lista<textus> ts ← [\"b\", \"a\"]\n    ts.ordina()\n    sit lista<textus> us ← ts.ordinata()\n    nota ys.longitudo()\n    nota us.longitudo()\n}\n",
    ));
}

#[test]
fn optional_element_list_sort_reaches_the_backends() {
    accepts(&compile(
        "incipit {\n    varia lista<signatus ∪ nihil> xs ← [nulla, 3]\n    xs.ordina()\n    sit lista<signatus ∪ nihil> ys ← xs.ordinata()\n    nota ys.longitudo()\n}\n",
    ));
}

#[test]
fn generic_type_param_list_sort_and_sorted_accept_while_nested_param_rejects() {
    accepts(&compile(
        "functio sort_generic<K>(varia lista<K> xs) → lista<K> {\n    xs.ordina()\n    redde xs.ordinata()\n}\n",
    ));
    rejects_with_id(
        &compile(
            "functio sort_nested_generic<K>(varia lista<lista<K>> xss) → vacuum {\n    xss.ordina()\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(
            "functio sorted_nested_generic<K>(lista<lista<K>> xss) → lista<lista<K>> {\n    redde xss.ordinata()\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
}
