//! tc1: aliases of read-only (`de`) places carry the read-only access.
//!
//! Unmarked binds alias (design note), so mutation through an alias of a `de`
//! parameter is rejected exactly like direct mutation, for plain genus binds
//! and contract-typed binds alike.

const PRELUDE: &str = r"
implendum Crescens {
    functio cresce(signatus per) → vacuum
    functio adde(varia signatus k) → vacuum
    functio mensura() → signatus
}
genus Quadratum implet Crescens {
    varia signatus latus
    functio cresce(signatus per) → vacuum { ego.latus ← ego.latus + per }
    functio adde(varia signatus k) → vacuum { ego.latus ← ego.latus + k }
    functio mensura() → signatus { redde ego.latus * ego.latus }
}
genus Punctum { varia signatus x }
incipit { }
";

use radix_diagnostics::DiagnosticId;

fn latin_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

fn error_ids(body: &str) -> Vec<Option<DiagnosticId>> {
    let source = format!("{PRELUDE}\n{body}\n");
    let lex = radix_lexer::lex_with_locale_pack(&source, &latin_pack());
    let mut parsed = radix_parser::parse(lex);
    assert!(parsed.success(), "parse: {:?}", parsed.errors);
    let program = parsed.program.take().expect("program");
    let config = crate::PassConfig::base();
    let result = crate::analyze(&program, &config, &mut parsed.interner);
    result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .map(|err| err.diagnostic_id)
        .collect()
}

fn assert_rejected(body: &str) {
    let found = error_ids(body);
    assert!(
        found.contains(&Some(DiagnosticId::AssignToFromParameter)),
        "{found:?}"
    );
}

fn assert_accepted(body: &str) {
    let found = error_ids(body);
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn plain_record_alias_of_reference_param_rejects_field_write() {
    assert_rejected("functio f(de Punctum q) → vacuum { sit Punctum b ← q\n b.x ← 5 }");
}

#[test]
fn contract_alias_of_reference_param_rejects_mutating_method() {
    assert_rejected("functio f(de Quadratum q) → vacuum { sit Crescens c ← q\n c.cresce(1) }");
}

#[test]
fn direct_mutation_of_reference_param_still_rejected() {
    assert_rejected("functio f(de Quadratum q) → vacuum { q.cresce(1) }");
}

#[test]
fn contract_alias_of_reference_param_allows_non_mutating_call() {
    assert_accepted(
        "functio f(de Quadratum q) → signatus { sit Crescens c ← q\n redde c.mensura() }",
    );
}

#[test]
fn constant_contract_alias_of_reference_param_rejects_mut_param_call() {
    assert_rejected(
        "functio f(de Quadratum q) → signatus { sit Crescens c ← q\n varia signatus k ← 1\n c.adde(k)\n redde 1 }",
    );
}

#[test]
fn contract_alias_of_mutable_local_still_mutates() {
    assert_accepted(
        "functio f() → vacuum { varia Quadratum q ← Quadratum { latus = 1 }\n sit Crescens c ← q\n c.cresce(1) }",
    );
}

#[test]
fn list_alias_of_reference_param_rejects_mutating_method() {
    assert_rejected(
        "functio f(de lista<signatus> xs) → vacuum { sit lista<signatus> ys ← xs\n ys.appende(9) }",
    );
}

#[test]
fn list_alias_of_reference_param_rejects_element_write() {
    assert_rejected(
        "functio f(de lista<signatus> xs) → vacuum { sit lista<signatus> ys ← xs\n ys[0] ← 1 }",
    );
}

#[test]
fn map_alias_of_reference_param_rejects_mutating_method() {
    assert_rejected(
        "functio f(de tabula<textus, signatus> m) → vacuum { sit tabula<textus, signatus> n ← m\n n.pone(\"a\", 1) }",
    );
}

#[test]
fn nested_collection_field_alias_of_reference_param_rejects_mutating_method() {
    assert_rejected(
        "genus Cont { varia lista<signatus> items }\nfunctio f(de Cont q) → vacuum { sit lista<signatus> ls ← q.items\n ls.appende(1) }",
    );
}

#[test]
fn list_alias_of_reference_param_allows_reads() {
    assert_accepted(
        "functio f(de lista<signatus> xs) → signatus { sit lista<signatus> ys ← xs\n redde ys.longitudo() }",
    );
}

#[test]
fn list_alias_of_mutable_local_still_mutates() {
    assert_accepted(
        "functio f() → vacuum { varia lista<signatus> xs ← [1]\n varia lista<signatus> ys ← xs\n ys.appende(9) }",
    );
}
