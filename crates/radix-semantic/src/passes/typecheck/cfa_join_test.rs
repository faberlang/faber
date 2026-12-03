//! N3 red-first pins for cross-statement flow facts and the ruled join.
//!
//! These fixtures exercise the public typechecker seam rather than the
//! assignment funnel: facts are expected to be selected before ordinary
//! binding lookup and then consumed by the existing access/type checks.

use crate::test_support;

fn nominal_union() -> &'static str {
    "genus Errata {\n    varia textus nuntius\n}\n\ngenus Bonum {\n    varia textus fructus\n}\n\n"
}

fn three_nominal_union() -> &'static str {
    "genus Errata {\n    varia textus nuntius\n}\n\ngenus Medius {\n    varia textus proprium\n}\n\ngenus Tertius {\n    varia textus clausum\n}\n\n"
}

#[test]
fn early_return_eliminates_the_tested_member_for_later_statements() {
    let source = format!(
        "{decls}functio f(Errata ∪ Bonum r) → textus {{\n\
             si r est Errata {{ redde r.nuntius }}\n\
             redde r.fructus\n\
         }}",
        decls = nominal_union(),
    );
    test_support::assert_accepts_la(&source);
}

#[test]
fn diverging_edge_does_not_block_the_surviving_else_fact() {
    let source = format!(
        "{decls}functio f(Errata ∪ Bonum r) → textus {{\n\
             si r est Errata {{ redde r.nuntius }} secus {{ nota \"bonum\" }}\n\
             redde r.fructus\n\
         }}",
        decls = nominal_union(),
    );
    test_support::assert_accepts_la(&source);
}

#[test]
fn branch_specific_facts_drop_at_a_normal_join() {
    let source = format!(
        "{decls}functio f(Errata ∪ Bonum r, bivalens c) → textus {{\n\
             si c {{ adfirma r est Errata }} secus {{ adfirma r est Bonum }}\n\
             redde r.nuntius\n\
         }}",
        decls = nominal_union(),
    );
    test_support::assert_rejects_with_id_la(
        &source,
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn member_subset_intersection_keeps_a_fact_common_to_both_edges() {
    let source = format!(
        "{decls}functio f(Errata ∪ Medius ∪ Tertius r, bivalens c) → textus {{\n\
             si c {{ adfirma r non est Errata }} secus {{ adfirma r non est Tertius }}\n\
             redde r.proprium\n\
         }}",
        decls = three_nominal_union(),
    );
    test_support::assert_accepts_la(&source);
}

#[test]
fn an_assigned_edge_kills_the_fact_an_untouched_edge_retains() {
    // The then edge stores `r`, so the join must reset the binding to its
    // recorded base even though the else edge still carries the incoming
    // `Errata` fact: the kill dominates the narrowing gate.
    let source = format!(
        "{decls}functio f(Errata ∪ Bonum r, bivalens c) → textus {{\n\
             adfirma r est Errata\n\
             si c {{ r ← Bonum {{ fructus = \"y\" }} }} secus {{ nota \"t\" }}\n\
             redde r.nuntius\n\
         }}",
        decls = nominal_union(),
    );
    test_support::assert_rejects_with_id_la(
        &source,
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}
