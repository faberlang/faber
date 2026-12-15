//! A bare sort or reduce expression is never a loop source (operator ruling
//! 2026-10-10, prior work): `PARSE030 itera_source_sort_reduce_unbound`.
//! Bind the value to a name first; a parenthesised expression stays a source.

use crate::test_support::{parse_ok_la, parse_program_la};

const ID: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::ForLoopSourceSortReduceUnbound;

fn refused(source: &str) -> usize {
    parse_program_la(source)
        .errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(ID))
        .count()
}

#[test]
fn bare_reduce_loop_source_is_refused_with_a_named_issue() {
    assert_eq!(
        refused(
            "functio t(tensor<numerus, [4]> xs) { itera ex reducta via summa ex xs sit x { nota x } }"
        ),
        1
    );
}

#[test]
fn bound_name_loop_source_is_accepted() {
    let source = "functio t(lista<numerus> xs) { sit lista<numerus> ys ← ordinata via ascendens ex xs\n itera ex ys sit x { nota x } }";
    assert_eq!(refused(source), 0);
    let _ = parse_ok_la(source);
}

#[test]
fn parenthesised_sort_loop_source_stays_legal() {
    let source =
        "functio t(lista<numerus> xs) { itera ex (ordinata via ascendens ex xs) sit x { nota x } }";
    assert_eq!(refused(source), 0);
    let _ = parse_ok_la(source);
}
