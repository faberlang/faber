//! Parser tests for the top-level `=` constant (st1 R1).
//!
//! Contract: `fixum T NAME = expr` at top level parses to an immutable
//! `compile_time` `VarDecl`. `_` is a legal type slot. A module-level `=`
//! constant takes the build-time embed and `praefixum` initializers; the
//! embed is an expression-position claim, so a block-level constant takes it
//! too.

use crate::ParseResult;
use crate::test_support::{parse_ok_la, parse_program_la};
use radix_syntax::{AstMutability, ExprKind, StmtKind, VarDecl};

fn first_decl(result: &ParseResult) -> &VarDecl {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected var decl, got {:?}", program.statements[0].kind);
    };
    decl
}

#[test]
fn top_level_fixum_equals_is_a_compile_time_constant() {
    let result = parse_ok_la("fixum numerus LIMES = 4 * 1024");
    let decl = first_decl(&result);
    assert!(decl.compile_time);
    assert_eq!(decl.mutability, AstMutability::Immutable);
    assert!(decl.ty.is_some());
    assert!(decl.init.is_some());
}

#[test]
fn top_level_fixum_hole_type_parses() {
    let result = parse_ok_la("fixum _ N = 10");
    assert!(first_decl(&result).compile_time);
}

#[test]
fn top_level_fixum_claims_the_embed_and_praefixum_initializers() {
    let result = parse_ok_la("fixum textus S = insere \"nuntius.txt\"");
    let init = first_decl(&result).init.as_ref().expect("initializer");
    assert!(matches!(init.kind, ExprKind::Insere(_)), "{:?}", init.kind);
    let result = parse_ok_la("fixum numerus Z = praefixum {\n    redde 7\n}");
    let init = first_decl(&result).init.as_ref().expect("initializer");
    assert!(
        matches!(init.kind, ExprKind::Praefixum(_)),
        "{:?}",
        init.kind
    );
}

#[test]
fn embed_spelling_stays_an_identifier_when_no_string_follows() {
    // Module level without a string path: still an ordinary call.
    let result = parse_ok_la("fixum numerus N = insere(3)");
    let init = first_decl(&result).init.as_ref().expect("initializer");
    assert!(!matches!(init.kind, ExprKind::Insere(_)), "{:?}", init.kind);
}

#[test]
fn block_level_constant_claims_the_embed() {
    // st1 U4: the embed is an expression-position claim, so a block-level
    // `=` constant takes it exactly like a module constant.
    let result = parse_program_la(
        "functio f() → textus {\n    fixum textus x = insere \"a.txt\"\n    redde x\n}",
    );
    assert!(format!("{:?}", result.program).contains("Insere("));
}
