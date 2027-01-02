//! Validation and round-trip tests for reduction-scoped `HirLabeledCoordinate`
//! (`stmt_id: None`) and `HirGroupKeyCandidate` records (#4950).

use crate::error::HirArtifactError;
use crate::test_support::text_stub_artifact;
use crate::{decode_sexp, encode_sexp, validate_hir_artifact};
use radix_hir::{
    HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirGroupKeyCandidate, HirId,
    HirLabeledCoordinate, HirLiteral, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, USER_DEF_ID_BASE};

fn build_reduction_artifact() -> (crate::HirArtifact, DefId, DefId, HirId) {
    let mut artifact = text_stub_artifact();
    let label_sym = Symbol(u32::try_from(artifact.interner.len()).unwrap_or(0));
    artifact.interner.push("year".to_owned());

    let pos_def = DefId(USER_DEF_ID_BASE + 50);
    let label_def = DefId(USER_DEF_ID_BASE + 51);
    let group_def = DefId(USER_DEF_ID_BASE + 52);
    let binder_def = DefId(USER_DEF_ID_BASE + 53);

    let reduction_id = HirId(40);
    let source_expr = HirExpression {
        id: HirId(41),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: None,
        span: Span::default(),
    };
    let group_key_expr = HirExpression {
        id: HirId(42),
        kind: HirExpressionKind::Path(group_def),
        ty: None,
        span: Span::default(),
    };
    let group_array = HirExpression {
        id: HirId(43),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(group_key_expr)]),
        ty: None,
        span: Span::default(),
    };
    let body_label_ref = HirExpression {
        id: HirId(44),
        kind: HirExpressionKind::Path(label_def),
        ty: None,
        span: Span::default(),
    };
    let body = HirBlock {
        statements: Vec::new(),
        expr: Some(Box::new(body_label_ref)),
        span: Span::default(),
        discipline: Default::default(),
        breakable: None,
        end: None,
    };
    let reduction_expr = HirExpression {
        id: reduction_id,
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(source_expr),
            lockstep: Vec::new(),
            coordinates: vec![(pos_def, label_sym)],
            walk_coordinates: Vec::new(),
            group: Some(Box::new(group_array)),
            filum: None,
            binding: Some((binder_def, label_sym)),
            filter: None,
            body: Some(body),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: None,
        span: Span::default(),
    };
    artifact.hir.entry = Some(HirBlock {
        statements: vec![HirStatement {
            id: HirId(45),
            kind: HirStatementKind::Expr(reduction_expr),
            span: Span::default(),
        }],
        expr: None,
        span: Span::default(),
        discipline: Default::default(),
        breakable: None,
        end: None,
    });
    artifact
        .presentation
        .loops
        .labeled_coordinates
        .push(HirLabeledCoordinate {
            expr: reduction_id,
            slot: 0,
            stmt_id: None,
            label_local: label_def,
            label: label_sym,
            position_local: pos_def,
        });
    artifact
        .presentation
        .loops
        .group_key_candidates
        .push(HirGroupKeyCandidate {
            expr: reduction_id,
            slot: 0,
            def_id: group_def,
            name: label_sym,
        });
    (artifact, label_def, group_def, reduction_id)
}

#[test]
fn valid_reduction_labeled_coord_and_group_candidate_round_trip() {
    let (artifact, label_def, group_def, reduction_id) = build_reduction_artifact();
    assert!(validate_hir_artifact(&artifact).is_ok());
    let encoded = match encode_sexp(&artifact) {
        Ok(text) => text,
        Err(err) => {
            assert!(false, "encode_sexp failed: {err:?}");
            return;
        }
    };
    let decoded = match decode_sexp(&encoded) {
        Ok(item) => item,
        Err(err) => {
            assert!(false, "decode_sexp failed: {err:?}");
            return;
        }
    };
    assert_eq!(decoded.presentation.loops.labeled_coordinates.len(), 1);
    assert_eq!(
        decoded.presentation.loops.labeled_coordinates[0].label_local,
        label_def
    );
    assert_eq!(
        decoded.presentation.loops.labeled_coordinates[0].stmt_id,
        None
    );
    assert_eq!(decoded.presentation.loops.group_key_candidates.len(), 1);
    assert_eq!(
        decoded.presentation.loops.group_key_candidates[0].def_id,
        group_def
    );
    assert_eq!(
        decoded.presentation.loops.group_key_candidates[0].expr,
        reduction_id
    );
}

#[test]
fn dangling_group_key_candidate_fails_validation() {
    let (mut artifact, _, _, _) = build_reduction_artifact();
    let bogus = DefId(USER_DEF_ID_BASE + 999);
    let label_sym = artifact.presentation.loops.group_key_candidates[0].name;
    let reduction_id = artifact.presentation.loops.group_key_candidates[0].expr;
    artifact
        .presentation
        .loops
        .group_key_candidates
        .push(HirGroupKeyCandidate {
            expr: reduction_id,
            slot: 1,
            def_id: bogus,
            name: label_sym,
        });
    assert!(matches!(
        validate_hir_artifact(&artifact),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "group key candidates",
            ..
        })
    ));
}

#[test]
fn dangling_labeled_reduction_coordinate_fails_validation() {
    let (mut artifact, _, _, _) = build_reduction_artifact();
    artifact.presentation.loops.labeled_coordinates[0].position_local =
        DefId(USER_DEF_ID_BASE + 888);
    assert!(matches!(
        validate_hir_artifact(&artifact),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "labeled coordinates",
            ..
        })
    ));
}
