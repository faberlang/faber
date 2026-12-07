use super::*;

#[test]
fn discard_binding_ids_round_trip_and_reject_invalid_rows() {
    let mut artifact = crate::test_support::transfer_artifact();
    let def = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = def;
    artifact.kernel_eligibility.functions[0].0 = def;
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    let radix_hir::HirStatementKind::Expr(transfer) =
        &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        panic!("expression")
    };
    let radix_hir::HirExpressionKind::CopyInto { target, .. } = &mut transfer.kind else {
        panic!("transfer")
    };
    target.kind = radix_hir::HirExpressionKind::Path(def);
    artifact.discard_binding_exprs = vec![radix_hir::HirId(8), radix_hir::HirId(9)];
    let bytes = crate::encode_sexp(&artifact).expect("text encode");
    assert_eq!(
        crate::decode_sexp(&bytes)
            .expect("text decode")
            .discard_binding_exprs,
        artifact.discard_binding_exprs
    );
    artifact.discard_binding_exprs.push(radix_hir::HirId(99));
    assert!(matches!(
        crate::decode_sexp(&crate::encode_sexp(&artifact).unwrap()),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 99,
            ..
        })
    ));
    artifact.discard_binding_exprs = vec![radix_hir::HirId(8), radix_hir::HirId(8)];
    assert!(matches!(
        crate::decode_sexp(&crate::encode_sexp(&artifact).unwrap()),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "discard bindings",
            ..
        })
    ));
}
