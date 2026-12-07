use super::*;

#[test]
fn discard_binding_ids_round_trip_and_reject_invalid_rows() {
    let mut artifact = crate::test_support::transfer_artifact();
    artifact.discard_binding_exprs = vec![radix_hir::HirId(8), radix_hir::HirId(9)];
    let bytes = crate::encode(&artifact).expect("postcard encode");
    assert_eq!(
        crate::decode(&bytes)
            .expect("postcard decode")
            .discard_binding_exprs,
        artifact.discard_binding_exprs
    );
    artifact.discard_binding_exprs.push(radix_hir::HirId(99));
    assert!(matches!(
        crate::decode(&crate::encode(&artifact).unwrap()),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 99,
            ..
        })
    ));
    artifact.discard_binding_exprs = vec![radix_hir::HirId(8), radix_hir::HirId(8)];
    assert!(matches!(
        crate::decode(&crate::encode(&artifact).unwrap()),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "discard bindings",
            ..
        })
    ));
}
