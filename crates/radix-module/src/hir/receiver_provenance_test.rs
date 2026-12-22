//! Receiver-bearing bounded borrow provenance survives artifact serialization.

use super::load_hir_sexp;
use crate::driver::{AnalyzeRequest, Session, analyze_source};
use crate::hir::serialize::from_analyzed;
use radix_types::ReturnedBorrowProvenance;

#[test]
fn receiver_and_parameter_provenance_survives_artifact_roundtrip() {
    let session = Session::new(crate::driver::Config::default().with_latin_locale());
    let unit = analyze_source(
        &session,
        "receiver.fab",
        r#"
genus Holder {
    varia lista<signatus, magnitudo 4> values
    functio view() → de lista<signatus, magnitudo 4> { redde ego.values }
    functio choose(de lista<signatus, magnitudo 4> other, bivalens flag) → de lista<signatus, magnitudo 4> {
        si flag { redde ego.values }
        redde other
    }
}
incipit {}
"#,
        AnalyzeRequest::default(),
    )
    .expect("analyze receiver return");
    let item = unit
        .hir
        .items
        .iter()
        .find(|item| matches!(item.kind, radix_hir::HirItemKind::Struct(_)))
        .unwrap();
    let radix_hir::HirItemKind::Struct(holder) = &item.kind else {
        unreachable!()
    };
    let method = &holder.methods[1];
    let receiver_method = &holder.methods[0];
    let expected_receiver = ReturnedBorrowProvenance::Receiver(item.def_id);
    assert_eq!(
        unit.provenance
            .get(receiver_method.def_id)
            .unwrap()
            .returned_borrow,
        expected_receiver
    );
    let expected = ReturnedBorrowProvenance::ReceiverAndParameters {
        receiver: item.def_id,
        parameters: vec![method.func.params[0].def_id],
    };
    assert_eq!(unit.provenance.get(method.def_id).unwrap().returned_borrow, expected);
    let artifact = from_analyzed(&unit, "deadbeef", "receiver.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize receiver provenance");
    let loaded = load_hir_sexp(&bytes).expect("load receiver provenance");
    assert_eq!(
        loaded
            .provenance
            .get(method.def_id)
            .unwrap()
            .returned_borrow,
        expected
    );
    assert_eq!(
        loaded
            .provenance
            .get(receiver_method.def_id)
            .unwrap()
            .returned_borrow,
        expected_receiver
    );
}
