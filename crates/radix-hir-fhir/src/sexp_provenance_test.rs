use super::*;
use crate::{
    FunctionProvenanceTableWire, FunctionProvenanceWire, LastUseWire, RegionRelationshipWire,
    ReturnedBorrowWire,
};

#[test]
fn sexp_provenance_round_trip_and_order() {
    let row = |function, returned_borrow| FunctionProvenanceWire {
        function: DefId(function),
        returned_borrow,
        required_regions: vec![
            RegionRelationshipWire {
                from: DefId(2),
                to: DefId(3),
            },
            RegionRelationshipWire {
                from: DefId(3),
                to: DefId(2),
            },
        ],
        last_uses: vec![LastUseWire {
            borrower: DefId(2),
            site: radix_hir::HirId(4),
        }],
    };
    let value = FunctionProvenanceTableWire {
        functions: vec![
            row(6, ReturnedBorrowWire::Receiver(DefId(2))),
            row(
                5,
                ReturnedBorrowWire::ReceiverAndParameters {
                    receiver: DefId(2),
                    parameters: vec![DefId(3)],
                },
            ),
            row(4, ReturnedBorrowWire::Parameters(vec![DefId(2), DefId(3)])),
            row(3, ReturnedBorrowWire::Parameter(DefId(2))),
            row(2, ReturnedBorrowWire::Definition(DefId(3))),
            row(1, ReturnedBorrowWire::None),
        ],
    };
    let encoded = encode_provenance(&value).unwrap().to_string_compact();
    assert_eq!(
        encoded,
        encode_provenance(&value).unwrap().to_string_compact()
    );
    let mut canonical = value.clone();
    canonical.functions.sort_by_key(|row| row.function.0);
    assert_eq!(
        decode_provenance(&parse_text(&encoded).unwrap()).unwrap(),
        canonical
    );
    let mut reversed = value.clone();
    reversed.functions.reverse();
    assert_eq!(
        encode_provenance(&reversed).unwrap().to_string_compact(),
        encoded
    );
    // Rows are an ordered vector, including duplicate keys; consumers use the first match.
    let duplicate = FunctionProvenanceTableWire {
        functions: vec![value.functions[0].clone(), value.functions[0].clone()],
    };
    assert_eq!(
        decode_provenance(&encode_provenance(&duplicate).unwrap()).unwrap(),
        duplicate
    );
    assert!(
        decode_provenance(&node(
            "provenance",
            [node(
                "function",
                [
                    encode_def_id(DefId(1)).unwrap(),
                    node("none", [Sexp::Nil]),
                    node("regions", []),
                    node("last-uses", [])
                ]
            )]
        ))
        .is_err()
    );
    let empty = FunctionProvenanceTableWire::default();
    assert_eq!(
        decode_provenance(&encode_provenance(&empty).unwrap()).unwrap(),
        empty
    );
}
