use super::*;
use crate::*;
use radix_hir::HirId;
use radix_lexer::Span;

#[test]
fn sexp_shape_obligations_roundtrip_and_order() {
    let span = Span { start: 3, end: 7 };
    let relation = |boundary| ShapeRelationWire {
        left: IndexId(2),
        right: IndexId(4),
        span,
        boundary,
    };
    let binding = RuntimeSizeBindingWire {
        parameter: 2,
        witness: IndexId(9),
        span,
    };
    let mut facts = ShapeObligationTableWire {
        calls: vec![
            ShapeCallObligationsWire {
                call: HirId(8),
                relations: vec![relation(ShapeRelationBoundaryWire::Call)],
            },
            ShapeCallObligationsWire {
                call: HirId(1),
                relations: vec![],
            },
        ],
        call_size_bindings: vec![CallSizeBindingsWire {
            call: HirId(8),
            bindings: vec![binding],
        }],
        functions: vec![ShapeFunctionObligationsWire {
            function: DefId(10001),
            relations: vec![
                relation(ShapeRelationBoundaryWire::FunctionEntry),
                relation(ShapeRelationBoundaryWire::FunctionReturn),
            ],
        }],
        stores: vec![ShapeStoreObligationsWire {
            initializer: HirId(6),
            relations: vec![relation(ShapeRelationBoundaryWire::Store)],
        }],
        function_size_bindings: vec![FunctionSizeBindingsWire {
            function: DefId(10001),
            bindings: vec![binding],
        }],
        proven_indexes: vec![HirId(9), HirId(2)],
        proven_slices: vec![HirId(11), HirId(5)],
        proven_ats: vec![HirId(12)],
        suffix_slices: vec![HirId(13), HirId(3)],
    };
    let text = encode_shape_obligations(&facts)
        .unwrap()
        .to_string_compact();
    facts.calls.reverse();
    facts.proven_indexes.reverse();
    facts.proven_slices.reverse();
    facts.suffix_slices.reverse();
    assert_eq!(
        text,
        encode_shape_obligations(&facts)
            .unwrap()
            .to_string_compact()
    );
    let decoded = decode_shape_obligations(&parse_text(&text).unwrap()).unwrap();
    assert_eq!(decoded, facts);
    assert_eq!(
        text,
        encode_shape_obligations(&decoded)
            .unwrap()
            .to_string_compact()
    );
    let empty = ShapeObligationTableWire::default();
    let empty_encoded = encode_shape_obligations(&empty).unwrap();
    let empty_text = empty_encoded.to_string_compact();
    assert!(!empty_text.contains("proven-slices"));
    assert!(!empty_text.contains("proven-ats"));
    assert!(!empty_text.contains("suffix-slices"));
    assert_eq!(decode_shape_obligations(&empty_encoded).unwrap(), empty);
    assert!(
        decode_shape_obligations(&parse_text(&text.replace("function-entry", "unknown")).unwrap())
            .is_err()
    );
    assert!(
        decode_shape_obligations(
            &parse_text(&text.replace("(proven-indexes 2 9)", "(proven-indexes 4294967296)"))
                .unwrap()
        )
        .is_err()
    );
}

#[test]
fn sexp_contract_roles_roundtrip_and_refuse_bad_ids() {
    let roles = ContractRolesWire {
        ordering: Some(DefId(10001)),
        ordering_bindings: vec![DefId(10002), DefId(10003)],
        closing: None,
        sinking: Some(DefId(10004)),
        sinking_bindings: vec![DefId(10005)],
    };
    let encoded = encode_contract_roles(&roles).unwrap();
    let text = encoded.to_string_compact();
    assert_eq!(
        decode_contract_roles(&parse_text(&text).unwrap()).unwrap(),
        roles
    );
    let mut reversed = roles.clone();
    reversed.ordering_bindings.reverse();
    assert_eq!(encode_contract_roles(&reversed).unwrap(), encoded);
    assert!(
        encode_contract_roles(&ContractRolesWire {
            closing: Some(DefId(0)),
            ..roles
        })
        .is_err()
    );
    assert!(decode_contract_roles(&parse_text("(contract-roles (ordering nil) (ordering-bindings) (closing nil) (sinking nil) (sinking-bindings (def builtin 0)))").unwrap()).is_err());
}
