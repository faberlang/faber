use super::*;
use crate::*;
use radix_hir::{HirId, WordDivisionPolicy, WordRouteFact};
use radix_types::BuiltinTensorEdgePolicy;

#[test]
fn sexp_edge_facts_roundtrip_and_canonical_order() {
    use ResolvedTensorEdgePolicyWire::*;
    let custom = Custom {
        policy_def: DefId(10001),
        remap: DefId(10002),
        transform: Some(DefId(10003)),
    };
    let ctx = TensorShiftContextWire {
        source_shape: IndexId(3),
        shift_expression: HirId(4),
    };
    let facts = TensorEdgePolicyTableWire {
        calls: vec![
            TensorEdgePolicyCallWire {
                call: HirId(9),
                policy: Deferred {
                    policy_type: TypeId(4),
                },
            },
            TensorEdgePolicyCallWire {
                call: HirId(2),
                policy: Builtin(BuiltinTensorEdgePolicy::Wrap),
            },
            TensorEdgePolicyCallWire {
                call: HirId(5),
                policy: custom,
            },
        ],
        shifted_expressions: vec![HirId(8), HirId(1)],
        shifted_view_expressions: vec![(HirId(7), ctx)],
        shifted_bindings: vec![DefId(10004)],
        shifted_view_bindings: vec![(DefId(10004), ctx)],
        limes_contexts: vec![(HirId(2), ctx)],
        function_requirements: vec![TensorEdgePolicyFunctionRequirementsWire {
            function: DefId(10005),
            requirements: vec![
                TensorEdgePolicyRequirementWire {
                    policy_type: TypeId(2),
                    element_type: TypeId(3),
                    rank: 2,
                },
                TensorEdgePolicyRequirementWire {
                    policy_type: TypeId(1),
                    element_type: TypeId(3),
                    rank: 1,
                },
            ],
        }],
        provider_impls: vec![
            TensorEdgePolicyProviderImplWire {
                policy_type: TypeId(2),
                element_type: TypeId(3),
                rank: 2,
                policy: custom,
            },
            TensorEdgePolicyProviderImplWire {
                policy_type: TypeId(1),
                element_type: TypeId(3),
                rank: 1,
                policy: Builtin(BuiltinTensorEdgePolicy::Clamp),
            },
        ],
        ordo_order: vec![OrdoOrderComparisonWire {
            lhs: HirId(6),
            rows: vec![(DefId(10007), 7), (DefId(10006), -3)],
        }],
        word_routes: vec![WordRouteWire {
            site: HirId(10),
            route: WordRouteFact {
                policy: WordDivisionPolicy::Modular,
                width: NumericWidth::U32,
            },
        }],
    };
    let encoded = encode_tensor_edge_policies(&facts).unwrap();
    let text = encoded.to_string_compact();
    let decoded = decode_tensor_edge_policies(&parse_text(&text).unwrap()).unwrap();
    let mut expected = facts.clone();
    expected.calls.sort_by_key(|r| r.call.0);
    expected.shifted_expressions.sort_by_key(|id| id.0);
    expected.function_requirements[0].requirements.reverse();
    expected.provider_impls.reverse();
    assert_eq!(decoded, expected);
    assert_eq!(encode_tensor_edge_policies(&decoded).unwrap(), encoded);
    assert_eq!(decoded.ordo_order[0].rows, facts.ordo_order[0].rows);
    assert_eq!(decoded.calls[1].policy, custom);
    assert_eq!(decoded.word_routes, facts.word_routes);
    let mut reordered = facts.clone();
    reordered.calls.reverse();
    reordered.shifted_expressions.reverse();
    reordered.provider_impls.reverse();
    reordered.function_requirements[0].requirements.reverse();
    assert_eq!(encode_tensor_edge_policies(&reordered).unwrap(), encoded);
    let empty = TensorEdgePolicyTableWire::default();
    assert_eq!(
        decode_tensor_edge_policies(&encode_tensor_edge_policies(&empty).unwrap()).unwrap(),
        empty
    );
}

#[test]
fn sexp_edge_rejects_malformed_rows() {
    let facts = TensorEdgePolicyTableWire {
        calls: vec![TensorEdgePolicyCallWire {
            call: HirId(1),
            policy: ResolvedTensorEdgePolicyWire::Deferred {
                policy_type: TypeId(2),
            },
        }],
        ..Default::default()
    };
    let text = encode_tensor_edge_policies(&facts)
        .unwrap()
        .to_string_compact();
    for bad in [
        text.replace("deferred", "unknown"),
        text.replace("(deferred 2)", "(deferred 4294967296)"),
        text.replace("(call 1", "(call 4294967296"),
    ] {
        assert_ne!(bad, text);
        assert!(decode_tensor_edge_policies(&parse_text(&bad).unwrap()).is_err());
    }
    let bad = TensorEdgePolicyTableWire {
        shifted_bindings: vec![DefId(0)],
        ..Default::default()
    };
    assert!(encode_tensor_edge_policies(&bad).is_err());
}
