use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

#[test]
fn method_generic_gates_keep_scatter_policy_and_nongeneric_refusals() {
    let sig = "(tf32[2, 3] x, tensor<i32, [4]> ids, tf32[2, 4] updates) → tf32[2, 3]";
    let call = |policy: &str| {
        format!("functio f{sig} {{ redde x.scatter<via {policy}>(axis 1, ids, updates) }}")
    };
    let _ = analyze_ok_la(&call("summa"));
    assert_rejects_with_id_la(&call("_"), DiagnosticId::PolicyHoleUnsolved);
    assert_rejects_with_id_la(
        "incipit { sit littera c ← 'A'\n nota c.digit<textus>() }",
        DiagnosticId::IntrinsicMethodTypeArgs,
    );
    let _ = analyze_ok_la("incipit { sit littera c ← 'A'\n nota c.digit() }");
}

#[test]
fn list_ordering_gate_covers_bisect_and_both_sort_methods() {
    use super::list_method_requires_ordering;
    use radix_intrinsics::{IntrinsicId, IntrinsicReceiver};

    for method in [IntrinsicId::Bisect, IntrinsicId::Sort, IntrinsicId::Sorted] {
        assert!(list_method_requires_ordering(
            IntrinsicReceiver::List,
            Some(method)
        ));
        assert!(!list_method_requires_ordering(
            IntrinsicReceiver::Tensor,
            Some(method)
        ));
    }
    assert!(!list_method_requires_ordering(
        IntrinsicReceiver::List,
        Some(IntrinsicId::Length)
    ));
    assert!(!list_method_requires_ordering(
        IntrinsicReceiver::List,
        None
    ));
}

#[test]
fn bisect_shares_sort_orderability_gate() {
    assert_rejects_with_id_la(
        "incipit { sit lista<lista<numerus>> xss ← [[2, 1], [1]]\n nota xss.biseca([1]) }",
        DiagnosticId::SortSourceUnordered,
    );
    let _ = analyze_ok_la("incipit { sit lista<numerus> xs ← [1, 2]\n nota xs.biseca(1) }");
}

#[test]
fn collection_mutation_error_channel_respects_receiver_bounds() {
    use super::collection_method_is_failable as failable;
    use crate::{IndexId, Primitive, Type, TypeId};
    use radix_intrinsics::IntrinsicId;
    let element = TypeId(0);
    let bounded = Type::RangedArray {
        element,
        min: 1,
        max: Some(4),
    };
    let unbounded = Type::RangedArray {
        element,
        min: 1,
        max: None,
    };
    let plain = Type::Array(element);
    let bytes = Type::Primitive(Primitive::Bytes);
    let capacity = IndexId(0);
    let capped = [
        Type::BoundedArray { element, capacity },
        Type::BoundedQueue { element, capacity },
        Type::BoundedStack { element, capacity },
        Type::BoundedString { capacity },
        Type::BoundedAscii { capacity },
        Type::BoundedBytes { capacity },
    ];
    for method in [IntrinsicId::Append, IntrinsicId::Sink] {
        for receiver in &capped {
            assert!(failable(receiver, Some(method)));
        }
        assert!(failable(&bounded, Some(method)));
        assert!(!failable(&unbounded, Some(method)));
        assert!(!failable(&plain, Some(method)));
        assert!(!failable(&bytes, Some(method)));
    }
    for method in [IntrinsicId::RemoveFirst, IntrinsicId::RemoveLast] {
        assert!(failable(&bounded, Some(method)));
        assert!(failable(&unbounded, Some(method)));
        assert!(!failable(&plain, Some(method)));
    }
    assert!(!failable(&bounded, Some(IntrinsicId::Length)));
    assert!(!failable(&bounded, None));
}

#[test]
fn receiver_components_preserve_map_and_list_method_types() {
    let _ = analyze_ok_la(
        "functio keys(tabula<textus, numerus> m) → lista<textus> { redde m.claves() }\n\
         functio values(tabula<textus, numerus> m) → lista<numerus> { redde m.valores() }\n\
         functio find(lista<numerus> xs) → vacuum { nota xs.biseca(1) }\nincipit {}",
    );
}

#[test]
fn collection_callback_recipes_preserve_result_carriers() {
    let _ = analyze_ok_la(
        "functio fold(lista<fractus> xs) → fractus { redde xs.reducta((fractus a, fractus b) ∴ a + b, 0.0) }\n\
         functio scan(lista<fractus> xs) → lista<fractus> { redde xs.cumulata((fractus a, fractus b) ∴ a + b, 0.0) }\n\
         functio map(lista<numerus> xs) → lista<numerus> { redde xs.mappata(numerus n ∴ n + 1) }\n\
         functio image(copia<numerus> xs) → copia<numerus> { redde xs.mappata(numerus n ∴ n + 1) }\nincipit {}",
    );
    assert_rejects_with_id_la(
        "functio bad(lista<fractus> xs) → lista<bivalens> { redde xs.cumulata((fractus a, fractus b) ∴ a + b, 0.0) }\nincipit {}",
        DiagnosticId::ExpressionTypeMismatch,
    );
}
