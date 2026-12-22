#![cfg(feature = "private-tests")]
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
        "incipit { sit ascii[1] c ← 'A'\n nota c.digit<textus>() }",
        DiagnosticId::IntrinsicMethodTypeArgs,
    );
    let _ = analyze_ok_la("incipit { sit ascii[1] c ← 'A'\n nota c.digit() }");
}

#[test]
fn list_ordering_gate_covers_bisect_both_sort_methods_and_selection_methods() {
    use super::list_method_requires_ordering;
    use radix_intrinsics::{IntrinsicId, IntrinsicReceiver};

    for method in [
        IntrinsicId::Bisect,
        IntrinsicId::Sort,
        IntrinsicId::Sorted,
        IntrinsicId::Argsort,
        IntrinsicId::TopK,
    ] {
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
        "incipit { sit lista<lista<signatus>> xss ← [[2, 1], [1]]\n nota xss.biseca([1]) }",
        DiagnosticId::SortSourceUnordered,
    );
    let _ = analyze_ok_la("incipit { sit lista<signatus> xs ← [1, 2]\n nota xs.biseca(1) }");
}

#[test]
fn selection_methods_share_sort_orderability_gate() {
    for source in [
        "incipit { sit lista<lista<signatus>> xss ← [[2, 1], [1]]\n nota xss.argsort() }",
        "incipit { sit lista<lista<signatus>> xss ← [[2, 1], [1]]\n sit [v, i] ← xss.topk(1)\n nota v }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::SortSourceUnordered);
    }
    for elements in ["signatus", "f64", "textus", "bivalens"] {
        let _ = analyze_ok_la(&format!(
            "incipit {{ sit lista<{elements}> xs ← []\n nota xs.argsort() }}"
        ));
        let _ = analyze_ok_la(&format!(
            "incipit {{ sit lista<{elements}> xs ← []\n sit [v, i] ← xs.topk(1)\n nota v }}"
        ));
    }
}

#[test]
fn selection_corpus_sources_report_ordering_diagnostic() {
    for case in [
        include_str!("../../../../../corpus/behavior/list-argsort-reject-unordered-en/main.fab"),
        include_str!("../../../../../corpus/behavior/list-topk-reject-unordered-en/main.fab"),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = crate::test_support::analyze_source_with_config(source, config);
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(errors, vec![Some(DiagnosticId::SortSourceUnordered)]);
    }
}

#[test]
fn bisect_rejects_optional_elements() {
    for source in [
        "incipit { sit lista<f64 ∪ nihil> xs ← [1.0, nulla]\n nota xs.biseca(1.0) }",
        "incipit { sit lista<lista<signatus> ∪ nihil> xs ← [[1], nulla]\n nota xs.biseca([1]) }",
        "incipit { sit lista<signatus ∪ nihil> xs ← [1, nulla]\n nota xs.biseca(1) }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::SortSourceUnordered);
    }
}

#[test]
fn bisect_optional_corpus_sources_report_ordering_diagnostic() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/list-bisect-reject-optional-float-en/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/list-bisect-reject-optional-unordered-en/main.fab"
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = crate::test_support::analyze_source_with_config(source, config);
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(errors, vec![Some(DiagnosticId::SortSourceUnordered)]);
    }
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
        "functio keys(tabula<textus, signatus> m) → lista<textus> { redde m.claves() }\n\
         functio values(tabula<textus, signatus> m) → lista<signatus> { redde m.valores() }\n\
         functio find(lista<signatus> xs) → vacuum { nota xs.biseca(1) }\nincipit {}",
    );
}

#[test]
fn collection_callback_recipes_preserve_result_carriers() {
    let _ = analyze_ok_la(
        "functio fold(lista<fractus> xs) → fractus { redde xs.reducta(functio (fractus a, fractus b) ∴ a + b, 0.0) }\n\
         functio scan(lista<fractus> xs) → lista<fractus> { redde xs.cumulata(functio (fractus a, fractus b) ∴ a + b, 0.0) }\n\
         functio map(lista<signatus> xs) → lista<signatus> { redde xs.mappata(functio (signatus n) ∴ n + 1) }\n\
         functio image(copia<signatus> xs) → copia<signatus> { redde xs.mappata(functio (signatus n) ∴ n + 1) }\nincipit {}",
    );
    assert_rejects_with_id_la(
        "functio bad(lista<fractus> xs) → lista<bivalens> { redde xs.cumulata(functio (fractus a, fractus b) ∴ a + b, 0.0) }\nincipit {}",
        DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn static_shape_rank_is_total_over_every_index_form() {
    use super::{static_shape_rank, tensor_shape_rank_from_index};
    use crate::{IndexExpr, IndexVar, RuntimeExtentId, TypeTable};

    let mut types = TypeTable::new();
    let lit = types.intern_index(IndexExpr::Literal(4));
    // Every `IndexExpr` variant: a bare shape parameter fixes no rank, and the
    // inference/unspecified forms fix none either; all other forms are rank one
    // except tuples, whose length is the rank (including the empty rank-zero one).
    let forms = [
        (IndexExpr::Literal(4), Some(1)),
        (IndexExpr::Tuple(vec![lit, lit, lit]), Some(3)),
        (IndexExpr::Tuple(Vec::new()), Some(0)),
        (
            IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: 0 }),
            Some(1),
        ),
        (
            IndexExpr::LengthRange {
                min: 1,
                max: Some(4),
                inclusive: true,
            },
            Some(1),
        ),
        (
            IndexExpr::Affine {
                base: lit,
                offset: -1,
            },
            Some(1),
        ),
        (
            IndexExpr::Divide {
                numerator: lit,
                divisor: 2,
            },
            Some(1),
        ),
        (IndexExpr::Add { lhs: lit, rhs: lit }, Some(1)),
        (IndexExpr::Subtract { lhs: lit, rhs: lit }, Some(1)),
        (
            IndexExpr::Scale {
                base: lit,
                factor: 2,
            },
            Some(1),
        ),
        (IndexExpr::Infer(IndexVar(0)), None),
        (IndexExpr::Unspecified, None),
        (IndexExpr::Param(radix_lexer::Symbol(0)), None),
    ];
    for (expr, expected) in forms {
        let id = types.intern_index(expr.clone());
        assert_eq!(static_shape_rank(&types, id), expected, "{expr:?}");
        if !matches!(expr, IndexExpr::Param(_)) {
            assert_eq!(
                tensor_shape_rank_from_index(&types, id),
                expected,
                "agrees with the shared rank rule: {expr:?}"
            );
        }
    }
}

#[test]
fn shaped_compare_classifier_matches_every_catalog_row() {
    use super::shaped_compare_op;
    use radix_intrinsics::{INTRINSICS, IntrinsicReceiver, MethodIntrinsic};
    use radix_types::shaped_compare::ShapedCompareOp;

    fn named(name: &str) -> Option<ShapedCompareOp> {
        match name {
            "below" => Some(ShapedCompareOp::Below),
            "beloweq" => Some(ShapedCompareOp::BelowEq),
            "above" => Some(ShapedCompareOp::Above),
            "aboveeq" => Some(ShapedCompareOp::AboveEq),
            _ => None,
        }
    }
    fn shaped_family(entry: &MethodIntrinsic) -> bool {
        matches!(
            entry.receiver,
            IntrinsicReceiver::Tensor | IntrinsicReceiver::Vector | IntrinsicReceiver::Matrix
        )
    }

    let mut classified = 0;
    for entry in INTRINSICS {
        let expected = shaped_family(entry)
            .then(|| named(entry.faber_name))
            .flatten();
        assert_eq!(
            shaped_compare_op(entry),
            expected,
            "{} on {:?}",
            entry.faber_name,
            entry.receiver
        );
        classified += usize::from(expected.is_some());
    }
    // Four fused comparisons registered on tensor, vector, and matrix.
    assert_eq!(classified, 12);
}

#[test]
fn scatter_packless_keeps_canonical_policies() {
    for word in ["summa", "factum", "maxima", "minima"] {
        let source = format!(
            "functio f(tf32[2, 3] x, tensor<i32, [2]> ids, tf32[2, 2] values) → tf32[2, 3] {{ redde x.scatter<via {word}>(axis 1, ids, values) }}"
        );
        let mut parsed = radix_parser::parse(radix_lexer::lex(&source));
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = None;
        let result = crate::analyze(
            parsed.program.as_ref().expect("parse"),
            &config,
            &mut parsed.interner,
        );
        assert!(result.success(), "{word}: {:?}", result.diagnostics);
    }
}
