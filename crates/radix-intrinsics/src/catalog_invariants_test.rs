//! Pure catalog invariants for the intrinsic registry (leaf-owned proof).
//!
//! The driver-integration suites (typecheck-through-pipeline, emitted Rust)
//! stay hosted in `radix-module/src/intrinsics/` until `radix-semantic`
//! extracts; this file proves the catalog's own contracts without the
//! compiler driver.

use std::collections::HashSet;

use super::{
    CatalogGenericDefault, CatalogGenericParam, INTRINSICS, IntrinsicMirKind, IntrinsicParamKind,
    IntrinsicReceiver, IntrinsicReturnKind, MethodIntrinsic, NAMESPACE_INTRINSICS,
    NamespaceIntrinsic, first_bucket_row, is_allocating_intrinsic, is_atomic_operator_method,
    is_mutating_receiver, lookup_method, lookup_method_for_type, lookup_method_for_type_id,
    lookup_method_generic, lookup_method_named, lookup_namespace_method,
    lookup_namespace_method_by_name, method_index, method_positions, mir_atomic_op,
    mir_collection_op, mir_is_higher_order_lista, namespace_index, namespace_positions,
    receivers_for_type, receivers_for_type_id, unique_bucket_row,
};
use radix_types::{
    GenericParamSort, IndexExpr, MirAtomicOp, MirCollectionOp, MirMathFunction, Primitive,
    SemanticMutability, Type,
};

#[test]
fn char_classification_receiver_is_isolated_and_methods_are_zero_arity_booleans() {
    let mut types = radix_types::TypeTable::new();
    let one = types.intern_index(IndexExpr::Literal(1));
    let two = types.intern_index(IndexExpr::Literal(2));
    let string_one = types.bounded_textus(one);
    let ascii_one = types.bounded_ascii(one);
    let string_two = types.bounded_textus(two);
    let ascii_two = types.bounded_ascii(two);
    let bare_string = types.primitive(Primitive::String);
    let bare_ascii = types.primitive(Primitive::Ascii);

    assert_eq!(
        receivers_for_type_id(string_one, &types),
        &[IntrinsicReceiver::ScalarText, IntrinsicReceiver::String]
    );
    assert_eq!(
        receivers_for_type_id(ascii_one, &types),
        &[
            IntrinsicReceiver::ScalarText,
            IntrinsicReceiver::Ascii,
            IntrinsicReceiver::String
        ]
    );
    assert!(!receivers_for_type_id(bare_string, &types).contains(&IntrinsicReceiver::ScalarText));
    assert!(!receivers_for_type_id(bare_ascii, &types).contains(&IntrinsicReceiver::ScalarText));
    assert!(!receivers_for_type_id(string_two, &types).contains(&IntrinsicReceiver::ScalarText));
    assert!(!receivers_for_type_id(ascii_two, &types).contains(&IntrinsicReceiver::ScalarText));

    for name in [
        "digit", "letter", "space", "upper", "lower", "control", "ascii",
    ] {
        let entry = lookup_method(IntrinsicReceiver::ScalarText, name, 0).expect(name);
        assert_eq!(entry.return_kind, super::IntrinsicReturnKind::Bool);
        assert!(lookup_method(IntrinsicReceiver::ScalarText, name, 1).is_none());
        assert!(lookup_method(IntrinsicReceiver::Ascii, name, 0).is_none());
        assert!(lookup_method(IntrinsicReceiver::String, name, 0).is_none());
    }
}

#[test]
fn complex_norm_aliases_abs_with_component_return_type() {
    let abs_entry = lookup_method(IntrinsicReceiver::Complex, "abs", 0).expect("complex abs");
    let norm_entry = lookup_method(IntrinsicReceiver::Complex, "norm", 0).expect("complex norm");
    assert_eq!(norm_entry.return_kind, IntrinsicReturnKind::Inner);
    assert_eq!(
        super::mir_complex_op(norm_entry),
        Some(radix_types::MirComplexOp::Abs)
    );
    assert_eq!(
        super::mir_complex_op(norm_entry),
        super::mir_complex_op(abs_entry)
    );
    assert!(lookup_method(IntrinsicReceiver::Complex, "norm", 1).is_none());
}

/// The canceled `list.prefill` / `lista.praeimple` constructor must stay absent
/// from the value-method catalog: it never became a method row and must not
/// resurface as one after the scaffolding removal.
#[test]
fn praeimple_constructor_is_not_a_value_method() {
    assert!(lookup_method_named(IntrinsicReceiver::List, "praeimple").is_none());
    assert!(lookup_method_named(IntrinsicReceiver::Tensor, "praeimple").is_none());
    assert!(lookup_method_named(IntrinsicReceiver::List, "appende").is_some());
}

#[test]
fn renamed_intrinsics_with_colliding_latin_words_have_no_catalog_alias() {
    for (receiver, old, standard) in [
        (IntrinsicReceiver::Float, "radix", "sqrt"),
        (IntrinsicReceiver::Tensor, "radix", "sqrt"),
        (IntrinsicReceiver::Numeric, "signum", "sign"),
        (IntrinsicReceiver::Tensor, "signum", "sign"),
        (IntrinsicReceiver::Tensor, "forma", "reshape"),
        (IntrinsicReceiver::Tensor, "media", "mean"),
    ] {
        assert!(
            lookup_method_named(receiver, standard).is_some(),
            "missing {receiver:?}.{standard}"
        );
        assert!(
            lookup_method_named(receiver, old).is_none(),
            "retired alias {receiver:?}.{old}"
        );
    }
}

#[test]
fn registry_rows_are_unique_per_receiver_name_generic_arity_and_value_arity() {
    let mut seen = std::collections::HashSet::new();
    for entry in INTRINSICS {
        let key = (
            entry.receiver,
            entry.faber_name,
            entry.generic.len(),
            entry.arg_count,
        );
        assert!(seen.insert(key), "duplicate registry row: {key:?}");
    }
}

/// The `intrinsic!` helper centralizes the policy defaults (`failable`,
/// `range_checked_arg`, and the three generic-diagnostic slots). Only the rows
/// named here may deviate, so a row that grows a policy field has to be added
/// deliberately instead of inheriting one by accident.
#[test]
fn macro_rows_keep_default_policy_unless_named() {
    let special: HashSet<(IntrinsicReceiver, &str, usize)> = [
        (IntrinsicReceiver::List, "apud", 1),
        // prior work: the list trims report on `⇥`, so they deviate from
        // the `intrinsic!` default policy exactly as the `at` read does.
        (IntrinsicReceiver::List, "prima", 1),
        (IntrinsicReceiver::List, "ultima", 1),
        (IntrinsicReceiver::List, "omissa", 1),
        (IntrinsicReceiver::List, "sectio", 2),
        // `lista<T>.sectio<magnitudo N>(off)` requires its static size and
        // reports a bounds failure on `⇥`.
        (IntrinsicReceiver::List, "sectio", 1),
        // Checked list mutation: an out-of-range index reports on `⇥` with the
        // list unchanged, so both rows deviate from the `intrinsic!` default
        // policy like the trims and window reads do.
        (IntrinsicReceiver::List, "insere", 2),
        (IntrinsicReceiver::List, "commuta", 2),
        (IntrinsicReceiver::Map, "apud", 1),
        (IntrinsicReceiver::Ascii, "apud", 1),
        (IntrinsicReceiver::String, "apud", 1),
        (IntrinsicReceiver::String, "sectio", 2),
        // prior work: Fractus rounding methods report NaN, ±∞, and out-of-i64-range on `⇥ textus`.
        (IntrinsicReceiver::Float, "floor", 0),
        (IntrinsicReceiver::Float, "round", 0),
        (IntrinsicReceiver::Float, "ceiling", 0),
        (IntrinsicReceiver::Float, "truncate", 0),
        (IntrinsicReceiver::Tensor, "accipe", 1),
        (IntrinsicReceiver::Tensor, "sectio", 1),
        (IntrinsicReceiver::Tensor, "sectio", 2),
        (IntrinsicReceiver::Tensor, "sectio", 3),
        (IntrinsicReceiver::Tensor, "ponde", 2),
        (IntrinsicReceiver::Tensor, "formata", 0),
        (IntrinsicReceiver::Tensor, "rope", 2),
        (IntrinsicReceiver::Tensor, "rope_half", 2),
        (IntrinsicReceiver::Tensor, "topk", 0),
        (IntrinsicReceiver::Tensor, "topk", 1),
        (IntrinsicReceiver::Tensor, "softmax", 0),
        (IntrinsicReceiver::Tensor, "attention", 3),
        (IntrinsicReceiver::Tensor, "attention", 5),
        (IntrinsicReceiver::Tensor, "limes", 0),
        (IntrinsicReceiver::Matrix, "apud", 1),
        (IntrinsicReceiver::Matrix, "ponde", 2),
        (IntrinsicReceiver::Numeric, "dextra", 1),
        (IntrinsicReceiver::Numeric, "dextrata", 1),
        (IntrinsicReceiver::Numeric, "divida", 1),
        (IntrinsicReceiver::Numeric, "divisa", 1),
        (IntrinsicReceiver::Numeric, "modula", 1),
        (IntrinsicReceiver::Numeric, "modulata", 1),
        (IntrinsicReceiver::Numeric, "power", 1),
        (IntrinsicReceiver::Numeric, "sinistra", 1),
        (IntrinsicReceiver::Numeric, "sinistrata", 1),
    ]
    .into_iter()
    .collect();
    for entry in INTRINSICS {
        let key = (entry.receiver, entry.faber_name, entry.arg_count);
        if special.contains(&key) {
            continue;
        }
        assert_eq!(entry.missing_generic_issue, None, "{key:?}");
        assert_eq!(entry.excess_generic_issue, None, "{key:?}");
        assert_eq!(entry.value_arity_issue, None, "{key:?}");
        assert!(!entry.failable, "{key:?}");
        assert_eq!(entry.range_checked_arg, None, "{key:?}");
    }
}

#[test]
fn empty_generic_rows_reject_angle_brackets_and_declared_rows_are_explicit() {
    let formata = lookup_method(IntrinsicReceiver::Tensor, "formata", 0).expect("formata");
    assert_eq!(formata.generic_arity(), 1);
    assert_eq!(formata.generic[0].sort, GenericParamSort::Type);
    let limes = lookup_method(IntrinsicReceiver::Tensor, "limes", 0).expect("limes");
    assert_eq!(limes.generic_arity(), 1);
    assert_eq!(limes.generic[0].sort, GenericParamSort::Policy);
    for entry in INTRINSICS {
        if matches!(
            entry.faber_name,
            "formata" | "rope" | "rope_half" | "softmax" | "attention" | "limes"
        ) || matches!(
            (entry.receiver, entry.faber_name, entry.arg_count),
            (
                IntrinsicReceiver::List | IntrinsicReceiver::Tensor,
                "sectio",
                1
            ) | (
                IntrinsicReceiver::List,
                "ordina" | "ordinata" | "argsort" | "topk" | "biseca",
                0 | 1
            ) | (IntrinsicReceiver::Tensor, "scatter", 3)
                | (IntrinsicReceiver::Tensor, "permute", 0)
                | (IntrinsicReceiver::Tensor, "topk" | "argsort", 0 | 1)
        ) {
            continue;
        }
        assert!(
            entry.generic.is_empty(),
            "{:?}::{} keeps an empty generic list",
            entry.receiver,
            entry.faber_name
        );
    }
}

#[test]
fn namespace_catalog_rows_are_unique_and_generic() {
    let mut seen = std::collections::HashSet::new();
    for entry in NAMESPACE_INTRINSICS {
        let key = (
            entry.namespace,
            entry.faber_name,
            entry.generic.len(),
            entry.arg_count,
        );
        assert!(seen.insert(key), "duplicate namespace row: {key:?}");
        assert!(
            !entry.generic.is_empty(),
            "{}::{} must declare generics",
            entry.namespace,
            entry.faber_name
        );
    }
    assert!(lookup_namespace_method("tensor", "creata", 1).is_some());
    assert!(lookup_namespace_method_by_name("sermo", "tuus").is_some());
    assert!(lookup_namespace_method("tensor", "creata", 2).is_none());
}

#[test]
fn reads_list_end_is_the_four_end_rows_by_canonical_identity() {
    for name in ["primus", "ultimus", "decapita", "detrahe"] {
        let entry = lookup_method(IntrinsicReceiver::List, name, 0)
            .unwrap_or_else(|| panic!("{name} is a list method"));
        assert!(entry.reads_list_end(), "{name} reads a list end");
    }
    // A window, a search, and the whole-list reads keep list results; only the
    // end read and the end removal narrow to the nullable end shape.
    for name in [
        "sectio", "prima", "ultima", "omissa", "accipe", "continet", "mappata", "summa",
    ] {
        for entry in INTRINSICS.iter().filter(|entry| entry.faber_name == name) {
            assert!(!entry.reads_list_end(), "{name} does not read a list end");
        }
    }
}

#[test]
fn lookup_resolves_registered_rows() {
    assert!(lookup_method(IntrinsicReceiver::Map, "claves", 0).is_some());
    assert!(lookup_method(IntrinsicReceiver::Regex, "consentit", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Regex, "inventa", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Match, "inventum", 0).is_some());
    assert!(lookup_method(IntrinsicReceiver::Match, "coetus", 1).is_some());
    assert!(
        lookup_method(IntrinsicReceiver::Map, "claves", 1).is_none(),
        "arity must be exact"
    );
    assert!(lookup_method(IntrinsicReceiver::List, "nonexistent", 0).is_none());
}

#[test]
fn lookup_generic_arity_distinguishes_empty_rows() {
    assert!(lookup_method_generic(IntrinsicReceiver::List, "longitudo", 0, 0).is_some());
    assert!(
        lookup_method_generic(IntrinsicReceiver::List, "longitudo", 1, 0).is_none(),
        "empty-generic rows do not match a nonempty generic arity"
    );
    let rope =
        lookup_method_generic(IntrinsicReceiver::Tensor, "rope", 2, 2).expect("generic rope row");
    assert_eq!(rope.generic[0].sort, GenericParamSort::Size);
    assert_eq!(rope.generic[1].sort, GenericParamSort::Policy);
    assert!(lookup_method_generic(IntrinsicReceiver::Tensor, "rope", 1, 2).is_none());
}

#[test]
fn rope_half_row_is_generic_over_dim() {
    let rope = lookup_method_generic(IntrinsicReceiver::Tensor, "rope_half", 1, 2)
        .expect("generic rope_half row");
    assert_eq!(rope.generic[0].sort, GenericParamSort::Size);
    assert!(lookup_method_generic(IntrinsicReceiver::Tensor, "rope_half", 0, 2).is_none());
}

#[test]
fn catalog_row_policy_words_are_isolated_metadata() {
    let rope = lookup_method_generic(IntrinsicReceiver::Tensor, "rope", 2, 2).expect("rope row");
    let softmax =
        lookup_method_generic(IntrinsicReceiver::Tensor, "softmax", 1, 0).expect("softmax row");
    let plain = lookup_method_generic(IntrinsicReceiver::Tensor, "rope_half", 1, 2)
        .expect("retired rope_half row");
    assert_eq!(rope.valid_via_words, &["interleaved", "half"]);
    assert_eq!(softmax.valid_via_words, &["full", "causal"]);
    assert!(plain.valid_via_words.is_empty());
    assert!(rope.admits_via_word("interleaved"));
    assert!(rope.admits_via_word("half"));
    assert!(!rope.admits_via_word("causal"));
    assert!(!rope.admits_via_word("Half"));
    assert!(softmax.admits_via_word("causal"));
    assert!(plain.admits_via_word("causal"));
    assert_eq!(rope.generic_arity(), 2);
    assert_eq!(softmax.generic_arity(), 1);
}

#[test]
fn list_sort_rows_declare_optional_direction_policy() {
    for (name, arity) in [
        ("ordina", 0),
        ("ordina", 1),
        ("ordinata", 0),
        ("ordinata", 1),
    ] {
        let row = lookup_method_generic(IntrinsicReceiver::List, name, 1, arity)
            .unwrap_or_else(|| panic!("expected generic list sort row {name}/{arity}"));
        assert_eq!(row.generic_arity(), 1);
        assert_eq!(row.generic[0].name, "direction");
        assert_eq!(row.generic[0].sort, GenericParamSort::Policy);
        assert_eq!(
            row.generic[0].default,
            Some(crate::CatalogGenericDefault::PolicyWord("ascendens"))
        );
        assert_eq!(row.valid_via_words, &["ascendens", "descendens"]);
        assert!(row.admits_via_word("ascendens"));
        assert!(row.admits_via_word("descendens"));
        assert!(!row.admits_via_word("full"));
        assert!(lookup_method_generic(IntrinsicReceiver::List, name, 0, arity).is_none());
    }
}

#[test]
fn list_bisect_and_position_rows_are_registered_with_their_result_recipes() {
    let bisect = lookup_method_generic(IntrinsicReceiver::List, "biseca", 1, 1)
        .expect("expected generic list bisect row");
    assert_eq!(bisect.return_kind, IntrinsicReturnKind::Int);
    assert_eq!(bisect.params, &[IntrinsicParamKind::Inner]);
    assert_eq!(bisect.generic[0].name, "direction");
    assert_eq!(
        bisect.generic[0].default,
        Some(crate::CatalogGenericDefault::PolicyWord("inferior"))
    );
    assert_eq!(bisect.valid_via_words, &["inferior", "superior"]);
    assert!(!is_mutating_receiver(bisect));

    let position =
        lookup_method(IntrinsicReceiver::List, "positio", 1).expect("expected list position row");
    assert_eq!(position.return_kind, IntrinsicReturnKind::OptionInt);
    assert_eq!(position.params, &[IntrinsicParamKind::Predicate]);
    assert_eq!(position.mir_kind, IntrinsicMirKind::HigherOrderPosition);
    assert!(!is_mutating_receiver(position));
}

#[test]
fn list_argsort_and_topk_rows_declare_selection_recipes_and_default_directions() {
    let argsort = lookup_method_generic(IntrinsicReceiver::List, "argsort", 1, 0)
        .expect("expected generic list argsort row");
    assert_eq!(argsort.return_kind, IntrinsicReturnKind::ArrayInt);
    assert_eq!(argsort.params, &[]);
    assert_eq!(argsort.generic[0].name, "direction");
    assert_eq!(
        argsort.generic[0].default,
        Some(CatalogGenericDefault::PolicyWord("ascendens"))
    );
    assert_eq!(argsort.valid_via_words, &["ascendens", "descendens"]);
    assert_eq!(
        argsort.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::Argsort)
    );
    assert!(is_allocating_intrinsic(argsort));
    assert!(!is_mutating_receiver(argsort));
    assert!(lookup_method_generic(IntrinsicReceiver::List, "argsort", 0, 0).is_none());

    let topk = lookup_method_generic(IntrinsicReceiver::List, "topk", 1, 1)
        .expect("expected generic list topk row");
    assert_eq!(topk.return_kind, IntrinsicReturnKind::TopKPair);
    assert_eq!(topk.params, &[IntrinsicParamKind::IntIndex]);
    assert_eq!(topk.generic[0].name, "direction");
    assert_eq!(
        topk.generic[0].default,
        Some(CatalogGenericDefault::PolicyWord("descendens"))
    );
    assert_eq!(topk.valid_via_words, &["ascendens", "descendens"]);
    assert_eq!(
        topk.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TopK)
    );
    assert!(is_allocating_intrinsic(topk));
    assert!(!is_mutating_receiver(topk));
    assert!(lookup_method_generic(IntrinsicReceiver::List, "topk", 1, 0).is_none());
}

#[test]
fn tensor_topk_catalog_rows_follow_size_before_policy_and_distinct_mir_op() {
    let rank1 = lookup_method_generic(IntrinsicReceiver::Tensor, "topk", 2, 0)
        .expect("expected 0-arg tensor topk row");
    let explicit_axis = lookup_method_generic(IntrinsicReceiver::Tensor, "topk", 2, 1)
        .expect("expected 1-arg tensor topk row");
    assert_eq!(rank1.axis_arg, None);
    assert_eq!(explicit_axis.axis_arg, Some(0));
    assert_eq!(explicit_axis.params, &[IntrinsicParamKind::IntIndex]);
    for row in [rank1, explicit_axis] {
        assert_eq!(row.return_kind, IntrinsicReturnKind::TensorTopkPair);
        assert_eq!(
            row.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::TensorTopk)
        );
        assert_eq!(row.generic.len(), 2);
        assert_eq!(row.generic[0].sort, GenericParamSort::Size);
        assert_eq!(row.generic[0].default, None);
        assert_eq!(row.generic[1].sort, GenericParamSort::Policy);
        assert_eq!(
            row.generic[1].default,
            Some(CatalogGenericDefault::PolicyWord("descendens"))
        );
        assert_eq!(row.valid_via_words, &["ascendens", "descendens"]);
        assert!(is_allocating_intrinsic(row));
        assert!(!is_mutating_receiver(row));
    }
    assert!(lookup_method_generic(IntrinsicReceiver::Tensor, "topk", 2, 2).is_none());
}

#[test]
fn catalog_generic_param_sorts_are_declaration_data() {
    const DIM: &[CatalogGenericParam] = &[CatalogGenericParam::magnitudo("dim")];
    let typus = CatalogGenericParam::typus("T");
    let magnitudo = CatalogGenericParam::magnitudo("dim");
    assert_eq!(typus.sort, GenericParamSort::Type);
    assert_eq!(magnitudo.sort, GenericParamSort::Size);
    let empty_row = lookup_method(IntrinsicReceiver::List, "longitudo", 0).expect("longitudo");
    let declared = MethodIntrinsic {
        generic: DIM,
        ..*empty_row
    };
    assert_eq!(empty_row.generic_arity(), 0);
    assert_eq!(declared.generic_arity(), 1);
    assert_ne!(
        (
            empty_row.receiver,
            empty_row.faber_name,
            empty_row.generic.len(),
            empty_row.arg_count
        ),
        (
            declared.receiver,
            declared.faber_name,
            declared.generic.len(),
            declared.arg_count
        ),
        "generic arity is part of the uniqueness key"
    );
}

#[test]
fn cumulata_is_a_lista_scan_row() {
    let entry =
        lookup_method(IntrinsicReceiver::List, "cumulata", 2).expect("lista cumulata scan row");
    assert_eq!(
        entry.params,
        &[IntrinsicParamKind::Reducer, IntrinsicParamKind::Accumulator]
    );
    assert_eq!(entry.return_kind, IntrinsicReturnKind::ReducerArray);
    assert_eq!(entry.mir_kind, IntrinsicMirKind::HigherOrderScan);
    let mut types = radix_types::TypeTable::new();
    let element = types.intern(Type::Primitive(Primitive::Int));
    let lista = Type::Array(element);
    assert_eq!(
        lookup_method_for_type(&lista, "cumulata", 2).map(|row| row.faber_name),
        Some("cumulata")
    );
    assert!(lookup_method(IntrinsicReceiver::Tensor, "cumulata", 2).is_none());
}

#[test]
fn cbrt_rows_resolve() {
    let scalar = lookup_method(IntrinsicReceiver::Float, "cbrt", 0).expect("fractus cbrt row");
    assert_eq!(scalar.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert!(scalar.params.is_empty() && scalar.generic.is_empty());
    assert_eq!(
        scalar.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::ScalarMath(MirMathFunction::Cbrt))
    );

    let tensor = lookup_method(IntrinsicReceiver::Tensor, "cbrt", 0).expect("tensor cbrt row");
    assert_eq!(tensor.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert!(tensor.params.is_empty() && tensor.generic.is_empty());
    assert_eq!(
        tensor.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TensorMath(MirMathFunction::Cbrt))
    );

    assert!(
        lookup_method(IntrinsicReceiver::Float, "cbrt", 1).is_none(),
        "cbrt takes no arguments"
    );
}

#[test]
fn tensor_slice_view_classification_is_not_a_copy_or_atomic_operation() {
    let slice = lookup_method(IntrinsicReceiver::Tensor, "sectio", 2).expect("tensor slice");
    let view = lookup_method_generic(IntrinsicReceiver::Tensor, "sectio", 1, 1)
        .expect("tensor slice view");
    assert_eq!(view.mir_kind, IntrinsicMirKind::TensorSliceView);
    assert!(!view.failable);
    assert_eq!(view.generic[0].sort, GenericParamSort::Size);
    assert_eq!(view.missing_generic_issue, Some("slice_view_size_required"));
    assert_eq!(view.params, &[IntrinsicParamKind::IntIndex]);
    assert_eq!(view.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert_eq!(mir_collection_op(view), None);
    assert_eq!(mir_atomic_op(view), None);
    assert!(!mir_is_higher_order_lista(view));
    assert_eq!(mir_collection_op(slice), Some(MirCollectionOp::TensorSlice));
}

#[test]
fn byte_slice_view_classification_is_not_a_copy_or_atomic_operation() {
    let slice = lookup_method(IntrinsicReceiver::List, "sectio", 2).expect("list slice");
    let view = MethodIntrinsic {
        mir_kind: IntrinsicMirKind::ByteSliceView,
        ..*slice
    };
    assert_eq!(mir_collection_op(&view), None);
    assert_eq!(mir_atomic_op(&view), None);
    assert!(!mir_is_higher_order_lista(&view));
    assert_eq!(mir_collection_op(slice), Some(MirCollectionOp::Slice));
    assert!(slice.failable);
    assert_eq!(slice.range_checked_arg, None);
    assert_eq!(slice.axis_arg, None);
    assert!(slice.valid_via_words.is_empty());
    assert!(slice.admits_via_word("arbitrary"));
    // The view is a distinct, generically sized row, not the two-argument copy.
    let view =
        lookup_method_generic(IntrinsicReceiver::List, "sectio", 1, 1).expect("byte slice view");
    assert_eq!(view.mir_kind, IntrinsicMirKind::ByteSliceView);
    assert!(view.valid_via_words.is_empty());
    assert!(view.admits_via_word("arbitrary"));
    assert!(view.failable);
    assert_eq!(view.generic[0].sort, GenericParamSort::Size);
    assert_eq!(view.missing_generic_issue, Some("slice_view_size_required"));
    assert_eq!(view.params, &[IntrinsicParamKind::IntIndex]);
    assert_eq!(view.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert_eq!(view.excess_generic_issue, None);
    assert_eq!(view.value_arity_issue, None);
    assert_eq!(view.range_checked_arg, None);
    assert_eq!(view.axis_arg, None);
    assert!(slice.generic.is_empty());
    assert_eq!(slice.arg_count, 2);
}

#[test]
fn predicate_twins_are_boolean_lista_higher_order_rows() {
    for (name, kind) in [
        ("omnia", IntrinsicMirKind::HigherOrderAll),
        ("quilibet", IntrinsicMirKind::HigherOrderAny),
    ] {
        let entry = lookup_method(IntrinsicReceiver::List, name, 1)
            .unwrap_or_else(|| panic!("lista {name} predicate row"));
        assert_eq!(entry.params, &[IntrinsicParamKind::Predicate]);
        assert_eq!(entry.return_kind, IntrinsicReturnKind::Bool);
        assert_eq!(entry.mir_kind, kind);
        assert!(mir_is_higher_order_lista(entry));
        assert_eq!(mir_collection_op(entry), None);
        assert_eq!(mir_atomic_op(entry), None);
    }

    let mut types = radix_types::TypeTable::new();
    let element = types.intern(Type::Primitive(Primitive::Int));
    let lista = Type::Array(element);
    assert_eq!(
        lookup_method_for_type(&lista, "omnia", 1).map(|row| row.faber_name),
        Some("omnia")
    );
    assert_eq!(
        lookup_method_for_type(&lista, "quilibet", 1).map(|row| row.faber_name),
        Some("quilibet")
    );
}

#[test]
fn reperta_is_an_optional_predicate_search_row_beside_primus() {
    let entry = lookup_method(IntrinsicReceiver::List, "reperta", 1).expect("lista reperta row");
    assert_eq!(entry.params, &[IntrinsicParamKind::Predicate]);
    assert_eq!(entry.return_kind, IntrinsicReturnKind::OptionInner);
    assert_eq!(entry.mir_kind, IntrinsicMirKind::HigherOrderFind);
    assert!(mir_is_higher_order_lista(entry));
    assert_eq!(mir_collection_op(entry), None);
    assert_eq!(mir_atomic_op(entry), None);
    // One signature only: no zero-argument overload, and `primus` is untouched.
    assert!(lookup_method(IntrinsicReceiver::List, "reperta", 0).is_none());
    let primus = lookup_method(IntrinsicReceiver::List, "primus", 0).expect("primus row");
    assert_eq!(
        primus.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::First)
    );
    // The regex `inventa` row is its own row on its own receiver.
    assert!(lookup_method(IntrinsicReceiver::Regex, "reperta", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::List, "inventa", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::Regex, "inventa", 1).is_some());
}

#[test]
fn list_join_catalog_lookup_preserves_receiver_and_arity() {
    let name = super::IntrinsicId::Join.canonical_key();
    let row = lookup_method(IntrinsicReceiver::List, name, 1).expect("join row");
    assert_eq!(row.params, &[IntrinsicParamKind::String]);
    assert_eq!(row.return_kind, IntrinsicReturnKind::String);
    assert_eq!(mir_collection_op(row), Some(MirCollectionOp::Join));
    assert!(!is_mutating_receiver(row));
    assert!(lookup_method(IntrinsicReceiver::List, name, 0).is_none());
    assert!(lookup_method_for_type(&Type::Primitive(Primitive::String), name, 1).is_none());
    let mut types = radix_types::TypeTable::new();
    let element = types.primitive(Primitive::String);
    let list = types.array(element);
    assert!(lookup_method_for_type_id(list, &types, name, 1).is_some());
    assert!(
        lookup_method(
            IntrinsicReceiver::List,
            super::IntrinsicId::Extend.canonical_key(),
            1
        )
        .is_some()
    );
}

#[test]
fn extende_is_a_vacuum_list_join_row_beside_appende() {
    let entry = lookup_method(IntrinsicReceiver::List, "extende", 1).expect("lista extende row");
    assert_eq!(entry.params, &[IntrinsicParamKind::ElementArray]);
    assert_eq!(entry.return_kind, IntrinsicReturnKind::Void);
    assert_eq!(entry.mir_kind, IntrinsicMirKind::ListExtend);
    // The join is lowered element by element in MIR: it is neither a single
    // collection op nor a higher-order closure row, and it mutates its receiver.
    assert_eq!(mir_collection_op(entry), None);
    assert_eq!(mir_atomic_op(entry), None);
    assert!(!mir_is_higher_order_lista(entry));
    assert!(is_mutating_receiver(entry));
    // One signature, on lists only; `appende` (one element) is untouched.
    assert!(lookup_method(IntrinsicReceiver::List, "extende", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Queue, "extende", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::Set, "extende", 1).is_none());
    let appende = lookup_method(IntrinsicReceiver::List, "appende", 1).expect("appende row");
    assert_eq!(
        appende.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::Append)
    );
}

#[test]
fn receivers_for_type_maps_semantic_families() {
    let mut types = radix_types::TypeTable::new();
    let element = types.intern(Type::Primitive(Primitive::Int));
    let lista = Type::Array(element);
    assert_eq!(receivers_for_type(&lista), &[IntrinsicReceiver::List]);
    let capacity = types.intern_index(IndexExpr::Literal(8));
    let bounded = Type::BoundedArray { element, capacity };
    assert_eq!(receivers_for_type(&bounded), &[IntrinsicReceiver::List]);
    let bounded_textus = Type::BoundedString { capacity };
    assert_eq!(
        receivers_for_type(&bounded_textus),
        &[IntrinsicReceiver::String]
    );
    let bare_ascii = Type::Primitive(Primitive::Ascii);
    assert_eq!(
        receivers_for_type(&bare_ascii),
        &[IntrinsicReceiver::Ascii, IntrinsicReceiver::String]
    );
    let bounded_ascii = Type::BoundedAscii { capacity };
    // Bare and bounded ASCII share the textus cord vocabulary alongside `.cursor()`,
    // so family-scoped consumers (such as locale pack spelling lookup) see every text method.
    assert_eq!(
        receivers_for_type(&bounded_ascii),
        &[IntrinsicReceiver::Ascii, IntrinsicReceiver::String]
    );
    let bounded_octeti = Type::BoundedBytes { capacity };
    assert_eq!(
        receivers_for_type(&bounded_octeti),
        &[IntrinsicReceiver::List]
    );
    assert_eq!(
        lookup_method_for_type(&bounded_ascii, "longitudo", 0)
            .expect("ascii<magnitudo N>.longitudo")
            .faber_name,
        "longitudo"
    );
    assert_eq!(
        lookup_method_for_type(&bounded_textus, "appende", 1)
            .expect("textus<magnitudo N>.appende")
            .faber_name,
        "appende"
    );
    let fractus = Type::Primitive(Primitive::Float);
    assert_eq!(
        receivers_for_type(&fractus),
        &[IntrinsicReceiver::Float, IntrinsicReceiver::Numeric]
    );
    let queue = Type::Queue(element);
    let stack = Type::Stack(element);
    let bounded_queue = Type::BoundedQueue { element, capacity };
    let bounded_stack = Type::BoundedStack { element, capacity };
    assert_eq!(receivers_for_type(&queue), &[IntrinsicReceiver::Queue]);
    assert_eq!(
        receivers_for_type(&bounded_queue),
        &[IntrinsicReceiver::Queue]
    );
    assert_eq!(receivers_for_type(&stack), &[IntrinsicReceiver::Stack]);
    assert_eq!(
        receivers_for_type(&bounded_stack),
        &[IntrinsicReceiver::Stack]
    );
    assert_eq!(receivers_for_type(&Type::Error), []);
}

#[test]
fn queue_and_stack_methods_share_core_collection_walkers() {
    for (receiver, push, pop, push_op, pop_op) in [
        (
            IntrinsicReceiver::Queue,
            "appende",
            "decapita",
            MirCollectionOp::Append,
            MirCollectionOp::RemoveFirst,
        ),
        (
            IntrinsicReceiver::Stack,
            "appende",
            "detrahe",
            MirCollectionOp::Append,
            MirCollectionOp::RemoveLast,
        ),
    ] {
        let push_entry = lookup_method(receiver, push, 1).expect("queue/stack push row");
        assert_eq!(push_entry.return_kind, IntrinsicReturnKind::Void);
        assert_eq!(mir_collection_op(push_entry), Some(push_op));
        let pop_entry = lookup_method(receiver, pop, 0).expect("queue/stack pop row");
        assert_eq!(pop_entry.return_kind, IntrinsicReturnKind::OptionInner);
        assert_eq!(mir_collection_op(pop_entry), Some(pop_op));
        let length_entry = lookup_method(receiver, "longitudo", 0).expect("queue/stack length row");
        assert_eq!(length_entry.return_kind, IntrinsicReturnKind::Int);
        assert_eq!(
            mir_collection_op(length_entry),
            Some(MirCollectionOp::Length)
        );
    }
}

#[test]
fn marked_receiver_dispatch_peels_access_marker() {
    let mut types = radix_types::TypeTable::new();
    let element = types.intern(Type::Primitive(Primitive::Int));
    let lista = types.intern(Type::Array(element));
    let marked = types.reference(SemanticMutability::Mutable, lista);

    assert_eq!(
        receivers_for_type_id(marked, &types),
        &[IntrinsicReceiver::List]
    );
    let entry = lookup_method_for_type_id(marked, &types, "longitudo", 0)
        .expect("marked lista receiver resolves read intrinsic");
    assert_eq!(entry.receiver, IntrinsicReceiver::List);
}

#[test]
fn nested_access_markers_are_consistent_for_special_dispatch() {
    let mut types = radix_types::TypeTable::new();
    let capacity = types.intern_index(IndexExpr::Literal(8));
    let bounded_text = types.intern(Type::BoundedString { capacity });
    let inner = types.reference(SemanticMutability::Mutable, bounded_text);
    let nested = types.reference(SemanticMutability::Mutable, inner);

    let append = lookup_method_for_type_id(nested, &types, "appende", 1)
        .expect("bounded text fallback survives nested access markers");
    assert_eq!(append.receiver, IntrinsicReceiver::List);

    let modular = types.intern(Type::ModularWord(radix_types::NumericWidth::I8));
    let inner = types.reference(SemanticMutability::Mutable, modular);
    let nested_modular = types.reference(SemanticMutability::Mutable, inner);
    assert!(lookup_method_for_type_id(nested_modular, &types, "abs", 0).is_none());
}

#[test]
fn lookup_for_type_prefers_fractus_rows_before_shared_numeric() {
    let fractus = Type::Primitive(Primitive::Float);
    let entry =
        lookup_method_for_type(&fractus, "round", 0).expect("fractus rounding row resolves");
    assert_eq!(entry.receiver, IntrinsicReceiver::Float);
}

#[test]
fn decimal_sqrt_is_limited_to_d64_and_bare_decimal() {
    let d64 = Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::D64);
    let bare_decimal = Type::Primitive(Primitive::Decimal);
    let dec32 = Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::DecimalBits(
            radix_types::DecimalFormat::new(32, 2).expect("decimal[32, 2]"),
        ),
    );
    let i32_ty = Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32);

    assert_eq!(
        receivers_for_type(&d64),
        &[IntrinsicReceiver::Decimal, IntrinsicReceiver::Numeric]
    );
    assert_eq!(
        receivers_for_type(&bare_decimal),
        &[IntrinsicReceiver::Decimal, IntrinsicReceiver::Numeric]
    );
    assert_eq!(receivers_for_type(&dec32), &[IntrinsicReceiver::Numeric]);
    assert_eq!(
        receivers_for_type(&i32_ty),
        &[IntrinsicReceiver::WordBits, IntrinsicReceiver::Numeric]
    );

    for receiver_ty in [&d64, &bare_decimal] {
        let entry = lookup_method_for_type(receiver_ty, "sqrt", 0)
            .expect("d64 and bare decimal resolve sqrt");
        assert_eq!(entry.receiver, IntrinsicReceiver::Decimal);
        assert_eq!(entry.return_kind, IntrinsicReturnKind::SameAsReceiver);
        assert_eq!(
            mir_collection_op(entry),
            Some(MirCollectionOp::ScalarMath(MirMathFunction::Sqrt))
        );
        // Float-only scalar math stays absent on decimal receivers.
        assert!(lookup_method_for_type(receiver_ty, "exp", 0).is_none());
        assert!(lookup_method_for_type(receiver_ty, "sin", 0).is_none());
        assert!(lookup_method_for_type(receiver_ty, "rsqrt", 0).is_none());
    }

    assert!(lookup_method_for_type(&dec32, "sqrt", 0).is_none());
    assert!(lookup_method_for_type(&i32_ty, "sqrt", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "sqrt", 0).is_none());
}

#[test]
fn mir_classification_accessors_partition_rows() {
    for entry in INTRINSICS {
        let collection = mir_collection_op(entry);
        let atomic = mir_atomic_op(entry);
        let higher_order = mir_is_higher_order_lista(entry);
        // A row is exactly one of: collection-op, atomic-op, higher-order, or codegen-only.
        let classified =
            u8::from(collection.is_some()) + u8::from(atomic.is_some()) + u8::from(higher_order);
        assert!(
            classified <= 1,
            "row {:?}/{} carries multiple MIR classifications",
            entry.receiver,
            entry.faber_name
        );
    }
    let summa = lookup_method(IntrinsicReceiver::List, "summa", 0).expect("lista summa row");
    assert_eq!(mir_collection_op(summa), Some(MirCollectionOp::Sum));
    let load = lookup_method(IntrinsicReceiver::Atomic, "load", 0).expect("atomic load row");
    assert_eq!(mir_atomic_op(load), Some(MirAtomicOp::Load));
}

#[test]
fn mutating_receiver_predicate_keys_on_catalog_rows() {
    let list_reverse = lookup_method(IntrinsicReceiver::List, "inverte", 0).unwrap();
    let word_reverse = lookup_method(IntrinsicReceiver::WordBits, "inverte", 0).unwrap();
    assert!(is_mutating_receiver(list_reverse));
    assert!(!is_mutating_receiver(word_reverse));
    assert_eq!(list_reverse.return_kind, IntrinsicReturnKind::Void);
    assert_eq!(
        list_reverse.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::ReverseInPlace)
    );
    assert_eq!(
        word_reverse.mir_kind,
        IntrinsicMirKind::WordBit(radix_types::WordBitOp::Reverse)
    );
    assert_eq!(
        word_reverse.return_kind,
        IntrinsicReturnKind::SameAsReceiver
    );
    let appende = lookup_method(IntrinsicReceiver::List, "appende", 1).expect("lista appende");
    assert!(
        is_mutating_receiver(appende),
        "Lista appende is the catalog mutating-receiver fact"
    );
    let longitudo =
        lookup_method(IntrinsicReceiver::List, "longitudo", 0).expect("lista longitudo");
    assert!(
        !is_mutating_receiver(longitudo),
        "Lista longitudo is a read"
    );
    let addita = lookup_method(IntrinsicReceiver::List, "addita", 1).expect("lista addita");
    assert!(
        !is_mutating_receiver(addita),
        "Lista addita returns a new list"
    );
    let detrahe = lookup_method(IntrinsicReceiver::List, "detrahe", 0).expect("lista detrahe");
    assert!(
        is_mutating_receiver(detrahe),
        "in-place pop mutates without a Vacuum return"
    );
}

#[test]
fn atomic_operator_predicate_admits_only_atomic_surface() {
    for method in ["load", "store", "exchange", "compare_exchange"] {
        assert!(
            is_atomic_operator_method(method),
            "{method} must be an atomic operator"
        );
    }
    assert!(
        !is_atomic_operator_method("fetch_add"),
        "unregistered atomic name must not pass"
    );
}

/// MC1 ratchet, catalog side: the five registry rows on the unit-cited
/// ratchet (module-lane bijection test derives the gap set by probing the
/// real module MIR lowerer) are `CodegenOnly` and unclassified by every MIR
/// accessor — the catalog shape of "registry row with no owner".
#[test]
fn ratchet_registry_rows_are_codegen_only_and_unclassified() {
    use super::IntrinsicMirKind;
    for (receiver, name, arity, unit) in [
        (IntrinsicReceiver::Numeric, "nega", 0, "MC2"),
        (IntrinsicReceiver::Numeric, "negativa", 0, "MC2"),
        (IntrinsicReceiver::Numeric, "complementa", 0, "MC2"),
        (IntrinsicReceiver::Numeric, "complementata", 0, "MC2"),
        (IntrinsicReceiver::Vector, "crea", 0, "MC3"),
    ] {
        let entry = lookup_method(receiver, name, arity).unwrap_or_else(|| {
            panic!("ratchet row {name}/0 must stay in the registry until {unit} lands")
        });
        assert_eq!(
            entry.mir_kind,
            IntrinsicMirKind::CodegenOnly,
            "{name}/0 must stay CodegenOnly until {unit} arms it"
        );
        assert_eq!(
            mir_collection_op(entry),
            None,
            "{name}/0 has no collection op"
        );
        assert_eq!(mir_atomic_op(entry), None, "{name}/0 has no atomic op");
        assert!(
            !mir_is_higher_order_lista(entry),
            "{name}/0 is not higher-order"
        );
    }
}

/// The MC4 ratchet rows (eleven at MC4; the LSR-W0 twins joined) are AIR-lane
/// method surface, NOT catalog rows: direction 3 (AIR/device allowlist → owner)
/// is the only seam that can pin them. Axis extrema are the exception: their
/// scalar and axis methods now have catalog owners and lower through existing
/// `TensorMax` / `TensorMin` operations.
#[test]
fn air_ratchet_rows_are_absent_from_the_tensor_catalog() {
    for (name, expected) in [
        ("maxima", MirCollectionOp::TensorMax),
        ("minima", MirCollectionOp::TensorMin),
    ] {
        let entry = lookup_method(IntrinsicReceiver::Tensor, name, 0)
            .unwrap_or_else(|| panic!("tensor extremum method {name} must be registered"));
        assert_eq!(entry.mir_kind, IntrinsicMirKind::Collection(expected));
        assert_eq!(entry.return_kind, IntrinsicReturnKind::OptionInner);
    }
    for name in [
        // LSR-W0: index twins own Lista rows only; Tensor arg-index methods remain absent.
        "argmaxima",
        "argminima",
        // K5 armed `exp`, `ln` and `sqrt` as Tensor rows (the lifted math
        // functions); they left this list with that unit.
        // `activatio_tanh` stays here after the AIR-lane spelling retired to
        // canonical `tanh`: the stale alias must keep having no Tensor row,
        // while the canonical row is pinned separately below.
        "activatio_tanh",
        "summa_axis",
        "reducta",
        "cumulata",
        "mappata",
        "filtrata",
    ] {
        for arity in 0..=4 {
            assert!(
                lookup_method(IntrinsicReceiver::Tensor, name, arity).is_none(),
                "AIR ratchet row {name} gained a Tensor registry row — update the MC1 ratchet"
            );
        }
    }
    // The canonical tanh spelling is the registered zero-arity Tensor row the
    // AIR allowlist now admits (`tensor.tanh()`); the stale alias above stays
    // absent alongside it.
    let tanh = lookup_method(IntrinsicReceiver::Tensor, "tanh", 0)
        .unwrap_or_else(|| panic!("canonical tensor tanh method must be registered"));
    assert_eq!(
        tanh.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TensorMath(MirMathFunction::Tanh))
    );
}

/// G-02 (prior work, point C): the copy-out elementwise methods on the
/// Vector, Matrix and Tensor receivers use the perfect (passive) forms that
/// the Numeric family already spells. The imperative forms stay Numeric-only.
#[test]
fn vector_matrix_tensor_copy_out_elementwise_methods_use_perfect_forms() {
    let receivers = [
        IntrinsicReceiver::Vector,
        IntrinsicReceiver::Matrix,
        IntrinsicReceiver::Tensor,
    ];
    for receiver in receivers {
        for name in ["subtracta", "multiplicata", "divisa"] {
            let entry = lookup_method(receiver, name, 1)
                .unwrap_or_else(|| panic!("{receiver:?} `{name}` row must exist"));
            assert_eq!(
                entry.return_kind,
                IntrinsicReturnKind::SameAsReceiver,
                "{receiver:?} `{name}` must stay copy-out"
            );
        }
    }
    for receiver in [IntrinsicReceiver::Vector, IntrinsicReceiver::Matrix] {
        for name in ["subtrahe", "multiplica", "divida"] {
            assert!(
                lookup_method(receiver, name, 1).is_none(),
                "{receiver:?} must not keep imperative `{name}`"
            );
        }
    }
    for name in ["subtrahe", "multiplica", "divisio"] {
        assert!(
            lookup_method(IntrinsicReceiver::Tensor, name, 1).is_none(),
            "Tensor must not keep old `{name}`"
        );
    }
    for name in ["divida", "divisa"] {
        assert!(
            lookup_method(IntrinsicReceiver::Numeric, name, 1).is_some(),
            "Numeric must keep `{name}`"
        );
    }
}

/// prior work (ruling 2026-10-15): the Matrix coordinate surface has
/// three reads. `accipe/1` is the nullable read (`T ∪ none`), `apud/1` is
/// the checked read and `ponde/2` the checked store; both report an
/// out-of-range coordinate on `⇥` and share the Tensor `TensorGet` /
/// `TensorSet` MIR ops.
#[test]
fn matrix_coordinate_three_reads_rows() {
    let accipe =
        lookup_method(IntrinsicReceiver::Matrix, "accipe", 1).expect("Matrix accipe/1 row");
    assert_eq!(accipe.return_kind, IntrinsicReturnKind::OptionInner);
    assert_eq!(mir_collection_op(accipe), Some(MirCollectionOp::TensorGet));
    assert!(!accipe.failable);

    let apud = lookup_method(IntrinsicReceiver::Matrix, "apud", 1).expect("Matrix apud/1 row");
    assert_eq!(apud.return_kind, IntrinsicReturnKind::Inner);
    assert_eq!(mir_collection_op(apud), Some(MirCollectionOp::TensorGet));
    assert!(apud.failable);
    assert_eq!(apud.range_checked_arg, Some(0));

    let ponde = lookup_method(IntrinsicReceiver::Matrix, "ponde", 2).expect("Matrix ponde/2 row");
    assert_eq!(ponde.return_kind, IntrinsicReturnKind::Void);
    assert_eq!(mir_collection_op(ponde), Some(MirCollectionOp::TensorSet));
    assert!(ponde.failable);
    assert_eq!(ponde.range_checked_arg, Some(0));
}

// PD-9: the five keyed lookups must stay byte-identical to the catalog's
// linear-scan semantics. The references below mirror the pre-index scan
// bodies exactly; catalog rows carry no `PartialEq`, so results are compared
// as catalog positions (pointer identity into the static catalog).

fn method_position(entry: Option<&'static MethodIntrinsic>) -> Option<usize> {
    entry.map(|row| {
        INTRINSICS
            .iter()
            .position(|candidate| std::ptr::eq(candidate, row))
            .expect("row is a catalog member")
    })
}

fn namespace_position(entry: Option<&'static NamespaceIntrinsic>) -> Option<usize> {
    entry.map(|row| {
        NAMESPACE_INTRINSICS
            .iter()
            .position(|candidate| std::ptr::eq(candidate, row))
            .expect("namespace row is a catalog member")
    })
}

fn linear_lookup_method(
    receiver: IntrinsicReceiver,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    let mut found = None;
    for entry in INTRINSICS {
        if entry.receiver == receiver && entry.faber_name == method && entry.arg_count == arg_count
        {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

fn linear_lookup_method_named(
    receiver: IntrinsicReceiver,
    method: &str,
) -> Option<&'static MethodIntrinsic> {
    let mut found = None;
    for entry in INTRINSICS {
        if entry.receiver == receiver && entry.faber_name == method {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

fn linear_lookup_method_generic(
    receiver: IntrinsicReceiver,
    method: &str,
    generic_count: usize,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    INTRINSICS.iter().find(|entry| {
        entry.receiver == receiver
            && entry.faber_name == method
            && entry.generic.len() == generic_count
            && entry.arg_count == arg_count
    })
}

fn linear_lookup_namespace_method(
    namespace: &str,
    method: &str,
    arg_count: usize,
) -> Option<&'static NamespaceIntrinsic> {
    let mut found = None;
    for entry in NAMESPACE_INTRINSICS {
        if entry.namespace == namespace
            && entry.faber_name == method
            && entry.arg_count == arg_count
        {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

fn linear_lookup_namespace_method_by_name(
    namespace: &str,
    method: &str,
) -> Option<&'static NamespaceIntrinsic> {
    let mut found = None;
    for entry in NAMESPACE_INTRINSICS {
        if entry.namespace == namespace && entry.faber_name == method {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

#[test]
fn keyed_lookups_match_linear_scan_reference_across_the_full_key_space() {
    let receivers: HashSet<IntrinsicReceiver> =
        INTRINSICS.iter().map(|entry| entry.receiver).collect();
    let mut method_names: Vec<&str> = INTRINSICS.iter().map(|entry| entry.faber_name).collect();
    method_names.extend(["nonexistent", "unregistra"]);
    for receiver in &receivers {
        for name in &method_names {
            for arg_count in 0..=5 {
                assert_eq!(
                    method_position(lookup_method(*receiver, name, arg_count)),
                    method_position(linear_lookup_method(*receiver, name, arg_count)),
                    "lookup_method({receiver:?}, {name}, {arg_count}) drifted from the linear reference"
                );
                assert_eq!(
                    method_position(lookup_method_named(*receiver, name)),
                    method_position(linear_lookup_method_named(*receiver, name)),
                    "lookup_method_named({receiver:?}, {name}) drifted from the linear reference"
                );
            }
            for generic_count in 0..=2 {
                for arg_count in 0..=5 {
                    assert_eq!(
                        method_position(lookup_method_generic(
                            *receiver,
                            name,
                            generic_count,
                            arg_count
                        )),
                        method_position(linear_lookup_method_generic(
                            *receiver,
                            name,
                            generic_count,
                            arg_count
                        )),
                        "lookup_method_generic({receiver:?}, {name}, {generic_count}, {arg_count}) drifted from the linear reference"
                    );
                }
            }
        }
    }

    let namespaces: HashSet<&str> = NAMESPACE_INTRINSICS
        .iter()
        .map(|entry| entry.namespace)
        .collect();
    let mut namespace_names: Vec<&str> = NAMESPACE_INTRINSICS
        .iter()
        .map(|entry| entry.faber_name)
        .collect();
    namespace_names.extend(["nonexistent", "unregistra"]);
    for namespace in &namespaces {
        for name in &namespace_names {
            for arg_count in 0..=3 {
                assert_eq!(
                    namespace_position(lookup_namespace_method(namespace, name, arg_count)),
                    namespace_position(linear_lookup_namespace_method(namespace, name, arg_count)),
                    "lookup_namespace_method({namespace}, {name}, {arg_count}) drifted from the linear reference"
                );
                assert_eq!(
                    namespace_position(lookup_namespace_method_by_name(namespace, name)),
                    namespace_position(linear_lookup_namespace_method_by_name(namespace, name)),
                    "lookup_namespace_method_by_name({namespace}, {name}) drifted from the linear reference"
                );
            }
        }
    }
}

#[test]
fn keyed_index_buckets_keep_catalog_order_and_full_membership() {
    for (receiver, rows) in method_index() {
        for (name, positions) in rows {
            assert!(!positions.is_empty(), "empty bucket {receiver:?}/{name}");
            for pair in positions.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "bucket {receiver:?}/{name} left catalog order"
                );
            }
            for &position in positions {
                let row = &INTRINSICS[position];
                assert_eq!(row.receiver, *receiver);
                assert_eq!(row.faber_name, *name);
            }
        }
    }
    for (position, entry) in INTRINSICS.iter().enumerate() {
        assert!(
            method_positions(entry.receiver, entry.faber_name).contains(&position),
            "row {position} ({:?}/{}) missing from its key bucket",
            entry.receiver,
            entry.faber_name
        );
    }

    for (namespace, rows) in namespace_index() {
        for (name, positions) in rows {
            assert!(!positions.is_empty(), "empty bucket {namespace}/{name}");
            for pair in positions.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "bucket {namespace}/{name} left catalog order"
                );
            }
            for &position in positions {
                let row = &NAMESPACE_INTRINSICS[position];
                assert_eq!(row.namespace, *namespace);
                assert_eq!(row.faber_name, *name);
            }
        }
    }
    for (position, entry) in NAMESPACE_INTRINSICS.iter().enumerate() {
        assert!(
            namespace_positions(entry.namespace, entry.faber_name).contains(&position),
            "namespace row {position} ({}/{}) missing from its key bucket",
            entry.namespace,
            entry.faber_name
        );
    }
}

#[test]
fn synthetic_duplicates_return_none_and_first_match_keeps_catalog_position() {
    // The real catalogs cannot carry duplicate keys (uniqueness invariants
    // above), so the duplicate-key and first-match semantics are pinned on a
    // synthetic twin pair through the shared bucket helpers.
    let template = *lookup_method(IntrinsicReceiver::List, "longitudo", 0).expect("template row");
    let catalog: &[MethodIntrinsic] = &[
        MethodIntrinsic { ..template },
        MethodIntrinsic { ..template },
    ];

    assert!(
        unique_bucket_row(&[0, 1], catalog, |_| true).is_none(),
        "a duplicate-key bucket must resolve to None"
    );
    assert!(std::ptr::eq(
        unique_bucket_row(&[1], catalog, |_| true).expect("unique row"),
        std::ptr::addr_of!(catalog[1])
    ));
    assert!(std::ptr::eq(
        first_bucket_row(&[0, 1], catalog, |_| true).expect("first match"),
        std::ptr::addr_of!(catalog[0])
    ));
    assert!(
        std::ptr::eq(
            first_bucket_row(&[1, 0], catalog, |_| true).expect("first match"),
            std::ptr::addr_of!(catalog[1])
        ),
        "first match follows bucket (catalog) order, not row identity"
    );
}

/// Operator ruling 2026-10-15, Q-X1: `longitudo` is the element count on every
/// collection (including vector and matrix); the tensor rank and the
/// Euclidean norm are the separate `rank` and `norm` rows, and the vector
/// norm moved off `longitudo` onto `norm`.
#[test]
fn length_is_the_element_count_and_rank_and_norm_are_named_rows() {
    for receiver in [
        IntrinsicReceiver::Tensor,
        IntrinsicReceiver::Vector,
        IntrinsicReceiver::Matrix,
    ] {
        let length = lookup_method(receiver, "longitudo", 0).expect("longitudo row");
        assert!(matches!(length.return_kind, IntrinsicReturnKind::Int));
    }
    let tensor_length = lookup_method(IntrinsicReceiver::Tensor, "longitudo", 0).expect("row");
    assert_eq!(
        mir_collection_op(tensor_length),
        Some(MirCollectionOp::Length)
    );

    let rank = lookup_method(IntrinsicReceiver::Tensor, "rank", 0).expect("rank row");
    assert_eq!(mir_collection_op(rank), Some(MirCollectionOp::TensorRank));
    assert!(matches!(rank.return_kind, IntrinsicReturnKind::Int));

    let norm = lookup_method(IntrinsicReceiver::Tensor, "norm", 0).expect("tensor norm row");
    assert_eq!(mir_collection_op(norm), Some(MirCollectionOp::TensorNorm));
    assert!(matches!(norm.return_kind, IntrinsicReturnKind::Inner));

    let vector_norm = lookup_method(IntrinsicReceiver::Vector, "norm", 0).expect("vector norm");
    assert!(matches!(
        vector_norm.return_kind,
        IntrinsicReturnKind::Inner
    ));
}

#[test]
fn tensor_slice_rows_are_failable_and_keep_the_tensor_slice_operation() {
    for arity in [2, 3] {
        let row =
            lookup_method(IntrinsicReceiver::Tensor, "sectio", arity).expect("tensor sectio row");
        assert!(row.failable);
        assert_eq!(row.range_checked_arg, None);
        assert_eq!(mir_collection_op(row), Some(MirCollectionOp::TensorSlice));
        assert!(matches!(
            row.return_kind,
            IntrinsicReturnKind::SameAsReceiver
        ));
    }
}

/// Text `sectio` is failable (`⇥ E`), matching `List.sectio`, and `accipe` /
/// `apud` read `OptionStringOne`/`StringOne` on `String` and `OptionAsciiOne`/`AsciiOne` on `Ascii`.
#[test]
fn text_slice_and_element_read_rows_match_ruling_5673() {
    let slice = lookup_method(IntrinsicReceiver::String, "sectio", 2).expect("textus sectio");
    assert!(slice.failable);
    assert_eq!(mir_collection_op(slice), Some(MirCollectionOp::Slice));

    let get = lookup_method(IntrinsicReceiver::String, "accipe", 1).expect("textus accipe");
    assert!(!get.failable);
    assert_eq!(get.return_kind, IntrinsicReturnKind::OptionStringOne);
    assert_eq!(mir_collection_op(get), Some(MirCollectionOp::Index));

    let at = lookup_method(IntrinsicReceiver::String, "apud", 1).expect("textus apud");
    assert!(at.failable);
    assert_eq!(at.return_kind, IntrinsicReturnKind::StringOne);
    assert_eq!(mir_collection_op(at), Some(MirCollectionOp::Index));

    let ascii_get = lookup_method(IntrinsicReceiver::Ascii, "accipe", 1).expect("ascii accipe");
    assert!(!ascii_get.failable);
    assert_eq!(ascii_get.return_kind, IntrinsicReturnKind::OptionAsciiOne);
    assert_eq!(mir_collection_op(ascii_get), Some(MirCollectionOp::Index));

    let ascii_at = lookup_method(IntrinsicReceiver::Ascii, "apud", 1).expect("ascii apud");
    assert!(ascii_at.failable);
    assert_eq!(ascii_at.return_kind, IntrinsicReturnKind::AsciiOne);
    assert_eq!(mir_collection_op(ascii_at), Some(MirCollectionOp::Index));
}

#[test]
fn failable_scalar_arithmetic_rows_report_on_error_channel_while_add_sub_mul_do_not() {
    for name in [
        "dextra",
        "dextrata",
        "divida",
        "divisa",
        "modula",
        "modulata",
        "power",
        "sinistra",
        "sinistrata",
    ] {
        let row = lookup_method(IntrinsicReceiver::Numeric, name, 1)
            .unwrap_or_else(|| panic!("Numeric {name}/1 row"));
        assert!(row.failable, "Numeric {name}/1 must be failable");
    }
    for name in [
        "adde",
        "addita",
        "subtrahe",
        "subtracta",
        "multiplica",
        "multiplicata",
    ] {
        let row = lookup_method(IntrinsicReceiver::Numeric, name, 1)
            .unwrap_or_else(|| panic!("Numeric {name}/1 row"));
        assert!(!row.failable, "Numeric {name}/1 must not be failable");
    }
}

#[test]
fn set_inclusion_relations_use_math_stems() {
    for (name, op) in [
        ("subset", MirCollectionOp::IsStrictSubset),
        ("subseteq", MirCollectionOp::IsSubset),
        ("supset", MirCollectionOp::IsStrictSuperset),
        ("supseteq", MirCollectionOp::IsSuperset),
    ] {
        let entry = lookup_method(IntrinsicReceiver::Set, name, 1).expect("set relation");
        assert_eq!(entry.params, &[IntrinsicParamKind::SetInner]);
        assert_eq!(entry.return_kind, IntrinsicReturnKind::Bool);
        assert_eq!(entry.mir_kind, IntrinsicMirKind::Collection(op));
        assert!(lookup_method(IntrinsicReceiver::List, name, 1).is_none());
        assert!(lookup_method(IntrinsicReceiver::Set, name, 0).is_none());
    }
    assert!(lookup_method(IntrinsicReceiver::Set, "subcopia", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::Set, "supercopia", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::Set, "is_subset", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::Set, "is_superset", 1).is_none());
}

#[test]
fn shaped_compare_methods_registered_on_tensor_vector_and_matrix() {
    for receiver in [
        IntrinsicReceiver::Tensor,
        IntrinsicReceiver::Vector,
        IntrinsicReceiver::Matrix,
    ] {
        for name in ["below", "beloweq", "above", "aboveeq"] {
            let entry = lookup_method(receiver, name, 1)
                .unwrap_or_else(|| panic!("{receiver:?}.{name}/1 missing"));
            assert_eq!(entry.return_kind, IntrinsicReturnKind::Bool);
            assert_eq!(entry.mir_kind, IntrinsicMirKind::CodegenOnly);
            assert!(!entry.failable);
            assert!(lookup_method(receiver, name, 0).is_none());
        }
    }
    for non_shaped in [
        IntrinsicReceiver::Set,
        IntrinsicReceiver::List,
        IntrinsicReceiver::Range,
        IntrinsicReceiver::String,
        IntrinsicReceiver::Numeric,
    ] {
        for name in ["below", "beloweq", "above", "aboveeq"] {
            assert!(
                lookup_method(non_shaped, name, 1).is_none(),
                "{non_shaped:?} must not expose {name}"
            );
        }
    }
}

#[test]
fn attention_rows_are_available_to_exact_arity_source_lookup() {
    for arity in [3, 5] {
        let row = lookup_method(IntrinsicReceiver::Tensor, "attention", arity)
            .unwrap_or_else(|| panic!("attention/{arity} should be registered"));
        assert_eq!(row.arg_count, arity);
        assert_eq!(row.receiver, IntrinsicReceiver::Tensor);
        assert_eq!(row.return_kind, IntrinsicReturnKind::SameAsReceiver);
        assert_eq!(
            &row.params[..3],
            &[
                IntrinsicParamKind::TensorPeer,
                IntrinsicParamKind::TensorPeer,
                IntrinsicParamKind::Inner
            ]
        );
        assert_eq!(
            &row.params[3..],
            if arity == 5 {
                &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex][..]
            } else {
                &[]
            }
        );
        assert_eq!(
            row.generic,
            &[super::CatalogGenericParam::via_words(
                "mask",
                "full",
                &["full", "causal"]
            )]
        );
        assert!(row.admits_via_word("full"));
        assert!(row.admits_via_word("causal"));
        assert!(!row.admits_via_word("half"));
        assert_eq!(
            row.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::TensorBatchedAttention)
        );
        assert_eq!(row.value_arity_issue, None);
    }
    assert!(lookup_method(IntrinsicReceiver::Tensor, "attention", 4).is_none());
}

#[test]
fn indexed_gather_method_lookup() {
    let row = lookup_method(IntrinsicReceiver::Tensor, "gather", 2).unwrap();
    assert_eq!(row.receiver, IntrinsicReceiver::Tensor);
    assert_eq!(row.arg_count, 2);
    assert_eq!(row.axis_arg, Some(0));
    assert_eq!(
        row.params,
        &[
            IntrinsicParamKind::IntIndex,
            IntrinsicParamKind::TensorIntegerIds
        ]
    );
    assert_eq!(row.return_kind, IntrinsicReturnKind::GatherShape);
    assert!(row.generic.is_empty());
    assert_eq!(
        row.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TensorIndexedGather)
    );
    let existing = lookup_method(IntrinsicReceiver::Tensor, "gather", 1).unwrap();
    assert_eq!(existing.params, &[IntrinsicParamKind::TensorIndexIds]);
    assert_eq!(existing.axis_arg, None);
    assert_eq!(
        existing.mir_kind,
        IntrinsicMirKind::Collection(MirCollectionOp::TensorGather)
    );
}

#[test]
fn indexed_scatter_method_lookup() {
    let row = lookup_method(IntrinsicReceiver::Tensor, "scatter", 3).unwrap();
    assert_eq!(row.receiver, IntrinsicReceiver::Tensor);
    assert_eq!(row.arg_count, 3);
    assert_eq!(row.axis_arg, Some(0));
    assert_eq!(
        row.params,
        &[
            IntrinsicParamKind::IntIndex,
            IntrinsicParamKind::TensorIntegerIds,
            IntrinsicParamKind::TensorPeer,
        ]
    );
    assert_eq!(row.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert_eq!(row.mir_kind, IntrinsicMirKind::CodegenOnly);
    assert_eq!(
        row.generic,
        &[CatalogGenericParam::via_words(
            "policy",
            "overwrite",
            &["summa", "factum", "maxima", "minima"]
        )]
    );
    for word in ["summa", "factum", "maxima", "minima"] {
        assert!(row.admits_via_word(word));
    }
    assert!(!row.admits_via_word("overwrite"));
    assert!(!row.admits_via_word("mean"));
    for arity in 0..=4 {
        assert_eq!(
            lookup_method(IntrinsicReceiver::Tensor, "scatter", arity).is_some(),
            arity == 3
        );
    }
    assert!(lookup_method(IntrinsicReceiver::List, "scatter", 3).is_none());
}

#[test]
fn canonical_method_ids_cover_catalog_and_round_trip() {
    for key in INTRINSICS
        .iter()
        .map(|row| row.faber_name)
        .chain(super::SERMO_VIEW_METHODS.iter().map(|row| row.faber_name))
    {
        let id = super::IntrinsicId::from_canonical_key(key)
            .unwrap_or_else(|| panic!("missing intrinsic identity for {key}"));
        assert_eq!(id.canonical_key(), key);
    }
    for row in INTRINSICS {
        let id = row
            .id()
            .unwrap_or_else(|| panic!("missing row identity for {}", row.faber_name));
        assert_eq!(
            id,
            super::IntrinsicId::from_canonical_key(row.faber_name).unwrap()
        );
    }
    assert_eq!(super::IntrinsicId::from_canonical_key("not_a_method"), None);
}

#[test]
fn text_find_catalog_keeps_receiver_and_arity_distinct() {
    for arity in [1, 2] {
        let row = lookup_method(IntrinsicReceiver::String, "reperi", arity).unwrap();
        assert_eq!(row.return_kind, IntrinsicReturnKind::OptionTextIndex);
        assert_eq!(
            row.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::Find)
        );
    }
    assert!(lookup_method(IntrinsicReceiver::String, "reperi", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::List, "reperi", 1).is_none());
    assert!(lookup_method(IntrinsicReceiver::List, "reperta", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Regex, "inventa", 1).is_some());
}

#[test]
fn cross_entropy_arity_lookup_keeps_dense_and_weighted_rows_separate() {
    let mut types = radix_types::TypeTable::new();
    let float = types.intern(Type::SizedNumeric(
        Primitive::Float,
        radix_types::NumericWidth::F32,
    ));
    let rows = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let tensor = types.intern(Type::Tensor(float, shape));
    for arity in [1, 2] {
        let row = lookup_method(IntrinsicReceiver::Tensor, "cross_entropy", arity).unwrap();
        assert_eq!(row.arg_count, arity);
        assert!(std::ptr::eq(
            row,
            lookup_method_for_type_id(tensor, &types, "cross_entropy", arity).unwrap()
        ));
    }
    let dense = lookup_method(IntrinsicReceiver::Tensor, "cross_entropy", 1).unwrap();
    assert_eq!(
        mir_collection_op(dense),
        Some(MirCollectionOp::TensorCruxEntropia)
    );
    let weighted = lookup_method(IntrinsicReceiver::Tensor, "cross_entropy", 2).unwrap();
    assert_eq!(
        mir_collection_op(weighted),
        Some(MirCollectionOp::TensorCruxEntropiaInteger)
    );
    assert!(lookup_method(IntrinsicReceiver::Tensor, "cross_entropy", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Tensor, "cross_entropy", 3).is_none());
    assert!(lookup_method(IntrinsicReceiver::List, "cross_entropy", 2).is_none());
}

#[test]
fn cross_entropy_resolves_with_checked_target_type() {
    use super::cross_entropy_mir_op;
    use radix_types::{AccessMarker, NumericWidth, TypeTable};

    let mut types = TypeTable::new();
    let rows = types.intern_index(IndexExpr::Literal(2));
    let cols = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, cols]));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dense = types.intern(Type::Tensor(float, shape));
    assert_eq!(
        cross_entropy_mir_op(&types, dense, 1),
        Some(MirCollectionOp::TensorCruxEntropia)
    );
    assert_eq!(cross_entropy_mir_op(&types, dense, 2), None);
    for width in [NumericWidth::I32, NumericWidth::U32] {
        let element = types.sized_numeric(Primitive::Int, width);
        let ids = types.intern(Type::Tensor(element, rows));
        let borrowed = types.access_marker(AccessMarker::Ref, ids);
        for arity in [1, 2] {
            assert_eq!(
                cross_entropy_mir_op(&types, borrowed, arity),
                Some(MirCollectionOp::TensorCruxEntropiaInteger)
            );
        }
        assert_eq!(cross_entropy_mir_op(&types, borrowed, 0), None);
        assert_eq!(cross_entropy_mir_op(&types, borrowed, 3), None);
    }
}

#[test]
fn list_mutations_have_specialized_mir_owners() {
    for (name, kind, params) in [
        (
            "insere",
            IntrinsicMirKind::ListInsert,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::Inner][..],
        ),
        (
            "commuta",
            IntrinsicMirKind::ListSwap,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex][..],
        ),
    ] {
        let row = lookup_method(IntrinsicReceiver::List, name, 2).unwrap();
        assert_eq!(row.mir_kind, kind);
        assert_eq!(row.params, params);
        assert!(row.failable);
        assert!(is_mutating_receiver(row));
        assert_eq!(mir_collection_op(row), None);
        assert_eq!(mir_atomic_op(row), None);
        assert!(lookup_method(IntrinsicReceiver::Queue, name, 2).is_none());
        assert!(lookup_method(IntrinsicReceiver::List, name, 1).is_none());
    }
}
#[test]
fn heap_catalog_exposes_only_priority_methods_on_both_capacity_modes() {
    let mut types = radix_types::TypeTable::new();
    let int = types.primitive(radix_types::Primitive::Int);
    let zero = types.intern_index(radix_types::IndexExpr::Literal(0));
    for capacity in [None, Some(zero)] {
        let heap = types.heap(int, capacity, radix_types::HeapDirection::Descending);
        for (name, arity, op, mutates) in [
            ("inice", 1, radix_types::MirCollectionOp::HeapPush, true),
            ("exime", 0, radix_types::MirCollectionOp::HeapPop, true),
            ("inspice", 0, radix_types::MirCollectionOp::HeapPeek, false),
            ("longitudo", 0, radix_types::MirCollectionOp::Length, false),
            ("inanis", 0, radix_types::MirCollectionOp::IsEmpty, false),
        ] {
            let row = crate::lookup_method_for_type_id(heap, &types, name, arity).unwrap();
            assert_eq!(row.receiver, crate::IntrinsicReceiver::Heap);
            assert_eq!(crate::mir_collection_op(row), Some(op));
            assert_eq!(crate::is_mutating_receiver(row), mutates);
        }
        assert!(crate::lookup_method_for_type_id(heap, &types, "vacua", 0).is_none());
        assert!(crate::lookup_method_for_type_id(heap, &types, "inice", 0).is_none());
    }
}

/// The `RangeFault` reachability audit (`docs/design/built-in-error-codes.md`):
/// no intervallum method declares a `textus` alternate exit, so no range
/// receiver call can carry a built-in fault into a `⇥` channel or a
/// `fac … cape` handler. A range method that fails (`clamp` on disjoint
/// ranges) traps. Adding a failable range row or a new range method must
/// revisit that audit.
#[test]
fn range_receiver_declares_no_failable_method() {
    let mut names: Vec<&str> = INTRINSICS
        .iter()
        .filter(|entry| entry.receiver == IntrinsicReceiver::Range)
        .map(|entry| entry.faber_name)
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "clamp",
            "continet",
            "inter",
            "longitudo",
            "subset",
            "subseteq",
            "supset",
            "supseteq",
            "union"
        ]
    );
    for entry in INTRINSICS
        .iter()
        .filter(|entry| entry.receiver == IntrinsicReceiver::Range)
    {
        assert!(
            !entry.failable,
            "{} declares an alternate exit",
            entry.faber_name
        );
        assert!(
            entry.range_checked_arg.is_none(),
            "{} carries a range-checked argument",
            entry.faber_name
        );
    }
}

#[test]
fn relation_paria_row_is_allocating_and_non_mutating() {
    let row = lookup_method(IntrinsicReceiver::Point, "paria", 0)
        .expect("expected Point paria intrinsic row");
    assert_eq!(row.mir_kind, IntrinsicMirKind::CodegenOnly);
    assert_eq!(row.return_kind, IntrinsicReturnKind::RelationPairs);
    assert!(is_allocating_intrinsic(row));
    assert!(!is_mutating_receiver(row));
    assert!(lookup_method(IntrinsicReceiver::Point, "paria", 1).is_none());
}

#[test]
fn relation_fiber_rows_are_allocating_and_non_mutating() {
    for name in ["fibra_sinistra", "fibra_dextra"] {
        let row = lookup_method(IntrinsicReceiver::Point, name, 1)
            .unwrap_or_else(|| panic!("expected Point {name} intrinsic row"));
        assert_eq!(row.mir_kind, IntrinsicMirKind::CodegenOnly);
        assert_eq!(row.return_kind, IntrinsicReturnKind::RelationFiber);
        assert_eq!(row.params, &[IntrinsicParamKind::SpacePoint]);
        assert!(is_allocating_intrinsic(row));
        assert!(!is_mutating_receiver(row));
        assert!(lookup_method(IntrinsicReceiver::Point, name, 0).is_none());
        assert!(lookup_method(IntrinsicReceiver::Point, name, 2).is_none());
    }
}

#[test]
fn point_power_row_is_non_allocating_non_mutating_and_single_arity() {
    let row = lookup_method(IntrinsicReceiver::Point, "power", 1)
        .expect("expected Point power intrinsic row");
    assert_eq!(row.mir_kind, IntrinsicMirKind::CodegenOnly);
    assert_eq!(row.return_kind, IntrinsicReturnKind::SameAsReceiver);
    assert_eq!(row.params, &[IntrinsicParamKind::IntIndex]);
    assert!(!row.failable);
    assert!(!is_allocating_intrinsic(row));
    assert!(!is_mutating_receiver(row));
    assert!(lookup_method(IntrinsicReceiver::Point, "power", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Point, "power", 2).is_none());
}
