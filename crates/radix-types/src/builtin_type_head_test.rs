//! Round-trip and classification tests for [`BuiltinTypeHead`].

use crate::{
    BuiltinTypeHead, CollectionKind, IntPolicy, Primitive, TensorFamilyKind, collection_type_specs,
    primitive_type_specs, tensor_family_type_specs,
};

#[test]
fn builtin_type_head_round_trips_every_catalog_and_special_head() {
    for spec in primitive_type_specs() {
        assert_eq!(
            BuiltinTypeHead::from_canonical_name(spec.text),
            Some(BuiltinTypeHead::Primitive(spec.primitive)),
            "primitive spec {}",
            spec.text
        );
        if spec.canonical {
            assert_eq!(
                BuiltinTypeHead::Primitive(spec.primitive).canonical_name(),
                spec.text
            );
        }
    }

    for spec in collection_type_specs() {
        assert_eq!(
            BuiltinTypeHead::from_canonical_name(spec.text),
            Some(BuiltinTypeHead::Collection(spec.kind))
        );
        assert_eq!(
            BuiltinTypeHead::Collection(spec.kind).canonical_name(),
            spec.text
        );
    }

    for spec in tensor_family_type_specs() {
        assert_eq!(
            BuiltinTypeHead::from_canonical_name(spec.text),
            Some(BuiltinTypeHead::TensorFamily(spec.kind))
        );
        assert_eq!(
            BuiltinTypeHead::TensorFamily(spec.kind).canonical_name(),
            spec.text
        );
    }

    let specials = [
        BuiltinTypeHead::IntPolicy(IntPolicy::Trapping),
        BuiltinTypeHead::IntPolicy(IntPolicy::Wrapping),
        BuiltinTypeHead::IntPolicy(IntPolicy::Saturating),
        BuiltinTypeHead::Words,
        BuiltinTypeHead::Pages,
        BuiltinTypeHead::Complex,
        BuiltinTypeHead::Tuple,
        BuiltinTypeHead::Record,
        BuiltinTypeHead::Series,
        BuiltinTypeHead::Error,
        BuiltinTypeHead::Trapped,
        BuiltinTypeHead::Template,
        BuiltinTypeHead::Signed,
        BuiltinTypeHead::Unsigned,
        BuiltinTypeHead::Decimal,
        BuiltinTypeHead::Frame,
        BuiltinTypeHead::Status,
        BuiltinTypeHead::Channel,
        BuiltinTypeHead::SendView,
        BuiltinTypeHead::ReceiveView,
    ];
    for head in specials {
        let name = head.canonical_name();
        assert_eq!(BuiltinTypeHead::from_canonical_name(name), Some(head));
        assert_eq!(BuiltinTypeHead::from_syntax(head.to_syntax()), head);
    }

    for spec in primitive_type_specs() {
        let head = BuiltinTypeHead::Primitive(spec.primitive);
        assert_eq!(BuiltinTypeHead::from_syntax(head.to_syntax()), head);
    }
    for spec in collection_type_specs() {
        let head = BuiltinTypeHead::Collection(spec.kind);
        assert_eq!(BuiltinTypeHead::from_syntax(head.to_syntax()), head);
    }
    for spec in tensor_family_type_specs() {
        let head = BuiltinTypeHead::TensorFamily(spec.kind);
        assert_eq!(BuiltinTypeHead::from_syntax(head.to_syntax()), head);
    }

    assert_eq!(BuiltinTypeHead::from_canonical_name("UserStruct"), None);
    assert!(BuiltinTypeHead::Collection(CollectionKind::List).is_bounded_capacity_head());
    assert!(BuiltinTypeHead::Primitive(Primitive::String).is_bounded_capacity_head());
    assert!(!BuiltinTypeHead::TensorFamily(TensorFamilyKind::Tensor).is_bounded_capacity_head());
}

#[test]
fn integer_heads_resolve_but_directional_views_do_not() {
    for (head, expected) in [
        (BuiltinTypeHead::Signed, true),
        (BuiltinTypeHead::Unsigned, true),
        (BuiltinTypeHead::SendView, false),
        (BuiltinTypeHead::ReceiveView, false),
    ] {
        assert_eq!(head.is_resolvable_builtin_head(), expected, "{head:?}");
    }
}
