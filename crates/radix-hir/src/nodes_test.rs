//! Leaf-owned tests for the `HirBinOp` glyph-product helpers used by the
//! fail-closed arm sweep (typecheck, AIR/MIR lowering, backend leaves).

use super::HirBinOp;

#[test]
fn reduction_thread_directive_serialization_distinguishes_modes() {
    use super::HirFilumDirective;

    for (directive, encoded) in [
        (HirFilumDirective::Lane, "\"Lane\""),
        (HirFilumDirective::Ordered, "\"Ordered\""),
    ] {
        assert_eq!(serde_json::to_string(&directive).unwrap(), encoded);
        assert_eq!(
            serde_json::from_str::<HirFilumDirective>(encoded).unwrap(),
            directive
        );
    }
    assert!(serde_json::from_str::<HirFilumDirective>("\"Group\"").is_err());
}

#[test]
fn annotation_queries_use_canonical_typed_keys() {
    use super::{HirAnnotation, HirAnnotationField, HirAnnotationValue};
    use radix_lexer::{Interner, Span};
    use radix_syntax::{AnnotationFamily, AnnotationFieldKey, KernelTier};

    let mut interner = Interner::new();
    let span = Span::default();
    let route_family = interner.intern(AnnotationFamily::Route.canonical_name());
    let route_key = interner.intern(AnnotationFieldKey::Route.canonical_name());
    let route = interner.intern("/example");
    let annotation = HirAnnotation::with_fields(
        route_family,
        vec![HirAnnotationField {
            name: route_key,
            value: HirAnnotationValue::String(route),
            span,
        }],
        span,
    );
    assert_eq!(annotation.ad_route(&interner), Some(route));
    assert_eq!(annotation.kernel_tier(&interner), KernelTier::Default);

    let kernel = interner.intern(AnnotationFamily::Kernel.canonical_name());
    let tier = interner.intern(AnnotationFieldKey::Tier.canonical_name());
    let relaxed = interner.intern(radix_lexer::KeywordId::Laxus.canonical_key());
    let annotation = HirAnnotation::with_fields(
        kernel,
        vec![HirAnnotationField {
            name: tier,
            value: HirAnnotationValue::Symbol(relaxed),
            span,
        }],
        span,
    );
    assert_eq!(annotation.kernel_tier(&interner), KernelTier::Relaxed);
    assert_eq!(annotation.ad_route(&interner), None);
}

#[test]
fn glyph_products_classify_consistently() {
    for op in [
        HirBinOp::Dot,
        HirBinOp::Cross,
        HirBinOp::TensorProduct,
        HirBinOp::Hadamard,
        HirBinOp::HadamardDiv,
    ] {
        assert!(
            op.is_glyph_product(),
            "{op:?} must classify as a glyph product"
        );
        assert!(
            op.glyph_spelling().is_some(),
            "{op:?} must carry a glyph spelling"
        );
    }
}

#[test]
fn non_glyph_ops_do_not_classify_as_glyph_products() {
    for op in [
        HirBinOp::Add,
        HirBinOp::Mul,
        HirBinOp::Eq,
        HirBinOp::Coalesce,
        HirBinOp::InRange,
        HirBinOp::Between,
        HirBinOp::NotInRange,
        HirBinOp::NotBetween,
        HirBinOp::Contains,
        HirBinOp::NotContains,
    ] {
        assert!(
            !op.is_glyph_product(),
            "{op:?} must not classify as a glyph product"
        );
        assert_eq!(
            op.glyph_spelling(),
            None,
            "{op:?} must carry no glyph spelling"
        );
    }
}

#[test]
fn glyph_spellings_match_the_pinned_codepoints() {
    assert_eq!(HirBinOp::Dot.glyph_spelling(), Some("⋅"));
    assert_eq!(HirBinOp::Cross.glyph_spelling(), Some("×"));
    assert_eq!(HirBinOp::TensorProduct.glyph_spelling(), Some("⊗"));
    assert_eq!(HirBinOp::Hadamard.glyph_spelling(), Some("⊙"));
    assert_eq!(HirBinOp::HadamardDiv.glyph_spelling(), Some("⊘"));
}

#[test]
fn walking_an_implicit_store_reaches_its_source() {
    use super::{
        HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStoreKind,
        HirStoreSite,
    };
    use crate::visit::{HirVisitor, walk_expr};
    use radix_lexer::Span;
    use radix_types::TypeId;

    struct Literals(u32);
    impl HirVisitor for Literals {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Literal(_)) {
                self.0 += 1;
            }
            walk_expr(self, expr);
        }
    }

    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(300)),
        ty: None,
        span: Span::default(),
    };
    let store = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(TypeId(1)),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            }),
        },
        ty: None,
        span: Span::default(),
    };
    let mut literals = Literals(0);
    literals.visit_expr(&store);
    assert_eq!(literals.0, 1);
}

/// An interface snapshot written before `size_static` existed (a map without
/// that key) must still deserialize; the field is serde-defaulted to `false`.
#[test]
fn hir_local_without_size_static_deserializes() {
    use super::{DefId, HirLocal};
    use radix_lexer::Symbol;
    use serde::Deserialize;
    use serde::de::value::{Error as ValueError, MapDeserializer};
    use serde::de::{Deserializer, IntoDeserializer, Visitor};

    // The small set of value shapes the local's fields need: newtype-wrapped
    // ids, booleans, and null for absent options.
    enum FieldValue {
        U32(u32),
        Bool(bool),
        Null,
    }

    struct FieldDeserializer(FieldValue);

    impl<'de> Deserializer<'de> for FieldDeserializer {
        type Error = ValueError;

        fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
        where
            V: Visitor<'de>,
        {
            match self.0 {
                FieldValue::U32(value) => visitor.visit_u32(value),
                FieldValue::Bool(value) => visitor.visit_bool(value),
                FieldValue::Null => visitor.visit_unit(),
            }
        }

        fn deserialize_newtype_struct<V>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error>
        where
            V: Visitor<'de>,
        {
            visitor.visit_newtype_struct(self)
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct seq tuple tuple_struct map struct
            enum identifier ignored_any
        }
    }

    impl IntoDeserializer<'_, ValueError> for FieldValue {
        type Deserializer = FieldDeserializer;

        fn into_deserializer(self) -> FieldDeserializer {
            FieldDeserializer(self)
        }
    }

    let original = HirLocal {
        def_id: DefId(7),
        name: Symbol(9),
        ty: None,
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: crate::HirLocalSize::default(),
    };
    // Every field except `size_static`, matching an older snapshot's map.
    let entries = vec![
        ("def_id", FieldValue::U32(original.def_id.0)),
        ("name", FieldValue::U32(original.name.0)),
        ("ty", FieldValue::Null),
        ("init", FieldValue::Null),
        ("mutable", FieldValue::Bool(original.mutable)),
        ("is_await", FieldValue::Bool(original.is_await)),
        (
            "runtime_provided",
            FieldValue::Bool(original.runtime_provided),
        ),
        ("await_store", FieldValue::Null),
        ("size_decl", FieldValue::Bool(false)),
    ];
    let map = MapDeserializer::<_, ValueError>::new(entries.into_iter());
    let restored =
        HirLocal::deserialize(map).expect("a snapshot without size_static must still deserialize");
    assert_eq!(restored.size, super::HirLocalSize::None);

    let encoded = postcard::to_allocvec(&original).expect("HIR local serializes through postcard");
    let round_tripped: HirLocal =
        postcard::from_bytes(&encoded).expect("HIR local deserializes through postcard");
    assert_eq!(round_tripped, original);

    let json = serde_json::to_value(&original).expect("HIR local serializes as a map");
    assert_eq!(json["size_decl"], false);
    assert_eq!(json["size_static"], false);
    assert!(json.get("size").is_none(), "size flags remain flattened");
}

/// A grouped reduction keeps a source coordinate only when a plain key names
/// it; index expressions and composite keys keep every coordinate.
#[test]
fn reduced_coordinates_are_those_not_kept_as_plain_keys() {
    use super::{
        HirArrayElement, HirExpression, HirExpressionKind, HirId, reduction_reduced_coordinates,
    };
    use radix_lexer::{Span, Symbol};
    use radix_types::DefId;

    fn path(id: u32, def: DefId) -> HirExpression {
        HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(def),
            ty: None,
            span: Span::default(),
        }
    }

    fn grouped(keys: Vec<HirExpression>) -> HirExpression {
        HirExpression {
            id: HirId(100),
            kind: HirExpressionKind::Array(keys.into_iter().map(HirArrayElement::Expr).collect()),
            ty: None,
            span: Span::default(),
        }
    }

    let i = DefId(1);
    let j = DefId(2);
    let coordinates = [(i, Symbol(1)), (j, Symbol(2))];

    let only_i = grouped(vec![path(10, i)]);
    assert_eq!(
        reduction_reduced_coordinates(&coordinates, &only_i),
        vec![1]
    );

    let both = grouped(vec![path(11, i), path(12, j)]);
    assert_eq!(
        reduction_reduced_coordinates(&coordinates, &both),
        Vec::<usize>::new()
    );

    let indexed_key = HirExpression {
        id: HirId(13),
        kind: HirExpressionKind::Index(Box::new(path(14, i)), Box::new(path(15, j))),
        ty: None,
        span: Span::default(),
    };
    let indexed = grouped(vec![indexed_key]);
    assert_eq!(
        reduction_reduced_coordinates(&coordinates, &indexed),
        vec![0, 1]
    );

    let lone = path(16, i);
    assert_eq!(reduction_reduced_coordinates(&coordinates, &lone), vec![1]);
}

#[test]
fn shaped_conversion_carriers_preserve_operands_and_tails() {
    use super::{
        HirExpression, HirExpressionKind, HirId, HirLiteral, HirShapedConversion,
        HirShapedConversionAssign,
    };
    use radix_lexer::{Span, Symbol};
    use radix_types::TypeId;

    let expr = |id| {
        Box::new(HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Literal(HirLiteral::Int(id.into())),
            ty: None,
            span: Span::new(id, id + 1),
        })
    };
    let conversion = HirShapedConversion {
        operator_span: Span::default(),
        source: expr(1),
        target_element: TypeId(2),
        params: vec![Symbol(3)],
        recovery: Some(expr(4)),
        span: Span::new(1, 5),
    };
    assert_eq!(conversion.source.id, HirId(1));
    assert_eq!(conversion.target_element, TypeId(2));
    assert_eq!(conversion.params, vec![Symbol(3)]);
    assert_eq!(conversion.recovery.unwrap().id, HirId(4));
    assert_eq!(conversion.span, Span::new(1, 5));

    let assignment = HirShapedConversionAssign {
        operator_span: Span::default(),
        target: expr(5),
        source: expr(6),
        params: vec![],
        recovery: None,
        span: Span::new(5, 7),
    };
    assert_eq!(assignment.target.id, HirId(5));
    assert_eq!(assignment.source.id, HirId(6));
    assert!(assignment.params.is_empty());
    assert!(assignment.recovery.is_none());
    assert_eq!(assignment.span, Span::new(5, 7));
}

#[test]
fn policy_keyword_identities_resolve_only_for_their_operation() {
    use super::{HirReductionOp as Op, HirSortDirection as Direction};
    use radix_lexer::KeywordId;

    for (op, id) in [
        (Op::Sum, KeywordId::Summa),
        (Op::Product, KeywordId::Factum),
        (Op::Max, KeywordId::Maxima),
        (Op::Min, KeywordId::Minima),
        (Op::ArgMax, KeywordId::Argmaxima),
        (Op::ArgMin, KeywordId::Argminima),
        (Op::All, KeywordId::Omnia),
        (Op::Any, KeywordId::Quilibet),
        (Op::Count, KeywordId::Numeratio),
        (Op::First, KeywordId::Prima),
    ] {
        assert_eq!(op.keyword_id(), Some(id));
        assert_eq!(Op::from_keyword_id(id), Some(op));
        assert_eq!(Direction::from_keyword_id(id), None);
    }
    for (direction, id) in [
        (Direction::Ascending, KeywordId::Ascendens),
        (Direction::Descending, KeywordId::Descendens),
    ] {
        assert_eq!(direction.keyword_id(), Some(id));
        assert_eq!(Direction::from_keyword_id(id), Some(direction));
        assert_eq!(Op::from_keyword_id(id), None);
    }
    assert_eq!(Op::from_keyword_id(KeywordId::Via), None);
    assert_eq!(Direction::from_keyword_id(KeywordId::Via), None);
}

#[test]
fn policy_param_roundtrips_without_a_keyword_identity() {
    use super::{HirReductionOp, HirSortDirection};
    use radix_lexer::Symbol;

    let reduction = HirReductionOp::Param(Symbol(37));
    let sort = HirSortDirection::Param(Symbol(42));
    assert_eq!(reduction.keyword_key(), "");
    assert_eq!(sort.keyword_key(), "");
    assert!(!HirReductionOp::Sum.keyword_key().is_empty());
    assert!(!HirSortDirection::Descending.keyword_key().is_empty());

    let bytes = postcard::to_allocvec(&reduction).unwrap();
    assert_eq!(
        postcard::from_bytes::<HirReductionOp>(&bytes).unwrap(),
        reduction
    );
    let bytes = postcard::to_allocvec(&sort).unwrap();
    assert_eq!(
        postcard::from_bytes::<HirSortDirection>(&bytes).unwrap(),
        sort
    );
    let json = serde_json::to_string(&reduction).unwrap();
    assert_eq!(
        serde_json::from_str::<HirReductionOp>(&json).unwrap(),
        reduction
    );
    let json = serde_json::to_string(&sort).unwrap();
    assert_eq!(
        serde_json::from_str::<HirSortDirection>(&json).unwrap(),
        sort
    );
}

#[test]
fn width_constant_rewrite_preserves_values_and_identity() {
    use super::{HirExpression, HirExpressionKind as K, HirId, HirLiteral as L, HirUnOp};
    use radix_lexer::Span;
    use radix_types::{NumericWidth as W, TypeId};

    let mut expr = HirExpression {
        id: HirId(1),
        kind: K::Literal(L::Int(42)),
        ty: None,
        span: Span::default(),
    };
    let original = expr.clone();
    assert!(!expr.rewrite_width_constant(W::I8, "NAN", TypeId(3), HirId(2)));
    assert_eq!(expr, original);
    assert!(expr.rewrite_width_constant(W::I64, "MIN", TypeId(3), HirId(2)));
    assert_eq!(expr.id, HirId(1));
    assert_eq!(expr.ty, Some(TypeId(3)));
    assert_eq!(expr.span, original.span);
    let K::Unary(HirUnOp::Neg, inner) = &expr.kind else {
        panic!("expected negation")
    };
    assert_eq!(inner.id, HirId(2));
    assert_eq!(inner.ty, Some(TypeId(3)));
    assert_eq!(inner.span, expr.span);
    assert_eq!(inner.kind, K::Literal(L::Int(1 << 63)));
    assert!(expr.rewrite_width_constant(W::U64, "MAX", TypeId(4), HirId(5)));
    assert_eq!(expr.kind, K::Literal(L::Int(u64::MAX)));
    assert!(expr.rewrite_width_constant(W::F32, "MAX", TypeId(4), HirId(5)));
    assert_eq!(expr.kind, K::Literal(L::Float(f64::from(f32::MAX))));
    assert!(expr.rewrite_width_constant(W::F32, "NAN", TypeId(4), HirId(5)));
    let K::Literal(L::Float(value)) = expr.kind else {
        panic!("expected float")
    };
    assert_eq!(value.to_bits(), 0x7ff8_0000_0000_0000);
}

#[test]
fn hir_id_reexport_is_the_shared_identity() {
    let from_hir = super::HirId(42);
    let from_types: radix_types::HirId = from_hir;
    assert_eq!(serde_json::to_string(&from_types).unwrap(), "42");
    let decoded: super::HirId = serde_json::from_str("42").unwrap();
    assert_eq!(decoded, from_hir);
}
