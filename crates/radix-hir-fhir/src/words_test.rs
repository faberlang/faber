//! FHIR wire round-trip tests for unified `words[N]` ≡ `bits[32 * N]` and `<word W>` (schema 130).

use crate::artifact::SCHEMA_VERSION;
use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
use radix_types::{BitsWidth, IndexExpr, Type, TypeTable};

#[test]
fn words_type_round_trips_through_fhir() {
    const { assert!(SCHEMA_VERSION >= 130) };
    let mut types = TypeTable::new();
    let w4 = types.bits(BitsWidth::from_word_count(4).unwrap());
    let sym = radix_lexer::Symbol(0);
    let param_n = types.intern_index(IndexExpr::Param(sym));
    let scaled = radix_types::scale_index(&mut types, param_n, 32).unwrap();
    let wn = types.symbolic_bits(scaled);

    let mut artifact = stub_artifact();
    artifact.types = types.snapshot();

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore");
    assert_eq!(restored.get(w4), &Type::Bits(BitsWidth::Width(128)));
    assert!(matches!(restored.get(wn), Type::SymbolicBits { .. }));
}

#[test]
fn word_param_constraint_round_trips_through_fhir() {
    use radix_hir::{HirItemKind, HirTypeParam, HirTypeParamConstraint};
    use radix_lexer::Span;
    use radix_syntax::GenericParamKind;
    use radix_types::{FuncSig, GenericParamDescriptor, GenericParamSort, TypeParamConstraint};

    const { assert!(SCHEMA_VERSION >= 130) };
    let mut types = TypeTable::new();
    let w8 = types.bits(BitsWidth::from_word_count(8).unwrap());
    let sym = radix_lexer::Symbol(1);
    let param_ty = types.intern(Type::Param(sym));
    let fn_ty = types.function(FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: sym,
            sort: GenericParamSort::Type,
            constraint: TypeParamConstraint::Word,
            default: Some(radix_types::SemanticGenericParamDefault::Type(w8)),
        }],
        params: vec![],
        ret: param_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });

    let mut artifact = stub_artifact();
    artifact.types = types.snapshot();
    if let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind {
        func.type_params.push(HirTypeParam {
            domain: None,
            def_id: radix_hir::DefId(11),
            kind: GenericParamKind::Type,
            name: sym,
            span: Span::default(),
            constraint: HirTypeParamConstraint::Word,
            default: Some(radix_types::SemanticGenericParamDefault::Type(w8)),
        });
    } else {
        panic!("expected stub item 0 to be a function");
    }

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore");
    let Type::Func(sig) = restored.get(fn_ty) else {
        panic!("expected function signature");
    };
    assert_eq!(sig.type_params[0].constraint, TypeParamConstraint::Word);
    let HirItemKind::Function(decoded_func) = &decoded.hir.items[0].kind else {
        panic!("expected decoded item 0 to be a function");
    };
    assert_eq!(
        decoded_func.type_params[0].constraint,
        HirTypeParamConstraint::Word
    );
}
