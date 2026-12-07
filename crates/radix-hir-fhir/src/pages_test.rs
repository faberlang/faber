//! FHIR wire round-trip tests for `Type::Pages` (schema 86).

use crate::artifact::SCHEMA_VERSION;
use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
use radix_types::{IndexExpr, Type, TypeTable};

#[test]
fn pages_type_round_trips_through_fhir() {
    const { assert!(SCHEMA_VERSION >= 86) };
    let mut types = TypeTable::new();
    let count4 = types.intern_index(IndexExpr::Literal(4));
    let p4 = types.pages(count4);
    let sym = radix_lexer::Symbol(0);
    let param_n = types.intern_index(IndexExpr::Param(sym));
    let pn = types.pages(param_n);

    let mut artifact = stub_artifact();
    artifact.types = types.snapshot();

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore");
    assert!(matches!(restored.get(p4), Type::Pages { .. }));
    assert!(matches!(restored.get(pn), Type::Pages { .. }));
    assert!(restored.is_aliasing_container(p4));
    assert!(restored.is_bounded_buffer(p4));
    assert_eq!(restored.first_authored_pages(), Some(count4));
}

#[test]
fn page_param_constraint_round_trips_through_fhir() {
    use radix_hir::{HirItemKind, HirTypeParam, HirTypeParamConstraint};
    use radix_lexer::Span;
    use radix_syntax::GenericParamKind;
    use radix_types::{FuncSig, GenericParamDescriptor, GenericParamSort, TypeParamConstraint};

    const { assert!(SCHEMA_VERSION >= 88) };
    let mut types = TypeTable::new();
    let count1 = types.intern_index(IndexExpr::Literal(1));
    let p1 = types.pages(count1);
    let sym = radix_lexer::Symbol(1);
    let param_ty = types.intern(Type::Param(sym));
    let fn_ty = types.function(FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: sym,
            sort: GenericParamSort::Type,
            constraint: TypeParamConstraint::Page,
            default: Some(radix_types::SemanticGenericParamDefault::Type(p1)),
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
            constraint: HirTypeParamConstraint::Page,
            default: Some(radix_types::SemanticGenericParamDefault::Type(p1)),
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
    assert_eq!(sig.type_params[0].constraint, TypeParamConstraint::Page);
    let HirItemKind::Function(decoded_func) = &decoded.hir.items[0].kind else {
        panic!("expected decoded item 0 to be a function");
    };
    assert_eq!(
        decoded_func.type_params[0].constraint,
        HirTypeParamConstraint::Page
    );
}
