use super::*;
use radix_hir::HirId;
use radix_lexer::Span;
use radix_types::{
    GenericBindingSource as S, GenericWitness as W, ResolvedGenericBinding as B,
    ResolvedGenericCall as C,
};

#[test]
fn sexp_resolved_generic_calls_roundtrip() {
    let mut source = Interner::new();
    let name = source.intern_raw("T");
    let policy = source.intern_raw("edge");
    let calls = vec![
        C {
            call_span: Span { start: 5, end: 10 },
            call_id: Some(HirId(7)),
            callee: Some(DefId(10001)),
            bindings: vec![
                B {
                    name,
                    source: S::Explicit,
                    witness: W::Type(TypeId(3)),
                },
                B {
                    name,
                    source: S::Inferred,
                    witness: W::Size(IndexId(4)),
                },
                B {
                    name,
                    source: S::Defaulted,
                    witness: W::Policy(GenericPolicyArg::Param(policy)),
                },
            ],
        },
        C {
            call_span: Span { start: 0, end: 0 },
            call_id: None,
            callee: None,
            bindings: vec![],
        },
    ];
    let text = encode_resolved_generic_calls(&calls, &source)
        .unwrap()
        .to_string_compact();
    let mut dest = Interner::new();
    let decoded = decode_resolved_generic_calls(&parse_text(&text).unwrap(), &mut dest).unwrap();
    assert_eq!(
        text,
        encode_resolved_generic_calls(&decoded, &dest)
            .unwrap()
            .to_string_compact()
    );
    assert_eq!(decoded[0].call_id, Some(HirId(7)));
    assert_eq!(decoded[0].callee, Some(DefId(10001)));
    assert_eq!(decoded[0].call_span, Span { start: 5, end: 10 });
    assert_eq!(decoded[0].bindings[0].source, S::Explicit);
    assert_eq!(decoded[0].bindings[0].witness, W::Type(TypeId(3)));
    assert_eq!(decoded[0].bindings[1].source, S::Inferred);
    assert_eq!(decoded[0].bindings[1].witness, W::Size(IndexId(4)));
    assert_eq!(decoded[0].bindings[2].source, S::Defaulted);
    assert_eq!(
        decoded[0].bindings[2].witness,
        W::Policy(GenericPolicyArg::Param(dest.intern_raw("edge")))
    );
    assert_eq!(decoded[1].callee, None);
    assert!(decode_resolved_generic_calls(&parse_text("(resolved-generic-calls (call (span 0 0) nil nil (bindings (binding \"T\" inferred (type 4294967296)))))").unwrap(), &mut dest).is_err());
    assert!(decode_resolved_generic_calls(&parse_text("(resolved-generic-calls (call (span 0 0) nil nil (bindings (binding \"T\" bogus (size 0)))))").unwrap(), &mut dest).is_err());
}
