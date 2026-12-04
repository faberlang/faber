use super::*;
use crate::{CaptureFactWire, CaptureModeWire, FunctionFactTableWire, FunctionFactWire};
use radix_types::SemanticParamMode;

#[test]
fn sexp_function_facts_roundtrip_and_order() {
    let fact = FunctionFactWire {
        has_direct_failure: true,
        may_fail: false,
        is_async: true,
        is_generator: false,
        requires_await: true,
        call_edges: vec![DefId(10002), DefId(10001)],
        captures: vec![
            CaptureFactWire {
                def_id: DefId(10002),
                mode: CaptureModeWire::Mutate,
            },
            CaptureFactWire {
                def_id: DefId(10001),
                mode: CaptureModeWire::Consume,
            },
        ],
        param_modes: vec![
            (DefId(10002), SemanticParamMode::Ref),
            (DefId(10001), SemanticParamMode::Move),
        ],
        err_ty: Some(TypeId(42)),
    };
    let table = FunctionFactTableWire {
        entries: vec![(DefId(10002), fact.clone()), (DefId(10001), fact.clone())],
        entry: Some(fact),
    };
    let mut reordered = table.clone();
    reordered.entries.reverse();
    for fact in reordered
        .entries
        .iter_mut()
        .map(|(_, fact)| fact)
        .chain(reordered.entry.iter_mut())
    {
        fact.call_edges.reverse();
        fact.captures.reverse();
        fact.param_modes.reverse();
    }
    let encoded = encode_function_facts(&table).unwrap().to_string_compact();
    assert_eq!(
        encoded,
        encode_function_facts(&reordered)
            .unwrap()
            .to_string_compact()
    );
    let decoded = decode_function_facts(&parse_text(&encoded).unwrap()).unwrap();
    let mut expected = reordered;
    expected.entries.sort_by_key(|(id, _)| id.0);
    assert_eq!(decoded, expected);
    assert_eq!(decoded.entries[0].0, DefId(10001));
    assert_eq!(
        decoded.entry.as_ref().unwrap().call_edges,
        vec![DefId(10001), DefId(10002)]
    );
    assert_eq!(decoded.entry.as_ref().unwrap().err_ty, Some(TypeId(42)));
    assert_eq!(
        encode_function_facts(&decoded).unwrap().to_string_compact(),
        encoded
    );
    let empty = FunctionFactTableWire {
        entries: vec![],
        entry: None,
    };
    assert_eq!(
        decode_function_facts(&encode_function_facts(&empty).unwrap()).unwrap(),
        empty
    );
    assert!(
        decode_function_facts(&parse_text("(function-facts (entries) (fact))").unwrap()).is_err()
    );
}
