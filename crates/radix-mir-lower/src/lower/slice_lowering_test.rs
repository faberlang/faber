#![cfg(feature = "private-tests")]
//! Phase 2 lowering checks for proven `sectio` / `apud`, `SliceFrom`, and direct `ascii` byte ops.

use super::return_shape_test::with_lowered_in;
use super::*;

fn function<'a>(lowered: &'a LoweredMirUnit<'_>, name: &str) -> &'a MirFunction {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
        })
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn collection_ops(function: &MirFunction) -> Vec<MirCollectionOp> {
    let mut ops = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                && let MirIntrinsic::Collection(op) = call.intrinsic
            {
                ops.push(op);
            }
        }
    }
    ops
}

fn all_collection_ops(lowered: &LoweredMirUnit<'_>) -> Vec<MirCollectionOp> {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(collection_ops)
        .collect()
}

#[test]
fn proven_slice_and_at_bypass_checked_helpers_and_suffix_uses_slice_from() {
    let source = "
functio f(textus s) → textus {
    si s.initium(\"::\") {
        sit textus head ← s.sectio(0, 2)
        sit textus tail ← s.sectio(2, s.longitudo())
        sit littera ch ← s.apud(0)
        si ch ≡ ':' {
            redde head + tail
        }
        redde head + tail
    }
    redde \"\"
}
";
    with_lowered_in("la", source, |lowered| {
        assert_eq!(
            lowered.validated.program().functions.len(),
            1,
            "proven slice/at must not emit checked helper functions"
        );
        let ops = collection_ops(function(lowered, "f"));
        assert!(ops.contains(&MirCollectionOp::Slice), "ops: {ops:?}");
        assert!(ops.contains(&MirCollectionOp::SliceFrom), "ops: {ops:?}");
        assert!(ops.contains(&MirCollectionOp::Index), "ops: {ops:?}");
        assert!(
            !ops.contains(&MirCollectionOp::Length),
            "proven suffix slice must not emit call-site Length: {ops:?}"
        );
    })
    .expect("proven slice and at lower and validate");
}

#[test]
fn unproven_suffix_slice_uses_checked_slice_from_without_call_site_length() {
    let source = "
functio g(textus s, signatus k) → textus ⇥ IndexFault {
    redde s.sectio(k, s.longitudo())
}

functio h(textus s, signatus k) → textus {
    redde s.sectio(k, s.longitudo()) ⊥ \"\"
}
";
    with_lowered_in("la", source, |lowered| {
        for name in ["g", "h"] {
            let ops = collection_ops(function(lowered, name));
            assert!(
                !ops.contains(&MirCollectionOp::Length),
                "{name} must not evaluate s.longitudo() at the call site: {ops:?}"
            );
        }
        let helpers: Vec<_> = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|func| func.name.is_none())
            .collect();
        assert_eq!(helpers.len(), 2, "expected one helper per channel");
        for helper in helpers {
            let ops = collection_ops(helper);
            assert!(ops.contains(&MirCollectionOp::SliceFrom), "helper ops: {ops:?}");
            assert!(ops.contains(&MirCollectionOp::Length), "helper ops: {ops:?}");
            assert!(!ops.contains(&MirCollectionOp::Slice), "helper ops: {ops:?}");
        }
    })
    .expect("unproven suffix slices lower and validate");
}

#[test]
fn ascii_and_bounded_ascii_lower_to_text_byte_len_and_text_slice_bytes() {
    let proven_source = "
functio f(ascii s, ascii[16] b) → ascii {
    si s.longitudo() ≽ 4 et b.longitudo() ≽ 2 {
        sit ascii[2] p1 ← s.sectio(1, 3)
        sit ascii[2] p2 ← b.sectio(0, 2)
        si p1 ≡ p2 {
            redde p1
        }
        redde p2
    }
    redde ''
}
";
    with_lowered_in("la", proven_source, |lowered| {
        assert_eq!(
            lowered.validated.program().functions.len(),
            1,
            "proven ascii slices must bypass checked helpers"
        );
        let ops = collection_ops(function(lowered, "f"));
        assert_eq!(
            ops.iter()
                .filter(|&&op| op == MirCollectionOp::TextByteLen)
                .count(),
            2,
            "both ascii and ascii[16] length() must emit TextByteLen: {ops:?}"
        );
        assert_eq!(
            ops.iter()
                .filter(|&&op| op == MirCollectionOp::TextSliceBytes)
                .count(),
            2,
            "both proven ascii and ascii[16] slice() must emit TextSliceBytes: {ops:?}"
        );
        assert!(!ops.contains(&MirCollectionOp::Length), "ops: {ops:?}");
        assert!(!ops.contains(&MirCollectionOp::Slice), "ops: {ops:?}");
    })
    .expect("proven ascii slice/length lower and validate");

    let unproven_source = "
functio u(ascii s, signatus k) → ascii ⇥ IndexFault {
    redde s.sectio(0, k)
}
";
    with_lowered_in("la", unproven_source, |lowered| {
        let ops = all_collection_ops(lowered);
        assert!(ops.contains(&MirCollectionOp::TextByteLen), "ops: {ops:?}");
        assert!(ops.contains(&MirCollectionOp::TextSliceBytes), "ops: {ops:?}");
        assert!(!ops.contains(&MirCollectionOp::Length), "ops: {ops:?}");
        assert!(!ops.contains(&MirCollectionOp::Slice), "ops: {ops:?}");
    })
    .expect("unproven ascii slice lowers and validates");
}
