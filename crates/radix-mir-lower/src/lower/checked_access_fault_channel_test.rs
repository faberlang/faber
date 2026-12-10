//! A checked `apud` read whose enclosing function declares the built-in fault
//! family routes through a helper that raises payload-free variants of that
//! family on its error edge; a `textus` channel keeps the text constant.

use super::return_shape_test::with_lowered_in;
use super::*;

pub(super) fn function<'a>(lowered: &'a LoweredMirUnit<'_>, name: &str) -> &'a MirFunction {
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

/// Payload-free variant `DefId`s constructed in every function whose error channel is `channel`.
fn family_raise_variants(lowered: &LoweredMirUnit<'_>, channel: MirType) -> Vec<DefId> {
    let mut variants = Vec::new();
    for function in &lowered.validated.program().functions {
        if function.error_ty != Some(channel) {
            continue;
        }
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Construct { aggregate, .. } = &statement.kind
                    && let MirAggregateKind::EnumVariant(variant_def) = aggregate.kind
                    && aggregate.ty == channel
                {
                    variants.push(variant_def);
                }
            }
        }
    }
    variants
}

const SOURCE: &str = "
functio per_indicem(lista<numerus> xs) → numerus ⇥ IndexFault {
    redde xs.apud(1)
}

functio from_text(textus s) → textus ⇥ IndexFault {
    redde s.apud(0)
}

functio per_clavem(tabula<textus, numerus> m) → numerus ⇥ MapFault {
    redde m.apud(\"k\")
}

functio per_textum(lista<numerus> xs) → numerus ⇥ textus {
    redde xs.apud(1)
}

functio per_fenestram(lista<numerus> xs) → lista<numerus> ⇥ IndexFault {
    redde xs.sectio(0, 1)
}

functio fenestra_textus(textus s) → textus ⇥ IndexFault {
    redde s.sectio(0, 1)
}
";

#[test]
fn family_channel_checked_read_raises_its_exact_variants() {
    with_lowered_in("la", SOURCE, |lowered| {
        let index = function(lowered, "per_indicem")
            .error_ty
            .expect("IndexFault channel");
        let map = function(lowered, "per_clavem")
            .error_ty
            .expect("MapFault channel");
        assert_ne!(index, map, "each family keeps its own channel type");
        let index_variants = family_raise_variants(lowered, index);
        assert_eq!(
            index_variants.len(),
            6,
            "the IndexFault helpers raise 2 variants each: 2 reads (NegativeIndex + past-end) and 2 windows"
        );
        let distinct_index: std::collections::HashSet<_> = index_variants.iter().copied().collect();
        assert_eq!(
            distinct_index.len(),
            5,
            "NegativeIndex is shared; list/text past-end and list/text window raise distinct variants"
        );
        assert_eq!(
            family_raise_variants(lowered, map).len(),
            1,
            "the MapFault helper raises the missing-key variant"
        );
        let text = function(lowered, "per_textum")
            .error_ty
            .expect("textus channel");
        assert!(
            family_raise_variants(lowered, text).is_empty(),
            "the text channel keeps its text constant"
        );
    })
    .expect("family-channel checked reads lower and validate");
}

#[test]
fn local_text_handler_in_family_function_keeps_text_channel() {
    let source = "
functio f(lista<numerus> xs) → numerus ⇥ IndexFault {
    fac {
        redde xs.apud(1)
    } cape err {
        redde 0
    }
}
";
    with_lowered_in("la", source, |lowered| {
        let index = function(lowered, "f").error_ty.expect("IndexFault channel");
        assert!(
            family_raise_variants(lowered, index).is_empty(),
            "a local cape handler keeps the textus channel instead of raising IndexFault"
        );
    })
    .expect("local textus handler inside IndexFault function lowers and validates");
}
