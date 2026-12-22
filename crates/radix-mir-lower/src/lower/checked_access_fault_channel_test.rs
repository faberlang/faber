#![cfg(feature = "private-tests")]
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

/// Sorted `Family.Variant` display names of every payload-free raise in the lowered program.
///
/// One operation per program: every family-channel function shares one channel type, so the
/// set names exactly the variants its checked helpers raise.
fn family_raise_variant_names(lowered: &LoweredMirUnit<'_>) -> Vec<String> {
    let mut names = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Construct { aggregate, .. } = &statement.kind
                    && let MirAggregateKind::EnumVariant(variant_def) = aggregate.kind
                    && Some(aggregate.ty) == function.error_ty
                    && let Some(name) = lowered
                        .validated
                        .validation()
                        .display_names
                        .get(&variant_def)
                {
                    names.push(name.clone());
                }
            }
        }
    }
    names.sort();
    names
}

const SOURCE: &str = "
functio per_indicem(lista<signatus> xs) → signatus ⇥ IndexFault {
    redde xs.apud(1)
}

functio from_text(textus s) → textus ⇥ IndexFault {
    redde s.apud(0)
}

functio per_clavem(tabula<textus, numerus> m) → signatus ⇥ MapFault {
    redde m.apud(\"k\")
}

functio per_textum(lista<signatus> xs) → signatus ⇥ textus {
    redde xs.apud(1)
}

functio per_fenestram(lista<signatus> xs) → lista<signatus> ⇥ IndexFault {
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
fn bare_ascii_checked_read_raises_the_text_variants() {
    // Bare `ascii` is text (EBNF: ASCII-only string with `littera` elements; the
    // checker widens it to `textus`), so its family raises must match bounded
    // `ascii[N]`, which widens to `textus` before the checked helpers.
    let apud = "
functio ex_ascii(ascii s) → littera ⇥ IndexFault {
    redde s.apud(9)
}
";
    with_lowered_in("la", apud, |lowered| {
        assert_eq!(
            family_raise_variant_names(lowered),
            vec!["IndexFault.NegativeIndex", "IndexFault.TextIndexOutOfBounds"],
            "a bare ascii apud read raises the text variants, not the list ones"
        );
    })
    .expect("bare ascii apud read lowers and validates");

    let sectio = "
functio fenestra_ascii(ascii s) → textus ⇥ IndexFault {
    redde s.sectio(0, 9)
}
";
    with_lowered_in("la", sectio, |lowered| {
        assert_eq!(
            family_raise_variant_names(lowered),
            vec!["IndexFault.TextWindowOutOfBounds"],
            "a bare ascii sectio window raises the text window variant, not the list one"
        );
    })
    .expect("bare ascii sectio window lowers and validates");
}

#[test]
fn bounded_ascii_checked_read_raises_the_text_variants() {
    let source = "
functio fenestra_ascii16() → textus ⇥ IndexFault {
    sit ascii[16] s ← ' Hello '
    redde s.sectio(0, 9)
}
";
    with_lowered_in("la", source, |lowered| {
        assert_eq!(
            family_raise_variant_names(lowered),
            vec!["IndexFault.TextWindowOutOfBounds"],
            "a bounded ascii[16] sectio window widens to textus and raises the text variant"
        );
    })
    .expect("bounded ascii sectio window lowers and validates");
}

#[test]
fn local_text_handler_in_family_function_keeps_text_channel() {
    let source = "
functio f(lista<signatus> xs) → signatus ⇥ IndexFault {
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
