#![cfg(feature = "private-tests")]
//! A checked `apud` read that fails inside a function declaring the built-in
//! fault family reaches an enclosing `cape` on that family's channel, where a
//! `discerne` selects the exact raised variant and a `ceterum` arm catches the
//! rest.

use super::checked_access_fault_channel_test::function;
use super::return_shape_test::with_lowered_in;

#[test]
fn raised_checked_access_variant_reaches_the_enclosing_catch() {
    // The corpus case's `+++ faber` section, without its headers; its stdout is the
    // CPU JIT proof, run after merge.
    const CASE: &str = include_str!(
        "../../../../corpus/behavior/fault-prelude/checked-access-fault-family-raises-and-matches/main.fab"
    );
    // `with_lowered_in` resolves no Norma module, so the entry block that prints
    // stays out of the lowered source.
    let source = CASE
        .split("+++ faber\n")
        .nth(1)
        .and_then(|body| body.split("\nincipit {").next())
        .expect("the case's faber section");
    with_lowered_in("la", source, |lowered| {
        let index = function(lowered, "per_indicem")
            .error_ty
            .expect("IndexFault channel");
        let map = function(lowered, "per_clavem")
            .error_ty
            .expect("MapFault channel");
        assert_ne!(index, map);
        for caller in ["indicem", "clavem"] {
            assert_eq!(
                function(lowered, caller).error_ty,
                None,
                "{caller} catches the raised fault and stays failable-free"
            );
        }
    })
    .expect("a caught family-channel checked read lowers and validates");
}

#[test]
fn raised_bare_ascii_text_variants_reach_the_enclosing_catch() {
    // The bare-ascii corpus case's `+++ faber` section, without its headers; its
    // stdout is the CPU JIT proof, run after merge.
    const CASE: &str = include_str!(
        "../../../../corpus/behavior/fault-prelude/bare-ascii-checked-access-raises-text-variants/main.fab"
    );
    let source = CASE
        .split("+++ faber\n")
        .nth(1)
        .and_then(|body| body.split("\nincipit {").next())
        .expect("the case's faber section");
    with_lowered_in("la", source, |lowered| {
        for raiser in ["ex_ascii", "fenestra_ascii", "fenestra_ascii16"] {
            assert_eq!(
                function(lowered, raiser).error_ty,
                Some(
                    function(lowered, "ex_ascii")
                        .error_ty
                        .expect("IndexFault channel")
                ),
                "{raiser} declares the family channel"
            );
        }
        for catcher in ["indicem", "fenestra", "fenestra16"] {
            assert_eq!(
                function(lowered, catcher).error_ty,
                None,
                "{catcher} catches the raised fault and stays failable-free"
            );
        }
    })
    .expect("the bare-ascii fault case lowers and validates");
}
