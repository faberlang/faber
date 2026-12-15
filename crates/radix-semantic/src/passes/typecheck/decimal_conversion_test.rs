//! decimal-widths D3: the semantic conversion/equality arms for
//! `numerus<d64>` / `numerus<d64>`.
//!
//! Matrix: within-width `≡` is exact; cross-family `≡` rejects (no
//! decimal-wins promotion). The `↦` rows are decimal↔integer
//! (round-half-even), float→decimal (string round-trip), decimal→float
//! (defined rounding), and text→decimal (text-parse row, settled at D3 —
//! consistent with plain `textus ↦ numerus`). `d64` is the only decimal width
//! (`d32` was removed, design note), so there is no decimal width conversion.

// --- equality lattice ---

// --- conversion rows: decimal ↔ integer (round-half-even) ---

// --- conversion rows: float ↔ decimal (string round-trip / defined rounding) ---

// --- conversion rows: text → decimal (settled at D3) ---

// --- CTR-02: channel contract for the builtin decimal rows ---
//
// The `textus → numerus<d64>` text-parse row is failable and keeps the
// builtin text payload law: a bare `↦` with no inline recovery is admitted
// only into a `⇥ textus` channel, and a non-text channel retains the
// `conversion_failure_channel_text_required` diagnostic. The d64→d64
// identity row is total and needs no channel. A builtin row (no conversion
// function, hence no declared `⇥ E`) never admits failable-call propagation
// through the registry seam.

use super::TypeChecker;
use crate::scope::ConversionPair;
use crate::{FuncSig, NumericWidth, Primitive, Resolver, TypeTable};
use radix_lexer::{Interner, Span};
use radix_target::Target;

#[test]
fn decimal_builtin_row_carries_no_declared_channel() {
    // A compiler-shipped builtin row has no conversion function and therefore
    // no declared `⇥ E` channel: the registry seam must not turn it into a
    // failable-call conversion. The `textus → numerus<d64>` text-parse row is
    // a real builtin conversion, and the numeric widening law is bypassed by
    // using `textus` as the thrown payload.
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let interner = Interner::new();
    let text = types.primitive(Primitive::String);
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    resolver
        .register_builtin_conversion(ConversionPair::new(text, d64), Span::new(1, 2))
        .expect("builtin row enrollment");

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.body.error_sink = Some(super::ErrorSink::Function(d64));
    let vacuum = checker.vacuum_type();
    let sig = FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: vacuum,
        err: Some(text),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let admitted = checker.reject_failable_call(&sig, crate::test_support::test_span());
    assert!(!admitted);
    assert_eq!(
        checker.expr_handoff.pending_conversion, None,
        "a builtin row must not select a conversion function"
    );
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped absence diagnostic retained");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "textus")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "d64")
    );
}
