#![cfg(feature = "private-tests")]
//! The masked CE + KL distillation loss backward corpus case, compiled.
//!
//! The admitting case of the scalar `Unary` VJP arm: the source spells its
//! class-weight constants as negated literals (`-2.0`, `-0.5`), which AIR
//! lowering emits as `Literal` + scalar `Unary { Neg }` bindings, and the
//! `Mul` VJP rule accumulates a scalar cotangent into the negation binding.
//! Before the arm existed the reverse walk refused that binding with
//! `reverse_ad_unsupported_binding` and call-graph companion generation
//! failed (E0470), so the case could not compile on any target.
//!
//! The receipt drives the real module driver over the checked-in corpus
//! source: analysis, AIR lowering, companion generation and CLIF object
//! emission, the phase that refused with E0470 before. The executed-gradient
//! oracle the case itself carries (its f64 VJP comparison, including the
//! exact-zero masked row) runs on the case's pinned clif-jit/cpu corpus route,
//! which this compile receipt feeds; the stepper's host kernels do not map
//! tensor `ln`, so a source-runner receipt is not this case's route. The
//! value-level gradient check of the new arm lives in `radix-air`'s
//! reverse-AD walk tests.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

const CASE: &str = include_str!("../../../../corpus/behavior/ad-activation/distillation-loss-backward/main.fab");

#[test]
fn distillation_loss_backward_corpus_compiles() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_locale_pack(pack),
    );
    let result = compile(&session, "main.fab", CASE, ModuleCompileRequest::default());
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::Severity::Error),
        "{:?}",
        result.diagnostics
    );
}
