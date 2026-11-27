//! Run-time size bindings and size arithmetic inside kernels must lower and validate.
//!
//! Reproduces the fusion-containment failure: a kernel with `<magnitudo NR, …>` size
//! parameters reads them in i64 arithmetic (`NR - 2`, `.minimus(NR - 1)`), while the
//! caller binds the size from a run-time integer (`sit magnitudo NR ← nr`) and builds a
//! tensor at that extent. Device form lifts arithmetic operands to the result width, so
//! integer-constant operands convert with their plain `numerus` MIR carrier as the
//! declared source; host form keeps store-directed conversions consistent with the value
//! it lowered. Ordinary scalar extremum and rounding methods on matching widths must keep
//! their direct call form beside the lift.

use super::*;
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_types::KernelLowering;

/// The shipped corpus behavior case, read from disk: the `+++ faber` section body is
/// what the corpus runner hands the compiler, so this checks the exact file the
/// pipeline runs instead of a paraphrase of it.
#[test]
fn corpus_case_runtime_size_binding_lowers_and_validates() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/kernel-size-arithmetic/runtime-size-binding-feeds-kernel-i64-size-arithmetic/main.fab",
    );
    let source = std::fs::read_to_string(&path).expect("corpus case file exists");
    let after_header = source
        .split_once("+++ faber\n")
        .expect("case carries a faber section")
        .1;
    let program = after_header.split("\n+++ ").next().unwrap_or(after_header);
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let unit =
        analyze_source(&session, "main.fab", program, AnalyzeRequest::default()).expect("the corpus case analyzes");
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..MirLoweringOptions::default() },
    )
    .expect("the corpus case lowers and passes MIR validation");
    let dump = dump_program(lowered.validated.program());
    assert!(
        dump.contains("runtime collection minimum("),
        "the case's clamp must survive lowering:\n{dump}"
    );
}

const SOURCE: &str = r"
@ publica
nucleum k<magnitudo NR, magnitudo N>(tensor<f32, [NR]> c, tensor<f32, [N]> r) → vacuum {
    itera ex r apud [i] filum lane sit x {
        sit i64 u ← NR - 2
        sit f32 y ← c[[u]] + x
        sit i64 ip ← (i + 1).maximus(0).minimus(NR - 1)
    }
}

incipit {
    sit numerus nr ← 5
    sit magnitudo NR ← nr
    varia tensor<f32, [magnitudo NR]> c ← tf32[magnitudo NR] {}
    varia tensor<f32, [magnitudo 2]> r ← tf32[magnitudo 2] {}
    k<magnitudo NR, magnitudo 2>(c, r)
}
";

fn dump_with(kernel_lowering: KernelLowering) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let unit = analyze_source(&session, "runtime-size-arithmetic.fab", SOURCE, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering, ..MirLoweringOptions::default() },
    )
    .expect("MIR lowering and validation succeed");
    dump_program(lowered.validated.program())
}

#[test]
fn kernel_size_arithmetic_with_runtime_size_binding_lowers_device_form() {
    let dump = dump_with(KernelLowering::Device);
    // The `2` of `NR - 2` converts at its plain-`numerus` MIR carrier into the i64
    // join, and the `.minimus(NR - 1)` receiver lifts to the call's i64 width
    // beside the i32 size read that feeds the argument.
    assert!(
        dump.contains("runtime convert runtime ty#1 -> ty#32(const int 2) -> ty#32"),
        "constant width-lift must declare the number carrier:\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime ty#41 -> ty#32(%9) -> ty#32"),
        "clamp receiver must lift to the call result width:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection minimum(%10, %12) -> ty#32"),
        "clamp call must land at the lifted width:\n{dump}"
    );
}

#[test]
fn kernel_size_arithmetic_with_runtime_size_binding_lowers_host_form() {
    let dump = dump_with(KernelLowering::Host);
    assert!(
        dump.contains("runtime collection minimum("),
        "host form must keep the clamp call:\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime"),
        "host form must keep its store-directed conversions:\n{dump}"
    );
}

#[test]
fn scalar_extremum_and_rounding_methods_on_matching_widths_lower_directly() {
    // The extremum receiver lift must leave ordinary scalar calls alone: a numerus or
    // fractus receiver at the call's own width keeps the direct clamp call, `absolute`
    // and `signum` keep their receivers, and the rounding family keeps its failable
    // conversions.
    let source = r"
incipit {
    sit numerus n ← -7
    nota n.abs()
    nota n.signum()
    nota n.minimus(3)
    nota n.maximus(3)

    sit fractus f ← -3.75
    nota f.minimus(2.5)
    nota f.maximus(2.5)
    nota f.rotunda()
}
";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let unit =
        analyze_source(&session, "scalar-methods.fab", source, AnalyzeRequest::default()).expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("lowering succeeds");
    assert!(
        dump.contains("runtime collection absolute(_0)"),
        "absolute keeps its receiver:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection signum(_0)"),
        "signum keeps its receiver:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection minimum(_0, const int 3) -> ty#1"),
        "numerus clamp keeps its receiver and width:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection minimum(_1, const float 2.5) -> ty#2"),
        "fractus clamp keeps its receiver and width:\n{dump}"
    );
    assert!(
        dump.contains("try_call f1(_1) ok"),
        "rounding keeps its failable call form:\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime ty#2 -> ty#1 hints"),
        "rounding converts its fractus carrier to numerus:\n{dump}"
    );
}
