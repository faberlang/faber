//! Run-time size bindings and size arithmetic inside kernels must lower and validate.
//!
//! Reproduces the fusion-containment failure: a kernel with `<magnitudo NR, …>` size
//! parameters reads them in i64 arithmetic (`NR - 2`, `.minimus(NR - 1)`), while the
//! caller binds the size from a run-time integer (`sit magnitudo NR ← nr`) and builds a
//! tensor at that extent. Device form lifts arithmetic operands to the result width, so
//! integer-constant operands convert with their plain `numerus` MIR carrier as the
//! declared source; host form keeps store-directed conversions consistent with the value
//! it lowered. Ordinary scalar extremum and rounding methods on matching widths must keep
//! their direct call form beside the lift. The `campus_sparc.fab` kernel shapes (`interpola`,
//! `integra_orbitae`) exercise the same constructs end to end and must lower and validate
//! in device and host form.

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
    sit signatus nr ← 5
    sit magnitudo NR ← nr
    varia tensor<f32, [magnitudo NR]> c ← tf32[magnitudo NR] {}
    varia tensor<f32, [magnitudo 2]> r ← tf32[magnitudo 2] {}
    k<magnitudo NR, magnitudo 2>(c, r)
}
";

fn dump_with(kernel_lowering: KernelLowering) -> (String, radix_types::TypeTable) {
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
    (dump_program(lowered.validated.program()), unit.types)
}

/// `ty#N` ids shift when the type-interning order changes, so tests read the ids
/// out of the dump and check the interned types they name instead of hard-coding
/// the numbers.
fn conversion_type_ids(line: &str) -> (u32, u32) {
    let source = line
        .split_once("runtime ty#")
        .expect("conversion names its source type")
        .1;
    let target = line
        .split_once(" -> ty#")
        .expect("conversion names its target type")
        .1;
    let parse = |text: &str| -> u32 {
        text.split(|c: char| !c.is_ascii_digit())
            .next()
            .expect("type id has digits")
            .parse()
            .expect("type id is numeric")
    };
    (parse(source), parse(target))
}

fn call_result_type_id(line: &str) -> u32 {
    let result = line
        .split_once(" -> ty#")
        .expect("collection call names its result type")
        .1;
    result
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .expect("type id has digits")
        .parse()
        .expect("type id is numeric")
}

#[test]
fn kernel_size_arithmetic_with_runtime_size_binding_lowers_device_form() {
    let (dump, types) = dump_with(KernelLowering::Device);
    let line_with = |needle: &str| {
        dump.lines()
            .find(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("missing `{needle}` in:\n{dump}"))
    };
    // The `2` of `NR - 2` converts at its plain-`numerus` MIR carrier into the i64
    // join, and the `.minimus(NR - 1)` receiver lifts to the call's i64 width
    // beside the i32 size read that feeds the argument.
    let constant_line = line_with("(const signed 2)");
    let (constant_source, constant_target) = conversion_type_ids(constant_line);
    assert_eq!(
        types.get(radix_types::TypeId(constant_source)),
        &radix_types::Type::Primitive(radix_types::Primitive::Int),
        "constant width-lift must declare the plain signatus carrier:\n{dump}"
    );
    assert_eq!(
        types.get(radix_types::TypeId(constant_target)),
        &radix_types::Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::I64),
        "constant width-lift must land on the i64 join:\n{dump}"
    );

    let receiver_line = line_with("(%9)");
    let (_, receiver_target) = conversion_type_ids(receiver_line);
    let argument_line = line_with("%13 = runtime convert runtime");
    assert!(
        argument_line.contains("(%12)"),
        "clamp argument conversion must consume %12 and produce %13:\n{dump}"
    );
    let (_, argument_target) = conversion_type_ids(argument_line);
    let call_line = line_with("runtime collection minimum(%10, %13)");
    let call_type = call_result_type_id(call_line);
    assert_eq!(
        types.get(radix_types::TypeId(call_type)),
        &radix_types::Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::I64),
        "clamp call must land at the lifted i64 width:\n{dump}"
    );
    assert_eq!(
        receiver_target, call_type,
        "clamp receiver must lift to the call result width:\n{dump}"
    );
    assert_eq!(
        argument_target, call_type,
        "clamp argument must lift to the call result width:\n{dump}"
    );
    assert_eq!(
        constant_target, call_type,
        "constant and clamp lifts must join at the same width:\n{dump}"
    );
}

#[test]
fn kernel_size_arithmetic_with_runtime_size_binding_lowers_host_form() {
    let (dump, _) = dump_with(KernelLowering::Host);
    assert!(
        dump.contains("runtime collection minimum("),
        "host form must keep the clamp call:\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime"),
        "host form must keep its store-directed conversions:\n{dump}"
    );
}

/// The `interpola` kernel shape from `corpus/simulations/fusion-containment/src/campus_sparc.fab`
/// (trimmed to its size-constructs): a run-time size binding feeding `NR - 2` clamps,
/// `((NR - 1) ↦ f32)` bounds tests and stores, a `cellula(...).maximus(0).minimus(...)`
/// call-result receiver, and 3-D coefficient reads at computed i64 indices, storing
/// into a walked output tensor. Both lowering forms must validate.
#[test]
fn campus_sparc_interpola_kernel_shape_lowers_and_validates() {
    let source = r"
nucleum cellula(f32 coordinata, i64 ultima) → i64 {
    varia i64 index ← 0

    itera ante ultima dum ¬ (((index + 1) ↦ f32) ≻ coordinata) {
        index ← index + 1
    }

    redde index.maximus(0).minimus(ultima)
}

@ publica
nucleum interpola<magnitudo NR, magnitudo NZ, magnitudo N>(tensor<f32, [NR, NZ, 8]> coefficientes, tensor<f32, [N]> radii, varia tensor<f32, [N]> psi_exitu, f32 r_min, f32 dr, f32 dz) → vacuum {
    itera ex radii apud [q] filum lane sit radius {
        sit f32 altitudo ← radii[[q]]
        varia f32 qr ← (radius - r_min) / dr
        varia f32 qz ← (altitudo - r_min) / dz

        si qr ≽ ((NR - 1) ↦ f32) {
            qr ← (NR - 1) ↦ f32
        }

        si qz ≽ ((NZ - 1) ↦ f32) {
            qz ← (NZ - 1) ↦ f32
        }

        sit i64 r_ultima ← NR - 2
        sit i64 z_ultima ← NZ - 2
        sit i64 i ← cellula(qr, r_ultima).maximus(0).minimus(r_ultima)
        sit i64 j ← cellula(qz, z_ultima).maximus(0).minimus(z_ultima)
        sit i64 ip ← (i + 1).maximus(0).minimus(NR - 1)
        sit i64 jp ← (j + 1).maximus(0).minimus(NZ - 1)
        sit f32 u ← qr - (i ↦ f32)
        sit vf32[4] psi00 ← [coefficientes[[i, j, 0]], coefficientes[[i, j, 1]], coefficientes[[i, j, 2]], coefficientes[[i, j, 3]]] ↦ vector<f32, magnitudo 4>
        sit vf32[4] psi10 ← [coefficientes[[ip, j, 0]], coefficientes[[ip, j, 1]], coefficientes[[ip, j, 2]], coefficientes[[ip, j, 3]]] ↦ vector<f32, magnitudo 4>
        psi_exitu[[q]] ← psi00[0] + psi10[1] + u
    }
}

incipit {
    sit signatus nr ← 5
    sit signatus nz ← 4
    sit magnitudo NR ← nr
    sit magnitudo NZ ← nz
    sit magnitudo N ← 2
    varia tensor<f32, [magnitudo NR, magnitudo NZ, 8]> coefficientes ← tf32[magnitudo NR, magnitudo NZ, 8] {}
    varia tensor<f32, [magnitudo N]> radii ← tf32[magnitudo N] {}
    varia tensor<f32, [magnitudo N]> psi_exitu ← tf32[magnitudo N] {}
    interpola(coefficientes, radii, varia psi_exitu, 0.1, 0.2, 0.3)
}
";
    for kernel_lowering in [KernelLowering::Device, KernelLowering::Host] {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirTypeScript),
        );
        let unit = analyze_source(&session, "interpola-shape.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
        let lowered = lower_analyzed_unit(
            unit.application_view(),
            MirLoweringOptions { kernel_lowering, ..MirLoweringOptions::default() },
        )
        .expect("MIR lowering and validation succeed");
        let dump = dump_program(lowered.validated.program());
        assert!(
            dump.contains("runtime collection minimum("),
            "the shape's clamps must survive lowering:\n{dump}"
        );
    }
}

/// The `integra_orbitae` kernel shape from `campus_sparc.fab` (trimmed to its
/// size-constructs): a lane over `tensor<i64, [N]>` whose element clamps against
/// `N - 1` and indexes a 2-D launch tensor, `((NR - 1) ↦ f32)` arithmetic, an inner
/// `dum` loop clamping `L - 1` for `lcfs` reads, and a per-particle vector store into
/// `varia tensor<vector<f32, magnitudo 4>, [N]>`. Both lowering forms must validate.
#[test]
fn campus_sparc_integra_orbitae_kernel_shape_lowers_and_validates() {
    let source = r"
@ publica
nucleum integra_orbitae<magnitudo NR, magnitudo N, magnitudo L>(tensor<f32, [NR, 8]> coefficientes, tensor<f32, [N, 6]> launches, tensor<f32, [L]> lcfs, tensor<i64, [N]> ordines, varia tensor<vector<f32, magnitudo 4>, [N]> position_momentum_exitu) → vacuum {
    itera ex ordines apud [particle] filum lane sit ordo {
        sit i64 index ← ordo.maximus(0).minimus(N - 1)
        varia f32 x ← launches[[index, 0]]
        varia f32 y ← launches[[index, 1]]
        sit f32 r_max ← ((NR - 1) ↦ f32) * 0.25
        sit f32 lcfs_step ← lcfs[[0]]
        sit i64 steps ← 3

        itera ante steps sit completed {
            sit i64 j ← completed.maximus(0).minimus(L - 1)
            sit f32 edge ← lcfs[[j]]
            x ← x + edge * 0.5
        }

        position_momentum_exitu[[particle]] ← [x, y, r_max, lcfs_step] ↦ vector<f32, magnitudo 4>
    }
}

incipit {
    sit signatus nr ← 5
    sit signatus n ← 2
    sit signatus l ← 3
    sit magnitudo NR ← nr
    sit magnitudo N ← n
    sit magnitudo L ← l
    varia tensor<f32, [magnitudo NR, 8]> coefficientes ← tf32[magnitudo NR, 8] {}
    varia tensor<f32, [magnitudo N, 6]> launches ← tf32[magnitudo N, 6] {}
    varia tensor<f32, [magnitudo L]> lcfs ← tf32[magnitudo L] {}
    varia tensor<i64, [magnitudo N]> ordines ← ti64[magnitudo N] {}
    varia tensor<vector<f32, magnitudo 4>, [magnitudo N]> exitus ← tensor<vector<f32, magnitudo 4>, [magnitudo N]> {}
    integra_orbitae(coefficientes, launches, lcfs, ordines, varia exitus)
}
";
    for kernel_lowering in [KernelLowering::Device, KernelLowering::Host] {
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirTypeScript),
        );
        let unit = analyze_source(&session, "integra-shape.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
        let lowered = lower_analyzed_unit(
            unit.application_view(),
            MirLoweringOptions { kernel_lowering, ..MirLoweringOptions::default() },
        )
        .expect("MIR lowering and validation succeed");
        let dump = dump_program(lowered.validated.program());
        assert!(
            dump.contains("runtime collection minimum("),
            "the shape's clamps must survive lowering:\n{dump}"
        );
    }
}

#[test]
fn scalar_extremum_and_rounding_methods_on_matching_widths_lower_directly() {
    // The extremum receiver lift must leave ordinary scalar calls alone: a numerus or
    // fractus receiver at the call's own width keeps the direct clamp call, `absolute`
    // and `signum` keep their receivers, and the rounding family lowers
    // directly without a failable `try_call` wrapper.
    let source = r"
incipit {
    sit signatus n ← -7
    nota n.abs()
    nota n.sign()
    nota n.minimus(3)
    nota n.maximus(3)

    sit fractus f ← -3.75
    nota f.minimus(2.5)
    nota f.maximus(2.5)
    nota f.round()
}
";
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let unit =
        analyze_source(&session, "scalar-methods.fab", source, AnalyzeRequest::default()).expect("analysis succeeds");
    // Integer arithmetic joins use an explicit i64 value type for a numerus
    // receiver; it has the same carrier width, but a distinct type id.
    assert_eq!(
        unit.types.get(radix_types::TypeId(1)),
        &radix_types::Type::Primitive(radix_types::Primitive::Int)
    );
    assert_eq!(
        unit.types.get(radix_types::TypeId(36)),
        &radix_types::Type::SizedNumeric(radix_types::Primitive::Int, radix_types::NumericWidth::I64)
    );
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
        dump.contains("runtime collection minimum(_0, const signed 3) -> ty#36"),
        "signatus clamp keeps its receiver and width:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection maximum(_0, const signed 3) -> ty#36"),
        "signatus maximum keeps its receiver and width:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection minimum(_1, const float 2.5) -> ty#2"),
        "fractus clamp keeps its receiver and width:\n{dump}"
    );
    assert!(!dump.contains("try_call"), "rounding lowers without failable try_call:\n{dump}");
    assert!(
        dump.contains("runtime collection round(_1) -> ty#1"),
        "rounding lowers directly to the round collection op:\n{dump}"
    );
}
