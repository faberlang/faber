//! Production-dispatch evidence for the cross-entropy primal and companion.
//!
//! The device package runs the AD cross-entropy primal (the two-stage
//! row-loss/mean crux program) and its generated backward companion through
//! the production device session: the CPU route (its own CPU runtime, as
//! `faber run --device cpu` builds it) and physical Metal when the hardware
//! is present. Both routes are compared with the sequential reference route
//! and, through the package's in-script epsilon-free form, with the closed-form
//! loss itself. The widened shapes cover rows and widths that are not
//! multiples of the Metal fold lane/group width, including the nightly
//! 256×49152 sweep shape.

use crate::package::clif_device::test_support::{
    ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::device::route_agreement_test::{FloatLines, assert_route};
use crate::package::device::{DeviceImageBackend, device_image_for_lowered};
use crate::package::mir::{faber_mir_seams, system_device_registry};
use faber_device_runtime::radix_device_core::error::E_DEVICE_NONE_ADMITTED;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix_kir_lower::CollectionKernelPlan;
use radix_mir_values::BufferHost;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/cross-entropy-adjoint")
}

/// The CPU device oracle.
fn run_on_reference(input: &Path) -> Vec<String> {
    run_cpu_oracle(input, &[])
}

/// The primal must plan as the ordered two-stage crux program (row loss
/// partials, then the cross-row mean) and the generated companion as its
/// row-softmax stage and its elementwise tail.
fn assert_primal_and_companion_unit_sequences(input: &Path) {
    let config = Config::default().with_target(Target::MirClif);
    let mut host = BufferHost::with_argumenta(Vec::new());
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _exit_code, _host| {
            let (image, omitted, _timing) =
                device_image_for_lowered(lowered, DeviceImageBackend::Metal, None)?;
            assert!(omitted.is_empty(), "omitted device kernels: {omitted:?}");

            let function_by_name = |name: &str| {
                validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| {
                        function
                            .name
                            .is_some_and(|found| lowered.interner.resolve(found) == name)
                    })
                    .unwrap_or_else(|| panic!("{name} function"))
                    .id
            };
            let plans_of = |name: &str| {
                let function = function_by_name(name);
                image
                    .kernels
                    .iter()
                    .filter(|(unit_function, _)| *unit_function == function)
                    .map(|(_, unit)| unit.plan.clone())
                    .collect::<Vec<CollectionKernelPlan>>()
            };
            let primal = plans_of("loss");
            assert_eq!(
                primal.len(),
                1,
                "the primal is one crux program whose two stages (row partials, cross-row mean) lower together"
            );
            assert!(
                matches!(primal[0], CollectionKernelPlan::CruxEntropia(_)),
                "the primal plans as the cross-entropy crux recipe"
            );
            assert_eq!(image.backward.len(), 1, "one generated backward companion");
            let companion = plans_of("loss_backward");
            assert_eq!(
                companion.len(),
                2,
                "the companion splits at the row softmax, then keeps its elementwise tail"
            );
            assert!(
                matches!(companion[0], CollectionKernelPlan::RowSoftmax(_)),
                "the companion's first stage is the row softmax"
            );
            assert!(
                matches!(companion[1], CollectionKernelPlan::Elementwise),
                "the companion's second stage is the elementwise tail"
            );
            Ok(())
        },
    )
    .unwrap_or_else(|diagnostics| panic!("device image construction failed: {diagnostics:?}"));
}

fn metal_available() -> bool {
    let mut registry = system_device_registry();
    match DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("Metal selection spelling"),
        MemoryBudget::new(1 << 30),
    ) {
        Ok(session) => {
            drop(session);
            true
        }
        Err(error) if error.code == E_DEVICE_NONE_ADMITTED => {
            eprintln!("no Metal device: skipped ({error})");
            false
        }
        Err(error) => panic!("failed to open Metal device session: {error}"),
    }
}

/// The package on a production device route.
fn run_on_route(device: &str, input: &Path) -> Vec<String> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(input, target, &[]))
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("{device} run failed: {err}"))
}

/// The five printed adjoint elements are reduction-derived f32 on the wide
/// shapes and may follow hardware fold order; the verdict line is exact.
fn wide_float_lines() -> FloatLines {
    vec![
        (0, Vec::new()),
        (1, Vec::new()),
        (2, Vec::new()),
        (3, Vec::new()),
        (4, Vec::new()),
    ]
}

/// `source.replace`, failing loudly when the pattern is absent: a widened
/// fixture missing one of its swaps must not pass for the base package.
fn must_replace(source: &str, from: &str, to: &str) -> String {
    assert!(
        source.contains(from),
        "the widened fixture's pattern is absent: {from:?}"
    );
    source.replace(from, to)
}

/// The package widened to `[rows, width]` with a one-hot target in rows 0 and
/// `hot_row` and hot logits at columns 0 and 3, keeping the in-script
/// closed-form loss check: row 0's target column carries softmax probability
/// `1/(1 + (width-1)·e⁻¹)` (its logit is 1); the hot row's target column
/// carries `1/((width-1) + e⁻²)` (its logit is 0 there, the -2 sits at
/// column 3); the row mean divides by the full row count.
fn widened_source(rows: usize, width: usize, hot_row: usize) -> String {
    let logits_and_targets = "    let tensor<f32, [2, 2]> logits ← [[0.0, 0.0], [0.0, 0.0]] ↦ tensor<f32, [2, 2]>\n    let tensor<f32, [2, 2]> targets ← [[1.0, 0.0], [0.0, 1.0]] ↦ tensor<f32, [2, 2]>";
    let tail = width - 1;
    let source = include_str!("../../../../corpus/device/cross-entropy-adjoint/src/main.fab");
    let source = must_replace(
        source,
        logits_and_targets,
        &format!(
            "    mut tensor<f32, [{rows}, {width}]> logits ← tf32[{rows}, {width}] {{}}\n    \
             mut tensor<f32, [{rows}, {width}]> targets ← tf32[{rows}, {width}] {{}}\n    \
             logits[[0, 0]] ← 1.0\n    \
             logits[[{hot_row}, 3]] ← -2.0\n    \
             targets[[0, 0]] ← 1.0\n    \
             targets[[{hot_row}, 7]] ← 1.0\n    \
             let tensor<f32, [{rows}, {width}]> logits_in ← logits\n    \
             let tensor<f32, [{rows}, {width}]> targets_in ← targets"
        ),
    );
    let source = must_replace(
        &source,
        "    let tensor<f32, [2, 2]> masked ← [[0.0, 0.0], [0.0, 0.0]] ↦ tensor<f32, [2, 2]>\n",
        "",
    );
    let source = must_replace(
        &source,
        "    let _ unmasked_gradients ← loss_backward(logits, targets, null, 1.0)\n    let tensor<f32, [2, 2]> unmasked_dx ← unmasked_gradients[0]\n\n    if ((unmasked_dx[[0, 0]] ↦ f64) + 0.25).abs() ≺ 0.00001 and ((unmasked_dx[[0, 1]] ↦ f64) - 0.25).abs() ≺ 0.00001 and ((unmasked_dx[[1, 0]] ↦ f64) - 0.25).abs() ≺ 0.00001 and ((unmasked_dx[[1, 1]] ↦ f64) + 0.25).abs() ≺ 0.00001 {\n        print \"gradient ok\"\n    } else {\n        print \"wrong gradient\"\n    }\n\n",
        "",
    );
    let source = must_replace(
        &source,
        "loss(logits, targets)",
        "loss(logits_in, targets_in)",
    );
    let source = must_replace(
        &source,
        "loss_backward(logits, masked, null, 1.0)",
        "loss_backward(logits_in, targets_in, null, 1.0)",
    );
    let source = must_replace(
        &source,
        "kernel loss(tensor<f32, [2, 2]> logits, tensor<f32, [2, 2]> targets) → f32",
        &format!(
            "kernel loss(tensor<f32, [{rows}, {width}]> logits, \
             tensor<f32, [{rows}, {width}]> targets) → f32"
        ),
    );
    let source = must_replace(
        &source,
        "    let tensor<f32, [2, 2]> dx ← gradients[0]",
        &format!("    let tensor<f32, [{rows}, {width}]> dx ← gradients[0]"),
    );
    let source = must_replace(
        &source,
        "    print dx[[1, 0]]\n    print dx[[1, 1]]",
        &format!(
            "    print dx[[{hot_row}, 3]]\n    print dx[[{hot_row}, 7]]\n    print dx[[{hot_row}, 9]]"
        ),
    );
    let source = must_replace(
        &source,
        "    let f64 expected ← -(0.5 + 0.0).ln()",
        &format!(
            "    let f64 em1 ← (-1.0).exp()\n    \
             let f64 em2 ← (-2.0).exp()\n    \
             let f64 p0 ← 1.0 / (1.0 + {tail}.0 * em1)\n    \
             let f64 p7 ← 1.0 / ({tail}.0 + em2)\n    \
             let f64 expected ← -(p0.ln() + p7.ln()) / {rows}.0"
        ),
    );
    must_replace(
        &source,
        "if ((got ↦ f64) - expected).abs() ≺ 0.00001 {",
        &format!(
            "if ((got ↦ f64) - expected).abs() ≺ 0.00001 and \
             (((dx[[0, 0]] ↦ f64) - (p0 - 1.0) / {rows}.0).abs() ≺ 0.0001 / {rows}.0) and \
             (((dx[[0, 1]] ↦ f64) - (1.0 - p0) / {tail}.0 / {rows}.0).abs() ≺ 0.0001 / {tail}.0 / {rows}.0) and \
             (((dx[[{hot_row}, 3]] ↦ f64) - em2 * p7 / {rows}.0).abs() ≺ 0.0001 * em2 / {tail}.0 / {rows}.0) and \
             (((dx[[{hot_row}, 7]] ↦ f64) - (p7 - 1.0) / {rows}.0).abs() ≺ 0.0001 / {rows}.0) and \
             (((dx[[{hot_row}, 9]] ↦ f64) - p7 / {rows}.0).abs() ≺ 0.0001 / {tail}.0 / {rows}.0) {{"
        ),
    )
}

fn write_widened(rows: usize, width: usize, hot_row: usize) -> (tempfile::TempDir, PathBuf) {
    let root = tempfile::tempdir().expect("widened fixture directory");
    let entry = root.path().join("main.fab");
    std::fs::write(&entry, widened_source(rows, width, hot_row))
        .expect("the widened fixture writes");
    (root, entry)
}

#[test]
fn cross_entropy_primal_and_companion_match_reference_on_production_routes() {
    let input = package();
    let reference = run_on_reference(&input);
    assert_eq!(
        reference,
        ["0.25", "0.25", "0.25", "0.25", "gradient ok", "ok"],
        "the reference route matches the package's closed-form oracle"
    );
    assert_primal_and_companion_unit_sequences(&input);

    let cpu = run_on_route("cpu", &input);
    assert_route(
        &cpu,
        &reference,
        &FloatLines::new(),
        "cpu cross-entropy adjoint",
    );

    if !metal_available() {
        return;
    }
    assert_route(
        &run_on_route("metal", &input),
        &reference,
        &FloatLines::new(),
        "Metal cross-entropy adjoint",
    );
}

#[test]
fn widened_cross_entropy_shapes_match_reference_on_production_routes() {
    let metal = metal_available();
    let floats = wide_float_lines();
    for (rows, width, hot_row) in [(2usize, 49152usize, 1usize), (257, 33, 256)] {
        let (_root, entry) = write_widened(rows, width, hot_row);
        let label = format!("[{rows}, {width}] cross-entropy adjoint");
        let reference = run_on_reference(&entry);
        assert_eq!(
            reference.last(),
            Some(&"ok".to_owned()),
            "{label}: the reference route matches the widened closed form"
        );
        assert_route(&run_on_route("cpu", &entry), &reference, &floats, &label);
        if metal {
            assert_route(&run_on_route("metal", &entry), &reference, &floats, &label);
        }
    }
}

#[test]
fn widened_cross_entropy_oracle_rejects_wrong_adjoints_on_cpu() {
    let (root, entry) = write_widened(2, 33, 1);
    let source = widened_source(2, 33, 1);
    assert_eq!(
        run_on_route("cpu", &entry).last().map(String::as_str),
        Some("ok")
    );
    for index in ["0, 0", "0, 1", "1, 3", "1, 7", "1, 9"] {
        let altered = must_replace(&source, &format!("(dx[[{index}]] ↦ f64)"), "(0.0 ↦ f64)");
        std::fs::write(root.path().join("main.fab"), altered).unwrap();
        assert_eq!(
            run_on_route("cpu", &entry).last().map(String::as_str),
            Some("wrong loss"),
            "oracle must reject zero at dx[[{index}]]"
        );
    }
}

/// The nightly `edge-clif-jit-metal` sweep shape, once: the sequential
/// reference would interpret 12.6M elements, so the two production routes are
/// judged against the package's in-script closed form and against each
/// other instead.
#[test]
fn nightly_cross_entropy_shape_matches_its_closed_form_on_production_routes() {
    let (_root, entry) = write_widened(256, 49152, 255);
    let cpu = run_on_route("cpu", &entry);
    assert_eq!(
        cpu.last(),
        Some(&"ok".to_owned()),
        "the cpu route matches the closed form on [256, 49152]"
    );

    if !metal_available() {
        return;
    }
    let metal = run_on_route("metal", &entry);
    assert_eq!(
        metal.last(),
        Some(&"ok".to_owned()),
        "the Metal route matches the closed form on [256, 49152]"
    );
    assert_route(&metal, &cpu, &wide_float_lines(), "Metal nightly shape");
}
