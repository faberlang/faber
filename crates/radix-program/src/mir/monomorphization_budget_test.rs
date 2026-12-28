#![cfg(feature = "private-tests")]
//! The shared generic monomorphization budget across both specialization paths.
//!
//! Local unit admission (`monomorphize`) and merged-package admission
//! (`package_instantiate`) count the same population: newly published generic
//! keys. Synthetic helper clones never consume the budget, and reuse of an
//! exact key is free. These tests drive the real pipeline end to end: a
//! package directory lowered exactly as an interpreted run lowers it, through
//! the same prepared-package entry.

use super::driver::with_prepared_package_mir_with_cli_mode_and_consumer;
use super::{CliPlanningMode, Config, Diagnostic, PackageMirConsumer};
use radix_module::diagnostics::DiagnosticId;
use std::fs;

const PACKAGE_TOML: &str = "[package]\nname = \"mono-budget\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n";

fn write_package(dir: &std::path::Path, sources: &[(&str, &str)]) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(dir.join("faber.toml"), PACKAGE_TOML).expect("write faber.toml");
    let mut entry = None;
    for (name, body) in sources {
        fs::write(src.join(name), body).expect("write unit source");
        if *name == "main.fab" {
            entry = Some(src.join(name));
        }
    }
    entry.expect("package needs main.fab")
}

/// `count` distinct concrete shapes drive one generic callee: every call
/// publishes a fresh key. `imported` splits callee and caller across sibling
/// units that sort callee-last, so unit lowering cannot admit the keys and
/// merged-package instantiation publishes them instead. Shapes start at 3 to
/// avoid the REF-01 default dimension.
fn sized_calls(imported: bool, count: usize) -> String {
    let mut main = String::from("+++\nlocale = \"en\"\n+++\n");
    if imported {
        main.push_str("\nimport from \"./z_shapes\" z\n");
    }
    main.push_str("\n");
    if !imported {
        main.push_str(
            "fn dispatch<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {\n    return x\n}\n\n",
        );
    }
    main.push_str("main {\n");
    for n in 3..3 + count {
        let callee = if imported { "z.dispatch" } else { "dispatch" };
        main.push_str(&format!(
            "    let tensor<f32, [{n}]> t{n} ← empty\n    let _ r{n} ← {callee}<size {n}>(t{n})\n"
        ));
    }
    main.push_str("    print \"ok\"\n}\n");
    main
}

fn shaper_unit() -> String {
    "+++\nlocale = \"en\"\n+++\n\n@ public\nfn dispatch<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {\n    return x\n}\n".to_owned()
}

fn published_key_count(
    entry: &std::path::Path,
    argumenta: &[String],
) -> Result<usize, Vec<Diagnostic>> {
    with_prepared_package_mir_with_cli_mode_and_consumer(
        &Config::default(),
        entry,
        argumenta,
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| Ok(lowered.monomorphizations.len()),
    )
}

fn limit_issue(errors: &[Diagnostic]) -> String {
    errors
        .iter()
        .filter(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed))
        .filter_map(|diagnostic| diagnostic.issue().map(str::to_owned))
        .find(|issue| issue.contains("monomorphization_limit_exceeded"))
        .unwrap_or_else(|| panic!("no monomorphization limit issue in {errors:?}"))
}

/// Local admission: one unit whose own generic callee is instantiated at more
/// than 64 distinct keys. The old per-run cap of 64 refused this shape; the
/// shared 1,024-new-key budget admits it, and every key is published exactly
/// once.
#[test]
fn monomorphization_budget_local() {
    let dir = crate::test_support::test_temp_dir("mono-budget-local");
    let entry = write_package(dir.as_ref(), &[("main.fab", &sized_calls(false, 70))]);
    let keys = published_key_count(&entry, &[]).unwrap_or_else(|errors| {
        panic!("70 finite local specializations must compile under the shared budget: {errors:?}")
    });
    assert!(
        keys >= 70,
        "each distinct shape is one published key; expected at least 70, got {keys}"
    );
}

/// Local admission with > 100 distinct generic specializations in a single
/// module, driven end to end through semantic analysis and MIR lowering.
#[test]
fn monomorphization_budget_local_over_100_distinct_specializations() {
    let dir = crate::test_support::test_temp_dir("mono-budget-local-120");
    let entry = write_package(dir.as_ref(), &[("main.fab", &sized_calls(false, 120))]);
    let keys = published_key_count(&entry, &[]).unwrap_or_else(|errors| {
        panic!("120 finite local specializations must compile under the shared budget: {errors:?}")
    });
    assert!(
        keys >= 120,
        "each distinct shape is one published key; expected at least 120, got {keys}"
    );
}

/// End-to-end semantic + MIR lowering of > 100 distinct field-walk generic
/// specializations in a single module (exercising the raised semantic
/// `MAX_FIELD_WALK_MONOMORPHIZATIONS` ceiling through MIR validation).
#[test]
fn monomorphization_budget_field_walk_over_100_distinct_specializations() {
    let mut main = String::from(
        "+++\nlocale = \"en\"\n+++\n\nfn count_fields<T>(T res) → signed {\n    mut signed n ← 0\n    for from res at [k] let v {\n        n ← n + 1\n    }\n    return n\n}\n\nmain {\n    mut signed total ← 0\n",
    );
    for i in 0..120 {
        main.push_str(&format!(
            "    let record<f{i}: int> r{i} ← {{ f{i} ← {i} }}\n    total ← total + count_fields(r{i})\n"
        ));
    }
    main.push_str("    print total\n}\n");

    let dir = crate::test_support::test_temp_dir("mono-budget-field-walk-120");
    let entry = write_package(dir.as_ref(), &[("main.fab", &main)]);
    let specialized_count = with_prepared_package_mir_with_cli_mode_and_consumer(
        &Config::default(),
        &entry,
        &[],
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| {
            let count = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|func| {
                    func.name.is_some_and(|sym| {
                        lowered.interner.resolve(sym).starts_with("count_fields__")
                    })
                })
                .count();
            Ok(count)
        },
    )
    .unwrap_or_else(|errors| {
        panic!("120 field-walk specializations must lower and validate in MIR: {errors:?}")
    });
    assert_eq!(
        specialized_count, 120,
        "expected 120 materialized field-walk functions in validated MIR"
    );
}

/// Package admission: the entry sorts before the sibling that defines the
/// generic, so unit lowering cannot see the template and every key is
/// published by merged-package instantiation. The old package cap counted
/// created functions, helpers included; the shared key budget counts
/// published instances instead and admits this breadth.
#[test]
fn monomorphization_budget_package() {
    let dir = crate::test_support::test_temp_dir("mono-budget-package");
    let entry = write_package(
        dir.as_ref(),
        &[
            ("main.fab", &sized_calls(true, 70)),
            ("z_shapes.fab", &shaper_unit()),
        ],
    );
    let keys = published_key_count(&entry, &[]).unwrap_or_else(|errors| {
        panic!(
            "70 package-published specializations must compile under the shared budget: {errors:?}"
        )
    });
    assert!(
        keys >= 70,
        "package admission must publish one key per distinct shape; expected at least 70, got {keys}"
    );
}

/// Locally published keys seed the package index but do not spend its budget.
/// Repeated imported calls also reuse their key without spending another slot.
#[test]
fn monomorphization_budget_package_seeded_keys_are_free() {
    let dir = crate::test_support::test_temp_dir("mono-budget-seeded");
    let local = sized_calls(false, 1024);
    let main = local
        .replace("\nfn dispatch", "\nimport from \"./z_shapes\" z\n\nfn dispatch")
        .replace(
            "    print \"ok\"",
            "    let tensor<f32, [2]> imported ← empty\n    let _ first ← z.dispatch<size 2>(imported)\n    let _ second ← z.dispatch<size 2>(imported)\n    print \"ok\"",
        );
    let entry = write_package(
        dir.as_ref(),
        &[("main.fab", &main), ("z_shapes.fab", &shaper_unit())],
    );
    let keys = published_key_count(&entry, &[]).unwrap_or_else(|errors| {
        panic!("seeded keys must not exhaust the package budget: {errors:?}")
    });
    assert_eq!(keys, 1025, "the repeated imported key must be reused");
}

/// The package pass still refuses its own 1,025th new key, even with a seed.
#[test]
fn monomorphization_budget_package_seeded_boundary() {
    let dir = crate::test_support::test_temp_dir("mono-budget-package-boundary");
    let main = sized_calls(true, 1025)
        .replace("\nmain {", "\nfn local<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {\n    return x\n}\n\nmain {\n    let tensor<f32, [2]> seed ← empty\n    let _ seeded ← local<size 2>(seed)");
    let entry = write_package(
        dir.as_ref(),
        &[("main.fab", &main), ("z_shapes.fab", &shaper_unit())],
    );
    let errors =
        published_key_count(&entry, &[]).expect_err("package budget must still be enforced");
    assert_eq!(
        limit_issue(&errors),
        "invalid_mir_generic_monomorphization_limit_exceeded_1024"
    );
}

/// Breadth beyond the budget is still refused: 1,025 finite distinct keys
/// exceed the shared 1,024-new-instance budget, and the diagnostic identity
/// carries the numeric limit.
#[test]
fn monomorphization_budget_boundary_refuses_the_1025th_key() {
    let dir = crate::test_support::test_temp_dir("mono-budget-boundary");
    let entry = write_package(dir.as_ref(), &[("main.fab", &sized_calls(false, 1025))]);
    let errors =
        published_key_count(&entry, &[]).expect_err("the 1,025th key must exceed the budget");
    assert_eq!(
        limit_issue(&errors),
        "invalid_mir_generic_monomorphization_limit_exceeded_1024",
        "the diagnostic identity carries the numeric budget"
    );
}

/// The restored multi-shape optimizer workloads: both training cases
/// instantiate the unfused generic helpers across four decoder-layer shapes.
/// Each must compile under the shared budget with its unfused breadth intact.
/// Later merges folded rank-one and shared-operand matrix products, which
/// removed several helper instances, so these workloads no longer cross the
/// old 64-key cap; the 70-key budget tests above carry that proof, and the
/// measured merged-package totals stay printed here so further drift stays
/// visible; they are not separate per-pass admission counts.
#[test]
fn monomorphization_muon_workloads() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for name in ["muon-layer-expr", "muon-layer-lane"] {
        let source = manifest
            .join("tests/fixtures/monomorphization")
            .join(format!("{name}.fab"));
        let body = fs::read_to_string(&source).unwrap_or_else(|errors| {
            panic!(
                "restored training case {} must be readable: {errors:?}",
                source.display()
            )
        });
        let dir = crate::test_support::test_temp_dir(&format!("mono-{name}"));
        let entry = write_package(dir.as_ref(), &[("main.fab", &body)]);
        let keys = published_key_count(&entry, &["1".to_owned()]).unwrap_or_else(|errors| {
            panic!("restored {name} workload must compile under the shared budget: {errors:?}")
        });
        println!("{name}: {keys} total published generic keys");
        assert!(
            keys >= 60,
            "the unfused helper set must keep its breadth; expected at least 60 keys, got {keys}"
        );
    }
}

#[test]
fn monomorphization_behavior_many_shapes() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/many-shapes/main.fab");
    let body = fs::read_to_string(source).expect("read behavior case");
    let dir = crate::test_support::test_temp_dir("mono-behavior-many-shapes");
    let entry = write_package(dir.as_ref(), &[("main.fab", &body)]);
    let keys = published_key_count(&entry, &[])
        .unwrap_or_else(|errors| panic!("behavior case must lower: {errors:?}"));
    assert!(keys >= 70, "expected 70 distinct shapes, got {keys}");
}

#[test]
fn monomorphization_behavior_imported_shapes() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/imported-shapes");
    let main = fs::read_to_string(source.join("main.fab")).expect("read behavior entry");
    let shapes = fs::read_to_string(source.join("z_shapes.fab")).expect("read behavior unit");
    let dir = crate::test_support::test_temp_dir("mono-behavior-imported-shapes");
    let entry = write_package(
        dir.as_ref(),
        &[("main.fab", &main), ("z_shapes.fab", &shapes)],
    );
    let keys = published_key_count(&entry, &[])
        .unwrap_or_else(|errors| panic!("imported behavior case must lower: {errors:?}"));
    assert_eq!(keys, 70, "repeated imported key must be reused");
}

#[test]
fn monomorphization_behavior_cross_package() {
    let case = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/monomorphization/cross-package-shapes");
    let entry = case.join("src/main.fab");
    assert!(
        entry.is_file(),
        "case entry must exist: {}",
        entry.display()
    );
    // The case's own manifest declares `library_home = "libhome"`; this test's
    // resolver takes the home from the config, so the shipped files run unmodified.
    let config = Config::default().with_library_home(case.join("libhome"));
    let keys = with_prepared_package_mir_with_cli_mode_and_consumer(
        &config,
        &entry,
        &[],
        CliPlanningMode::Parsed,
        PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(),
        |_, lowered| Ok(lowered.monomorphizations.len()),
    )
    .unwrap_or_else(|errors| panic!("cross-package behavior case must lower: {errors:?}"));
    assert_eq!(
        keys, 70,
        "one published key per distinct shape imported across the package boundary"
    );
}

#[test]
fn monomorphization_budget_recursive_key_reuse() {
    let body = r#"+++
locale = "en"
+++
fn recur<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    return recur<size N>(x)
}
main {
    let tensor<f32, [3]> x ← empty
    let _ y ← recur<size 3>(x)
}
"#;
    let dir = crate::test_support::test_temp_dir("mono-recursive-reuse");
    let entry = write_package(dir.as_ref(), &[("main.fab", body)]);
    let keys = published_key_count(&entry, &[])
        .unwrap_or_else(|errors| panic!("same-key recursion must lower: {errors:?}"));
    assert_eq!(keys, 1, "recursive calls must reuse their published key");
}

/// A source-level attempt to construct the next, larger recursive argument is
/// rejected before either MIR specialization worklist runs.
#[test]
fn monomorphization_runaway_source_refusal() {
    let recursive = r#"fn recur<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    let tensor<f32, [N + 1]> next ← empty
    let _ ignored ← recur(next)
    return x
}
"#;
    for imported in [false, true] {
        let (source, library) = if imported {
            (
                "import from \"./z_shapes\" z\n".to_owned(),
                format!("+++\nlocale = \"en\"\n+++\n@ public\n{recursive}"),
            )
        } else {
            (recursive.to_owned(), String::new())
        };
        let callee = if imported { "z.recur" } else { "recur" };
        let source = format!(
            "+++\nlocale = \"en\"\n+++\n{source}\nmain {{\n    let tensor<f32, [3]> x ← empty\n    let _ y ← {callee}(x)\n}}\n"
        );
        let dir = crate::test_support::test_temp_dir("mono-runaway-refusal");
        let entry = if imported {
            write_package(
                dir.as_ref(),
                &[("main.fab", &source), ("z_shapes.fab", &library)],
            )
        } else {
            write_package(dir.as_ref(), &[("main.fab", &source)])
        };
        let errors =
            published_key_count(&entry, &[]).expect_err("growing recursion must be refused");
        assert!(
            errors.iter().any(
                |error| error.diagnostic_id == Some(DiagnosticId::VacuaRequiresResolvedExtents)
            ),
            "expected unresolved extent refusal (imported={imported}): {errors:?}"
        );
    }
}

#[test]
fn monomorphization_budget_imported_recursive_key_reuse() {
    let main = r#"+++
locale = "en"
+++
import from "./z_shapes" z
main {
    let tensor<f32, [3]> x ← empty
    let _ y ← z.recur<size 3>(x)
}
"#;
    let library = r#"+++
locale = "en"
+++
@ public
fn recur<size N>(tensor<f32, [N]> x) → tensor<f32, [N]> {
    return recur<size N>(x)
}
"#;
    let dir = crate::test_support::test_temp_dir("mono-imported-recursive-reuse");
    let entry = write_package(
        dir.as_ref(),
        &[("main.fab", main), ("z_shapes.fab", library)],
    );
    let keys = published_key_count(&entry, &[])
        .unwrap_or_else(|errors| panic!("imported same-key recursion must lower: {errors:?}"));
    assert_eq!(
        keys, 1,
        "imported recursive calls must reuse their published key"
    );
}

#[test]
fn empty_rank_two_arg_extrema_validate_in_package() {
    use radix_mir::{MirFilumForm, MirIntrinsic, MirReduceOp, MirStatementKind};
    use radix_types::{Type, i64s_from_literal_index};

    for (case, expected_shape) in [
        (
            "rank-two-argmax-tie-returns-the-lowest-row-major-coordinate",
            vec![0, 3],
        ),
        ("rank-two-arg-extrema-empty-last-axis", vec![3, 0]),
    ] {
        let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/behavior/reduction-thread")
            .join(case)
            .join("main.fab");
        let body = fs::read_to_string(source).expect("read behavior case");
        let dir = crate::test_support::test_temp_dir("empty-arg-extrema");
        let entry = write_package(dir.as_ref(), &[("main.fab", &body)]);
        with_prepared_package_mir_with_cli_mode_and_consumer(
            &Config::default().with_target(radix_module::codegen::Target::MirClif),
            &entry, &[], CliPlanningMode::Parsed, PackageMirConsumer::ExternalTarget,
            &crate::test_support::test_mir_seams(),
            |_, lowered| {
                let types = lowered.validated.validation().types.as_table();
                let mut ops = Vec::new();
                for function in &lowered.validated.program().functions {
                    let Some(param) = function.params.first() else { continue };
                    let Type::Tensor(_, shape) = types.get(param.ty.semantic_id()) else { continue };
                    if i64s_from_literal_index(*shape, types) != Some(expected_shape.clone()) { continue }
                    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
                        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else { continue };
                        let MirIntrinsic::ThreadReduce(op) = &call.intrinsic else { continue };
                        assert_eq!(op.form, MirFilumForm::Grid);
                        assert_eq!(op.coordinates.len(), 2);
                        assert!(matches!(types.get(call.return_ty.semantic_id()), Type::Tuple(elements) if elements.len() == 2));
                        assert!(types.nullable_inner(function.return_ty.semantic_id()).is_some());
                        ops.push(op.op);
                    }
                }
                assert_eq!(ops.len(), 2, "{case}: {ops:?}");
                assert!(ops.contains(&MirReduceOp::ArgMax) && ops.contains(&MirReduceOp::ArgMin));
                Ok(())
            },
        ).unwrap_or_else(|errors| panic!("{case} must validate: {errors:?}"));
    }
}

#[test]
fn whole_tensor_scalar_sqrt_corpus_compiles() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let source = manifest.join("../../corpus/device/whole-tensor-scalar-sqrt/src/main.fab");
    let body = fs::read_to_string(source).unwrap();
    let dir = crate::test_support::test_temp_dir("whole-tensor-scalar-sqrt");
    let entry = write_package(dir.as_ref(), &[("main.fab", &body)]);
    with_prepared_package_mir_with_cli_mode_and_consumer(
        &Config::default(), &entry, &[], CliPlanningMode::Parsed, PackageMirConsumer::Interpreted,
        &crate::test_support::test_mir_seams(), |_, lowered| {
            use radix_kir::{Determinism, KernelTier, ScalarType, Target};
            use radix_kir_lower::{kernel_decomposition::decompose_kernel_function, lane::{LaneKernel, lower_tensor_kernel, param_name}};
            use radix_kir_oracle::{Buffer, Memory, Value, run};
            let function = lowered.validated.program().functions.iter()
                .find(|f| f.name.is_some_and(|name| lowered.interner.resolve(name) == "normalize"))
                .expect("normalize kernel");
            let context = lowered.validated.validation();
            let decomposition = decompose_kernel_function(function, context).expect("decompose source kernel");
            assert_eq!(decomposition.subchains.len(), 1);
            let signature = radix_mir::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(function, context, &lowered.interner).expect("source kernel ABI");
            let kernel = LaneKernel { name: "normalize", function, signature: &signature, context, domain: Some(0), rank: 1, nested_workgroup: None, functions: &[], recoverable: &[], checked_slots: &[] };
            let target = Target::cranelift();
            let program = lower_tensor_kernel(&kernel, &decomposition.subchains[0].plan, &target, KernelTier::Default, Determinism::Bounded).expect("lower source kernel");
            radix_kir::validate(&program, &target).expect("validate source KIR");
            let name = |local| param_name(signature.resources().find(|r| r.source_local == Some(radix_mir::MirLocalId(local))).unwrap().binding);
            for (input, sum, eps, expected) in [([3.0, 4.0], 25.0, 1.0, [0.5, 2.0 / 3.0]), ([0.0, 0.0], 0.0, 0.25, [0.0, 0.0])] {
                let mut memory = Memory::new().with_buffer(&name(0), Buffer::from_f32(&input))
                    .with_buffer(&name(1), Buffer::from_f32(&[sum]))
                    .with_buffer(&name(2), Buffer::zeroed(ScalarType::F32, 2))
                    .with_scalar(&name(3), Value::F32(eps));
                run(&program, &mut memory).expect("execute source kernel KIR");
                for (got, want) in memory.buffer(&name(2)).unwrap().f32s().iter().zip(expected) {
                    assert!((got - want).abs() < 0.00001, "{got} != {want}");
                }
            }
            Ok(())
        },
    ).expect("scalar normalization corpus compiles");
}

#[test]
fn whole_tensor_scalar_sqrt_rejects_unsafe_neighbors() {
    let source = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/whole-tensor-scalar-sqrt/src/main.fab");
    let body = fs::read_to_string(source).unwrap();
    for (label, replacement, refusal) in [
        (
            "sin",
            "let f32 inv ← 1.0 / (ss[0].sin() + eps)",
            "ScalarMath(Sin)",
        ),
        (
            "alias",
            "let f32 inv ← 1.0 / (dst[[0]].sqrt() + eps)",
            "reads its output parameter",
        ),
        (
            "integer",
            "let f32 inv ← 1.0 / ((1 ↦ i32).sqrt() + eps)",
            "E0547",
        ),
        (
            "effect",
            "print \"effect\"\n    let f32 inv ← 1.0 / (ss[0].sqrt() + eps)",
            "E0678",
        ),
    ] {
        let changed = body.replace("let f32 inv ← 1.0 / (ss[0].sqrt() + eps)", replacement);
        let dir = crate::test_support::test_temp_dir(label);
        let entry = write_package(dir.as_ref(), &[("main.fab", &changed)]);
        let result = with_prepared_package_mir_with_cli_mode_and_consumer(
            &Config::default(),
            &entry,
            &[],
            CliPlanningMode::Parsed,
            PackageMirConsumer::Interpreted,
            &crate::test_support::test_mir_seams(),
            |_, lowered| {
                let function = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| {
                        f.name
                            .is_some_and(|name| lowered.interner.resolve(name) == "normalize")
                    })
                    .expect("normalize kernel");
                if label == "alias" {
                    let signature = radix_mir::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                        function, lowered.validated.validation(), &lowered.interner,
                    ).expect("alias source ABI");
                    let error = radix_kir_lower::device_program_plans::kernel_plan_for_function(
                        function,
                        &signature,
                        lowered.validated.validation(),
                    )
                    .expect_err("whole-function plan must reject output aliasing");
                    let detail = error.message;
                    assert!(detail.contains("reads a mutable output parameter"));
                }
                let error = radix_kir_lower::kernel_decomposition::decompose_kernel_function(
                    function,
                    lowered.validated.validation(),
                )
                .expect_err("unsupported source must not decompose");
                let detail = error.message;
                assert!(detail.contains(refusal), "{label}: {detail}");
                Ok(())
            },
        );
        if matches!(label, "integer" | "effect") {
            let diagnostics = result.expect_err("unsupported source must fail analysis");
            assert!(
                diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.code.as_deref() == Some(refusal)),
                "{label}: {diagnostics:?}"
            );
        } else {
            result.unwrap_or_else(|errors| panic!("{label}: {errors:?}"));
        }
    }
}
