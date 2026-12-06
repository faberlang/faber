//! Source → AIR/AD → validated MIR → device plan → fused KIR.

use crate::driver::{AnalyzeRequest, Config, DeviceMode, Session, analyze_source};
use radix_kir::{Access, Determinism, KernelTier, Param, ScalarType, StageWork, Target};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::recipes::{Recipe, recipe_of};
use radix_kir_lower::{KernelEmission, integer_cross_entropy_recipe::lower_kernel, profile_resources::resource_elems};

fn session(locale: &str) -> Session {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .expect("integer loss locale pack");
    Session::new(
        Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(pack),
    )
}

fn analyze_case(session: &Session, case: &str) -> crate::driver::AnalyzedModule {
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout")
        .unwrap()
        .0;
    let mut analysis = analyze_source(session, "integer_loss.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("integer loss source: {diagnostics:?}"));
    crate::driver::prepare_mir_lowering_interner(&mut analysis);
    analysis
}

macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!("../../../../corpus/behavior/cross-entropy-int/", $name, "/main.fab"))
    };
}

const EN_UNWEIGHTED: &str = fixture!("en-integer-ids");
const EN_WEIGHTED: &str = fixture!("en-weighted-ids");
const LA_UNWEIGHTED: &str = fixture!("la-integer-ids");
const LA_WEIGHTED: &str = fixture!("la-weighted-ids");
const EMPTY: &str = fixture!("empty-batch");
const EMPTY_VJP: &str = fixture!("empty-batch-vjp");

#[test]
fn integer_cross_entropy_sources_build_fused_device_recipes() {
    let wide = EN_UNWEIGHTED
        .replace("tf32[2, 3]", "tensor<f64, [2, 3]>")
        .replace("tensor<f32, [2, 3]>", "tensor<f64, [2, 3]>")
        .replace("→ f32", "→ f64");
    for (case, locale, ids, weighted, expect_vjp, storage) in [
        (EN_UNWEIGHTED, "en", ScalarType::I32, false, false, ScalarType::F32),
        (EN_WEIGHTED, "en", ScalarType::I32, true, true, ScalarType::F32),
        (LA_UNWEIGHTED, "la", ScalarType::U32, false, true, ScalarType::F32),
        (LA_WEIGHTED, "la", ScalarType::U32, true, false, ScalarType::F32),
        (EMPTY, "en", ScalarType::U32, false, false, ScalarType::F32),
        (EMPTY_VJP, "en", ScalarType::U32, true, true, ScalarType::F32),
        (wide.as_str(), "en", ScalarType::I32, false, false, ScalarType::F64),
    ] {
        let session = session(locale);
        let mut analysis = analyze_case(&session, case);
        let lowered = crate::driver::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
            .unwrap_or_else(|error| panic!("integer loss MIR: {} {:?}", error.message, error.args));
        let (program, _, emissions) = build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions { split_recipes: true, ..Default::default() },
            None,
        )
        .unwrap_or_else(|error| panic!("integer loss device plan: {error:?}"));
        let (mut primal, mut vjp) = (false, false);
        for (unit, mut emission) in program.kernels.iter().zip(emissions) {
            let recipe = recipe_of(unit).unwrap();
            assert_ne!(recipe, Recipe::CruxRows);
            let CollectionKernelPlan::IntegerCrossEntropy(plan) = &unit.plan else {
                continue;
            };
            assert_eq!(plan.ids, ids);
            assert_eq!(plan.weighted, weighted);
            if plan.vjp {
                vjp = true;
                assert_eq!(recipe, Recipe::IntegerCrossEntropyVjp);
            } else {
                primal = true;
                assert_eq!(recipe, Recipe::IntegerCrossEntropy);
            }
            let sig = &mut emission.signature;
            assert_eq!(
                sig.output.element_count,
                if plan.vjp {
                    u64::from(plan.rows) * u64::from(plan.width)
                } else {
                    1
                }
            );
            assert!(sig.extra_outputs.is_empty(), "{}: {sig:?}", unit.entry);
            assert_eq!(sig.extra_inputs.len(), 1 + usize::from(weighted) + usize::from(plan.vjp));
            assert_eq!(sig.extra_inputs[0].element_count, u64::from(plan.rows));
            if plan.vjp {
                assert_eq!(sig.extra_inputs.last().unwrap().element_count, 1);
            }
            let mut elems = resource_elems(unit, &lowered.validated.validation().types);
            assert_eq!(elems.get(&sig.extra_inputs[0].binding), Some(&ids));
            let target = Target::cranelift();
            let lower = |emission: &KernelEmission, elems: &std::collections::BTreeMap<u32, ScalarType>| {
                lower_kernel(
                    &unit.entry,
                    emission,
                    plan,
                    elems,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded,
                )
            };
            assert_eq!(elems.get(&sig.input.binding), Some(&storage));
            if storage != ScalarType::F32 {
                let refusal = lower(&emission, &elems).expect_err("f64 must not bind to the fused f32 ABI");
                assert!(matches!(refusal, radix_kir_lower::LowerError::Shape { .. }));
                continue;
            }
            let original = lower(&emission, &elems).unwrap_or_else(|error| panic!("{}: {error:?}", unit.entry));
            radix_kir::validate(&original, &target).unwrap();
            // Permute the physical logits and output slots without changing the MIR operand roles.
            let sig = &mut emission.signature;
            std::mem::swap(&mut sig.input.binding, &mut sig.output.binding);
            let program = lower(&emission, &elems).unwrap();
            radix_kir::validate(&program, &target).unwrap();
            assert!(program.scratch.is_empty());
            let [stage] = program.stages.as_slice() else {
                panic!("expected one fused stage");
            };
            let StageWork::Kernel(kernel) = &stage.work else {
                panic!("expected KIR kernel");
            };
            assert!(
                matches!(&kernel.params[0], Param::Buffer { name, elem, access: Access::Write, .. } if name == "b0" && *elem == ScalarType::F32.into())
            );
            assert!(
                matches!(&kernel.params[1], Param::Buffer { name, elem, access: Access::Read, .. } if name == "b1" && *elem == ids.into())
            );
            assert_eq!(kernel.params.len(), 3 + usize::from(weighted) + usize::from(plan.vjp));
            if ids == ScalarType::I32 {
                compare_compiled_result(&program, &target, &emission, plan.vjp, weighted);
            }
            let sig = &emission.signature;
            for binding in [sig.input.binding, sig.output.binding]
                .into_iter()
                .chain(sig.extra_inputs.iter().map(|resource| resource.binding))
            {
                let valid = elems.insert(binding, ScalarType::F64).unwrap();
                assert!(lower(&emission, &elems).is_err(), "accepted wrong storage in binding {binding}");
                elems.insert(binding, valid);
            }
        }
        assert!(primal, "{locale} integer primal must have a device plan");
        assert_eq!(vjp, expect_vjp);
    }
}

/// Drive the same CPU device dispatcher as the CLIF JIT, including resource transfers,
/// scalar result collection, companion calls and the outward runtime diagnostic.
#[cfg(feature = "mir-clif")]
#[test]
fn integer_cross_entropy_corpus_executes_on_cpu() {
    use faber_cli::package::{CaseDeviceSession, run_test_case};
    use std::{num::NonZeroU32, path::Path, process::Command};

    const CHILD: &str = "FABER_INTEGER_CROSS_ENTROPY_CASE";
    const START: &str = "integer cross-entropy entry\n";
    const ZERO_WEIGHT: &str = "integer cross-entropy has zero total weight";
    let cases = [
        ("en-integer-ids", EN_UNWEIGHTED, "en", None),
        ("en-weighted-ids", EN_WEIGHTED, "en", None),
        ("la-integer-ids", LA_UNWEIGHTED, "la", None),
        ("la-weighted-ids", LA_WEIGHTED, "la", None),
        ("empty-batch", EMPTY, "en", Some(ZERO_WEIGHT)),
        ("empty-batch-vjp", EMPTY_VJP, "en", Some(ZERO_WEIGHT)),
        (
            "zero-classes-active-id",
            fixture!("zero-classes-active-id"),
            "en",
            Some("index out of range"),
        ),
        (
            "zero-classes-zero-weights",
            fixture!("zero-classes-zero-weights"),
            "en",
            Some(ZERO_WEIGHT),
        ),
        ("zero-denominator", fixture!("zero-denominator"), "en", Some(ZERO_WEIGHT)),
        ("large-active-id", fixture!("large-active-id"), "en", Some("index out of range")),
        (
            "negative-active-id",
            fixture!("negative-active-id"),
            "en",
            Some("index out of range"),
        ),
        (
            "negative-weight",
            fixture!("negative-weight"),
            "en",
            Some("checked arithmetic failed"),
        ),
        (
            "nonfinite-weight",
            fixture!("nonfinite-weight"),
            "en",
            Some("checked arithmetic failed"),
        ),
        (
            "overflowing-weight-total",
            fixture!("overflowing-weight-total"),
            "en",
            Some("checked arithmetic failed"),
        ),
    ];
    if let Ok(child) = std::env::var(CHILD) {
        let (name, case, locale, _) = cases.into_iter().find(|row| row.0 == child).unwrap();
        let session = session(locale);
        let mut analysis = analyze_case(&session, case);
        let lowered = crate::driver::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
            .unwrap_or_else(|error| panic!("{name}: {} {:?}", error.message, error.args));
        let names = radix_mir::names::MirNames::new(
            lowered.validated.program(),
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        let entry = names.explicit_entry_function().expect("corpus main").id;
        let input = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/behavior/cross-entropy-int")
            .join(name)
            .join("main.fab");
        let device = CaseDeviceSession::Cpu {
            input: &input,
            lowered: &lowered,
            workers: Some(NonZeroU32::MIN),
            deterministic_kernels: false,
            providers_none: false,
            partitions: NonZeroU32::MIN,
        };
        print!("{START}");
        #[allow(unreachable_code)] // The child exits inside the JIT runner.
        match run_test_case(&lowered.validated, &lowered.interner, entry, &device) {}
    }
    for (name, case, _, fault) in cases {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["integer_cross_entropy_corpus_executes_on_cpu", "--nocapture"])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, stdout) = stdout
            .split_once(START)
            .unwrap_or_else(|| panic!("{name} did not enter CLIF: {stderr}"));
        if let Some(fault) = fault {
            assert!(!output.status.success(), "{name} returned normally");
            assert!(
                stderr.contains("E_DEVICE_KERNEL_FAULT") && stderr.contains(fault),
                "{name}: {stderr}"
            );
            assert!(stdout.is_empty(), "{name} printed before faulting: {stdout}");
        } else {
            assert!(output.status.success(), "{name}: {stderr}");
            assert_eq!(stdout, case.split_once("+++ text stdout\n").unwrap().1, "{name}");
        }
    }
}

/// Execute the source-selected KIR on CPU, using the emission's permuted ABI.
fn compare_compiled_result(
    program: &radix_kir::Program,
    target: &Target,
    emission: &KernelEmission,
    vjp: bool,
    weighted: bool,
) {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    fn read<T>(values: &[T]) -> PackedArgRepr {
        PackedArgRepr {
            read: values.as_ptr().cast(),
            scratch: std::ptr::null_mut(),
            len: std::mem::size_of_val(values),
            element: 0,
        }
    }
    let (logits, ids, weights): (&[f32], &[i32], &[f32]) = if weighted {
        (
            &[1000., 1000., 1000., f32::NAN, f32::NAN, f32::NAN, 1000., 999., 998.],
            &[1, -1, 2],
            &[3., 0., 1.],
        )
    } else {
        (&[1000., 1000., -1000., 1000., -1000., 1000.], &[0, 1], &[1., 1.])
    };
    let seed = [2_f32];
    let sig = &emission.signature;
    let mut output = vec![f32::NAN; if vjp { logits.len() } else { 1 }];
    let mut args = vec![
        (sig.input.binding, read(logits)),
        (sig.extra_inputs[0].binding, read(ids)),
        (
            sig.output.binding,
            PackedArgRepr {
                read: output.as_ptr().cast(),
                scratch: output.as_mut_ptr().cast(),
                len: std::mem::size_of_val(output.as_slice()),
                element: 4,
            },
        ),
    ];
    if weighted {
        args.push((sig.extra_inputs[1].binding, read(weights)));
    }
    if vjp {
        args.push((sig.extra_inputs.last().unwrap().binding, read(&seed)));
    }
    args.sort_by_key(|(binding, _)| *binding);
    let args = args.into_iter().map(|(_, arg)| arg).collect::<Vec<_>>();
    let compiled = compile_lane_stage(program, target, 0).unwrap();
    let mut status = [0; 4];
    // SAFETY: args match the validated kernel ABI, retain live input/output storage, and
    // status has room for all native status words. This stage owns exactly one invocation.
    unsafe {
        (compiled.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], 0, "{status:?}");

    // Independent direct f64 shifted-softmax reference, not the online builder recurrence.
    let total = weights.iter().map(|&w| f64::from(w)).sum::<f64>();
    let mut reference = 0.;
    for (b, row) in logits.chunks_exact(3).enumerate() {
        let scale = f64::from(weights[b]) / total;
        if scale == 0. {
            if vjp {
                assert!(output[b * 3..][..3].iter().all(|x| x.to_bits() == 0));
            }
            continue;
        }
        let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let exp = <[f32; 3]>::try_from(row)
            .unwrap()
            .map(|x| (f64::from(x) - max).exp());
        let z = exp.iter().sum::<f64>();
        let id = usize::try_from(ids[b]).unwrap();
        reference += scale * (max - f64::from(row[id]) + z.ln());
        if vjp {
            for j in 0..3 {
                let expected = f64::from(seed[0]) * scale * (exp[j] / z - f64::from(u8::from(j == id)));
                let observed = f64::from(output[b * 3 + j]);
                assert!(
                    (observed - expected).abs() < 1e-6,
                    "gradient [{b}, {j}]: {observed} != {expected}"
                );
            }
        }
    }
    if !vjp {
        let observed = f64::from(output[0]);
        assert!((observed - reference).abs() < 2e-4, "loss: {observed} != {reference}");
    }
}
