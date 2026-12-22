use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};

fn metal_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: 32,
        unified_memory: false,
    }
}

const SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
@ kernel\n@ public\n\
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {\n\
\x20   out[1] ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 0.0\n}\n\n\
@ kernel\n@ public\n\
fn sm<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {\n\
\x20   out[2] ← reduce via sum from src at [i, j] thread lane let v { return v }\n}\n\n\
@ kernel\n@ public\n\
fn twice<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {\n\
\x20   out[0] ← reduce via sum from src at [i, j] thread lane let v { return v * 2.0 }\n}\n\n\
main {\n\
\x20   let tensor<f32, [2, 4]> x ← tf32[2, 4] {}\n\
\x20   mut tensor<f32, [4]> o ← tf32[4] {}\n\
\x20   mx(x, mut o)\n\
\x20   sm(x, mut o)\n\
\x20   twice(x, mut o)\n}\n";

/// Each reduction lowers and prints for Metal: every one, including the
/// computed term, is a single-pass `.reduce` stage, and the term fuses into
/// the fold element.
#[test]
fn grid_reductions_print_with_fused_computed_terms() {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let _cuda_emitter = crate::device_kernels_cuda::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, SOURCE).unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, step_ids, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        // An untrained compute package selects no step functions and keeps
        // the single-run lifetime.
        assert!(step_ids.is_empty(), "no training facts, no step functions");
        assert_eq!(
            program.lifetime,
            radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
            "an untrained package is a single run"
        );
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let mut sink = super::ModuleSink::default();
        let metal = DeviceClass::Backend(DeviceBackend::Metal);
        let out = super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (metal, metal_caps()),
            None,
            &mut sink,
        )
        .unwrap();
        assert!(out.refused.is_empty(), "{:?}", out.refused);
        assert_eq!(out.units.len(), 3, "{:?}", out.not_yet);
        let mut shapes: Vec<(usize, usize)> = out
            .units
            .values()
            .map(|printed| {
                let [(record, _)] = printed.classes.as_slice() else {
                    panic!("one class expected");
                };
                (record.stages.len(), record.scratch.len())
            })
            .collect();
        shapes.sort_unstable();
        // One `.reduce` stage over `partials` and `tickets` scratches; a
        // computed term fuses into the fold element and adds neither a stage
        // nor a scratch.
        assert_eq!(shapes, [(1, 2), (1, 2), (1, 2)]);
        assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
        // On a CUDA device the same three lower, into modules of their own.
        let cuda = DeviceClass::Backend(DeviceBackend::Cuda);
        let mut cuda_caps = metal_caps();
        cuda_caps.compute_capability = ComputeCapability { major: 8, minor: 0 };
        cuda_caps.workgroup_shared_memory_max_bytes = 48 * 1024;
        let mut cuda_sink = super::ModuleSink::default();
        let other = super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (cuda, cuda_caps),
            None,
            &mut cuda_sink,
        )
        .unwrap();
        assert!(other.refused.is_empty(), "{:?}", other.refused);
        assert_eq!(other.units.len(), 3);
        assert!(other.not_yet.is_empty(), "{:?}", other.not_yet);
        // A CUDA device below compute capability 8.0 refuses all three by name.
        let old = super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (cuda, metal_caps()),
            None,
            &mut super::ModuleSink::default(),
        )
        .unwrap();
        assert!(old.units.is_empty());
        assert_eq!(old.refused.len(), 3, "{:?}", old.refused);
        // The shared library and each reduction's program alone: the
        // fallback when the library does not compile, so one kernel's failure
        // refuses only that kernel.
        let (modules, isolated) = sink.finish().expect("finish module sink");
        assert_eq!(modules.len(), 1);
        let firsts: Vec<String> = out
            .units
            .values()
            .map(|printed| printed.classes[0].0.stages[0].entry.clone())
            .collect();
        assert_eq!(isolated.len(), 3);
        for first in &firsts {
            let alone = isolated.get(first).expect("each class has its own module");
            let text = String::from_utf8_lossy(alone.source()).into_owned();
            assert!(text.contains(first.as_str()));
            for other in firsts.iter().filter(|other| *other != first) {
                assert!(!text.contains(other.as_str()), "{text}");
            }
        }
        // A Metal device no KIR target admits refuses the reductions KIR owns
        // by name, as every other KIR-owned family does.
        let mut narrow_caps = metal_caps();
        narrow_caps.collective_width = 16;
        let narrow = super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            (metal, narrow_caps),
            None,
            &mut super::ModuleSink::default(),
        )
        .unwrap();
        assert!(narrow.units.is_empty());
        assert_eq!(narrow.refused.len(), 3, "{:?}", narrow.refused);
        assert!(
            narrow
                .refused
                .iter()
                .all(|(_, reason)| reason.contains("subgroup width 16")),
            "{:?}",
            narrow.refused
        );
        assert!(narrow.not_yet.is_empty());
    })
    .expect("the package lowers");
}

/// The grid reductions of the package at `entry` on `device`.
fn units_at(
    entry: &std::path::Path,
    device: (DeviceClass, DeviceCapabilities),
) -> super::KirRowUnits {
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("device program")
        .expect("device kernels");
        let emissions = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        // The CPU class compiles its stages only into a live CPU image, and the
        // AMD class materializes an HSACO code object by spawning clang and
        // ld.lld; a dry sink prints and records either without one. Code-object
        // materialization stays covered by the ignored toolchain tests.
        let mut sink = if matches!(
            device.0,
            DeviceClass::Cpu | DeviceClass::Backend(DeviceBackend::Amd)
        ) {
            super::ModuleSink::dry()
        } else {
            super::ModuleSink::default()
        };
        super::kir_grid_units(
            &program.kernels,
            &emissions,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
            lowered.validated.validation().types.as_table(),
            &lowered.device_function_metadata,
            radix_kir::Determinism::Bounded,
            device,
            None,
            &mut sink,
        )
        .expect("grid units")
    })
    .expect("the package lowers")
}

/// Count is an indicator sum in the shared grid-reduction recipe. Each KIR target accepts the
/// same source form, independent of the device family selected by the host.
#[test]
fn grid_count_indicator_lowers_for_metal_cuda_and_amd() {
    const COUNT_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn count(tf32[0] src) → i32 {
    return reduce via count from src at [i] thread lane let value {
        return value ≻ 0.0
    }
}
main {
    let tf32[0] src ← empty
    print count(src)
}
"#;
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, COUNT_SOURCE).unwrap();

    for (backend, major, minor, subgroup, shared) in [
        (DeviceBackend::Metal, 0, 0, 32, 32 * 1024),
        (DeviceBackend::Cuda, 8, 0, 32, 48 * 1024),
        (DeviceBackend::Amd, 9, 4, 64, 64 * 1024),
    ] {
        let mut caps = metal_caps();
        caps.compute_capability = ComputeCapability { major, minor };
        caps.collective_width = subgroup;
        caps.workgroup_shared_memory_max_bytes = shared;
        let units = units_at(&entry, (DeviceClass::Backend(backend), caps));
        if backend == DeviceBackend::Amd {
            let named_refusal = units
                .refused
                .iter()
                .any(|(_, reason)| reason.contains("kernel `k0`"));
            let named_not_yet = units.not_yet.iter().any(|(entry, _, _)| entry == "k0");
            assert!(
                units.units.len() == 1 || named_refusal || named_not_yet,
                "{backend:?}: {:?} {:?}",
                units.refused,
                units.not_yet
            );
        } else {
            assert_eq!(units.units.len(), 1, "{backend:?}: {:?}", units.refused);
            assert!(units.refused.is_empty(), "{backend:?}: {:?}", units.refused);
            assert!(units.not_yet.is_empty(), "{backend:?}: {:?}", units.not_yet);
        }
    }
}

/// Optional whole-grid extrema over a literal empty source use the shared payload form
/// wherever each backend supports it, and otherwise retain a named lowering refusal.
#[test]
fn grid_optional_extremum_reduction_lowers_or_refuses_by_backend() {
    const OPTIONAL_EXTREMUM_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn argmax(tf32[0] src) → i32 ∪ none {
    return reduce via argmax from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn argmin(tf32[0] src) → i32 ∪ none {
    return reduce via argmin from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn max(tf32[0] src) → f32 ∪ none {
    return reduce via max from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn min(tf32[0] src) → f32 ∪ none {
    return reduce via min from src at [i] thread lane let value {
        return value
    }
}

main {
    let tf32[0] src ← empty
    print argmax(src)
    print argmin(src)
    print max(src)
    print min(src)
}
"#;
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, OPTIONAL_EXTREMUM_SOURCE).unwrap();
    assert_optional_extremum_backends(&entry);
}

/// A run-time source extent is the ordinary optional case: the source is not a
/// literal zero-length shape, so the payload cell carries the winner and each
/// backend either lowers the four kernels or refuses each by name.
#[test]
fn grid_optional_extremum_reduction_lowers_a_run_time_source_by_backend() {
    const OPTIONAL_EXTREMUM_RUNTIME_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn argmax<size N>(tf32[N] src) → i32 ∪ none {
    return reduce via argmax from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn argmin<size N>(tf32[N] src) → i32 ∪ none {
    return reduce via argmin from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn max<size N>(tf32[N] src) → f32 ∪ none {
    return reduce via max from src at [i] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn min<size N>(tf32[N] src) → f32 ∪ none {
    return reduce via min from src at [i] thread lane let value {
        return value
    }
}

main {
    let signed n ← 3
    let size N ← n
    let tf32[size N] src ← tf32[size N] {}
    print argmax(src)
    print argmin(src)
    print max(src)
    print min(src)
}
"#;
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, OPTIONAL_EXTREMUM_RUNTIME_SOURCE).unwrap();
    assert_optional_extremum_backends(&entry);
}

/// Each backend takes the optional payload form for all four extrema, or
/// refuses each of them by name rather than guessing a result cell.
fn assert_optional_extremum_backends(entry: &std::path::Path) {
    for (backend, major, minor, subgroup, shared) in [
        (DeviceBackend::Metal, 0, 0, 32, 32 * 1024),
        (DeviceBackend::Cuda, 8, 0, 32, 48 * 1024),
        (DeviceBackend::Amd, 9, 4, 64, 64 * 1024),
    ] {
        let mut caps = metal_caps();
        caps.compute_capability = ComputeCapability { major, minor };
        caps.collective_width = subgroup;
        caps.workgroup_shared_memory_max_bytes = shared;
        let units = units_at(entry, (DeviceClass::Backend(backend), caps));
        if !units.units.is_empty() {
            assert_eq!(units.units.len(), 4, "{backend:?}");
            assert!(units.refused.is_empty(), "{backend:?}: {:?}", units.refused);
            assert!(units.not_yet.is_empty(), "{backend:?}: {:?}", units.not_yet);
        } else {
            // A backend that does not take the payload result refuses each
            // optional reduction by name rather than guessing a result cell.
            assert_eq!(
                units.refused.len() + units.not_yet.len(),
                4,
                "{backend:?}: {:?} {:?}",
                units.refused,
                units.not_yet
            );
            for (_, reason) in &units.refused {
                assert!(
                    reason.contains("cannot launch through KIR")
                        && reason.contains("a KIR printer for"),
                    "{backend:?}: {reason}"
                );
            }
            for (unit, reason, _) in &units.not_yet {
                let named = unit.strip_prefix('k').is_some_and(|rest| {
                    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
                });
                assert!(
                    named && reason.contains("a KIR printer for"),
                    "{backend:?}: {unit}: {reason}"
                );
            }
        }
    }
}

/// A rank-two arg extremum over a runtime-shaped source returns its winner's
/// row-major coordinate tuple. Each backend lowers the tuple result as one unit
/// or refuses it by name; this is a lowering check and launches no device.
#[test]
fn grid_rank_two_arg_reduction_lowers_or_refuses_by_backend() {
    const RANK_TWO_ARG_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn argmax<size H, size W>(tf32[H, W] src) → tuple<i32, i32> ∪ none {
    return reduce via argmax from src at [i, j] thread lane let value {
        return value
    }
}

@ kernel
@ public
fn argmin<size H, size W>(tf32[H, W] src) → tuple<i32, i32> ∪ none {
    return reduce via argmin from src at [i, j] thread lane let value {
        return value
    }
}

main {
    let tf32[2, 3] src ← [[1.0, 5.0, 2.0], [5.0, 0.0, 1.0]] ↦ tensor<f32, [2, 3]>
    print argmax(src)
    print argmin(src)
}
"#;
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, RANK_TWO_ARG_SOURCE).unwrap();
    for (backend, major, minor, subgroup, shared) in [
        (DeviceBackend::Metal, 0, 0, 32, 32 * 1024),
        (DeviceBackend::Cuda, 8, 0, 32, 48 * 1024),
        (DeviceBackend::Amd, 9, 4, 64, 64 * 1024),
    ] {
        let mut caps = metal_caps();
        caps.compute_capability = ComputeCapability { major, minor };
        caps.collective_width = subgroup;
        caps.workgroup_shared_memory_max_bytes = shared;
        let units = units_at(&entry, (DeviceClass::Backend(backend), caps));
        if !units.units.is_empty() {
            assert_eq!(units.units.len(), 2, "{backend:?}");
            assert!(units.refused.is_empty(), "{backend:?}: {:?}", units.refused);
            assert!(units.not_yet.is_empty(), "{backend:?}: {:?}", units.not_yet);
        } else {
            assert_eq!(
                units.refused.len() + units.not_yet.len(),
                2,
                "{backend:?}: {:?} {:?}",
                units.refused,
                units.not_yet
            );
            for (_, reason) in &units.refused {
                assert!(
                    reason.contains("cannot launch through KIR")
                        && reason.contains("a KIR printer for"),
                    "{backend:?}: {reason}"
                );
            }
            for (unit, reason, _) in &units.not_yet {
                let named = unit.strip_prefix('k').is_some_and(|rest| {
                    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
                });
                assert!(
                    named && reason.contains("a KIR printer for"),
                    "{backend:?}: {unit}: {reason}"
                );
            }
        }
    }
}

/// term that reads a captured tensor at a data-dependent index lowers too (its
/// terms stage binds the fault record).
const C4_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
kernel clampabs(f32 v) → f32 {\n    if v ≺ 0.0 then return 0.0 - v\n    return v\n}\n\n\
kernel look(tensor<f32, [4]> t, i32 k) → f32 {\n    return t[[k]]\n}\n\n\
@ public\nkernel mxh<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {\n\
\x20   out[2] ← reduce via max from src at [i, j] thread lane let v {\n        return clampabs(v - 9.0)\n    } coalesce 0.0\n}\n\n\
@ public\nkernel table_sum<size N>(tensor<i32, [N]> idx, tensor<f32, [4]> table, mut tensor<f32, [4]> out) → void {\n\
\x20   out[0] ← reduce via sum from idx at [i] thread lane let k {\n        return look(table, k)\n    }\n}\n\n\
main {\n    let tensor<f32, [2, 4]> x ← tf32[2, 4] {}\n    mut tensor<f32, [4]> o ← tf32[4] {}\n    mxh(x, mut o)\n\
\x20   let tensor<i32, [3]> idx ← ti32[3] {}\n    let tensor<f32, [4]> t ← tf32[4] {}\n    table_sum(idx, t, mut o)\n}\n";

#[test]
fn a_term_with_a_helper_call_and_a_term_with_captures_lower() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, C4_SOURCE).unwrap();
    let metal = (DeviceClass::Backend(DeviceBackend::Metal), metal_caps());
    let out = units_at(&entry, metal);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert_eq!(out.units.len(), 2, "{:?}", out.not_yet);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
    // `mxh`'s helper term is safe, so it fuses into the fold element and
    // lowers as one `.reduce` stage that binds no `FaultRecord`. `table_sum`'s
    // term reads the captured `table` at a data-dependent index, so it keeps a
    // separate `.terms` stage ahead of the fold; that stage binds
    // `FaultRecord` for `t[[k]]`'s gather bounds and the `.reduce` after it
    // binds none.
    let binds_fault = |stage: &radix_kir::StageRecord| {
        stage
            .bindings
            .iter()
            .any(|binding| matches!(binding.source, radix_kir::BindingSource::FaultRecord))
    };
    let mut pattern: Vec<Vec<bool>> = out
        .units
        .values()
        .map(|printed| {
            printed.classes[0]
                .0
                .stages
                .iter()
                .map(binds_fault)
                .collect()
        })
        .collect();
    pattern.sort();
    assert_eq!(pattern, [vec![false], vec![true, false]]);
}

/// A term that scales by a captured scalar lowers.
const CAPTURE_KINDS_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
@ public\nkernel scaled<size N>(tensor<f32, [N]> src, f32 k, mut tensor<f32, [4]> out) → void {\n\
\x20   out[0] ← reduce via sum from src at [i] thread lane let v { return v * k }\n}\n\n\
main {\n    let tensor<f32, [3]> x ← tf32[3] {}\n    mut tensor<f32, [4]> o ← tf32[4] {}\n    scaled(x, 2.0, mut o)\n}\n";

#[test]
fn a_term_that_captures_a_scalar_lowers() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, CAPTURE_KINDS_SOURCE).unwrap();
    let metal = (DeviceClass::Backend(DeviceBackend::Metal), metal_caps());
    let out = units_at(&entry, metal);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert_eq!(out.units.len(), 1, "{:?}", out.not_yet);
    assert!(out.not_yet.is_empty(), "{:?}", out.not_yet);
}

/// The grouped sum of `c4-grouped-many-buckets` (a key `i % 16384`) lowers.
#[test]
fn the_grouped_sum_fixture_lowers() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/c4-grouped-many-buckets");
    let metal = (DeviceClass::Backend(DeviceBackend::Metal), metal_caps());
    let out = units_at(&entry, metal);
    assert!(out.refused.is_empty(), "{:?}", out.refused);
    assert_eq!(out.units.len(), 1, "{:?}", out.not_yet);
}

/// A grid reduction whose result feeds more kernel body lowers as the
/// reduce-then-tail form: the fold stages write their scratch and one
/// single-lane tail stage consumes it. The three tails are the float sum, the
/// max with a `coalesce` identity, and the exact integer sum.
const TAIL_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
@ kernel\n@ public\n\
fn tsum<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [3]> out) → void {\n\
\x20   let f32 total ← reduce via sum from src at [i, j] thread lane let v { return v }\n\
\x20   out[0] ← total\n\
\x20   out[1] ← total * 2.0\n\
\x20   out[2] ← -total\n}\n\n\
@ kernel\n@ public\n\
fn tmax<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [3]> out) → void {\n\
\x20   let f32 top ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 0.0\n\
\x20   out[0] ← top\n\
\x20   out[1] ← top + 1.0\n\
\x20   out[2] ← -top\n}\n\n\
@ kernel\n@ public\n\
fn tisum<size H, size W>(tensor<i32, [H, W]> src, mut tensor<i64, [3]> out) → void {\n\
\x20   let i64 total ← reduce via sum from src at [i, j] thread lane let v { return v }\n\
\x20   out[0] ← total\n\
\x20   out[1] ← total + 1\n\
\x20   out[2] ← -total\n}\n\n\
main {\n\
\x20   let tensor<f32, [2, 4]> x ← tf32[2, 4] {}\n\
\x20   mut tensor<f32, [3]> o ← tf32[3] {}\n\
\x20   tsum(x, mut o)\n\
\x20   tmax(x, mut o)\n\
\x20   let tensor<i32, [2, 4]> w ← ti32[2, 4] {}\n\
\x20   mut tensor<i64, [3]> wo ← ti64[3] {}\n\
\x20   tisum(w, mut wo)\n}\n";

/// The float-sum, max-with-coalesce and integer-sum tails lower and print for
/// Metal, CUDA (PTX), ROCm (AMDGCN) and the CPU (Cranelift): one class program
/// each whose stages are the fold's plus one single-lane tail stage.
#[test]
fn grid_reduce_tails_lower_and_print_for_metal_cuda_amd_and_cpu() {
    let _cuda_emitter = crate::device_kernels_cuda::replay::enter();
    let _amd_emitter = crate::device_kernels_amd::replay::enter();
    let _metal_emitter = crate::device_kernels_metal::replay::enter();
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, TAIL_SOURCE).unwrap();
    for (class, major, minor, subgroup, shared) in [
        (
            DeviceClass::Backend(DeviceBackend::Metal),
            0,
            0,
            32,
            32 * 1024,
        ),
        (
            DeviceClass::Backend(DeviceBackend::Cuda),
            8,
            0,
            32,
            48 * 1024,
        ),
        (
            DeviceClass::Backend(DeviceBackend::Amd),
            9,
            4,
            64,
            64 * 1024,
        ),
        (DeviceClass::Cpu, 0, 0, 32, 32 * 1024),
    ] {
        let mut caps = metal_caps();
        caps.compute_capability = ComputeCapability { major, minor };
        caps.collective_width = subgroup;
        caps.workgroup_shared_memory_max_bytes = shared;
        let units = units_at(&entry, (class, caps));
        if class == DeviceClass::Backend(DeviceBackend::Amd) && !cfg!(feature = "kir-amdgcn") {
            // The lean build has no AMDGCN printer, so AMD either lowers a
            // tail or names each one it cannot print; never a silent drop.
            // With `kir-amdgcn` built it lowers all three like every other
            // class below.
            assert_eq!(
                units.units.len() + units.refused.len() + units.not_yet.len(),
                3,
                "{class:?}: {:?} {:?}",
                units.refused,
                units.not_yet
            );
        } else {
            assert!(units.refused.is_empty(), "{class:?}: {:?}", units.refused);
            assert!(
                units.not_yet.is_empty(),
                "{class:?}: the tails lower: {:?}",
                units.not_yet
            );
            assert_eq!(
                units.units.len(),
                3,
                "{class:?}: the three tails lower together"
            );
        }
        for (entry, printed) in &units.units {
            let [(record, _)] = printed.classes.as_slice() else {
                panic!("one class expected");
            };
            // A GPU fold is one single-pass `.reduce` stage over a `partials`
            // and `tickets` scratch; the CPU runs the fold serially as
            // `partials` and `combine` and so keeps no tickets. Both add the
            // tail stage, and the scratch carries the fold's plus the reduced
            // value the tail reads.
            let expected = if matches!(class, DeviceClass::Cpu) {
                (3, 2)
            } else {
                (2, 3)
            };
            assert_eq!(
                (record.stages.len(), record.scratch.len()),
                expected,
                "{class:?} {entry}: fold stages plus the tail stage"
            );
            println!("{class:?} {entry}: {record:#?}");
        }
    }
}

/// A grouped or an arg grid reduction whose result feeds more kernel body
/// reaches the grid entry as a reduce-then-tail form and is refused there by
/// name: the entry is recorded as not-yet, never lowered and never silently
/// dropped. Both tails carry the composed-form refusal identity.
const GROUPED_TAIL_SOURCE: &str = "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
@ kernel\n@ public\n\
fn gtail<size N>(tf32[N] a, tensor<i32, [N]> g, mut tensor<f32, [3]> out) → void {\n\
\x20   let tensor<f32, [3]> buckets ← reduce via sum from a at [i] per [g[i]] thread lane let s {\n\
\x20       return s\n\
\x20   }\n\
\x20   out[0] ← buckets[0]\n\
\x20   out[1] ← buckets[1]\n\
\x20   out[2] ← buckets[2]\n}\n\n\
@ kernel\n@ public\n\
fn atail<size N>(tf32[N] a, mut tensor<i32, [2]> out) → void {\n\
\x20   let i32 best ← reduce via argmax from a at [i] thread lane let s {\n\
\x20       return s\n\
\x20   } coalesce (-1) ↦ i32\n\
\x20   out[0] ← best\n\
\x20   out[1] ← best + 1\n}\n\n\
main {\n\
\x20   let tf32[6] a ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [6]>\n\
\x20   let tensor<i32, [6]> g ← [0, 1, 0, 1, 0, 1] ↦ tensor<i32, [6]>\n\
\x20   mut tensor<f32, [3]> o ← tf32[3] {}\n\
\x20   gtail(a, g, mut o)\n\
\x20   mut tensor<i32, [2]> ao ← ti32[2] {}\n\
\x20   atail(a, mut ao)\n}\n";

#[test]
fn grouped_and_arg_grid_reduction_tails_are_refused_by_name_at_the_grid_entry() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, GROUPED_TAIL_SOURCE).unwrap();
    let metal = (DeviceClass::Backend(DeviceBackend::Metal), metal_caps());
    let units = units_at(&entry, metal);
    assert!(units.refused.is_empty(), "{:?}", units.refused);
    assert!(
        units.units.is_empty(),
        "no tail lowers: {:?}",
        units.units.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        units
            .not_yet
            .iter()
            .filter(|(_, recipe, _)| {
                recipe == "a grouped or arg grid reduction followed by more body"
            })
            .count(),
        2,
        "both tails are refused with the composed-form identity: not-yet {:?}",
        units.not_yet
    );
    assert_eq!(
        units.not_yet.len(),
        2,
        "both tails are accounted for: {:?}",
        units.not_yet
    );
}

#[test]
fn recoverable_grid_writes_do_not_fall_back_to_legacy_emitter() {
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/radix-kir-lower/src/lane/recoverable_grid_fixture.fab"
    ));
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).unwrap();
    for backend in [
        DeviceBackend::Metal,
        DeviceBackend::Cuda,
        DeviceBackend::Amd,
    ] {
        let units = units_at(&entry, (DeviceClass::Backend(backend), metal_caps()));
        assert!(units.units.is_empty());
        assert!(units.not_yet.is_empty());
        assert_eq!(units.refused.len(), 1, "{backend:?}: {:?}", units.refused);
        assert!(
            units.refused[0]
                .1
                .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
        );
    }
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_lowered_package_mir(&config, &entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap()
        .unwrap();
        let mut emissions: std::collections::BTreeMap<_, _> = program
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        for stale in [false, true] {
            if stale {
                // A stale record size must not enable the legacy fallback.
                let emission = emissions.get_mut(&program.kernels[0].entry).unwrap();
                let sites = emission
                    .signature
                    .extra_inputs
                    .iter_mut()
                    .find_map(|resource| {
                        if let radix_mir::MirKernelResourceKind::FaultRecord { sites } =
                            &mut resource.kind
                        {
                            Some(sites)
                        } else {
                            None
                        }
                    })
                    .expect("fault record");
                *sites += 1;
                assert!(
                    radix_kir_lower::profile::fault_slots(
                        &program.kernels[0],
                        emission,
                        lowered.validated.validation()
                    )
                    .0
                    .is_empty()
                );
            }
            let units = super::kir_session_units(
                super::KirProgram {
                    units: &program.kernels,
                    emissions: &emissions,
                    functions: &lowered.validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                super::KirSelection {
                    determinism: radix_kir::Determinism::Bounded,
                    providers_none: true,
                    device: (DeviceClass::Backend(DeviceBackend::Metal), metal_caps()),
                    spanned: false,
                    gpu_library: None,
                },
                &mut super::ModuleSink::dry(),
            )
            .unwrap();
            assert!(units.units.is_empty());
            assert!(units.not_yet.is_empty());
            assert_eq!(units.refused.len(), 1);
            assert!(
                units.refused[0]
                    .1
                    .contains(radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE)
            );
        }
    })
    .expect("the fixture lowers");
}
