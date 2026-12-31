//! "Serialized by the backend" advice: code + data, never wording.

use super::*;
use std::path::PathBuf;

fn acceptance(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// The advice for an acceptance package as `(kernel, serialized)` rows.
fn advice_for(package: &str, device: AdviceDevice, partitions: u32) -> Vec<(String, Serialized)> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &acceptance(package), |lowered| {
        split_advice(lowered, device, partitions)
    })
    .expect("package lowers")
    .expect("device image builds")
    .into_iter()
    .map(|row| (row.kernel, row.serialized))
    .collect()
}

fn rows(expected: &[(&str, Serialized)]) -> Vec<(String, Serialized)> {
    expected
        .iter()
        .map(|(kernel, serialized)| ((*kernel).to_owned(), serialized.clone()))
        .collect()
}

/// `rope_lane` is f32 and now splits by its lanes: the lane simplifier rebuilds its
/// neighbour-read offset index, so KIR admits it. Only `residual_add` is advised
/// as not splitting.
#[test]
fn recipes_do_not_split_across_metal_partitions_but_row_programs_do() {
    let stated = Serialized::NotSplit(SpanFallback::Unstated);
    assert_eq!(
        advice_for("a1-rungs", AdviceDevice::Metal, 2),
        rows(&[("residual_add", stated)])
    );
}

#[test]
fn an_unspanned_metal_device_has_no_split_advice() {
    assert_eq!(advice_for("a1-rungs", AdviceDevice::Metal, 1), Vec::new());
}

/// KIR's whole-grid reduction states a first-partition span (its stages are `staged`), so a
/// spanned Metal image reports each reduction as not split, with the reason KIR gives.
#[test]
fn grid_reductions_run_on_the_first_metal_partition_as_kir_states() {
    let staged = Serialized::NotSplit(SpanFallback::Staged);
    assert_eq!(
        advice_for("c4-grid-reduce", AdviceDevice::Metal, 2),
        rows(&[
            ("mx", staged.clone()),
            ("mxh", staged.clone()),
            ("sm", staged)
        ])
    );
}

/// KIR's scans state their own span: an ungrouped scan splits by workgroup (its carry and apply
/// stages), a grouped scan is staged on the first partition. The advice reads each from the
/// class program, not from a lane range an emitter reflects.
#[test]
fn a_scan_is_advised_as_its_kir_class_program_states() {
    assert_eq!(
        advice_for("c4-scan-device", AdviceDevice::Metal, 2),
        rows(&[(
            "scan_grouped_sum",
            Serialized::NotSplit(SpanFallback::Staged)
        )])
    );
    assert_eq!(
        advice_for("c4-scan-empty", AdviceDevice::Metal, 2),
        Vec::new()
    );
}

/// The CPU launches through KIR, whose stages split across its workers by lane interval: grid
/// reductions and recipes are not serialized there, so they carry no advice row.
#[test]
fn the_cpu_device_has_no_serialization_advice_for_grid_reductions_and_recipes() {
    assert_eq!(
        advice_for("c4-grid-reduce", AdviceDevice::Cpu, 2),
        Vec::new()
    );
    assert_eq!(advice_for("a1-rungs", AdviceDevice::Cpu, 1), Vec::new());
}

#[test]
fn permuted_writes_do_not_gain_shape_only_split_advice() {
    let advice = advice_for("lane-permutation-store", AdviceDevice::Metal, 2);
    assert_eq!(advice.len(), 4);
    assert!(
        advice.iter().all(|(_, serialized)| {
            *serialized == Serialized::NotSplit(SpanFallback::WritesNotLaneLocal)
        }),
        "permuted outputs are not contiguous lane slices: {advice:?}"
    );
}

#[test]
fn a_single_lane_kernel_is_advised_on_every_device() {
    for device in [AdviceDevice::Cpu, AdviceDevice::Metal] {
        let advice = advice_for("c4-single-lane", device, 2);
        assert!(!advice.is_empty(), "{device:?}");
        assert!(
            advice
                .iter()
                .all(|(_, serialized)| *serialized == Serialized::SingleLane),
            "{device:?}: {advice:?}"
        );
    }
}

fn arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> Option<&'a str> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn advice_is_info_with_its_code_and_data() {
    let row = KernelAdvice {
        kernel: "gemv".to_owned(),
        entry: Some("k1".to_owned()),
        serialized: Serialized::NotSplit(SpanFallback::Recipe),
    };
    let diagnostic = advice_diagnostic(&row, AdviceDevice::Metal, 2, "pkg");
    assert_eq!(diagnostic.severity, Severity::Info);
    assert!(!diagnostic.is_error());
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::NotSplit)
    );
    assert!(radix::module::is_known_diagnostic_code(
        diagnostic.effective_code().expect("flat code")
    ));
    assert_eq!(arg(&diagnostic, "kernel"), Some("gemv"));
    assert_eq!(arg(&diagnostic, "entry"), Some("k1"));
    assert_eq!(arg(&diagnostic, "reason"), Some("recipe"));
    assert_eq!(arg(&diagnostic, "device"), Some("metal"));
    assert_eq!(arg(&diagnostic, "partitions"), Some("2"));
    assert_eq!(diagnostic.file, "pkg");
}

#[test]
fn every_serialized_case_has_its_issue() {
    use radix::module::diagnostics::DiagnosticId;

    let cases = [
        (
            Serialized::SingleLane,
            DiagnosticId::SingleLane,
            None,
            None,
            None,
        ),
        (
            Serialized::NotSplit(SpanFallback::WritesNotLaneLocal),
            DiagnosticId::NotSplit,
            Some("writes-not-lane-local"),
            None,
            None,
        ),
        (
            Serialized::SplitDependsOnShapes,
            DiagnosticId::SplitDependsOnShapes,
            None,
            None,
            None,
        ),
        (
            Serialized::NotPlaced("refused".to_owned()),
            DiagnosticId::NotPlaced,
            Some("refused"),
            None,
            None,
        ),
        (
            Serialized::SurvivingLoopFault(radix_kir_lower::lane::LoopFaultKind::Bounds),
            DiagnosticId::SurvivingLoopFault,
            None,
            Some("bounds"),
            None,
        ),
        (
            Serialized::SurvivingLoopFault(radix_kir_lower::lane::LoopFaultKind::Arithmetic),
            DiagnosticId::SurvivingLoopFault,
            None,
            Some("arithmetic"),
            None,
        ),
        (
            Serialized::DeclinedUnitStrideVectorization {
                buffer: "src".to_owned(),
                reason: radix_kir_lower::lane::VectorizeDeclineReason::UnprovenBounds,
            },
            DiagnosticId::DeclinedUnitStrideVectorization,
            Some("unproven-bounds"),
            None,
            Some("src"),
        ),
    ];
    for (serialized, expected_id, reason, kind, buffer) in cases {
        let row = KernelAdvice {
            kernel: "k".to_owned(),
            entry: None,
            serialized,
        };
        let diagnostic = advice_diagnostic(&row, AdviceDevice::Cpu, 1, "pkg");
        assert_eq!(diagnostic.diagnostic_id, Some(expected_id));
        assert_eq!(arg(&diagnostic, "reason"), reason);
        assert_eq!(arg(&diagnostic, "kind"), kind);
        assert_eq!(arg(&diagnostic, "buffer"), buffer);
        assert_eq!(arg(&diagnostic, "entry"), None);
        assert_eq!(diagnostic.severity, Severity::Info);
    }
}

fn audit_for_path(
    package: &std::path::Path,
    partitions: u32,
) -> Vec<(String, Avoidable, Option<String>)> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, package, |lowered| {
        span_audit(lowered, AdviceDevice::Cuda, partitions)
    })
    .expect("package lowers")
    .expect("device image builds")
    .into_iter()
    .map(|row| (row.kernel, row.avoidable, row.into_kernel))
    .collect()
}

fn audit_for(package: &str, partitions: u32) -> Vec<(String, Avoidable, Option<String>)> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &acceptance(package), |lowered| {
        span_audit(lowered, AdviceDevice::Cuda, partitions)
    })
    .expect("package lowers")
    .expect("device image builds")
    .into_iter()
    .map(|row| (row.kernel, row.avoidable, row.into_kernel))
    .collect()
}

/// Report the actual spanned KIR selection when the audit cannot classify a writer.
#[cfg(all(feature = "device", feature = "device-runtime", feature = "device"))]
fn a2_spanned_selection() -> String {
    use super::super::kir_target::{ModuleSink, nominal_device};
    use super::super::kir_units::{KirProgram, KirSelection, kir_session_units};

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(
        &config,
        &acceptance("a2-flood-stencil"),
        |lowered| {
            let (image, _, _) =
                device_image_for_lowered(lowered, DeviceImageBackend::CudaSpanned, None)
                    .expect("device image builds");
            let target = radix_kir::Target::nvptx_sm80();
            let mut results = Vec::new();
            for (function, unit) in &image.kernels {
                let kernel = kernel_name(lowered.into(), *function);
                if !["stage1", "stage2", "potential", "init_state", "depth_plane"]
                    .contains(&kernel.as_str())
                {
                    continue;
                }
                let printed = kir_session_units(
                    KirProgram {
                        units: std::slice::from_ref(unit),
                        emissions: &image.emissions,
                        functions: &lowered.validated.program().functions,
                        validation: lowered.validated.validation(),
                        metadata: &lowered.device_function_metadata,
                    },
                    KirSelection {
                        providers_none: false,
                        determinism: radix_kir::Determinism::Bounded,
                        device: nominal_device(&target).expect("CUDA target"),
                        spanned: true,
                        gpu_library: None,
                    },
                    &mut ModuleSink::dry(),
                );
                results.push(match printed {
                    Ok(printed) => format!(
                        "{kernel} ({}): printed={}, not_yet={:?}, refused={:?}",
                        unit.entry,
                        printed.units.contains_key(&unit.entry),
                        printed.not_yet,
                        printed.refused
                    ),
                    Err(reason) => format!("{kernel} ({}): {reason}", unit.entry),
                });
            }
            results.join("; ")
        },
    )
    .expect("package lowers")
}

/// A2: the stencil kernels have no read set (`UnboundedRead`), the CFL
/// maximum fuses into `stage2` (the kernel that wrote its source), and the
/// single-lane `advance` replicates and syncs nothing.
#[test]
fn the_a2_audit_names_unbounded_reads_and_the_fusable_reduction() {
    let audit = audit_for("a2-flood-stencil", 2);
    for kernel in ["stage1", "stage2", "potential", "init_state", "depth_plane"] {
        if !audit.contains(&(kernel.to_owned(), Avoidable::UnboundedRead, None)) {
            #[cfg(all(feature = "device", feature = "device-runtime", feature = "device"))]
            eprintln!("{kernel} spanned selection: {}", a2_spanned_selection());
            panic!("{kernel}: {audit:?}");
        }
    }
    let fusable: Vec<_> = audit
        .iter()
        .filter(|(_, avoidable, _)| matches!(avoidable, Avoidable::FusableWithPrevious { .. }))
        .collect();
    assert_eq!(fusable.len(), 1, "{audit:?}");
    assert_eq!(fusable[0].0, "wave_speed");
    assert_eq!(fusable[0].2.as_deref(), Some("stage2"));
    assert!(audit.iter().all(|(kernel, _, _)| kernel != "advance"));
}

#[test]
fn only_a_spanned_private_copy_device_has_an_audit() {
    assert_eq!(audit_for("a2-flood-stencil", 1), Vec::new());
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    for device in [AdviceDevice::Metal, AdviceDevice::Cpu] {
        let rows = crate::test_support::with_check_lowered_package_mir(
            &config,
            &acceptance("a2-flood-stencil"),
            |lowered| span_audit(lowered, device, 2),
        )
        .expect("lowers")
        .expect("audit");
        assert!(rows.is_empty(), "{device:?}");
    }
}

#[test]
fn a_first_partition_kernel_audits_as_a_broadcast() {
    let audit = audit_for("a1-rungs", 2);
    assert!(audit.contains(&(
        "residual_add".to_owned(),
        Avoidable::FirstFallback(SpanFallback::Unstated),
        None
    )));
    // A kernel KIR splits has no row.
    assert!(audit.iter().all(|(kernel, _, _)| kernel != "gemv"));
}

#[test]
fn an_audit_row_is_info_with_its_data() {
    let row = AuditRow {
        kernel: "wave_speed".to_owned(),
        entry: "k9".to_owned(),
        avoidable: Avoidable::FusableWithPrevious {
            into_entry: "k8".to_owned(),
        },
        into_kernel: Some("stage2".to_owned()),
    };
    let diagnostic = audit_diagnostic(&row, AdviceDevice::Cuda, 2, "pkg");
    assert_eq!(diagnostic.severity, Severity::Info);
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::AvoidableSync)
    );
    assert_eq!(arg(&diagnostic, "kind"), Some("partials-all-gather"));
    assert_eq!(arg(&diagnostic, "avoidable"), Some("fusable-with-previous"));
    assert_eq!(arg(&diagnostic, "reason"), Some("stage2"));
    assert_eq!(arg(&diagnostic, "entry"), Some("k9"));
}

fn placement_for(package: &std::path::Path, partitions: u32, device: AdviceDevice) -> Vec<String> {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, package, |lowered| {
        placement_table(lowered, device, partitions)
    })
    .expect("package lowers")
    .expect("device image builds")
}

/// A KIR spanned lane image reflects per-buffer slab origins: the lane-output
/// buffers (`a`, `u`), the GEMV rows (`w`) and its output (`o`) are launchable
/// slab candidates, kept replicas while the budget is unknown; a buffer also
/// read by a single-lane kernel (`t`) reports the forcing binding and reason.
#[test]
fn the_placement_table_reports_live_kir_slab_choices_and_reasons() {
    let table = placement_for(&acceptance("c4-slab-placement"), 2, AdviceDevice::Cuda);
    let mut expected = vec![
        "a: replica, budget unknown".to_owned(),
        "o: replica, budget unknown".to_owned(),
        "t: replica, forced_by bump (binding 1, single-lane)".to_owned(),
        "u: replica, budget unknown".to_owned(),
        "w: replica, budget unknown".to_owned(),
        "x: replica".to_owned(),
    ];
    expected.sort();
    assert_eq!(table, expected);
}

#[test]
fn only_a_spanned_private_copy_device_has_a_placement_table() {
    let package = acceptance("c4-slab-placement");
    assert!(placement_for(&package, 1, AdviceDevice::Cuda).is_empty());
    assert!(placement_for(&package, 2, AdviceDevice::Metal).is_empty());
    assert!(placement_for(&package, 2, AdviceDevice::Cpu).is_empty());
}

/// The whole-read weights and the matmul that reads them are replicas: the added single-lane
/// reader forces `w` whole, and the matmul output `o` is demoted with its left operand.
#[test]
fn a_whole_read_of_the_weights_leaves_the_matmul_and_its_output_replicas() {
    let root = std::env::temp_dir().join(format!("faber-slab-plan-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    std::fs::copy(
        acceptance("c4-slab-placement").join("faber.toml"),
        root.join("faber.toml"),
    )
    .expect("manifest");
    let source = std::fs::read_to_string(acceptance("c4-slab-placement").join("src/main.fab"))
        .expect("fixture")
        .replace(
            "main {",
            "@ kernel\n@ public\nfn peek(mut tensor<f32, [8]> p, tensor<f32, [16, 8]> w) → void {\n    p[0] ← w[[0, 0]]\n}\n\nmain {",
        )
        .replace(
            "    gemv(w, x, mut o)\n",
            "    gemv(w, x, mut o)\n    mut tensor<f32, [8]> p ← tf32[8] {}\n    peek(mut p, w)\n",
        );
    std::fs::write(root.join("src/main.fab"), source).expect("source");
    let table = placement_for(&root, 2, AdviceDevice::Cuda);
    let line = |name: &str| {
        table
            .iter()
            .find(|line| line.starts_with(&format!("{name}:")))
            .unwrap_or_else(|| panic!("{name} in {table:?}"))
            .clone()
    };
    assert_eq!(line("p"), "p: replica", "{table:?}");
    assert_eq!(
        line("w"),
        "w: replica, forced_by peek (binding 1, single-lane)",
        "{table:?}"
    );
    assert_eq!(
        line("o"),
        "o: replica, forced_by gemv (binding 2, first-partition)",
        "{table:?}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A windowed lane split states its read windows, so the lane grids' reads are
/// halo or gather reads rather than unbounded ones and carry no row: the audit
/// names the slab candidates forced to a replica and writer outputs gathered
/// for a later single-lane reader.
#[test]
fn the_audit_names_lane_reads_and_forced_slab_candidates() {
    let audit = audit_for("c4-slab-placement", 2);
    let expected = vec![
        (
            "fill_lane".to_owned(),
            Avoidable::WholeReadOfSlabCandidate {
                entry: "k2".to_owned(),
                binding: 1,
            },
            Some("bump".to_owned()),
        ),
        (
            "fill_lane".to_owned(),
            Avoidable::OutputGatherForNextReader {
                next_entry: "k2".to_owned(),
            },
            Some("bump".to_owned()),
        ),
    ];
    assert_eq!(audit, expected);
}

/// A write-only lane split has no unbounded-read row across eight partitions;
/// windowed lane grids likewise carry none.
#[test]
fn a_write_only_lane_split_has_no_unbounded_read_row() {
    let root = std::env::temp_dir().join(format!("faber-lane-unread-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    std::fs::copy(
        acceptance("c4-slab-placement").join("faber.toml"),
        root.join("faber.toml"),
    )
    .expect("manifest");
    let source = std::fs::read_to_string(acceptance("c4-slab-placement").join("src/main.fab"))
        .expect("fixture")
        .replace(
            "@ public\nkernel copy_lane",
            "@ public\nkernel fill_zero(mut tensor<f32, [8]> z) \u{2192} void {\n    for from z at [i] thread lane {\n        z[[i]] \u{2190} 0.0\n    }\n}\n\n@ public\nkernel copy_lane",
        )
        .replace(
            "    copy_lane(a, mut u)\n",
            "    copy_lane(a, mut u)\n    mut tensor<f32, [8]> z \u{2190} tf32[8] {}\n    fill_zero(mut z)\n",
        );
    std::fs::write(root.join("src/main.fab"), source).expect("source");
    let audit = audit_for_path(&root, 8);
    assert_eq!(
        audit,
        vec![
            (
                "fill_lane".to_owned(),
                Avoidable::WholeReadOfSlabCandidate {
                    entry: "k3".to_owned(),
                    binding: 1,
                },
                Some("bump".to_owned()),
            ),
            (
                "fill_lane".to_owned(),
                Avoidable::OutputGatherForNextReader {
                    next_entry: "k3".to_owned(),
                },
                Some("bump".to_owned()),
            ),
        ]
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn audit_span_requires_an_explicit_empty_lane_read_set() {
    use radix_kir::Size;
    use radix_kir::program::{ReadWindow, RelativeRead, WriteTarget};

    assert_eq!(
        audit_span(StaticSpan::Splits, true, true, Some(&[]), true),
        None
    );
    let window = [(
        1,
        ReadWindow {
            target: WriteTarget::Buffer("b1".into()),
            relative: Some(RelativeRead {
                bytes_per_unit: Size::lit(4),
                before_bytes: Size::lit(4),
                after_bytes: Size::lit(4),
                align_rows: 1,
            }),
            absolute: None,
        },
    )];
    assert_eq!(
        audit_span(StaticSpan::Splits, true, true, None, false),
        None
    );
    assert_eq!(
        audit_span(StaticSpan::Splits, true, true, Some(&[]), false),
        Some(Avoidable::UnboundedRead)
    );
    assert_eq!(
        audit_span(StaticSpan::Splits, true, true, Some(&window), false),
        None
    );
    assert_eq!(
        audit_span(
            StaticSpan::First(SpanFallback::NoLaneRange),
            true,
            true,
            None,
            false
        ),
        Some(Avoidable::FirstFallback(SpanFallback::NoLaneRange))
    );
    assert_eq!(
        audit_span(
            StaticSpan::First(SpanFallback::NoLaneRange),
            false,
            true,
            None,
            false
        ),
        None
    );
    assert_eq!(
        audit_span(StaticSpan::Replicates, true, true, Some(&[]), false),
        None
    );
    assert_eq!(
        audit_span(StaticSpan::Splits, false, true, Some(&[]), false),
        None
    );
    assert_eq!(
        audit_span(StaticSpan::Splits, true, false, Some(&[]), false),
        None
    );
}

/// Exercise placement from the lowered package and its actual KIR read windows.
#[cfg(all(feature = "device", feature = "device"))]
#[test]
fn under_budget_ping_pong_stencil_uses_halo_slabs() {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(
        &config,
        &acceptance("c4-ping-pong-halo"),
        |lowered| {
            let (image, _, _) =
                device_image_for_lowered(lowered, DeviceImageBackend::CudaSpanned, None)
                    .expect("spanned image");
            let plan = placement_plan(
                lowered,
                &image,
                SlabRole::launchable,
                Some(&radix_kir::Target::nvptx_sm80()),
                PlacementLimits {
                    min_budget: Some(4096),
                    partitions: 4,
                },
            );
            let candidates: Vec<_> = plan
                .tensors()
                .filter(|(_, buffer)| {
                    matches!(buffer.verdict, Verdict::Slab { halo_bytes, .. } if halo_bytes > 0)
                        && buffer.bindings.iter().any(|binding| {
                            matches!(
                                binding.role,
                                super::super::span_plan::Role::Slab {
                                    role: SlabRole::LaneOutput,
                                    ..
                                }
                            )
                        })
                })
                .collect();
            assert!(
                !candidates.is_empty(),
                "real ping-pong pipeline has no bounded candidate"
            );
            assert!(
                candidates
                    .iter()
                    .any(|(_, buffer)| buffer.bindings.iter().any(|binding| {
                        binding.kernel == "smooth_shift"
                            && matches!(
                                binding.role,
                                super::super::span_plan::Role::Slab {
                                    role: SlabRole::LaneHaloRead,
                                    ..
                                }
                            )
                    })),
                "shift-view stencil must be eligible, not just the guarded-index stencil"
            );
            for (_, buffer) in candidates {
                assert_eq!(
                    plan.chosen_layout(buffer, 32, 128, 0, true),
                    ChosenLayout::Slab
                );
            }
            let wrap_inputs: Vec<_> = plan
                .tensors()
                .filter(|(_, buffer)| {
                    buffer.bindings.iter().any(|binding| {
                        binding.kernel == "smooth_wrap"
                            && binding.access == radix_mir::abi::MirKernelResourceAccess::Read
                    })
                })
                .collect();
            assert!(!wrap_inputs.is_empty(), "wrap reader must be present");
            for (_, buffer) in wrap_inputs {
                assert!(matches!(
                    plan.chosen_layout(buffer, 32, 128, 0, true),
                    ChosenLayout::Replica { .. }
                ));
            }
            Ok::<(), String>(())
        },
    )
    .expect("package lowers")
    .expect("placement succeeds");
}

#[cfg(all(feature = "mir-clif", feature = "mir-metal", feature = "device"))]
#[test]
fn lane_math_lowering_refusals_are_not_placed() {
    for device in [AdviceDevice::Cpu, AdviceDevice::Metal, AdviceDevice::Cuda] {
        for partitions in [1, 2] {
            let advice = advice_for("lane-kir-refusals/main.fab", device, partitions);
            for (kernel, form) in [
                ("narrow", "fma in a narrow float format"),
                ("expm1_lane", "expm1"),
            ] {
                assert!(
                    advice.iter().any(|(name, reason)| name == kernel
                        && matches!(reason, Serialized::NotPlaced(text) if text.contains(form))),
                    "{device:?}/{partitions}: {advice:?}"
                );
            }
            assert!(
                !advice.iter().any(|(name, reason)| name == "supported"
                    && matches!(reason, Serialized::NotPlaced(_))),
                "{device:?}/{partitions}: {advice:?}"
            );
        }
    }
}

#[cfg(all(feature = "mir-clif", feature = "mir-metal", feature = "device"))]
#[test]
fn metal_half_fma_is_placed() {
    for partitions in [1, 2] {
        let advice = advice_for(
            "../behavior/device-f16/f16-fma-single-round/main.fab",
            AdviceDevice::Metal,
            partitions,
        );
        assert!(
            !advice
                .iter()
                .any(|(name, reason)| name == "fused" && matches!(reason, Serialized::NotPlaced(_))),
            "{partitions}: {advice:?}"
        );
    }
}

#[test]
fn kir_loop_fault_and_vectorize_advisories_surface_through_lane_advisories_until_proven() {
    use radix::module::diagnostics::DiagnosticId;

    let root = std::env::temp_dir().join(format!("faber-kir-advisories-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"kir_advisories\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(
        root.join("src/main.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
kernel unproven_walk(tensor<f32, [4, 16]> src, mut tensor<f32, [4]> out) → void {
    for from out at [row] thread lane let v {
        mut f32 acc ← v * 0.0
        for exclusive 16 let k {
            acc ← acc + src[[row, k + 1]]
        }
        out[row] ← acc
    }
}

@ public
kernel proven_walk(tensor<f32, [4, 16]> src, mut tensor<f32, [4]> out) → void {
    for from out at [row] thread lane let v {
        mut f32 acc ← v * 0.0
        for exclusive 16 let k {
            acc ← acc + src[[row, k]]
        }
        out[row] ← acc
    }
}

@ public
kernel arithmetic_loop(tensor<f32, [4, 16]> src, mut tensor<f32, [4]> out) → void {
    for from out at [row] thread lane let v {
        mut f32 acc ← v * 0.0
        for exclusive 16 let k {
            let f32 x ← src[[row, k]]
            acc ← acc + (x.power(v) ⊥ NaN)
        }
        out[row] ← acc
    }
}

main {
}
"#,
    )
    .expect("source");

    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let (metal_rows, cpu_rows, cpu_split_rows) =
        crate::test_support::with_check_lowered_package_mir(&config, &root, |lowered| {
            let metal = lane_advisories(lowered, AdviceDevice::Metal, 1)?;
            let cpu = lane_advisories(lowered, AdviceDevice::Cpu, 1)?;
            let cpu_split = split_advice(lowered, AdviceDevice::Cpu, 1)?;
            Ok::<_, Vec<Diagnostic>>((metal, cpu, cpu_split))
        })
        .expect("package lowers")
        .expect("device image builds");
    std::fs::remove_dir_all(&root).ok();

    assert_eq!(
        cpu_split_rows,
        Vec::new(),
        "split_advice must stay empty on unspanned CPU even when lane advisories fire"
    );

    for (device, device_name, rows) in [
        (AdviceDevice::Metal, "metal", metal_rows),
        (AdviceDevice::Cpu, "cpu", cpu_rows),
    ] {
        let diags: Vec<Diagnostic> = rows
            .iter()
            .map(|row| advice_diagnostic(row, device, 1, "pkg"))
            .collect();

        assert!(
            diags.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::SurvivingLoopFault)
                    && arg(d, "kernel") == Some("unproven_walk")
                    && arg(d, "kind") == Some("bounds")
                    && arg(d, "device") == Some(device_name)
            }),
            "{device_name}: expected I0011 bounds advisory for unproven_walk, got {diags:?}"
        );
        assert!(
            diags.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::DeclinedUnitStrideVectorization)
                    && arg(d, "kernel") == Some("unproven_walk")
                    && arg(d, "buffer") == Some("src")
                    && arg(d, "reason") == Some("unproven-bounds")
                    && arg(d, "device") == Some(device_name)
            }),
            "{device_name}: expected I0012 unproven-bounds advisory for unproven_walk, got {diags:?}"
        );
        assert!(
            diags.iter().any(|d| {
                d.diagnostic_id == Some(DiagnosticId::SurvivingLoopFault)
                    && arg(d, "kernel") == Some("arithmetic_loop")
                    && arg(d, "kind") == Some("arithmetic")
            }),
            "{device_name}: expected I0011 arithmetic advisory for arithmetic_loop, got {diags:?}"
        );
        assert!(
            !diags.iter().any(|d| {
                arg(d, "kernel") == Some("proven_walk")
                    && matches!(
                        d.diagnostic_id,
                        Some(
                            DiagnosticId::SurvivingLoopFault
                                | DiagnosticId::DeclinedUnitStrideVectorization
                        )
                    )
            }),
            "{device_name}: proven_walk must emit zero I0011/I0012 advisories, got {diags:?}"
        );
    }
}
