//! Slab origins reflected from a KIR stage's bindings.

use super::stage_slab_origins;
use radix_kir::constants_block::{ConstantEntry, ConstantValue, ConstantsBlock};
use radix_kir::{
    Access, Binding, BindingSource, BoundParam, Launch, ScalarType, Size, StageRecord, StageSpan,
};

fn buffer(slot: u32, name: &str) -> Binding {
    Binding {
        slot,
        source: BindingSource::Param(BoundParam::buffer(name, ScalarType::F32, Access::Read)),
    }
}

/// What one device-gather corpus case prints and compiles on the CPU: its
/// gather kernel entries, what printed for them, and the compiled stage
/// table the finish recorded the gather sites on.
fn printed_gather_case(
    case: &str,
) -> (
    Vec<String>,
    crate::device::kir_target::KirRowUnits,
    crate::device::native_clif::KirTable,
) {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
    use radix_kir_lower::CollectionKernelPlan;
    use std::path::Path;

    let entry = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/device-gather/")
        .join(case);
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let mut out = None;
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let (image, omitted, _) = super::super::image::device_image_for_lowered(
            lowered,
            super::super::image::DeviceImageBackend::Cpu,
            None,
        )
        .expect("the CPU image builds");
        assert!(
            omitted.is_empty(),
            "the CPU image retains all kernels: {omitted:?}"
        );
        let units: Vec<_> = image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
        let gather_entries: Vec<_> = units
            .iter()
            .filter(|unit| matches!(unit.plan, CollectionKernelPlan::Gather(_)))
            .map(|unit| unit.entry.clone())
            .collect();
        assert!(!gather_entries.is_empty(), "the case plans a table gather");
        let cpu = image.cpu.as_ref().expect("the CPU image token");
        let mut sink = super::ModuleSink::cpu(cpu.artifact());
        let printed = super::kir_session_units(
            super::KirProgram {
                units: &units,
                emissions: &image.emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: (
                    DeviceClass::Cpu,
                    DeviceCapabilities {
                        compute_capability: ComputeCapability { major: 0, minor: 0 },
                        sm_count: 0,
                        dtype_surface: DtypeSurface::empty(),
                        max_threads_per_workgroup: 0,
                        workgroup_shared_memory_min_bytes: 0,
                        workgroup_shared_memory_max_bytes: 0,
                        collective_width: 0,
                        unified_memory: false,
                    },
                ),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("KIR session selection");
        let (_, table) = sink
            .finish_cpu(&printed.units, &printed.gather_sites)
            .expect("the CPU KIR stages compile");
        out = Some((gather_entries, printed, table));
    })
    .expect("the corpus package lowers");
    out.expect("the gather case printed")
}

/// The session units of one behavior corpus case on the CPU, its units
/// visited in the order given: printed class programs, refusals and not-yet
/// forms, from a dry sink (no module is compiled).
fn dry_session_units(
    case: &str,
    units_order: Vec<radix_kir_lower::KernelUnit>,
) -> super::KirRowUnits {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
    use std::path::Path;

    let entry = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/")
        .join(case);
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let mut out = None;
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let (image, omitted, _) = super::super::image::device_image_for_lowered(
            lowered,
            super::super::image::DeviceImageBackend::Cpu,
            None,
        )
        .expect("the CPU image builds");
        assert!(
            omitted.is_empty(),
            "the CPU image retains all kernels: {omitted:?}"
        );
        let mut sink = super::ModuleSink::dry();
        let printed = super::kir_session_units(
            super::KirProgram {
                units: &units_order,
                emissions: &image.emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: (
                    DeviceClass::Cpu,
                    DeviceCapabilities {
                        compute_capability: ComputeCapability { major: 0, minor: 0 },
                        sm_count: 0,
                        dtype_surface: DtypeSurface::empty(),
                        max_threads_per_workgroup: 0,
                        workgroup_shared_memory_min_bytes: 0,
                        workgroup_shared_memory_max_bytes: 0,
                        collective_width: 0,
                        unified_memory: false,
                    },
                ),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("KIR session selection");
        out = Some(printed);
    })
    .expect("the corpus package lowers");
    out.expect("the case printed")
}

/// One entry's outcome: the stage entries of each printed class, its
/// not-yet form, or the refusal that names it.
fn session_outcomes(
    printed: &super::KirRowUnits,
) -> (
    std::collections::BTreeMap<String, Vec<Vec<String>>>,
    std::collections::BTreeMap<String, String>,
    std::collections::BTreeSet<String>,
) {
    let classes = printed
        .units
        .iter()
        .map(|(entry, printed)| {
            (
                entry.clone(),
                printed
                    .classes
                    .iter()
                    .map(|(record, _)| {
                        record
                            .stages
                            .iter()
                            .map(|stage| stage.entry.clone())
                            .collect()
                    })
                    .collect(),
            )
        })
        .collect();
    let not_yet = printed
        .not_yet
        .iter()
        .map(|(entry, form, _)| (entry.clone(), form.clone()))
        .collect();
    let refused = printed
        .refused
        .iter()
        .map(|(_, reason)| reason.clone())
        .collect();
    (classes, not_yet, refused)
}

/// The classifier routes each unit to one family, so the session's outcome
/// for a unit — its printed class programs, its refusal reason, its not-yet
/// form — is the same whatever order the units are visited in, and every
/// unit leaves the selection with exactly one outcome. The case plans a
/// lane-grid kernel and a row-softmax kernel: two families, one program.
#[test]
fn session_outcomes_do_not_depend_on_unit_order() {
    let case = "copy-into/a-kernel-copies-a-row-softmax-into-its-mut-output/main.fab";
    let units = {
        let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/behavior/")
            .join(case);
        let config = radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif);
        let mut held = None;
        crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
            let (image, omitted, _) = super::super::image::device_image_for_lowered(
                lowered,
                super::super::image::DeviceImageBackend::Cpu,
                None,
            )
            .expect("the CPU image builds");
            assert!(omitted.is_empty(), "the CPU image retains all kernels");
            held = Some(
                image
                    .kernels
                    .iter()
                    .map(|(_, unit)| unit.clone())
                    .collect::<Vec<_>>(),
            );
        })
        .expect("the corpus package lowers");
        held.expect("the case has kernels")
    };
    assert!(
        units.len() >= 2,
        "the case mixes at least two kernel families: {:?}",
        units
            .iter()
            .map(|unit| unit.entry.clone())
            .collect::<Vec<_>>()
    );
    let forward = dry_session_units(case, units.clone());
    let mut reversed = units.clone();
    reversed.reverse();
    let backward = dry_session_units(case, reversed);
    assert_eq!(session_outcomes(&forward), session_outcomes(&backward));
    // Every unit leaves with exactly one outcome: printed, not-yet or refused.
    for unit in &units {
        let outcomes = [
            forward.units.contains_key(&unit.entry),
            forward
                .not_yet
                .iter()
                .any(|(entry, _, _)| *entry == unit.entry),
            forward
                .refused
                .iter()
                .any(|(_, reason)| reason.contains(&format!("`{}`", unit.entry))),
        ];
        assert_eq!(
            outcomes.iter().filter(|took| **took).count(),
            1,
            "`{}` leaves exactly one outcome: printed {:?}, not-yet {:?}, refused {:?}",
            unit.entry,
            forward.units.contains_key(&unit.entry),
            forward
                .not_yet
                .iter()
                .find(|(entry, _, _)| entry == &unit.entry),
            forward.refused,
        );
    }
}

/// The printed stage entries a gather kernel's classes compiled to.
fn gather_stage_entries(
    printed: &crate::device::kir_target::KirRowUnits,
    entry: &str,
) -> Vec<String> {
    printed
        .units
        .get(entry)
        .into_iter()
        .flat_map(|unit| {
            unit.classes
                .iter()
                .flat_map(|(record, _)| record.stages.iter().map(|stage| stage.entry.clone()))
        })
        .collect()
}

/// The gather fault's facts ride the compiled chunk: the site's ids binding
/// and the table's row extent resolve from the printed bindings, so a
/// gather-bounds fault names the id and the row extent without re-deriving
/// them. The run-time case's extent is a launch binding.
#[test]
fn gather_units_are_printed_into_the_session_units() {
    let (gather_entries, printed, table) =
        printed_gather_case("gather-rows-by-run-time-extent-ids/main.fab");
    let mut stage_entries_seen = 0;
    for entry in gather_entries {
        assert!(printed.units.contains_key(&entry), "`{entry}` is printed");
        assert!(
            !printed.not_yet.iter().any(|(named, _, _)| named == &entry),
            "`{entry}` is not refused as not-yet: {:?}",
            printed.not_yet
        );
        assert!(
            table.served.contains(&entry),
            "`{entry}` has CPU KIR stages"
        );
        for stage in gather_stage_entries(&printed, &entry) {
            stage_entries_seen += 1;
            let chunk = table
                .stages
                .get(&stage)
                .unwrap_or_else(|| panic!("`{stage}` compiles into the stage table"));
            let signature = chunk.signature();
            assert_eq!(
                signature.gather.len(),
                1,
                "`{stage}` records its one gather site: {:?}",
                signature.gather
            );
            let site = &signature.gather[0];
            assert_eq!(site.id_width, 4);
            assert!(!site.id_signed);
            assert!(
                site.ids < signature.element_of.len(),
                "the ids binding {} is one of the {} stage bindings",
                site.ids,
                signature.element_of.len(),
            );
            let radix_device_cpu::GatherRows::Constants { binding: rows, .. } = site.rows else {
                panic!("the run-time case's row extent is a binding: {site:?}")
            };
            assert!(
                rows < signature.element_of.len() && rows != site.ids,
                "the extent binding {rows} is a stage binding beside the ids",
            );
        }
    }
    assert!(
        stage_entries_seen > 0,
        "the case printed at least one stage entry across its gather entries"
    );
}

/// The out-of-range case's table extent is a literal, so the compiled gather
/// chunk records the extent itself: a gather-bounds fault names `rows 5`
/// beside the ids binding without reading any launch binding for it.
#[test]
fn a_literal_extent_gather_chunk_carries_its_row_extent() {
    let (gather_entries, printed, table) =
        printed_gather_case("gather-out-of-range-stops-the-program/main.fab");
    let mut stage_entries_seen = 0;
    for entry in gather_entries {
        assert!(
            !printed.not_yet.iter().any(|(named, _, _)| named == &entry),
            "`{entry}` is not refused as not-yet: {:?}",
            printed.not_yet
        );
        for stage in gather_stage_entries(&printed, &entry) {
            stage_entries_seen += 1;
            let chunk = table
                .stages
                .get(&stage)
                .unwrap_or_else(|| panic!("`{stage}` compiles into the stage table"));
            let signature = chunk.signature();
            assert_eq!(
                signature.gather.len(),
                1,
                "`{stage}` records its one gather site: {:?}",
                signature.gather
            );
            let site = &signature.gather[0];
            assert_eq!(
                site.rows,
                radix_device_cpu::GatherRows::Literal(5),
                "the case's table is [5, 3], so the extent is the literal 5"
            );
            assert_eq!(site.id_width, 4);
            assert!(!site.id_signed);
            assert!(
                site.ids < signature.element_of.len(),
                "the ids binding {} is one of the {} stage bindings",
                site.ids,
                signature.element_of.len(),
            );
        }
    }
    assert!(
        stage_entries_seen > 0,
        "the case printed at least one stage entry across its gather entries"
    );
}

/// A stage that binds a constants block reflects the origins inside it, each
/// at the block's argument.
#[test]
fn origins_come_from_a_constants_block() {
    let block = ConstantsBlock {
        name: "stage".to_owned(),
        entries: vec![
            ConstantEntry {
                offset: 0,
                value: ConstantValue::Window("window".to_owned()),
            },
            ConstantEntry {
                offset: 8,
                value: ConstantValue::SlabOrigin {
                    buffer: "b1".to_owned(),
                },
            },
            ConstantEntry {
                offset: 24,
                value: ConstantValue::SlabOrigin {
                    buffer: "b2".to_owned(),
                },
            },
        ],
        size: 40,
    };
    let record = StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: "k".to_owned(),
        launch: Launch::linear(Size::lit(64), Size::lit(1)),
        bindings: vec![
            buffer(0, "b0"),
            Binding {
                slot: 1,
                source: BindingSource::Constants(block),
            },
        ],
        span: StageSpan::Replicate,
    };
    let origins: Vec<(u32, u32, u32)> = stage_slab_origins(&record)
        .into_iter()
        .map(|origin| (origin.buffer, origin.position, origin.offset_bytes))
        .collect();
    assert_eq!(origins, vec![(1, 1, 8), (2, 1, 24)]);
}

/// A slab-origin entry at the head of its constants block keeps the block's
/// argument at offset zero.
#[test]
fn a_parameter_origin_keeps_its_argument() {
    let record = StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: "k".to_owned(),
        launch: Launch::linear(Size::lit(64), Size::lit(1)),
        bindings: vec![
            buffer(0, "b0"),
            Binding {
                slot: 1,
                source: BindingSource::Constants(ConstantsBlock {
                    name: "stage".to_owned(),
                    entries: vec![ConstantEntry {
                        offset: 0,
                        value: ConstantValue::SlabOrigin {
                            buffer: "b0".to_owned(),
                        },
                    }],
                    size: 16,
                }),
            },
        ],
        span: StageSpan::Replicate,
    };
    let origins: Vec<(u32, u32)> = stage_slab_origins(&record)
        .into_iter()
        .map(|origin| (origin.buffer, origin.position))
        .collect();
    assert_eq!(origins, vec![(0, 1)]);
}

/// The CPU session of one package built from source text: its kernel units,
/// the printed classes, refusals and not-yet forms, and the compiled CPU
/// stage table, from the image's own Cranelift sink.
#[allow(clippy::type_complexity, reason = "one helper return")]
fn cpu_session_of_source(
    source: &str,
) -> (
    Vec<radix_kir_lower::KernelUnit>,
    crate::device::kir_target::KirRowUnits,
    crate::device::native_clif::KirTable,
    Vec<crate::device::image::Omission>,
) {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};

    let dir = tempfile::tempdir().expect("a temporary directory");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, source).expect("the source writes");
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let mut out = None;
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let (image, omitted, _) = super::super::image::device_image_for_lowered(
            lowered,
            super::super::image::DeviceImageBackend::Cpu,
            None,
        )
        .expect("the CPU image builds");
        let units: Vec<_> = image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
        let cpu = image.cpu.as_ref().expect("the CPU image token");
        let mut sink = super::ModuleSink::cpu(cpu.artifact());
        let printed = super::kir_session_units(
            super::KirProgram {
                units: &units,
                emissions: &image.emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: (
                    DeviceClass::Cpu,
                    DeviceCapabilities {
                        compute_capability: ComputeCapability { major: 0, minor: 0 },
                        sm_count: 0,
                        dtype_surface: DtypeSurface::empty(),
                        max_threads_per_workgroup: 0,
                        workgroup_shared_memory_min_bytes: 0,
                        workgroup_shared_memory_max_bytes: 0,
                        collective_width: 0,
                        unified_memory: false,
                    },
                ),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("KIR session selection");
        let (_, table) = sink
            .finish_cpu(&printed.units, &printed.gather_sites)
            .expect("the CPU KIR stages compile");
        out = Some((units, printed, table, omitted));
    })
    .expect("the package lowers");
    out.expect("the source printed")
}

/// The composed cross-entropy corpus case drives the whole device route: the
/// kernel keeps its scalar consumer after the reduction call, the KIR session
/// prints the three-stage tail (`.rows`, `.mean`, `.tail`), and every stage
/// compiles into the CPU stage table.
#[test]
fn cross_entropy_composed_case_prints_its_scalar_tail_on_the_cpu() {
    use radix_kir_lower::CollectionKernelPlan;
    use std::path::Path;

    let entry_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/cross-entropy-composed/main.fab");
    let source = std::fs::read_to_string(&entry_path).expect("the case reads");
    let (units, printed, table, omitted) = cpu_session_of_source(&source);
    assert!(
        omitted.is_empty(),
        "the CPU image retains all kernels: {omitted:?}"
    );
    let crux: Vec<_> = units
        .iter()
        .filter(|unit| matches!(unit.plan, CollectionKernelPlan::CruxEntropia(_)))
        .map(|unit| unit.entry.clone())
        .collect();
    assert_eq!(
        crux.len(),
        1,
        "the composed kernel plans as cross-entropy: {:?}",
        units
            .iter()
            .map(|unit| unit.entry.clone())
            .collect::<Vec<_>>()
    );
    let entry = &crux[0];
    assert!(
        printed.units.contains_key(entry),
        "`{entry}` is printed: not-yet {:?}, refused {:?}",
        printed.not_yet,
        printed.refused
    );
    let stages = gather_stage_entries(&printed, entry);
    // The printer symbolizes the kernel entry as `kir_<entry>`: the composed
    // consumer lowers as the third stage after the row partials and the mean.
    let symbol = format!("kir_{}", entry.replace(['-', '.'], "_"));
    assert_eq!(
        stages,
        vec![
            format!("{symbol}_rows"),
            format!("{symbol}_mean"),
            format!("{symbol}_tail"),
        ],
        "the composed consumer lowers as the third stage"
    );
    assert!(
        !printed.not_yet.iter().any(|(named, _, _)| named == entry),
        "`{entry}` is not refused as not-yet: {:?}",
        printed.not_yet
    );
    assert!(
        !printed
            .refused
            .iter()
            .any(|(_, reason)| reason.contains(&format!("`{entry}`"))),
        "`{entry}` is not refused: {:?}",
        printed.refused
    );
    assert!(
        table.served.contains(entry),
        "`{entry}` is served by the CPU stage table"
    );
    for stage in &stages {
        assert!(
            table.stages.contains_key(stage),
            "`{stage}` compiles into the CPU stage table"
        );
    }
}

/// A cross-entropy whose scalar tail is longer than one literal operation is
/// refused by name through the same route: the kernel keeps its plan and its
/// emitted body, and the session records the refusal instead of discarding
/// the consumer or the kernel.
#[test]
fn cross_entropy_composed_refuses_a_longer_scalar_chain() {
    use radix_kir_lower::CollectionKernelPlan;

    let source = r#"+++ toml
locale = "en"

+++ faber
# Two literal operations after the reduction: more body than the composed
# recognizer admits.
@ kernel
@ public
fn shifted_cross_entropy(tf32[2, 2] logits, tf32[2, 2] targets) → f32 {
    return logits.cross_entropy(targets) * 2.0 + 1.0
}

main {
    mut tensor<f32, [2, 2]> logits ← tf32[2, 2] {}
    mut tensor<f32, [2, 2]> targets ← tf32[2, 2] {}
    let f32 got ← shifted_cross_entropy(logits, targets)
    print got
}
"#;
    let (units, printed, _, omitted) = cpu_session_of_source(source);
    assert!(
        omitted.is_empty(),
        "the kernel is not discarded from the image: {omitted:?}"
    );
    let crux: Vec<_> = units
        .iter()
        .filter(|unit| matches!(unit.plan, CollectionKernelPlan::CruxEntropia(_)))
        .map(|unit| unit.entry.clone())
        .collect();
    assert_eq!(
        crux.len(),
        1,
        "the kernel still plans as cross-entropy: {:?}",
        units
            .iter()
            .map(|unit| unit.entry.clone())
            .collect::<Vec<_>>()
    );
    let entry = &crux[0];
    assert!(
        !printed.units.contains_key(entry),
        "`{entry}` does not print a program"
    );
    let not_yet = printed.not_yet.iter().any(|(named, _, _)| named == entry);
    let refused = printed
        .refused
        .iter()
        .any(|(_, reason)| reason.contains(&format!("`{entry}`")));
    assert!(
        not_yet || refused,
        "`{entry}` is refused as not-yet or refused, not discarded: not-yet {:?}, refused {:?}",
        printed.not_yet,
        printed.refused
    );
}

#[test]
fn lane_read_windows_reflect_only_numbered_buffer_targets() {
    use radix_kir::program::{ReadWindow, RelativeRead, WriteTarget};
    let read = |target| ReadWindow {
        target,
        relative: Some(RelativeRead {
            bytes_per_unit: Size::lit(4),
            before_bytes: Size::lit(8),
            after_bytes: Size::lit(4),
            align_rows: 1,
        }),
        absolute: None,
    };
    let expected = read(WriteTarget::Buffer("b12".into()));
    let reads = vec![
        expected.clone(),
        read(WriteTarget::Buffer("other".into())),
        read(WriteTarget::Buffer("b4294967296".into())),
        read(WriteTarget::Scratch("b3".into())),
    ];
    let lanes = StageSpan::SplitLanes {
        range: "r".into(),
        lanes: Size::lit(64),
        owned: vec![],
        reads: reads.clone(),
    };
    assert_eq!(super::lane_read_windows(&lanes), Some(vec![(12, expected)]));
    let empty = StageSpan::SplitLanes {
        range: "r".into(),
        lanes: Size::lit(64),
        owned: vec![],
        reads: vec![],
    };
    assert_eq!(super::lane_read_windows(&empty), Some(Vec::new()));
    let workgroups = StageSpan::SplitWorkgroups {
        range: "r".into(),
        workgroups_per_unit: 1,
        owned: vec![],
        reads,
    };
    assert!(super::lane_read_windows(&workgroups).is_none());
}

/// The matrix-product corpus cases run the whole CPU session-unit selection:
/// the CPU image keeps every kernel, nothing is refused or left not-yet, and
/// the CPU KIR stages compile. A CPU product class-selection change that
/// refuses a matrix-product program at the tool phase fails here, not only on
/// the nightly.
#[test]
fn matrix_product_programs_admit_at_cpu_session_selection() {
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
    for case in [
        "behavior/device-programs/rank-one-matmul-products-run/main.fab",
        "behavior/row-norm-fusion/rmsnorm-projection/main.fab",
        "behavior/row-norm-fusion/rmsnorm-projection-composed/main.fab",
        "product/kernel-fused-mean-extents",
        "product/kernel-generic-backward",
        "product/tensor-fragment/tiny-linear-device",
        "product/tensor-fragment/tiny-linear-device-relu",
        "product/tensor-fragment/tiny-linear-device-two-matmul",
        "reference/concept/reducta-range-kernel-en/reducta-range-kernel-en.fab",
        "reference/kernel/transpose/product-followed.fab",
    ] {
        let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus")
            .join(case);
        let config = radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif);
        crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
            let (image, omitted, _) = super::super::image::device_image_for_lowered(
                lowered,
                super::super::image::DeviceImageBackend::Cpu,
                None,
            )
            .expect("the CPU image builds");
            assert!(
                omitted.is_empty(),
                "{case}: the CPU image retains all kernels: {omitted:?}"
            );
            let units: Vec<_> = image.kernels.iter().map(|(_, unit)| unit.clone()).collect();
            let cpu = image.cpu.as_ref().expect("the CPU image token");
            let mut sink = super::ModuleSink::cpu(cpu.artifact());
            let printed = super::kir_session_units(
                super::KirProgram {
                    units: &units,
                    emissions: &image.emissions,
                    functions: &lowered.validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: &lowered.device_function_metadata,
                },
                super::KirSelection {
                    providers_none: false,
                    determinism: radix_kir::Determinism::Bounded,
                    device: (
                        DeviceClass::Cpu,
                        DeviceCapabilities {
                            compute_capability: ComputeCapability { major: 0, minor: 0 },
                            sm_count: 0,
                            dtype_surface: DtypeSurface::empty(),
                            max_threads_per_workgroup: 0,
                            workgroup_shared_memory_min_bytes: 0,
                            workgroup_shared_memory_max_bytes: 0,
                            collective_width: 0,
                            unified_memory: false,
                        },
                    ),
                    spanned: false,
                    gpu_library: None,
                },
                &mut sink,
            )
            .expect("KIR session selection");
            sink.finish_cpu(&printed.units, &printed.gather_sites)
                .expect("the CPU KIR stages compile");
            assert!(
                printed.refused.is_empty() && printed.not_yet.is_empty(),
                "{case}: the tool phase refuses the program: \
                 refused={:?} not_yet={:?}",
                printed.refused,
                printed.not_yet
            );
        })
        .expect("the corpus package lowers");
    }
}
