//! The scatter-add recipe on the CPU device path: admission, printing, and the
//! ID-bounds fault site, driven by the backward companion of a gather case.
//!
//! The corpus cases own the executed behavior (accumulated repeated ids,
//! untouched rows, and the out-of-range stop); these tests prove the same
//! kernels reach the CPU device as scatter-add classes instead of a refusal.

use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use std::path::{Path, PathBuf};

fn corpus(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/device-scatter-add")
        .join(path)
        .join("main.fab")
}

fn cpu_caps() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 0,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 0,
        unified_memory: false,
    }
}

/// Print the CPU classes of one behavior case and return the scatter-add
/// entries with the finished stage table its fault sites were recorded on.
fn printed_scatter_case(
    case: &str,
) -> (
    Vec<String>,
    super::KirRowUnits,
    super::super::native_clif::KirTable,
) {
    let entry = corpus(case);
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
        let scatter_entries: Vec<_> = units
            .iter()
            .filter(|unit| matches!(unit.plan, CollectionKernelPlan::ScatterAdd(_)))
            .map(|unit| unit.entry.clone())
            .collect();
        assert!(
            !scatter_entries.is_empty(),
            "the gather backward companion plans a scatter-add; entries: {:?}",
            units
                .iter()
                .map(|u| (&u.entry, &u.plan))
                .collect::<Vec<_>>()
        );
        let cpu = image.cpu.as_ref().expect("the CPU image token");
        let mut sink = super::ModuleSink::cpu(cpu.artifact());
        let printed = super::super::kir_session_units(
            super::super::KirProgram {
                units: &units,
                emissions: &image.emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: (DeviceClass::Cpu, cpu_caps()),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .expect("KIR session selection");
        for entry in &scatter_entries {
            assert!(
                printed.units.contains_key(entry),
                "scatter-add `{entry}` printed; refused: {:?}, not yet: {:?}",
                printed.refused,
                printed.not_yet
            );
            assert!(
                !printed
                    .refused
                    .iter()
                    .any(|(_, reason)| reason.contains(entry)),
                "scatter-add `{entry}` is not refused: {:?}",
                printed.refused
            );
        }
        let (_, table) = sink
            .finish_cpu(&printed.units, &printed.gather_sites)
            .expect("the CPU KIR stages compile");
        out = Some((scatter_entries, printed, table));
    })
    .expect("the corpus package lowers");
    out.expect("the scatter-add case printed")
}

/// The CPU device admits the backward companion's scatter-add as a two-stage
/// class and records its ID-bounds fault site on the validation stage.
///
/// The executed behavior — row 2 twice, row 0 once, rows 1 and 3 untouched —
/// is the corpus case's stdout, run by the post-merge corpus pass.
#[test]
fn cpu_device_admits_the_scatter_add_recipe_and_records_its_fault_site() {
    let (entries, printed, table) =
        printed_scatter_case("scatter-add-backward-accumulates-repeated-ids");
    let entry = &entries[0];
    let class = printed
        .units
        .get(entry)
        .expect("the printed scatter-add class");
    let (record, _) = class.classes.first().expect("one class record");
    assert_eq!(
        record.stages.len(),
        2,
        "ID-bounds validation then ordered accumulation"
    );
    let validate = &record.stages[0];
    assert!(
        validate.entry.ends_with("_scatter_add_validate_ids"),
        "the first stage is the ID-bounds validation: {}",
        validate.entry
    );
    let site = printed
        .gather_sites
        .get(&validate.entry)
        .expect("the validation stage records its bounds-fault site");
    assert!(!site.id_signed, "the case carries u32 ids");
    assert!(
        matches!(site.rows, super::KirGatherRows::Literal(4)),
        "the 4-row result extent is literal: {:?}",
        site.rows
    );
    assert!(
        matches!(
            validate.bindings[site.ids].param(),
            Some(radix_kir::param::BoundParam::Buffer { .. })
        ),
        "the site's ids slot is the stage's ids buffer binding"
    );
    assert!(
        table.stages.contains_key(&validate.entry),
        "the validation stage compiled into the CPU table"
    );
}

/// The out-of-range case lowers the same class, so its fault is decided by the
/// run-time id data, not by a compile-time refusal; the corpus case pins the
/// named stop.
#[test]
fn cpu_device_admits_the_scatter_add_class_before_any_id_is_read() {
    let (entries, printed, _) =
        printed_scatter_case("scatter-add-backward-out-of-range-id-stops-the-program");
    let class = printed
        .units
        .get(&entries[0])
        .expect("the printed scatter-add class");
    let (record, _) = class.classes.first().expect("one class record");
    assert_eq!(record.stages.len(), 2);
    let site = printed
        .gather_sites
        .get(&record.stages[0].entry)
        .expect("the validation stage records its bounds-fault site");
    assert!(!site.id_signed);
    assert!(
        matches!(site.rows, super::KirGatherRows::Literal(4)),
        "the 4-row result extent is literal: {:?}",
        site.rows
    );
}
