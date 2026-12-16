//! A dry AMD admission of a list of packages, for inventory: which kernels the AMD session
//! launches through KIR and which it refuses by name, computed on the fake AMD driver with no GPU.
//!
//! An ignored driver, not a test. It admits each package exactly as the run route does (the same
//! image, KIR selection, code-object compile and admission refusals) and records the outcome as
//! one JSON line. It needs clang's AMDGPU target and `ld.lld` on `PATH`. Run:
//!
//! ```text
//! FABER_AMD_INVENTORY_CASES=cases.json FABER_AMD_INVENTORY_OUT=out.jsonl \
//!   cargo test -p faber --lib amd_inventory -- --ignored --exact \
//!   package::device::session_dispatch::amd_inventory_test::amd_inventory_driver
//! ```
//!
//! `cases.json` is a list of `{"case": <path under the repository root>, "args": [<argument>...]}`.
//! `FABER_AMD_INVENTORY_SHARD=<index>/<count>` runs every count-th case from index.

#![cfg(all(feature = "run", feature = "kir-amdgcn", feature = "mir-clif"))]

use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use std::io::Write;
use std::path::PathBuf;

fn fake_mi300x() -> DeviceRegistry {
    use faber_device_runtime::radix_device_amd::{AmdDeviceInfo, AmdRuntime, FakeAmdDriver};
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![AmdDeviceInfo {
            ordinal: 0,
            name: "fake MI300X".into(),
            uuid: String::new(),
            pci_bus_id: "0000:c1:00.0".into(),
            gcn_arch: "gfx942".into(),
            total_bytes: 1 << 36,
            compute_units: 304,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 65_536,
            shared_memory_max_bytes: 65_536,
            warp_size: 64,
            integrated: false,
            driver_version: 60_443_484,
            degraded: None,
        }],
    ))));
    registry
}

/// The text an inventory row reports for a diagnostic. This is a driver that records outcomes,
/// not an assertion about prose; destructuring names the field the inventory deliberately reports.
fn reported_text(diagnostic: &radix::module::diagnostics::Diagnostic) -> String {
    let radix::module::diagnostics::Diagnostic { message, .. } = diagnostic;
    message.clone()
}

fn refusal_row(refusal: &super::RefusedKernel) -> serde_json::Value {
    super::inventory_refusal_row_test::refusal_row(refusal)
}

/// One case's outcome, as the JSON object written to the output.
fn admit_case(input: &std::path::Path, args: Vec<String>) -> serde_json::Value {
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    let mut host = radix_mir_values::BufferHost::with_argumenta(args);
    let mut registry = fake_mi300x();
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        input,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                input,
                radix::program::mir::DeviceSelection::Amd,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            Ok(
                match session_dispatcher(input, admitted, lowered, validated) {
                    Ok(built) => {
                        let dispatcher = built.dispatcher.borrow();
                        serde_json::json!({
                            "admitted": true,
                            "kernels": dispatcher.kernels.len(),
                            "kir_kernels": dispatcher.kir.len(),
                            "refused": dispatcher.refused.values().map(refusal_row).collect::<Vec<_>>(),
                        })
                    }
                    Err(diagnostics) => serde_json::json!({
                        "admitted": false,
                        "refusals": diagnostics.iter().map(reported_text).collect::<Vec<_>>(),
                    }),
                },
            )
        },
    );
    match outcome {
        Ok(value) => value,
        Err(diagnostics) => serde_json::json!({
            "admitted": false,
            "prepare_error": diagnostics.iter().map(reported_text).collect::<Vec<_>>(),
        }),
    }
}

#[test]
#[ignore = "driver: dry AMD admission of the packages in FABER_AMD_INVENTORY_CASES"]
fn amd_inventory_driver() {
    let (Ok(cases), Ok(out)) = (
        std::env::var("FABER_AMD_INVENTORY_CASES"),
        std::env::var("FABER_AMD_INVENTORY_OUT"),
    ) else {
        panic!("set FABER_AMD_INVENTORY_CASES and FABER_AMD_INVENTORY_OUT");
    };
    let (index, count) = std::env::var("FABER_AMD_INVENTORY_SHARD")
        .ok()
        .and_then(|shard| {
            let (i, n) = shard.split_once('/')?;
            Some((i.parse::<usize>().ok()?, n.parse::<usize>().ok()?))
        })
        .unwrap_or((0, 1));
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(&cases).expect("read cases")).expect("cases");
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out)
        .expect("open output");
    for case in cases.iter().skip(index).step_by(count) {
        let path = case["case"].as_str().expect("case path");
        let args = case["args"]
            .as_array()
            .map(|args| {
                args.iter()
                    .filter_map(|a| a.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let mut row = admit_case(&root.join(path), args);
        row["case"] = serde_json::Value::String(path.to_owned());
        writeln!(file, "{row}").expect("write row");
    }
}
