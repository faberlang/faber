//! Hardware tests: they need a machine with `ROCm` and an AMD GPU, so they are
//! ignored by default (`cargo test -p radix-device-amd -- --ignored` on one).
//! They exercise `SystemAmdDriver` directly, the one layer the fake and the
//! recording runtime cannot prove.

use radix_device_amd::{
    AmdDriver, AmdErrorClass, BufferBinding, DriverArg, SystemAmdDriver, gfx_target,
};

/// A real code object for gfx942 (`src/fixtures/scale_noop.ll`).
const GFX942: &[u8] = include_bytes!("../src/fixtures/scale_noop_gfx942.hsaco");

fn bound() -> (SystemAmdDriver, String) {
    let mut driver = SystemAmdDriver::new();
    let devices = driver.discover().unwrap();
    assert!(!devices.is_empty(), "ROCm reported no device");
    let device = &devices[0];
    assert!(device.degraded.is_none(), "{:?}", device.degraded);
    assert!(matches!(device.warp_size, 32 | 64));
    assert!(
        gfx_target(&device.gcn_arch).is_some(),
        "{}",
        device.gcn_arch
    );
    let arch = device.gcn_arch.clone();
    driver.bind(device.ordinal).unwrap();
    (driver, arch)
}

#[test]
#[ignore = "needs ROCm and an AMD GPU"]
fn discovery_describes_the_installed_devices() {
    let mut driver = SystemAmdDriver::new();
    for device in driver.discover().unwrap() {
        eprintln!("{device:#?}");
        assert_ne!(device.pci_bus_id, "");
        assert!(device.total_bytes > 0 && device.compute_units > 0);
    }
}

#[test]
#[ignore = "needs ROCm and an AMD GPU"]
fn buffers_are_zeroed_and_round_trip() {
    let (mut driver, _) = bound();
    let buffer = driver.alloc(4096).unwrap();
    assert_eq!(driver.read(buffer, 0, 4096).unwrap(), vec![0; 4096]);
    let pattern: Vec<u8> = (0..=255).collect();
    driver.write(buffer, 256, &pattern).unwrap();
    assert_eq!(driver.read(buffer, 256, 256).unwrap(), pattern);
    driver.write_async(buffer, 512, &pattern).unwrap();
    let transfer = driver.read_async(buffer, 512, 256).unwrap();
    assert_eq!(driver.complete_readback(transfer).unwrap(), pattern);
    driver.clear(buffer).unwrap();
    assert_eq!(driver.read(buffer, 0, 4096).unwrap(), vec![0; 4096]);
    driver.release(buffer).unwrap();
}

#[test]
#[ignore = "needs ROCm and a gfx942 (MI300-class) GPU"]
fn a_gfx942_kernel_runs_and_a_foreign_code_object_is_refused() {
    let (mut driver, arch) = bound();
    if gfx_target(&arch).map(|target| target.processor) != Some("gfx942".to_owned()) {
        let error = driver
            .load_module(GFX942, &["scale".to_owned()])
            .unwrap_err();
        assert_eq!(error.class, AmdErrorClass::Rejected);
        return;
    }
    let module = driver.load_module(GFX942, &["scale".to_owned()]).unwrap();
    let input = driver.alloc(256).unwrap();
    let output = driver.alloc(256).unwrap();
    let values: Vec<f32> = (0..64_u8).map(f32::from).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    driver.write(input, 0, &bytes).unwrap();
    let n = 64_u32.to_ne_bytes();
    let extent = 64_u64.to_ne_bytes();
    let bind = |handle| {
        DriverArg::Buffer(BufferBinding {
            handle,
            offset: 0,
            span: 256,
        })
    };
    driver
        .launch(
            module.id,
            "scale",
            &[
                bind(output),
                bind(input),
                DriverArg::Bytes(&n),
                DriverArg::Bytes(&extent),
            ],
            [1, 1, 1],
            [64, 1, 1],
        )
        .unwrap();
    driver.sync().unwrap();
    let result = driver.read(output, 0, 256).unwrap();
    let doubled: Vec<u8> = values
        .iter()
        .flat_map(|v| (v * 2.0).to_ne_bytes())
        .collect();
    assert_eq!(result, doubled);
    assert_eq!(driver.counters().command_submits, 1);
    assert!(driver.last_step_gpu_timing().is_some());
}

#[test]
#[ignore = "needs ROCm and a gfx942 (MI300-class) GPU"]
fn runtime_uploads_inline_pointer_argument_for_gfx942_launch() {
    use radix_device_amd::AmdRuntime;
    use radix_device_core::partition::MemoryBudget;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_core::runtime::{Arg, LaunchGeometry, ModuleSource};
    use radix_device_core::session::DeviceSession;

    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(SystemAmdDriver::new())));
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 20),
    )
    .unwrap();
    let module = session
        .compile(&ModuleSource::new(GFX942, vec!["scale".into()]))
        .unwrap();
    let output = session.alloc(256).unwrap();
    let values: Vec<f32> = (0..64_u8).map(f32::from).collect();
    let input: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let n = 64u32.to_ne_bytes();
    let extent = 64u64.to_ne_bytes();
    session
        .launch(
            module,
            "scale",
            &[
                Arg::Buffer {
                    id: output.id(),
                    offset_bytes: 0,
                    span_bytes: 256,
                },
                Arg::Bytes(&input),
                Arg::Bytes(&n),
                Arg::Bytes(&extent),
            ],
            LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
        )
        .unwrap();
    session.sync().unwrap();
    let result = session.read(output, 0, 256).unwrap();
    let expected: Vec<u8> = values
        .iter()
        .flat_map(|v| (v * 2.0).to_ne_bytes())
        .collect();
    assert_eq!(result, expected);
}
