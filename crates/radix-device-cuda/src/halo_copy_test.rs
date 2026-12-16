//! The same halo consumer used by the multi-process fake CUDA tests, through
//! the real spanning runtime, with a deliberately dropped peer payload.
use super::*;
use radix_device_core::runtime::{
    Arg, InlineWord, LaunchGeometry, LaunchSpan, Layout, ModuleSource, SlabBinding, SlabReadWindow,
    SlabSpec, UnitExtent, UnitWrite,
};

const PTX: &str = include_str!("../../../fixtures/halo_copy.ptx");

fn run(drop_bytes: bool) -> (Vec<u8>, Vec<u8>) {
    const HALF: u64 = 64;
    const TOTAL: u64 = HALF * 2;
    let devices = two_devices();
    let runtime = spanning(
        move || {
            let driver = FakeCudaDriver::with_devices(devices.clone());
            if drop_bytes {
                driver.with_dropped_peer_bytes()
            } else {
                driver
            }
        },
        true,
    )
    .unwrap();
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let mut opened = open(&mut registry, 2).unwrap();
    let slab = opened
        .runtime
        .alloc_laid_out(
            TOTAL,
            &Layout::Slab(SlabSpec {
                row_bytes: 16,
                align_rows: 1,
                halo_bytes: HALF,
            }),
        )
        .unwrap();
    let input: Vec<u8> = (0..TOTAL)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(1))
        .collect();
    opened.runtime.write(slab.clone(), 0, &input).unwrap();
    let module = opened
        .runtime
        .compile(&ModuleSource::new(
            PTX.as_bytes().to_vec(),
            vec!["produce_halo".into(), "consume_halo".into()],
        ))
        .unwrap();
    let range = [0u8; 8];
    let origin = [0u8; 16];
    let args = [
        Arg::Buffer {
            id: slab.id,
            offset_bytes: 0,
            span_bytes: TOTAL,
        },
        Arg::Bytes(&range),
        Arg::Bytes(&origin),
    ];
    let geom = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    let span = |read_window| LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 1,
            offset_bytes: 0,
        },
        lanes: TOTAL / 16,
        own_writes: vec![UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 16,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: Vec::new(),
        fault_records: Vec::new(),
        slab_bindings: vec![SlabBinding {
            argument: 0,
            origin_argument: InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            element_bytes: 4,
            local_stride: 0,
            read_window,
        }],
    };
    opened
        .runtime
        .launch_spanned(module, "produce_halo", &args, geom, &span(None))
        .unwrap();
    opened
        .runtime
        .launch_spanned(
            module,
            "consume_halo",
            &args,
            geom,
            &span(Some(SlabReadWindow::LocalHalo {
                bytes_per_unit: 16,
                before_bytes: HALF,
                after_bytes: HALF,
                align_units: 1,
            })),
        )
        .unwrap();
    opened.runtime.sync().unwrap();
    let output = opened.runtime.read(slab, 0, TOTAL).unwrap();
    let expected = (0..TOTAL as usize)
        .map(|i| input[(i + HALF as usize) % TOTAL as usize] ^ 0x3c ^ 0xa5)
        .collect();
    (output, expected)
}

#[test]
fn halo_copy_detects_dropped_peer_payload() {
    let (actual, expected) = run(false);
    assert_eq!(actual, expected);
    let (dropped, expected) = run(true);
    assert_ne!(
        &dropped[..64],
        &expected[..64],
        "first direction must detect a drop"
    );
    assert_ne!(
        &dropped[64..],
        &expected[64..],
        "second direction must detect a drop"
    );
}
