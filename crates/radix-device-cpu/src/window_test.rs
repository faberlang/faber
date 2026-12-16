use super::*;
use crate::ClosureEngine;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::BufferWindow;

fn runtime() -> Box<dyn DeviceRuntime> {
    let engine = ClosureEngine::new().with_kernel("window", |context| {
        if let Some(window) = context.window() {
            if window.lane_start != 500
                || window.lane_end != 504
                || context.buffer_window(0).map(|view| view.origin_bytes) != Some(500)
            {
                return Err("window was not preserved".to_owned());
            }
        }
        for group in context.workgroups() {
            context.write(
                0,
                usize::try_from(group).map_err(|error| error.to_string())?,
                &[9],
            )?;
        }
        Ok(())
    });
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(engine),
        NonZeroUsize::new(2).expect("workers"),
    )));
    registry
        .open(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1024),
        )
        .expect("CPU opens")
        .runtime
}

#[test]
fn private_launch_preserves_global_window_on_every_chunk_without_global_allocation() {
    let mut runtime = runtime();
    let module = runtime
        .compile(&ModuleSource::new(
            b"private".as_slice(),
            vec!["window".to_owned()],
        ))
        .expect("module");
    let buffer = runtime.alloc(4).expect("only resident bytes");
    let args = [Arg::Buffer {
        id: buffer.id,
        offset_bytes: 0,
        span_bytes: 4,
    }];
    let window = LaunchWindow {
        lane_start: 500,
        lane_end: 504,
        buffers: vec![BufferWindow {
            binding: 0,
            logical_bytes: 1_000_000_000,
            origin_bytes: 500,
        }],
    };
    runtime
        .launch_windowed(
            module,
            "window",
            &args,
            LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
            &window,
        )
        .expect("window launch");
    assert_eq!(
        runtime.read(buffer.clone(), 0, 4).expect("executes chunks"),
        vec![9; 4]
    );
}

#[test]
fn private_launch_rejects_bad_ranges_duplicate_bindings_and_out_of_extent_windows() {
    let mut runtime = runtime();
    let module = runtime
        .compile(&ModuleSource::new(
            b"private".as_slice(),
            vec!["window".to_owned()],
        ))
        .expect("module");
    let buffer = runtime.alloc(4).expect("allocation");
    let args = [Arg::Buffer {
        id: buffer.id,
        offset_bytes: 0,
        span_bytes: 4,
    }];
    for mutation in 0..4 {
        let mut window = LaunchWindow {
            lane_start: 500,
            lane_end: 504,
            buffers: vec![BufferWindow {
                binding: 0,
                logical_bytes: 1000,
                origin_bytes: 500,
            }],
        };
        match mutation {
            0 => window.lane_end = 499,
            1 => window.buffers[0].origin_bytes = 999,
            2 => window.buffers.push(window.buffers[0].clone()),
            3 => window.buffers[0].binding = 1,
            _ => unreachable!(),
        }
        assert!(
            runtime
                .launch_windowed(
                    module,
                    "window",
                    &args,
                    LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
                    &window
                )
                .is_err()
        );
    }
    runtime
        .sync()
        .expect("invalid launches did not enqueue work");
    assert_eq!(runtime.read(buffer, 0, 4).expect("read"), vec![0; 4]);
}

#[test]
fn a_private_window_launch_keeps_its_direct_slots_on_the_snapshot_path() {
    // A windowed launch renumbers its lanes from the window origin, which the
    // engine's stripe proof does not cover, so the runtime lends it no buffer:
    // the body sees no direct target and its writes take the snapshot path.
    // The same entry launched without a window is lent, so the window is what
    // withheld it.
    let direct_chunks = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&direct_chunks);
    let engine = ClosureEngine::new()
        .with_kernel(
            "window_direct",
            move |context: &mut crate::LaunchContext| {
                let direct = unsafe { context.direct_target(0) };
                let Some((base, len)) = direct else {
                    if context.buffer(0).is_err() {
                        return Err("a windowed direct slot has no snapshot view".to_owned());
                    }
                    for group in context.workgroups() {
                        context.write(
                            0,
                            usize::try_from(group).map_err(|error| error.to_string())?,
                            &[9],
                        )?;
                    }
                    return Ok(());
                };
                counter.fetch_add(1, Ordering::Relaxed);
                for group in context.workgroups() {
                    let at = usize::try_from(group).map_err(|error| error.to_string())?;
                    if at >= len {
                        return Err("write leaves the lent buffer".to_owned());
                    }
                    // SAFETY: the launch's lanes are the only writers of the
                    // bytes this chunk's groups address.
                    unsafe { *base.add(at) = 9 };
                }
                Ok(())
            },
        )
        .with_direct_slots("window_direct", vec![0]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(engine),
        NonZeroUsize::new(2).expect("workers"),
    )));
    let mut runtime = registry
        .open(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1024),
        )
        .expect("CPU opens")
        .runtime;
    let module = runtime
        .compile(&ModuleSource::new(
            b"private".as_slice(),
            vec!["window_direct".to_owned()],
        ))
        .expect("module");
    let buffer = runtime.alloc(4).expect("allocation");
    let args = [Arg::Buffer {
        id: buffer.id,
        offset_bytes: 0,
        span_bytes: 4,
    }];
    let window = LaunchWindow {
        lane_start: 500,
        lane_end: 504,
        buffers: vec![BufferWindow {
            binding: 0,
            logical_bytes: 1_000_000_000,
            origin_bytes: 500,
        }],
    };
    runtime
        .launch_windowed(
            module,
            "window_direct",
            &args,
            LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
            &window,
        )
        .expect("window launch");
    assert_eq!(
        runtime.read(buffer.clone(), 0, 4).expect("executes chunks"),
        vec![9; 4]
    );
    assert_eq!(
        direct_chunks.load(Ordering::Relaxed),
        0,
        "the window launch was lent no buffer"
    );
    runtime
        .launch(
            module,
            "window_direct",
            &args,
            LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
        )
        .expect("plain launch");
    assert_eq!(runtime.read(buffer, 0, 4).expect("read"), vec![9; 4]);
    assert!(
        direct_chunks.load(Ordering::Relaxed) > 0,
        "the unwindowed launch was lent its buffer"
    );
}
