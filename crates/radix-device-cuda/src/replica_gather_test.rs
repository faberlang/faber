//! Split producers and immediate consumers over real spanning transport.
use super::*;
use radix_device_core::HostError;
use radix_device_core::runtime::{
    Arg, InlineWord, LaunchGeometry, LaunchSpan, Layout, LayoutKind, ModuleSource, SlabBinding,
    SlabSpec, SpanSyncKind, UnitExtent, UnitWrite,
};
use radix_device_core::session::{DeviceSession, SessionHandle};
use radix_device_core::session_backing::{
    BackingSource, BackingTransfer, BindingTransfer, ResidentBinding,
};
use radix_mir_values::dense::{DenseCell, DenseKind, DenseStorage};
use radix_mir_values::kernel_dispatch::{
    DeviceToken, ElementRange, KernelDispatcher, ResidencyHook,
};
use radix_mir_values::value::TensorValue;
use radix_mir_values::{RunnerError, Value, tensor_value_filled};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

const FORCED_BY: &str = "consume unbounded read";

const PTX: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry produce(
 .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3,
 .param .align 4 .b8 p4[12]
) { ret; }
.visible .entry consume(
 .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3,
 .param .u64 p4, .param .align 4 .b8 p5[32]
) { ret; }
";

fn window(args: &[crate::driver::DriverArg<'_>], index: usize) -> (usize, usize, usize) {
    let crate::driver::DriverArg::Bytes(bytes) = &args[index] else {
        panic!("window")
    };
    let word = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    (word(0), word(4), word(8))
}
fn handle(arg: &crate::driver::DriverArg<'_>) -> crate::driver::HandleId {
    let crate::driver::DriverArg::Buffer(binding) = arg else {
        panic!("buffer")
    };
    binding.handle
}
/// Whether the runtime still holds the handle as the originally forced replica.
fn replica_row(session: &DeviceSession, handle: SessionHandle, bytes: u64) -> bool {
    session.placement_of(handle).is_some_and(|row| {
        row.layout == LayoutKind::Replica
            && row.forced_by.as_deref() == Some(FORCED_BY)
            && row.bytes == bytes
    })
}
fn value(width: usize, epoch: usize, table: usize, index: usize) -> Vec<u8> {
    let number = (epoch * 100_000 + table * 10_000 + index + 1) as f64;
    if width == 4 {
        (number as f32).to_le_bytes().to_vec()
    } else {
        number.to_le_bytes().to_vec()
    }
}
fn oracle(
    entry: &str,
    args: &[crate::driver::DriverArg<'_>],
    buffers: &mut BTreeMap<crate::driver::HandleId, Vec<u8>>,
    initial_byte: u8,
) {
    if entry == "produce" {
        let (first, end, epoch) = window(args, 4);
        for (table, arg) in args[..4].iter().enumerate() {
            let data = buffers.get_mut(&handle(arg)).unwrap();
            let width = data.len() / 4225;
            if epoch == 1 {
                assert!(data.iter().all(|byte| *byte == initial_byte));
            }
            for index in first..end {
                let value = value(width, epoch, table, index);
                data[index * width..(index + 1) * width].copy_from_slice(&value[..width]);
            }
        }
    } else if entry == "consume" {
        let (first, end, epoch) = window(args, 5);
        for part in first..end {
            let mut ok = true;
            for (table, arg) in args[..4].iter().enumerate() {
                let data = &buffers[&handle(arg)];
                let width = data.len() / 4225;
                for index in [0, 2112, 2113, 4224] {
                    let expected = value(width, epoch, table, index);
                    ok &= data[index * width..(index + 1) * width] == expected[..width];
                }
            }
            let crate::driver::DriverArg::Bytes(constants) = &args[5] else {
                panic!("constants")
            };
            let origin = u64::from_le_bytes(constants[16..24].try_into().unwrap()) as usize;
            buffers.get_mut(&handle(&args[4])).unwrap()[part - origin] &= u8::from(ok);
        }
    }
}

struct NoHostReads;

impl KernelDispatcher for NoHostReads {
    fn dispatch(
        &mut self,
        _: radix_mir::MirFunctionId,
        _: &mut [Value],
        _: radix_lexer::Span,
    ) -> Result<Option<Value>, RunnerError> {
        panic!("fixture launches through DeviceSession")
    }

    fn make_host_current(&mut self, _: DeviceToken, _: ElementRange) -> Result<(), RunnerError> {
        panic!("must not download a table while rebinding")
    }
}

struct TableBacking<'a> {
    data: &'a DenseCell,
    width: usize,
}

impl BackingSource for TableBacking<'_> {
    fn byte_len(&self) -> u64 {
        (self.data.len() * self.width) as u64
    }

    fn is_deferred_zeros(&self) -> bool {
        self.data.is_deferred_zeros()
    }

    fn with_typed_bytes<R>(&self, use_bytes: impl FnOnce(Cow<'_, [u8]>) -> R) -> Option<R> {
        self.data.with_le_bytes(0..self.data.len(), use_bytes)
    }
}

struct ReplicaBindings {
    hook: ResidencyHook,
    residents: BTreeMap<u64, SessionHandle>,
    write_ns: u64,
    staging_bytes: usize,
    settled: bool,
}

impl ReplicaBindings {
    fn bind(
        &mut self,
        session: &mut DeviceSession,
        table: &TensorValue,
        layout: &Layout,
        width: usize,
        first_use: bool,
    ) -> SessionHandle {
        let (handle, transfer) = BackingTransfer {
            session,
            write_api_ns: &mut self.write_ns,
            peak_staging_bytes: &mut self.staging_bytes,
            settlement_proven: &mut self.settled,
        }
        .bind(
            ResidentBinding {
                layout,
                marker: table
                    .device_residency()
                    .map(|(token, current)| (token.0, current)),
                resolve: |id| {
                    self.residents
                        .get(&id)
                        .map(|handle| (*handle, layout.kind()))
                },
            },
            &TableBacking {
                data: &table.data,
                width,
            },
            |id| {
                assert!(first_use, "rebind must not mark a stale host twin current");
                table.mark_device_resident(DeviceToken(id), self.hook.clone(), true);
            },
            HostError::clone,
            |_, _, _| panic!("fixture must upload matching typed bytes"),
        )
        .unwrap();
        if first_use {
            let expect_cleared = table.data.is_deferred_zeros();
            assert!(matches!(
                transfer,
                BindingTransfer::FirstUse {
                    typed: true,
                    cleared
                } if cleared == expect_cleared
            ));
            assert!(self.residents.insert(handle.id(), handle).is_none());
        } else {
            assert!(matches!(transfer, BindingTransfer::Reused));
        }
        assert_eq!(
            table.device_residency(),
            Some((DeviceToken(handle.id()), true))
        );
        handle
    }
}

fn exercise(mode: u8, width: usize, initial: Option<u8>) {
    let devices = two_devices();
    let runtime = spanning(
        move || {
            let d = FakeCudaDriver::with_devices(devices.clone()).with_launch_oracle(Arc::new(
                move |entry, args, buffers| oracle(entry, args, buffers, initial.unwrap_or(0)),
            ));
            match mode {
                0 => d.without_peer_links(),
                1 => d,
                2 => d.with_host_staged_destination(1),
                4 => d.with_host_staged_destination(0),
                _ => d.with_dropped_peer_bytes(),
            }
        },
        true,
    )
    .unwrap();
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let mut session = DeviceSession::from_opened(open(&mut registry, 2).unwrap()).unwrap();
    let module = session
        .compile(&ModuleSource::new(
            PTX,
            vec!["produce".into(), "consume".into()],
        ))
        .unwrap();
    let layout = Layout::Replica {
        forced_by: Some(FORCED_BY.into()),
    };
    let bytes = (4225 * width) as u64;
    let kind = if width == 4 {
        DenseKind::F32
    } else {
        DenseKind::F64
    };
    let tables = std::array::from_fn::<_, 4, _>(|_| {
        let tensor = match initial {
            None => {
                let filled = tensor_value_filled(
                    Value::Float(0.0),
                    Some(kind),
                    4225,
                    vec![4225],
                    radix_lexer::Span::default(),
                )
                .unwrap();
                let Value::Tensor(tensor) = filled else {
                    panic!("typed zero fill must produce a tensor");
                };
                tensor
            }
            Some(fill) => {
                let storage = if width == 4 {
                    DenseStorage::F32(vec![f32::from_le_bytes([fill; 4]); 4225])
                } else {
                    DenseStorage::F64(vec![f64::from_le_bytes([fill; 8]); 4225])
                };
                Rc::new(RefCell::new(
                    TensorValue::try_contiguous_typed(storage, vec![4225]).unwrap(),
                ))
            }
        };
        assert_eq!(tensor.borrow().data.is_deferred_zeros(), initial.is_none());
        tensor
    });
    let mut residency = ReplicaBindings {
        hook: Rc::new(RefCell::new(NoHostReads)),
        residents: BTreeMap::new(),
        write_ns: 0,
        staging_bytes: 0,
        settled: true,
    };
    let out = session
        .alloc_laid_out(
            2,
            &Layout::Slab(SlabSpec {
                row_bytes: 1,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .unwrap();
    session.write(out, 0, &[1, 1]).unwrap();
    let producer = LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 4,
            offset_bytes: 0,
        },
        lanes: 4225,
        own_writes: (0..4)
            .map(|argument| UnitWrite {
                argument,
                base_bytes: 0,
                bytes_per_unit: width as u64,
                extent: UnitExtent::Whole,
            })
            .collect(),
        min_nonzero_u32: vec![],
        fault_records: vec![],
        slab_bindings: vec![],
    };
    let consumer = LaunchSpan::Split {
        lane_range_arg: InlineWord {
            argument: 5,
            offset_bytes: 0,
        },
        lanes: 2,
        own_writes: vec![UnitWrite {
            argument: 4,
            base_bytes: 0,
            bytes_per_unit: 1,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: vec![],
        fault_records: vec![],
        slab_bindings: vec![SlabBinding {
            argument: 4,
            origin_argument: InlineWord {
                argument: 5,
                offset_bytes: 16,
            },
            element_bytes: 1,
            local_stride: 0,
            read_window: None,
        }],
    };
    let table_arg = |handle: &SessionHandle| Arg::Buffer {
        id: handle.id(),
        offset_bytes: 0,
        span_bytes: bytes,
    };
    for epoch in 1_u32..=2 {
        let mut constants = [0_u8; 32];
        constants[8..12].copy_from_slice(&epoch.to_le_bytes());
        let producer_handles: [SessionHandle; 4] = std::array::from_fn(|table| {
            residency.bind(
                &mut session,
                &tables[table].borrow(),
                &layout,
                width,
                epoch == 1,
            )
        });
        assert!(
            producer_handles
                .iter()
                .all(|&h| replica_row(&session, h, bytes))
        );
        let mut args: Vec<_> = producer_handles.iter().map(table_arg).collect();
        args.push(Arg::Bytes(&constants[..12]));
        session
            .launch_spanned(
                module,
                "produce",
                &args,
                LaunchGeometry::new([34, 1, 1], [128, 1, 1]),
                &producer,
            )
            .unwrap();
        for (table, handle) in tables.iter().zip(producer_handles) {
            // Like dispatch's write commit, keep the device current while invalidating the host twin.
            table.borrow().mark_device_resident(
                DeviceToken(handle.id()),
                residency.hook.clone(),
                false,
            );
        }
        let consumer_handles: [SessionHandle; 4] = std::array::from_fn(|table| {
            residency.bind(&mut session, &tables[table].borrow(), &layout, width, false)
        });
        assert_eq!(consumer_handles, producer_handles);
        let mut args: Vec<_> = consumer_handles.iter().map(table_arg).collect();
        args.push(Arg::Buffer {
            id: out.id(),
            offset_bytes: 0,
            span_bytes: 2,
        });
        args.push(Arg::Bytes(&constants));
        session
            .launch_spanned(
                module,
                "consume",
                &args,
                LaunchGeometry::new([2, 1, 1], [1, 1, 1]),
                &consumer,
            )
            .unwrap();
    }
    let stats = session.stats().span.unwrap();
    let producer_stats = stats.entries.iter().find(|e| e.entry == "produce").unwrap();
    let gather = producer_stats
        .syncs
        .iter()
        .find(|s| s.kind == SpanSyncKind::OwnWriteGather)
        .unwrap();
    assert_eq!(
        (gather.count, gather.bytes),
        (16, (2 * 4 * 4225 * width) as u64)
    );
    let consumer_stats = stats.entries.iter().find(|e| e.entry == "consume").unwrap();
    assert!(
        consumer_stats
            .syncs
            .iter()
            .all(|s| s.kind != SpanSyncKind::OwnWriteGather)
    );
    if mode == 1 {
        assert!(
            stats
                .syncs
                .iter()
                .all(|s| s.kind != SpanSyncKind::HostWaitAll)
        );
    }
    assert_eq!(
        session.read(out, 0, 2).unwrap(),
        if mode == 3 { [0, 0] } else { [1, 1] }
    );
    // Placement and the backing handle survive from producer to consumer: no
    // later upload re-sent a replica after the first-use write.
    assert!(
        residency
            .residents
            .values()
            .all(|&h| replica_row(&session, h, bytes))
    );
    assert_eq!(session.live_handle_count(), 6); // module, slab output, four forced replicas
    // (`replica_write_bytes` counts the further copies of a replica write;
    // deferred zeros clear on-device per partition with zero host bytes sent.)
    let expected_replica_writes = if initial.is_none() { 0 } else { 4 * bytes };
    assert_eq!(
        stats.replica_write_bytes, expected_replica_writes,
        "{stats:?}"
    );
    for link in &stats.links {
        let units = if link.from == 0 { 2113 } else { 2112 };
        assert_eq!(
            (link.transfers, link.bytes),
            (8, (8 * units * width) as u64)
        );
    }
    let peer_count = stats
        .links
        .iter()
        .filter(|link| link.class == radix_device_core::runtime::PeerLinkClass::Peer)
        .count();
    assert_eq!(
        peer_count,
        match mode {
            0 => 0,
            1 | 3 => 2,
            _ => 1,
        }
    );
}

#[test]
fn forced_replica_split_gather_delivers_both_halves_to_immediate_consumers() {
    for mode in [0, 1, 2, 4] {
        for width in [4, 8] {
            for initial in [0, 0x7d] {
                exercise(mode, width, Some(initial));
            }
        }
    }
}

#[test]
fn deferred_zero_forced_replica_first_use_survives_to_both_consumers() {
    for mode in [0, 1] {
        for width in [4, 8] {
            exercise(mode, width, None);
        }
    }
}

#[test]
fn replica_oracle_detects_silently_dropped_bytes_despite_successful_accounting() {
    exercise(3, 4, Some(0));
}
