//! Span real compiler-generated KIR across isolated in-memory children.
use crate::span_plan::{PlacementKernel, PlacementLimits, PlacementPlan, SlabRole, StaticSpan};
use radix_device_core::backend::DeviceClass;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DeviceDiscoverySnapshot, DtypeSurface,
};
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::runtime::*;
use radix_device_core::span::SpanningRuntime;
use radix_kir::{Program, ScalarType, StageSpan};
use radix_kir_oracle::{Buffer, Memory, run};
use std::collections::BTreeMap;
use std::sync::Arc;

struct Child {
    program: Arc<Program>,
    partition: Option<VirtualDevice>,
    buffers: BTreeMap<u64, Vec<u8>>,
    next: u64,
}
impl DeviceRuntime for Child {
    fn class(&self) -> DeviceClass {
        DeviceClass::Cpu
    }
    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        Ok(DeviceDiscoverySnapshot::from_enumerated(0, Vec::new()))
    }
    fn open_partition(&mut self, partition: &VirtualDevice) -> HostResult<()> {
        self.partition = Some(partition.clone());
        Ok(())
    }
    fn compile(&mut self, _: &ModuleSource) -> HostResult<ModuleId> {
        Ok(ModuleId::new(1))
    }
    fn alloc(&mut self, len: u64) -> HostResult<DeviceHandle> {
        self.next += 1;
        self.buffers.insert(self.next, vec![0; len as usize]);
        let partition = self.partition.as_ref().unwrap();
        Ok(DeviceHandle {
            class: DeviceClass::Cpu,
            kind: DeviceHandleKind::Buffer { len_bytes: len },
            id: self.next,
            device: partition.bound_device().unwrap().clone(),
            partition: partition.partition_id(),
        })
    }
    fn wrap_mapped(&mut self, _: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(HostError::device_unsupported("oracle child"))
    }
    fn write(&mut self, buffer: DeviceHandle, offset: u64, bytes: &[u8]) -> HostResult<()> {
        self.buffers.get_mut(&buffer.id).unwrap()[offset as usize..offset as usize + bytes.len()]
            .copy_from_slice(bytes);
        Ok(())
    }
    fn read(&mut self, buffer: DeviceHandle, offset: u64, len: u64) -> HostResult<Vec<u8>> {
        Ok(self.buffers[&buffer.id][offset as usize..(offset + len) as usize].to_vec())
    }
    fn launch(
        &mut self,
        _: ModuleId,
        _: &str,
        args: &[Arg<'_>],
        _: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        let Arg::Buffer { id: input, .. } = &args[0] else {
            panic!("input")
        };
        let Arg::Buffer { id: output, .. } = &args[1] else {
            panic!("output")
        };
        let word = |n| {
            let Arg::Bytes(bytes) = &args[n] else {
                panic!("inline word")
            };
            *bytes
        };
        let range = word(2);
        let u32_at =
            |bytes: &[u8], start| u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
        let (first, end) = (u32_at(range, 0), u32_at(range, 4));
        let StageSpan::SplitLanes { range, .. } = &self.program.stages[0].span else {
            panic!("split")
        };
        let mut memory = Memory::new()
            .with_range(range, first, end)
            .with_extent("b0", 0, 32)
            .with_extent("b1", 0, 32)
            .with_buffer(
                "b0",
                Buffer::from_bytes(ScalarType::F32, self.buffers[input].clone()),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(ScalarType::F32, self.buffers[output].clone()),
            )
            .with_slab_origin(
                "b0",
                u64::from_le_bytes(word(3)[..8].try_into().unwrap()),
                0,
            )
            .with_slab_origin(
                "b1",
                u64::from_le_bytes(word(4)[..8].try_into().unwrap()),
                0,
            );
        let execution = run(&self.program, &mut memory).expect("compiler-generated KIR executes");
        assert_eq!(execution.fault, None);
        *self.buffers.get_mut(output).unwrap() = memory.buffer("b1").unwrap().bytes().to_vec();
        Ok(LaunchId::new(1))
    }
    fn sync(&mut self) -> HostResult<()> {
        Ok(())
    }
    fn release(&mut self, handle: DeviceHandle) -> HostResult<()> {
        self.buffers.remove(&handle.id);
        Ok(())
    }
    fn stats(&self) -> RuntimeStats {
        RuntimeStats::default()
    }
}

pub(super) fn run_spanned(
    program: &Program,
    unit: &radix_kir_lower::device_program::KernelUnit,
    wrap: bool,
) {
    for partitions in [3, 4] {
        run_with_partitions(program, unit, wrap, partitions, false);
        if !wrap {
            run_with_partitions(program, unit, wrap, partitions, true);
        }
    }
}

fn run_with_partitions(
    program: &Program,
    unit: &radix_kir_lower::device_program::KernelUnit,
    wrap: bool,
    partitions: u64,
    unproven: bool,
) {
    let StageSpan::SplitLanes { reads, .. } = &program.stages[0].span else {
        panic!("split")
    };
    let proof = reads
        .iter()
        .find(|read| read.target == radix_kir::WriteTarget::Buffer("b0".into()))
        .and_then(|read| read.relative.as_ref());
    assert_eq!(proof.is_none(), wrap);
    let halo = proof.map(|proof| {
        (
            proof.bytes_per_unit.literal().unwrap().unwrap(),
            proof.before_bytes.literal().unwrap().unwrap(),
            proof.after_bytes.literal().unwrap().unwrap(),
        )
    });
    let program = Arc::new(program.clone());
    let child_program = program.clone();
    let mut runtime = SpanningRuntime::across_devices(Box::new(move || {
        Ok(Box::new(Child {
            program: child_program.clone(),
            partition: None,
            buffers: BTreeMap::new(),
            next: 0,
        }))
    }))
    .unwrap();
    runtime.discover().unwrap();
    let caps = DeviceCapabilities {
        compute_capability: ComputeCapability { major: 0, minor: 0 },
        sm_count: 0,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 128,
        workgroup_shared_memory_min_bytes: 0,
        workgroup_shared_memory_max_bytes: 0,
        collective_width: 1,
        unified_memory: true,
    };
    let parts: Vec<_> = (0..partitions)
        .map(|i| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(i + 1),
                DeviceClass::Cpu,
                DeviceBinding::Physical(PhysicalDeviceId::cpu(format!("oracle-{i}"))),
                caps.clone(),
                MemoryBudget::new(4096),
                SafePhysicalLimit::new(4096),
            )
            .unwrap()
        })
        .collect();
    runtime.open_partitions(&parts).unwrap();
    let module = runtime
        .compile(&ModuleSource::new("oracle", vec!["smooth".into()]))
        .unwrap();
    // Feed the real lowering's reads and reflected origin parameters to the production
    // placement policy. Both argument identities alias across the ping-pong calls.
    let radix_kir::program::StageWork::Kernel(kernel) = &program.stages[0].work else {
        panic!("kernel")
    };
    let mut origins = Vec::new();
    for (position, param) in kernel.params.iter().enumerate() {
        match param {
            radix_kir::Param::SlabOrigin { buffer } => origins.push((
                buffer[1..].parse().unwrap(),
                InlineWord {
                    argument: position,
                    offset_bytes: 0,
                },
            )),
            radix_kir::Param::Constants { slots, .. } => {
                for (index, slot) in slots.iter().enumerate() {
                    if let radix_kir::param::ConstantSlot::SlabOrigin { buffer } = slot {
                        origins.push((
                            buffer[1..].parse().unwrap(),
                            InlineWord {
                                argument: position,
                                offset_bytes: radix_kir::param::constant_slot_offset(slots, index)
                                    .unwrap()
                                    as usize,
                            },
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    let windows: Vec<_> = reads
        .iter()
        .filter_map(|read| {
            let radix_kir::WriteTarget::Buffer(name) = &read.target else {
                return None;
            };
            Some((name.strip_prefix('b')?.parse().ok()?, read.clone()))
        })
        .collect();
    let kernels = [PlacementKernel {
        name: "smooth",
        unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: if unproven { None } else { Some(&windows) },
    }];
    let input = unit.resources[0].buffer.id;
    let output = unit.resources[1].buffer.id;
    let plan = PlacementPlan::build(
        &kernels,
        &[(input, output)],
        SlabRole::launchable,
        PlacementLimits {
            partitions,
            min_budget: Some(4096),
        },
    );
    let placement = plan.buffer(input).unwrap();
    let layout = plan.layout_for_backing(placement, &[32], 128, true, 0);
    if !wrap && !unproven {
        for (shape, whole, reserved) in [
            (&[32][..], false, 0),
            (&[][..], true, 0),
            (&[0][..], true, 0),
            (&[33][..], true, 0),
            (&[32, 1][..], true, 0),
        ] {
            assert!(matches!(
                plan.layout_for_backing(placement, shape, 128, whole, reserved),
                Layout::Replica { .. }
            ));
        }
    }
    let replica = matches!(layout, Layout::Replica { .. });
    assert_eq!(replica, wrap || unproven, "placement: {placement:?}");
    let a = runtime.alloc_laid_out(128, &layout).unwrap();
    let b = runtime.alloc_laid_out(128, &layout).unwrap();
    let mut expected: Vec<f32> = (1..=32).map(|v| v as f32).collect();
    runtime
        .write(
            a.clone(),
            0,
            &expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let range = [0u8; 8];
    let origin = [0u8; 16];
    let inline = |argument| InlineWord {
        argument,
        offset_bytes: 0,
    };
    let span = LaunchSpan::Split {
        lane_range_arg: inline(2),
        lanes: 32,
        own_writes: vec![UnitWrite {
            argument: 1,
            base_bytes: 0,
            bytes_per_unit: 4,
            extent: UnitExtent::Whole,
        }],
        min_nonzero_u32: vec![],
        fault_records: vec![],
        slab_bindings: if let (false, Some((stride, before, after))) = (replica, halo) {
            vec![
                SlabBinding {
                    argument: 0,
                    origin_argument: inline(3),
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: Some(SlabReadWindow::LocalHalo {
                        bytes_per_unit: stride,
                        before_bytes: before,
                        after_bytes: after,
                        align_units: 1,
                    }),
                },
                SlabBinding {
                    argument: 1,
                    origin_argument: inline(4),
                    element_bytes: 4,
                    local_stride: 0,
                    read_window: None,
                },
            ]
        } else {
            vec![]
        },
    };
    for step in 0..5 {
        let (src, dst) = if step % 2 == 0 { (&a, &b) } else { (&b, &a) };
        let bind = |h: &DeviceHandle| Arg::Buffer {
            id: h.id,
            offset_bytes: 0,
            span_bytes: 128,
        };
        runtime
            .launch_spanned(
                module,
                "smooth",
                &[
                    bind(src),
                    bind(dst),
                    Arg::Bytes(&range),
                    Arg::Bytes(&origin),
                    Arg::Bytes(&origin),
                ],
                LaunchGeometry::new([1, 1, 1], [64, 1, 1]),
                &span,
            )
            .unwrap();
        expected = (0..32)
            .map(|i| {
                let left = if i == 0 {
                    if wrap { 31 } else { 0 }
                } else {
                    i - 1
                };
                let right = if i == 31 {
                    if wrap { 0 } else { 31 }
                } else {
                    i + 1
                };
                expected[left] + expected[i] + expected[right]
            })
            .collect();
        let got: Vec<_> = runtime
            .read(dst.clone(), 0, 128)
            .unwrap()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        assert_eq!(got, expected, "step {step}");
    }
    let stats = runtime.stats().span.unwrap();
    if replica {
        assert!(
            stats
                .syncs
                .iter()
                .any(|s| s.kind == SpanSyncKind::OwnWriteGather && s.bytes > 0)
        );
    } else {
        assert_eq!(
            stats
                .syncs
                .iter()
                .filter(|s| s.kind == SpanSyncKind::HaloExchange)
                .map(|s| s.bytes)
                .sum::<u64>(),
            4 * (partitions - 1) * 2 * 4
        );
        assert!(
            stats
                .syncs
                .iter()
                .all(|s| s.kind != SpanSyncKind::OwnWriteGather)
        );
    }
}
