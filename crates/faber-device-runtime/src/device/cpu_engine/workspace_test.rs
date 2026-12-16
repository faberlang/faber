use super::*;
use crate::device::cpu_engine::{CpuKernel, CpuLanePlan, CpuOutput, CpuParam};
use crate::device::element::{ElementKind, ScalarKind};
use radix_mir::abi::{LaneWriteMap, LaneWriteSelector};
use radix_mir::{MirFunctionId, MirKernelBuiltinInput};
use radix_mir_values::Value;
use radix_mir_values::dense::DenseCell;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

fn f32_kind() -> ElementKind {
    ElementKind {
        scalar: ScalarKind::F32,
        lanes: None,
    }
}

fn i32_kind() -> ElementKind {
    ElementKind {
        scalar: ScalarKind::I32,
        lanes: None,
    }
}

fn write_kernel() -> CpuKernel {
    CpuKernel {
        #[cfg(feature = "mir-clif")]
        native: None,
        function: MirFunctionId(0),
        entry: "write".to_owned(),
        plan: CpuLanePlan::Grid { domain: 0 },
        builtins: Vec::<MirKernelBuiltinInput>::new(),
        params: vec![CpuParam::Tensor {
            kind: f32_kind(),
            rank: 1,
            written: true,
        }],
        write_maps: Some(vec![LaneWriteMap {
            binding: 0,
            prefix: Vec::new(),
        }]),
        outputs: Vec::<CpuOutput>::new(),
        scratch_slots: 0,
        fault_record: None,
        recoverable: Vec::new(),
        checked_slots: Vec::new(),
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn worker_reuses_decoded_snapshot_per_launch_and_replaces_it_for_a_new_snapshot() {
    let kernel = write_kernel();
    let first_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let second_bytes = f32_bytes(&[9.0, 8.0, 7.0, 6.0]);
    let first_args =
        vec![super::super::decode_tensor(&first_bytes, f32_kind(), vec![4]).expect("valid tensor")];
    let second_args = vec![
        super::super::decode_tensor(&second_bytes, f32_kind(), vec![4]).expect("valid tensor"),
    ];
    let mut decodes = 0;
    let mut cache = WorkerLaunchCache::default();
    {
        let workspace = cache
            .prepare(71, &kernel, || {
                decodes += 1;
                Ok(first_args)
            })
            .expect("first launch snapshot");
        let (args, reused) = workspace.chunk_args(&kernel, true);
        assert_eq!(reused, [true]);
        let Value::Tensor(tensor) = &args[0] else {
            panic!("tensor argument");
        };
        let data = Arc::clone(&tensor.borrow().data);
        assert!(data.write_le_bytes(1..2, &f32_bytes(&[22.0])));
        let (writes, scanned) = capture_backing_ranges(f32_kind(), 0, &data, &first_bytes, &[1..2])
            .expect("mapped lane write encodes");
        assert_eq!(scanned, 1);
        let changed: Vec<_> = writes.iter().collect();
        assert_eq!(
            restore_changed_bytes(f32_kind(), &data, &first_bytes, &changed),
            Ok(1)
        );
        assert_eq!(
            data.as_le_bytes(0..4).as_deref(),
            Some(first_bytes.as_slice())
        );
    }
    {
        let workspace = cache
            .prepare(71, &kernel, || {
                decodes += 1;
                Ok(second_args.clone())
            })
            .expect("same launch snapshot");
        let (args, _) = workspace.chunk_args(&kernel, true);
        let Value::Tensor(tensor) = &args[0] else {
            panic!("tensor argument");
        };
        assert_eq!(
            tensor.borrow().data.as_le_bytes(0..4).as_deref(),
            Some(first_bytes.as_slice())
        );
    }
    {
        let workspace = cache
            .prepare(72, &kernel, || {
                decodes += 1;
                Ok(second_args)
            })
            .expect("new launch snapshot");
        let (args, _) = workspace.chunk_args(&kernel, true);
        let Value::Tensor(tensor) = &args[0] else {
            panic!("tensor argument");
        };
        assert_eq!(
            tensor.borrow().data.as_le_bytes(0..4).as_deref(),
            Some(second_bytes.as_slice())
        );
    }
    assert_eq!(decodes, 2);

    let mut other_worker = WorkerLaunchCache::default();
    other_worker
        .prepare(72, &kernel, || {
            decodes += 1;
            Ok(vec![
                super::super::decode_tensor(&second_bytes, f32_kind(), vec![4])
                    .expect("valid tensor"),
            ])
        })
        .expect("the other worker has its own snapshot");
    assert_eq!(decodes, 3);
}

#[test]
fn a_chunk_scans_and_restores_only_changed_elements_in_its_proven_domain() {
    let kind = f32_kind();
    let before = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tensor = super::super::decode_tensor(&before, kind, vec![6]).expect("valid tensor");
    let Value::Tensor(tensor) = tensor else {
        panic!("tensor argument");
    };
    let data = Arc::clone(&tensor.borrow().data);
    assert!(data.write_le_bytes(2..4, &f32_bytes(&[30.0, 40.0])));

    let (writes, scanned) =
        capture_backing_ranges(kind, 0, &data, &before, &[2..4]).expect("mapped range encodes");
    assert_eq!(scanned, 2);
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].offset, 8);
    assert_eq!(writes[0].bytes, f32_bytes(&[30.0, 40.0]));
    let changed: Vec<_> = writes.iter().collect();
    assert_eq!(restore_changed_bytes(kind, &data, &before, &changed), Ok(2));
    assert_eq!(data.as_le_bytes(0..6).as_deref(), Some(before.as_slice()));
}

#[test]
fn mapped_lane_ranges_preserve_global_coordinates_and_partial_rows() {
    let mut kernel = write_kernel();
    kernel.params = vec![
        CpuParam::Scalar {
            kind: i32_kind(),
            as_bool: false,
        },
        CpuParam::Tensor {
            kind: f32_kind(),
            rank: 2,
            written: false,
        },
        CpuParam::Tensor {
            kind: f32_kind(),
            rank: 3,
            written: true,
        },
    ];
    let maps = [LaneWriteMap {
        binding: 2,
        prefix: vec![LaneWriteSelector::Argument(0)],
    }];
    kernel.write_maps = Some(maps.to_vec());
    let shapes = [None, Some(vec![2, 3]), Some(vec![4, 2, 3])];
    let ranges = mapped_lane_ranges(&kernel, &maps, &shapes, 1, 1, 5, |arg| {
        (arg == 0).then_some(2)
    })
    .expect("mapped row and lane suffix");
    assert_eq!(ranges.get(&2), Some(&vec![13..17]));

    let wrong_shape = [None, Some(vec![2, 3]), Some(vec![4, 2, 4])];
    assert!(mapped_lane_ranges(&kernel, &maps, &wrong_shape, 1, 1, 5, |_| Some(2)).is_none());
}

#[test]
fn mapped_writeback_keeps_vector_element_layout() {
    let kind = ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(2),
    };
    let vector = |a, b| {
        Value::Vector(Rc::new(RefCell::new(vec![
            Value::Float(a),
            Value::Float(b),
        ])))
    };
    let data = DenseCell::from_values(vec![vector(1.0, 2.0), vector(3.0, 4.0)], None);
    let before = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let _ = data.with_values(|values| {
        let Value::Vector(lanes) = &values[1] else {
            panic!("vector cell");
        };
        lanes.borrow_mut()[0] = Value::Float(30.0);
    });

    let (writes, scanned) = capture_backing_ranges(kind, 4, &data, &before, &[1..2])
        .expect("one vector element encodes");
    assert_eq!(scanned, 1);
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].offset, 8);
    assert_eq!(writes[0].bytes, f32_bytes(&[30.0, 4.0]));
}

#[test]
fn invalidating_a_failed_launch_prevents_reusing_its_workspace() {
    let kernel = write_kernel();
    let bytes = f32_bytes(&[1.0]);
    let args =
        vec![super::super::decode_tensor(&bytes, f32_kind(), vec![1]).expect("valid tensor")];
    let mut cache = WorkerLaunchCache::default();
    let workspace = cache
        .prepare(91, &kernel, || Ok(args.clone()))
        .expect("launch workspace");
    let (chunk_args, reused) = workspace.chunk_args(&kernel, true);
    assert_eq!(reused, [true]);
    let Value::Tensor(tensor) = &chunk_args[0] else {
        panic!("tensor argument");
    };
    assert!(
        tensor
            .borrow()
            .data
            .write_le_bytes(0..1, &f32_bytes(&[99.0]))
    );
    cache.invalidate(91);

    let (fresh, _) = cache
        .prepare(91, &kernel, || Ok(args))
        .expect("failed workspace is decoded again")
        .chunk_args(&kernel, true);
    let Value::Tensor(tensor) = &fresh[0] else {
        panic!("tensor argument");
    };
    assert_eq!(
        tensor.borrow().data.as_le_bytes(0..1).as_deref(),
        Some(bytes.as_slice())
    );
}

#[test]
fn vector_writable_workspace_reuses() {
    let kind = ElementKind {
        scalar: ScalarKind::F32,
        lanes: Some(4),
    };
    let mut kernel = write_kernel();
    let CpuParam::Tensor { kind: bound, .. } = &mut kernel.params[0] else {
        panic!("tensor parameter");
    };
    *bound = kind;

    let before = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let snapshot = vec![super::super::decode_tensor(&before, kind, vec![2]).expect("valid tensor")];
    let Value::Tensor(snapshot_tensor) = &snapshot[0] else {
        panic!("tensor argument");
    };
    let snapshot_data = Arc::clone(&snapshot_tensor.borrow().data);

    let mut cache = WorkerLaunchCache::default();
    let workspace = cache
        .prepare(31, &kernel, || Ok(snapshot))
        .expect("vector launch workspace");
    let (args, reused) = workspace.chunk_args(&kernel, true);
    assert_eq!(reused, [true]);
    let Value::Tensor(tensor) = &args[0] else {
        panic!("tensor argument");
    };
    let data = Arc::clone(&tensor.borrow().data);
    // The reusable buffer owns fresh lane cells, so chunk writes never touch
    // the snapshot's own values.
    let shared_cell = |cell: &DenseCell, index: usize| {
        cell.with_values(|values| match &values[index] {
            Value::Vector(lanes) => Rc::as_ptr(lanes),
            _ => panic!("vector cell"),
        })
        .expect("boxed backing")
    };
    assert_ne!(shared_cell(&data, 0), shared_cell(&snapshot_data, 0));

    // One chunk writes one vector element through the shared reusable cell.
    let replacement = Value::Vector(Rc::new(RefCell::new(vec![
        Value::Float(50.0),
        Value::Float(60.0),
        Value::Float(70.0),
        Value::Float(80.0),
    ])));
    assert!(data.set(1, &replacement));
    let (writes, scanned) =
        capture_backing_ranges(kind, 0, &data, &before, &[0..2]).expect("vector capture encodes");
    assert_eq!(scanned, 2);
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].offset, 16);
    assert_eq!(writes[0].bytes, f32_bytes(&[50.0, 60.0, 70.0, 80.0]));

    // Capture restores the snapshot element, with fresh lane storage rather
    // than a cell the snapshot buffer also holds.
    let changed: Vec<_> = writes.iter().collect();
    assert_eq!(restore_changed_bytes(kind, &data, &before, &changed), Ok(1));
    assert_ne!(shared_cell(&data, 1), shared_cell(&snapshot_data, 1));
    let restored = data
        .with_values(|values| match &values[1] {
            Value::Vector(lanes) => lanes.borrow().clone(),
            _ => panic!("vector cell"),
        })
        .expect("boxed backing");
    assert_eq!(
        restored,
        vec![
            Value::Float(5.0),
            Value::Float(6.0),
            Value::Float(7.0),
            Value::Float(8.0),
        ]
    );

    // An unmapped launch still isolates chunks with a fresh deep copy.
    let (fallback, reused) = workspace.chunk_args(&kernel, false);
    assert_eq!(reused, [false]);
    let Value::Tensor(fresh) = &fallback[0] else {
        panic!("tensor argument");
    };
    assert!(!Arc::ptr_eq(&fresh.borrow().data, &data));
}
