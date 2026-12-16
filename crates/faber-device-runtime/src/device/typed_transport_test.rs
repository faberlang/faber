//! Typed transport over the fake Metal runtime: a typed backing whose storage
//! kind matches the device element kind uploads as its little-endian bytes,
//! and every other backing keeps the element-wise encode.
//!
//! The fake Metal driver is platform-independent and copies writes into host
//! storage, so the round trip is real marshalling with no GPU.

use super::*;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir_values::dense::DenseStorage;

const K: MirFunctionId = MirFunctionId(1);

/// The six values every fixture uploads, in order.
const VALUES: [f32; 6] = [-2.25, 1.5, 3.0, 4.5, -5.75, 6.25];

fn session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![MetalDeviceInfo {
            name: "fake metal".into(),
            registry_id: 77,
            api_total_bytes: 96_000_000,
            max_threads_per_workgroup: 768,
            workgroup_shared_memory_min_bytes: 24_576,
            workgroup_shared_memory_max_bytes: 24_576,
            collective_width: 16,
            unified_memory: false,
            macos_major: 0,
            apple_gpu_family: 0,
        }],
    ))));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .expect("fake metal session")
}

/// Kernel `k(read) -> write` over a `tensor<T, [3, 2]>`.
fn unit(types: &mut TypeTable, element_ty: radix_types::TypeId) -> KernelUnit {
    let element_ty = MirType::semantic(element_ty);
    let resource = |index: u32, access: MirKernelResourceAccess| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(index),
            name: format!("b{index}"),
            role: if access == MirKernelResourceAccess::Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            },
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty,
            element_count: 6,
            shape: Some(vec![3, 2]),
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: index,
        },
        access,
    };
    KernelUnit {
        function: K,
        entry: "k".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            resource(0, MirKernelResourceAccess::Read),
            resource(1, MirKernelResourceAccess::Write),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn dispatcher(
    types: &mut TypeTable,
    element_ty: radix_types::TypeId,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    let kernels = vec![unit(types, element_ty)];
    SessionKernelDispatcher::new(session(), b"kernel void k() {}".to_vec(), kernels, types)
        .expect("dispatcher")
}

fn tensor(storage: DenseStorage) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![3, 2]).expect("typed tensor"),
    ))
}

/// Dispatch the read tensor once, then hand back its device token.
fn upload(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    tensor: &Rc<RefCell<TensorValue>>,
) -> DeviceToken {
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [Value::Tensor(Rc::clone(tensor))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    dispatcher.borrow_mut().flush().expect("flush");
    tensor.borrow().device_residency().expect("resident").0
}

fn resident_handle(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    token: DeviceToken,
) -> SessionHandle {
    let dispatcher = dispatcher.borrow();
    match dispatcher
        .residency
        .get_resolved(token.0)
        .expect("resident buffer")
        .1
    {
        Residency::Resident(state) => state.handle,
        Residency::Streamed(_) => panic!("buffer has not been materialized on the device"),
    }
}

/// The device buffer's bytes, read straight from the session.
fn device_bytes(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    token: DeviceToken,
    len: usize,
) -> Vec<u8> {
    let handle = resident_handle(dispatcher, token);
    dispatcher
        .borrow_mut()
        .session
        .read(handle, 0, len as u64)
        .expect("device read")
}

fn f32_bytes() -> Vec<u8> {
    VALUES.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_element_ty(types: &mut TypeTable) -> radix_types::TypeId {
    types.sized_numeric(Primitive::Float, NumericWidth::F32)
}

/// Kernel `k(read) -> rank-0 write`: one fresh scalar-result resource.
fn scalar_output_unit(types: &mut TypeTable, element_ty: radix_types::TypeId) -> KernelUnit {
    let mut unit = unit(types, element_ty);
    let read = unit.resources[0].clone();
    let mut scalar = unit.resources[1].clone();
    scalar.version.element_count = 1;
    scalar.version.shape = Some(Vec::new());
    unit.resources = vec![read, scalar];
    unit
}

/// A dispatcher over one kernel unit built from `types`.
fn dispatcher_with(
    types: &mut TypeTable,
    kernel: KernelUnit,
) -> Rc<RefCell<SessionKernelDispatcher>> {
    SessionKernelDispatcher::new(
        session(),
        b"kernel void k() {}".to_vec(),
        vec![kernel],
        types,
    )
    .expect("dispatcher")
}

#[test]
fn fresh_outputs_of_a_dense_kind_are_typed() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    let out = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch")
        .expect("tensor output");
    let Value::Tensor(out) = out else {
        panic!("tensor output")
    };
    assert_eq!(
        out.borrow().data.kind(),
        Some(DenseKind::F32),
        "a fresh dense output is typed, not a boxed zero vector"
    );
    let token = out.borrow().device_residency().expect("resident").0;
    let stores = out.borrow().data.element_stores();
    let hook: ResidencyHook = d.clone();
    hook.borrow_mut()
        .make_host_current(token, ElementRange { start: 0, end: 6 })
        .expect("download");
    let data = out.borrow().data.clone();
    assert_eq!(
        data.element_stores(),
        stores,
        "the fresh-output readback went through bytes"
    );
    for index in 0..6 {
        assert_eq!(data.get(index), Some(Value::Float(0.0)), "element {index}");
    }
}

#[test]
fn scalar_result_of_a_dense_kind_downloads_typed() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let kernel = scalar_output_unit(&mut types, element_ty);
    let d = dispatcher_with(&mut types, kernel);
    let hook: ResidencyHook = d.clone();
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let mut args = [Value::Tensor(Rc::clone(&t))];
    let out = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    assert_eq!(out, Some(Value::Float(0.0)), "f32 scalar carrier");

    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let kernel = scalar_output_unit(&mut types, element_ty);
    let d = dispatcher_with(&mut types, kernel);
    let hook: ResidencyHook = d.clone();
    let t = tensor(DenseStorage::I64(vec![7; 6]));
    let mut args = [Value::Tensor(Rc::clone(&t))];
    let out = hook
        .borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("dispatch");
    assert_eq!(out, Some(Value::Int(0)), "i64 scalar carrier");
}

#[test]
fn typed_upload_writes_the_storage_bytes_and_boxes_nothing() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let token = upload(&d, &t);

    assert_eq!(device_bytes(&d, token, 24), f32_bytes(), "device bytes");
    assert_eq!(
        t.borrow().data.boxed_elements(),
        0,
        "typed backing boxes no elements"
    );
    assert_eq!(
        t.borrow().data.element_stores(),
        0,
        "typed backing stores no elements"
    );
}

#[test]
fn values_backed_upload_writes_the_same_bytes() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let values = VALUES.iter().map(|v| Value::Float(f64::from(*v))).collect();
    let t = tensor_of_values(values);
    let token = upload(&d, &t);

    assert_eq!(device_bytes(&d, token, 24), f32_bytes(), "device bytes");
}

#[test]
fn mismatched_storage_kind_keeps_the_element_wise_encode() {
    let mut types = TypeTable::new();
    let element_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let token = upload(&d, &t);

    let bytes = device_bytes(&d, token, 48);
    assert_eq!(bytes.len(), 48, "f64 elements are eight bytes each");
    for (index, chunk) in bytes.chunks_exact(8).enumerate() {
        let widened = f64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        assert_eq!(
            widened,
            f64::from(VALUES[index]),
            "element {index} is the widened f32"
        );
    }
}

fn tensor_of_values(values: Vec<Value>) -> Rc<RefCell<TensorValue>> {
    Rc::new(RefCell::new(
        TensorValue::try_contiguous(values, vec![3, 2]).expect("values tensor"),
    ))
}

/// Poison every element of the host backing, so a download has to restore it.
fn poison(tensor: &Rc<RefCell<TensorValue>>) {
    let backing = tensor.borrow().data.clone();
    for index in 0..backing.len() {
        assert!(backing.set(index, &Value::Float(-1.0)));
    }
}

fn download(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    token: DeviceToken,
    range: ElementRange,
) {
    let hook: ResidencyHook = dispatcher.clone();
    hook.borrow_mut()
        .make_host_current(token, range)
        .expect("download");
}

#[test]
fn typed_download_restores_bytes_without_element_stores() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let token = upload(&d, &t);
    poison(&t);

    let (boxed, stores) = {
        let data = t.borrow().data.clone();
        (data.boxed_elements(), data.element_stores())
    };
    download(&d, token, ElementRange { start: 0, end: 6 });
    {
        let data = t.borrow().data.clone();
        assert_eq!(data.boxed_elements(), boxed, "the download boxes nothing");
        assert_eq!(
            data.element_stores(),
            stores,
            "the download stores no elements"
        );
    }
    let values = t.borrow().data.to_values();
    for (index, value) in values.iter().enumerate() {
        assert_eq!(
            value,
            &Value::Float(f64::from(VALUES[index])),
            "element {index}"
        );
    }
}

#[test]
fn typed_download_of_a_partial_range_leaves_the_rest() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let token = upload(&d, &t);
    poison(&t);

    let stores = t.borrow().data.element_stores();
    download(&d, token, ElementRange { start: 2, end: 4 });
    let data = t.borrow().data.clone();
    assert_eq!(
        data.element_stores(),
        stores,
        "the download stores no elements"
    );
    for index in 0..6 {
        let expected = if (2..4).contains(&index) {
            f64::from(VALUES[index])
        } else {
            -1.0
        };
        assert_eq!(
            data.get(index),
            Some(Value::Float(expected)),
            "element {index}"
        );
    }
}

#[test]
fn values_backed_download_still_stores_element_wise() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let values = VALUES.iter().map(|v| Value::Float(f64::from(*v))).collect();
    let t = tensor_of_values(values);
    let token = upload(&d, &t);
    poison(&t);

    let stores = t.borrow().data.element_stores();
    download(&d, token, ElementRange { start: 0, end: 6 });
    let data = t.borrow().data.clone();
    assert_eq!(
        data.element_stores(),
        stores + 6,
        "the fallback stores one element per value"
    );
    for index in 0..6 {
        assert_eq!(
            data.get(index),
            Some(Value::Float(f64::from(VALUES[index]))),
            "element {index}"
        );
    }
}

#[test]
fn typed_download_after_a_host_write_reuploads_then_downloads_bytes() {
    let mut types = TypeTable::new();
    let element_ty = f32_element_ty(&mut types);
    let d = dispatcher(&mut types, element_ty);
    let t = tensor(DenseStorage::F32(VALUES.to_vec()));
    let token = upload(&d, &t);

    // The residency sync point downloads, then marks the device copy stale.
    assert!(t.borrow().set_value_at(0, Value::Float(-1.0)).is_some());
    let hook: ResidencyHook = d.clone();
    let mut args = [Value::Tensor(Rc::clone(&t))];
    hook.borrow_mut()
        .dispatch(K, &mut args, Span::default())
        .expect("re-upload dispatch");
    d.borrow_mut().flush().expect("flush");
    assert_eq!(
        d.borrow().transfers().uploads,
        2,
        "the host write re-uploads"
    );

    let stores = t.borrow().data.element_stores();
    download(&d, token, ElementRange { start: 0, end: 6 });
    let data = t.borrow().data.clone();
    assert_eq!(
        data.element_stores(),
        stores,
        "the download stores no elements"
    );
    let values = data.to_values();
    assert_eq!(values[0], Value::Float(-1.0), "the host write round trips");
    for (index, value) in values.iter().enumerate().skip(1) {
        assert_eq!(
            value,
            &Value::Float(f64::from(VALUES[index])),
            "element {index}"
        );
    }
}

// --- record (fixed-layout genus) elements -----------------------------------
//
// A neutral 34-byte record, an `f16` head and 32 `i8` slots. The dispatcher
// treats it as an opaque row of `resolve_struct_layout`'s size: the host
// backing is a `Record` storage, the bytes cross the transport verbatim, and no
// boxed `Value` is built on either side.

mod record {
    use super::*;
    use radix::module::hir::DefId;
    use radix_mir::MirValidationContext;
    use radix_mir_values::dense::RecordLayout;
    use radix_types::TypeId;
    use std::collections::HashMap;

    const DEF: DefId = DefId(21);
    const ROW: usize = 34;
    const ROWS: usize = 6;

    /// The IEEE half bits of 0.5, 1.0, 1.5, 2.0, 2.5 and 3.0.
    const HEADS: [u16; ROWS] = [0x3800, 0x3c00, 0x3e00, 0x4000, 0x4100, 0x4200];

    /// Row `i`: an `f16` head of `(i + 1) / 2`, slot `j` = `7 i + j - 40`.
    fn row(i: usize) -> Vec<u8> {
        let mut bytes = HEADS[i].to_le_bytes().to_vec();
        bytes.extend((0..32).map(|j| (7 * i as i32 + j - 40) as i8 as u8));
        bytes
    }

    fn rows() -> Vec<u8> {
        (0..ROWS).flat_map(row).collect()
    }

    pub(super) fn record_types() -> (TypeTable, TypeId, Arc<RecordLayout>) {
        let mut types = TypeTable::new();
        let genus = types.intern(Type::Struct(DEF));
        let f16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
        let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
        let capacity = types.intern_index(radix_types::IndexExpr::Literal(32));
        let slots = types.bounded_array(i8, capacity);
        let mut interner = radix::module::lexer::Interner::new();
        let (head, qs) = (interner.intern("d"), interner.intern("qs"));
        let layout = {
            let mut ctx = MirValidationContext::new(&types);
            ctx.struct_fields.insert(
                DEF,
                [
                    (head, MirType::semantic(f16)),
                    (qs, MirType::semantic(slots)),
                ]
                .into_iter()
                .collect(),
            );
            ctx.struct_field_order.insert(DEF, vec![head, qs]);
            RecordLayout::resolve(genus, &ctx).expect("a fixed record layout")
        };
        assert_eq!(layout.size(), ROW, "34 bytes: f16 + 32 x i8");
        (types, genus, Arc::new(layout))
    }

    fn record_tensor(layout: &Arc<RecordLayout>, bytes: Vec<u8>) -> Rc<RefCell<TensorValue>> {
        tensor(DenseStorage::from_record_bytes(Arc::clone(layout), bytes).expect("whole rows"))
    }

    fn dispatcher_with_layout(
        types: &mut TypeTable,
        genus: TypeId,
        layout: &Arc<RecordLayout>,
    ) -> Rc<RefCell<SessionKernelDispatcher>> {
        let kernel = unit(types, genus);
        let records = HashMap::from([(genus, Arc::clone(layout))]);
        SessionKernelDispatcher::with_records(
            session(),
            b"kernel void k() {}".to_vec(),
            vec![kernel],
            types,
            records,
        )
        .expect("dispatcher")
    }

    fn dispatch_once(
        d: &Rc<RefCell<SessionKernelDispatcher>>,
        t: &Rc<RefCell<TensorValue>>,
    ) -> Result<Option<Value>, RunnerError> {
        let hook: ResidencyHook = d.clone();
        let mut args = [Value::Tensor(Rc::clone(t))];
        let out = hook.borrow_mut().dispatch(K, &mut args, Span::default());
        out
    }

    #[test]
    fn record_upload_is_one_typed_resident_upload_across_repeated_dispatches() {
        let (mut types, genus, layout) = record_types();
        let d = dispatcher_with_layout(&mut types, genus, &layout);
        let t = record_tensor(&layout, rows());
        for _ in 0..3 {
            dispatch_once(&d, &t).expect("dispatch").expect("output");
        }
        d.borrow_mut().flush().expect("flush");

        let stats = d.borrow().transfers();
        assert_eq!(
            stats.uploads, 1,
            "the input is resident after the first call"
        );
        assert_eq!(
            stats.typed_uploads, 1,
            "and that upload is the typed byte seam"
        );
        assert_eq!(stats.uploaded_bytes, (ROWS * ROW) as u64);

        let token = t.borrow().device_residency().expect("resident").0;
        assert_eq!(device_bytes(&d, token, ROWS * ROW), rows(), "device bytes");
        let data = t.borrow().data.clone();
        assert_eq!(data.boxed_elements(), 0, "no Vec<Value> bridge");
        assert_eq!(data.element_stores(), 0);
        assert!(
            data.with_values(|_| ()).is_none(),
            "the host backing is not boxed"
        );
    }

    #[test]
    fn fresh_record_output_is_a_record_backing_and_downloads_bytes() {
        let (mut types, genus, layout) = record_types();
        let d = dispatcher_with_layout(&mut types, genus, &layout);
        let t = record_tensor(&layout, rows());
        let Some(Value::Tensor(out)) = dispatch_once(&d, &t).expect("dispatch") else {
            panic!("tensor output");
        };
        assert_eq!(
            out.borrow().data.record_size(),
            Some(ROW),
            "typed zero rows"
        );
        assert_eq!(
            out.borrow().data.as_le_bytes(0..ROWS),
            Some(vec![0; ROWS * ROW])
        );

        // The device computes into the output buffer; here the fake driver
        // stands in for the kernel by writing the rows straight into it.
        let token = out.borrow().device_residency().expect("resident").0;
        let handle = resident_handle(&d, token);
        d.borrow_mut()
            .session
            .write(handle, 0, &rows())
            .expect("device write");
        download(
            &d,
            token,
            ElementRange {
                start: 0,
                end: ROWS,
            },
        );

        let data = out.borrow().data.clone();
        assert_eq!(data.as_le_bytes(0..ROWS), Some(rows()), "rows restored");
        assert_eq!(data.boxed_elements(), 0);
        assert_eq!(data.element_stores(), 0, "the download stores no element");
        let stats = d.borrow().transfers();
        assert_eq!((stats.downloads, stats.typed_downloads), (1, 1));
        assert_eq!(stats.downloaded_bytes, (ROWS * ROW) as u64);
    }

    #[test]
    fn a_partial_record_download_restores_only_its_rows() {
        let (mut types, genus, layout) = record_types();
        let d = dispatcher_with_layout(&mut types, genus, &layout);
        let t = record_tensor(&layout, rows());
        let Some(Value::Tensor(out)) = dispatch_once(&d, &t).expect("dispatch") else {
            panic!("tensor output");
        };
        let token = out.borrow().device_residency().expect("resident").0;
        let handle = resident_handle(&d, token);
        d.borrow_mut()
            .session
            .write(handle, 0, &rows())
            .expect("device write");
        download(&d, token, ElementRange { start: 2, end: 4 });
        let data = out.borrow().data.clone();
        assert_eq!(
            data.as_le_bytes(2..4),
            Some(rows()[2 * ROW..4 * ROW].to_vec())
        );
        assert_eq!(data.as_le_bytes(0..2), Some(vec![0; 2 * ROW]));
        assert_eq!(data.as_le_bytes(4..ROWS), Some(vec![0; 2 * ROW]));
    }

    #[test]
    fn a_record_resource_without_a_resolved_layout_is_unsupported_by_name() {
        let (mut types, genus, layout) = record_types();
        let kernel = unit(&mut types, genus);
        let d = SessionKernelDispatcher::new(
            session(),
            b"kernel void k() {}".to_vec(),
            vec![kernel],
            &types,
        )
        .expect("dispatcher");
        let t = record_tensor(&layout, rows());
        let err = dispatch_once(&d, &t).expect_err("no layout");
        assert_eq!(err.issue, E_DEVICE_UNSUPPORTED);
        assert_eq!(
            err.arg("reason"),
            Some("genus_record_without_resolved_layout_not_yet")
        );
    }

    #[test]
    fn a_boxed_or_mismatched_backing_never_uploads_as_a_record() {
        let (mut types, genus, layout) = record_types();
        let d = dispatcher_with_layout(&mut types, genus, &layout);

        // A boxed `Values` backing has no record encoding.
        let boxed = tensor_of_values(vec![Value::Int(0); ROWS]);
        let err = dispatch_once(&d, &boxed).expect_err("boxed backing");
        assert_eq!(err.issue, E_DEVICE_UNSUPPORTED);
        assert_eq!(
            err.arg("reason"),
            Some("tensor_element_does_not_fit_device_type")
        );

        // A numeric dense backing of the right byte count is not a record.
        let numeric = tensor(DenseStorage::U8(vec![0; ROWS * ROW]));
        assert!(dispatch_once(&d, &numeric).is_err());
        assert_eq!(d.borrow().transfers().typed_uploads, 0);
    }
}

// --- the same transport on a real Metal device ------------------------------

mod record_metal {
    use super::*;
    use crate::system_registry::system_device_registry;

    const ROWS: usize = 6;
    const ROW: usize = 34;

    /// `struct Rec` is the layout law's 34 bytes (`half` at 0, 32 `char` at 2,
    /// alignment 2); the kernel copies row `i` of the input to the output.
    /// The grid rounds up to a whole workgroup, so the kernel stops at `ROWS`
    /// (6): a lane past it would copy memory beyond the input over memory
    /// beyond the output, which can belong to another test's live allocation.
    const COPY_MSL: &str = r"
#include <metal_stdlib>
using namespace metal;
struct Rec { half d; char qs[32]; };
kernel void k(device const Rec* a [[buffer(0)]],
              device Rec* b [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    if (i >= 6) { return; }
    b[i] = a[i];
}
";

    fn rows() -> Vec<u8> {
        (0..ROWS)
            .flat_map(|i| {
                // Varied head bits (finite halves) and a slot ramp wide enough
                // to cross the signed-byte boundary.
                let head = (0x3c00_u16 + i as u16 * 0x0100).to_le_bytes();
                let mut row = head.to_vec();
                row.extend((0..32).map(|j| (i as i32 * 41 + j * 9 - 128) as i8 as u8));
                row
            })
            .collect()
    }

    #[test]
    fn record_tensor_round_trips_through_a_metal_kernel_on_the_typed_byte_seam() {
        let mut registry = system_device_registry();
        let Ok(session) = DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(1 << 30),
        ) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let (mut types, genus, layout) = super::record::record_types();
        let kernel = unit(&mut types, genus);
        let records = std::collections::HashMap::from([(genus, Arc::clone(&layout))]);
        let d = SessionKernelDispatcher::with_records(
            session,
            COPY_MSL.as_bytes().to_vec(),
            vec![kernel],
            &types,
            records,
        )
        .expect("dispatcher over real Metal");

        let input = tensor(
            DenseStorage::from_record_bytes(Arc::clone(&layout), rows()).expect("whole rows"),
        );
        let mut last = None;
        for _ in 0..3 {
            let hook: ResidencyHook = d.clone();
            let mut args = [Value::Tensor(Rc::clone(&input))];
            let out = hook
                .borrow_mut()
                .dispatch(K, &mut args, Span::default())
                .expect("dispatch")
                .expect("output");
            last = Some(out);
        }
        let Some(Value::Tensor(out)) = last else {
            panic!("tensor output");
        };
        let token = out.borrow().device_residency().expect("resident").0;
        let hook: ResidencyHook = d.clone();
        hook.borrow_mut()
            .make_host_current(
                token,
                ElementRange {
                    start: 0,
                    end: ROWS,
                },
            )
            .expect("download");

        let data = out.borrow().data.clone();
        assert_eq!(
            data.as_le_bytes(0..ROWS),
            Some(rows()),
            "kernel copied every row"
        );
        assert_eq!(data.boxed_elements(), 0);
        assert_eq!(data.element_stores(), 0);
        let stats = d.borrow().transfers();
        assert_eq!(
            stats.uploads, 1,
            "one resident upload across three dispatches"
        );
        assert_eq!(stats.typed_uploads, 1);
        assert_eq!(stats.uploaded_bytes, (ROWS * ROW) as u64);
        assert!(stats.typed_downloads >= 1, "{stats:?}");
        assert_eq!(input.borrow().data.boxed_elements(), 0);
    }
}
