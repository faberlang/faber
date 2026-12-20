use super::*;

#[test]
fn artifact_token_round_trips_the_image_id() {
    assert_eq!(image_id_of(&artifact_for(42)), Some(42));
    assert_eq!(image_id_of(b"faber-cpu-lanes/1/"), None);
    assert_eq!(image_id_of(b"#include <metal_stdlib>"), None);
}

#[cfg(feature = "mir-clif")]
#[test]
fn native_argument_widths_come_directly_from_the_launch_signature() {
    let signature = native::NativeSignature {
        element_of: vec![None, Some(8), Some(4), None],
        fault_record: None,
        kir_record: false,
        gather: Vec::new(),
    };
    let widths: Vec<_> = (0..signature.element_of.len())
        .map(|index| native_element_width(&signature, index))
        .collect();
    assert_eq!(widths, [0, 8, 4, 0]);
    assert_eq!(native_element_width(&signature, 4), 0);
}

#[test]
fn immutable_tensor_input_is_decoded_once_for_eight_workers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let kind = ElementKind {
        scalar: super::super::element::ScalarKind::I64,
        lanes: Some(2),
    };
    let bytes: Vec<u8> = (0_i64..2048).flat_map(i64::to_le_bytes).collect();
    let entry = Arc::new(Mutex::new(SharedLaunchInputs::new(8, 1)));
    let decodes = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let entry = Arc::clone(&entry);
            let bytes = bytes.clone();
            let decodes = Arc::clone(&decodes);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let value = {
                    let mut entry = entry.lock().expect("launch input lock");
                    entry
                        .tensor_arg(0, || {
                            decodes.fetch_add(1, Ordering::Relaxed);
                            decode_tensor(&bytes, kind, vec![1024])
                                .ok_or_else(|| "test tensor does not decode".to_owned())
                        })
                        .expect("shared tensor value")
                };
                let Value::Tensor(tensor) = value else {
                    panic!("decoded input is a tensor");
                };
                let backing = Arc::clone(&tensor.borrow().data);
                let element = backing.get(1023).expect("last element");
                let Value::Vector(vector) = element else {
                    panic!("decoded element is a vector");
                };
                let lanes = vector.borrow();
                let (Value::Int(first), Value::Int(second)) = (&lanes[0], &lanes[1]) else {
                    panic!("decoded vector lanes are integers");
                };
                let values = (*first, *second);
                let pointer = Rc::as_ptr(&vector) as usize;
                barrier.wait();
                (backing, values, pointer)
            })
        })
        .collect();
    let workers: Vec<_> = workers
        .into_iter()
        .map(|worker| worker.join().expect("worker completes"))
        .collect();

    assert_eq!(decodes.load(Ordering::Relaxed), 1);
    assert!(
        workers
            .iter()
            .skip(1)
            .all(|(backing, _, _)| Arc::ptr_eq(&workers[0].0, backing))
    );
    assert!(
        workers
            .iter()
            .skip(1)
            .all(|(_, _, pointer)| *pointer != workers[0].2)
    );
    assert!(workers.iter().all(|(_, values, _)| *values == (2046, 2047)));
}

/// Publication records the element-sized ranges that differ from the
/// launch snapshot, coalesced over adjacent elements only: the shared
/// `changed_element_ranges` of the interpreted engine and the native
/// boundary.
#[test]
fn changed_element_ranges_coalesce_adjacent_elements_only() {
    let before = [0u8; 16];
    let mut after = before;
    after[0] = 1; // element 0
    after[5] = 1; // element 1
    after[13] = 1; // element 3
    assert_eq!(
        changed_element_ranges(&before, &after, 4),
        vec![0..8, 12..16]
    );
    assert_eq!(
        changed_element_ranges(&before, &before, 4),
        [] as [std::ops::Range<usize>; 0]
    );
}

/// Commit every chunk of one launch on its own thread, the higher chunks
/// started first; chunk `stops` reports a throw. Returns, per chunk, whether
/// it was told to record nothing.
fn commit_all(order: &Arc<LaunchOrder>, launch: u64, count: u64, stops: u64) -> Vec<bool> {
    let handles: Vec<_> = (0..count)
        .rev()
        .map(|chunk| {
            let order = Arc::clone(order);
            std::thread::spawn(move || {
                let mut turn = order.join(launch, chunk, count);
                turn.commit(chunk == stops)
            })
        })
        .collect();
    let mut dropped: Vec<bool> = handles
        .into_iter()
        .map(|handle| handle.join().expect("chunk thread"))
        .collect();
    dropped.reverse();
    dropped
}

/// The chunks after the first throwing chunk record nothing, the chunks up to
/// it record their writes, whatever order the workers reach the commit in;
/// the launch's state goes with its last chunk.
#[test]
fn chunks_past_the_first_throw_record_nothing() {
    let order = Arc::new(LaunchOrder::default());
    let dropped = commit_all(&order, 1, 8, 3);
    assert_eq!(
        dropped,
        [false, false, false, false, true, true, true, true]
    );
    let clean = commit_all(&order, 2, 4, u64::MAX);
    assert_eq!(clean, [false; 4]);
    assert!(order.lock().is_empty(), "every launch state is released");
}

/// A chunk that ends without reporting (it panicked) stopped: the chunks above
/// it record nothing and do not wait forever.
#[test]
fn a_chunk_that_never_reports_stops_the_chunks_above_it() {
    let order = LaunchOrder::default();
    drop(order.join(7, 0, 2));
    let mut above = order.join(7, 1, 2);
    assert!(above.commit(false));
    drop(above);
    assert!(order.lock().is_empty());
}

#[test]
fn an_interpreted_lane_launch_is_refused_on_every_private_runtime() {
    use faber_device_runtime::radix_device_core::backend::DeviceClass;
    use faber_device_runtime::radix_device_core::policy::BudgetRequest;
    use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use faber_device_runtime::radix_device_core::runtime::{LaunchGeometry, ModuleSource};
    use radix::module::lexer::Span;
    use radix_mir::*;
    use std::num::NonZeroUsize;

    let mut types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let shape = types.intern_index(IndexExpr::Literal(2048));
    let tensor = MirType::semantic(types.intern(Type::Tensor(int.semantic_id(), shape)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::Ref,
                span: Span::default(),
            }],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span: Span::default(),
        }],
    };
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Owned(Arc::new(interner.clone()));
    let validated = ValidatedMir::new(program, context).expect("no-op kernel validates");
    let image = Arc::new(
        cpu_image(
            &validated,
            vec![(
                "noop".to_owned(),
                Ok(CpuKernelBuild {
                    kernel: CpuKernel {
                        #[cfg(feature = "mir-clif")]
                        native: None,
                        function: MirFunctionId(0),
                        entry: "noop".to_owned(),
                        plan: CpuLanePlan::Grid { domain: 0 },
                        builtins: vec![],
                        params: vec![CpuParam::Tensor {
                            kind: ElementKind {
                                scalar: super::super::element::ScalarKind::I64,
                                lanes: None,
                            },
                            rank: 1,
                            written: false,
                        }],
                        write_maps: None,
                        outputs: vec![],
                        scratch_slots: 0,
                        // Enables the same ordered-turn path used by recoverable kernels.
                        fault_record: Some(0),
                        recoverable: vec![(0, "not reached".to_owned())],
                        checked_slots: Vec::new(),
                    },
                    extents: vec![],
                    aliases: vec![],
                }),
            )],
            interner,
        )
        .expect("CPU image"),
    );
    let engine = Arc::new(CpuLaneEngine::default());
    engine.install(&image);
    let workers = NonZeroUsize::new(2).expect("worker count");
    let open = |engine: Arc<CpuLaneEngine>| {
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(
            faber_device_runtime::radix_device_cpu::CpuRuntime::new(engine, workers),
        ));
        registry
            .open(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1 << 20),
            )
            .expect("private CPU runtime opens")
            .runtime
    };
    let source = ModuleSource::new(image.artifact(), vec!["noop".to_owned()]);
    let mut first = open(Arc::clone(&engine));
    let mut second = open(engine);
    let first_module = first.compile(&source).expect("first module");
    let second_module = second.compile(&source).expect("second module");
    let bytes = vec![0; 2048 * 8];
    let first_buffer = first.alloc(bytes.len() as u64).expect("first buffer");
    let second_buffer = second.alloc(bytes.len() as u64).expect("second buffer");
    first
        .write(first_buffer.clone(), 0, &bytes)
        .expect("initialize first buffer");
    second
        .write(second_buffer.clone(), 0, &bytes)
        .expect("initialize second buffer");
    let extent = 2048u32.to_le_bytes();
    let first_args = [
        faber_device_runtime::radix_device_core::runtime::Arg::Buffer {
            id: first_buffer.id,
            offset_bytes: 0,
            span_bytes: bytes.len() as u64,
        },
        faber_device_runtime::radix_device_core::runtime::Arg::Bytes(&extent),
    ];
    let second_args = [
        faber_device_runtime::radix_device_core::runtime::Arg::Buffer {
            id: second_buffer.id,
            offset_bytes: 0,
            span_bytes: bytes.len() as u64,
        },
        faber_device_runtime::radix_device_core::runtime::Arg::Bytes(&extent),
    ];
    let geometry = LaunchGeometry::new([2048, 1, 1], [1, 1, 1]);
    let first_id = first
        .launch(first_module, "noop", &first_args, geometry)
        .expect("first launch");
    let second_id = second
        .launch(second_module, "noop", &second_args, geometry)
        .expect("second launch");
    assert_eq!(first_id.get(), second_id.get(), "runtime-local IDs overlap");

    std::thread::scope(|scope| {
        let first_sync = scope.spawn(|| first.sync());
        let second_sync = scope.spawn(|| second.sync());
        // The test image carries no native chunk executor, and the interpreted lane engine is
        // never a fallback: each runtime's launch is refused by kernel name (`ENGINE002`).
        for sync in [first_sync, second_sync] {
            let error = sync
                .join()
                .expect("runtime thread")
                .expect_err("an interpreted lane launch is refused");
            assert_eq!(
                error.code,
                faber_device_runtime::radix_device_core::error::E_DEVICE_KERNEL_FAULT
            );
            assert!(error.has_arg("code", "ENGINE002"), "{error:?}");
            assert!(error.has_arg("issue", "refused"), "{error:?}");
            assert!(error.has_arg("kernel", "noop"), "{error:?}");
        }
    });
    assert!(
        image.order.lock().is_empty(),
        "both snapshot states are retired"
    );
}

#[test]
fn tensor_element_counts_reject_negative_and_overflowing_shapes() {
    assert_eq!(tensor_element_count(&[2, 3]), Ok(6));
    assert_eq!(tensor_element_count(&[2, 0]), Ok(0));
    assert!(tensor_element_count(&[i64::MAX, 3]).is_err());
    assert_eq!(tensor_element_count(&[-1]), Err("has a negative extent"));
}

#[test]
fn tensor_codec_rejects_overflowing_byte_lengths() {
    let kind = ElementKind {
        scalar: super::super::element::ScalarKind::I64,
        lanes: None,
    };
    assert!(decode_tensor(&[], kind, vec![i64::MAX]).is_none());
    assert!(
        encode_output(
            &CpuOutput {
                kind,
                len: Some(usize::MAX),
            },
            &Value::Int(0),
        )
        .is_none()
    );
}

#[test]
fn cpu_float_grid_sum_and_product_match_bytes_at_each_worker_count() {
    const SOURCE: &str = r#"@ public
kernel sum_grid(tensor<f32, [2048]> src, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via sum from src at [i] thread lane let v { return v }
}

@ public
kernel product_grid(tensor<f32, [2048]> src, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via product from src at [i] thread lane let v { return v }
}

@ cli { name = "float-grid-worker-order" }
main args args {
    mut tensor<f32, [2048]> src ← tf32[2048] {}
    for range 0 ‥ 2048 let i {
        src[[i]] ← 1.0
        if i ≡ 0 { src[[i]] ← 100000000.0 }
        if i ≡ 2047 { src[[i]] ← -100000000.0 }
    }
    mut tensor<f32, [1]> sum_out ← tf32[1] {}
    mut tensor<f32, [1]> product_out ← tf32[1] {}
    sum_grid(src, mut sum_out)
    product_grid(src, mut product_out)
    print sum_out[0]
    print product_out[0]
}
"#;

    let package = tempfile::tempdir().expect("temporary package");
    std::fs::create_dir_all(package.path().join("src")).expect("source directory");
    std::fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"float-grid-worker-order\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(package.path().join("src/main.fab"), SOURCE).expect("source");

    let mut expected: Option<Vec<Vec<u8>>> = None;
    for workers in [1_u32, 2, 7, 8] {
        use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
        let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let stdout = run_package(req)
            .into_stdout_or_err()
            .unwrap_or_else(|err| panic!("CPU run with {workers} workers: {err}"));
        let bytes = stdout
            .into_iter()
            .map(String::into_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            bytes.len(),
            2,
            "sum and product outputs at {workers} workers"
        );
        assert_eq!(bytes[0], b"1024.0", "the block-ordered f32 sum");
        if let Some(expected) = &expected {
            assert_eq!(
                bytes, *expected,
                "byte-identical output at {workers} workers"
            );
        } else {
            expected = Some(bytes);
        }
    }
}

#[test]
fn cpu_tail_grid_sum_writes_each_tail_cell() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    const SOURCE: &str = r#"@ public
kernel tail_sum_grid(tensor<f32, [2048]> src, mut tensor<f32, [3]> out) → void {
    let f32 total ← reduce via sum from src at [i] thread lane let v { return v }
    out[0] ← total
    out[1] ← total * 2.0
    out[2] ← -total
}

@ cli { name = "float-tail-grid" }
main args args {
    mut tensor<f32, [2048]> src ← tf32[2048] {}
    for range 0 ‥ 2048 let i {
        src[[i]] ← 1.0
    }
    mut tensor<f32, [3]> out ← tf32[3] {}
    tail_sum_grid(src, mut out)
    print out[0]
    print out[1]
    print out[2]
}
"#;

    let package = tempfile::tempdir().expect("temporary package");
    std::fs::create_dir_all(package.path().join("src")).expect("source directory");
    std::fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"float-tail-grid\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(package.path().join("src/main.fab"), SOURCE).expect("source");

    let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(4);
    let stdout = run_package(req)
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("CPU tail run: {err}"));
    let cells: Vec<f32> = stdout
        .iter()
        .map(|line| line.trim().parse::<f32>().expect("a printed cell"))
        .collect();
    assert_eq!(cells.len(), 3, "one line per tail cell");
    for (index, (cell, want)) in cells.iter().zip([2048.0_f32, 4096.0, -2048.0]).enumerate() {
        assert!(
            (cell - want).abs() <= 1e-3 * want.abs().max(1.0),
            "cell {index}: {cell} against {want}"
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn cpu_lane_vec4_and_scalar_writes_match_bytes_at_each_worker_count() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    const ROWS: usize = 3001;
    let source = format!(
        r#"@ public
kernel stripe_vec4_write(
    tensor<f32, [{ROWS}]> src,
    mut tensor<vector<f32, size 4>, [{ROWS}]> vec_out,
    mut tensor<f32, [{ROWS}]> scalar_out
) → void {{
    for from src at [i] thread lane let v {{
        vec_out[[i]] ← [v, v + 1.0, v + 2.0, v + 3.0] ↦ vector<f32, size 4>
        scalar_out[[i]] ← v + 4.0
    }}
}}

@ cli {{ name = "cpu-lane-vec4-stripe" }}
main args args {{
    mut tensor<f32, [{ROWS}]> src ← tf32[{ROWS}] {{}}
    for range 0 ‥ {ROWS} let i {{
        src[[i]] ← (i + 1) ↦ f32
    }}
    mut tensor<vector<f32, size 4>, [{ROWS}]> vec_out ← tensor<vector<f32, size 4>, [{ROWS}]> {{}}
    mut tensor<f32, [{ROWS}]> scalar_out ← tf32[{ROWS}] {{}}
    stripe_vec4_write(src, mut vec_out, mut scalar_out)
    for range 0 ‥ {ROWS} let i {{
        let vector<f32, size 4> vec ← vec_out[[i]]
        print vec[0]
        print vec[1]
        print vec[2]
        print vec[3]
        print scalar_out[[i]]
    }}
}}
"#
    );

    let package = tempfile::tempdir().expect("temporary package");
    std::fs::create_dir_all(package.path().join("src")).expect("source directory");
    std::fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"cpu-lane-vec4-stripe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(package.path().join("src/main.fab"), source).expect("source");

    let expected_lines: Vec<Vec<u8>> = (0..ROWS)
        .flat_map(|row| {
            let base = row + 1;
            (0..5).map(move |offset| format!("{}.0", base + offset).into_bytes())
        })
        .collect();

    let mut first: Option<Vec<Vec<u8>>> = None;
    for workers in [1_u32, 2, 7, 8] {
        let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "CPU run with {workers} workers: {}",
            run.stderr
        );
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU run emitted runtime receipt");
        assert!(
            receipt.kir_chunk_striped_calls > 0,
            "run_kir_chunk ran with Some(extents) at {workers} workers"
        );
        assert!(
            receipt.kir_chunk_stride4_calls > 0,
            "run_kir_chunk proved stride-4 write stripe at {workers} workers"
        );
        let bytes = run
            .stdout_lines
            .into_iter()
            .map(String::into_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            bytes, expected_lines,
            "vec4 and scalar outputs at {workers} workers"
        );
        if let Some(first) = &first {
            assert_eq!(bytes, *first, "byte-identical output at {workers} workers");
        } else {
            first = Some(bytes);
        }
    }
}

/// A stripe stage with no fault record is lent its live output buffers: the
/// direct-write path engages (the descriptor is the runtime's memory, no
/// seeding, diff, overlap or apply) and the program's output stays exactly
/// what the scratch path produces, byte for byte, at any worker count.
#[cfg(feature = "mir-clif")]
#[test]
fn a_stripe_stage_without_a_fault_record_writes_its_live_buffers_directly() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    const ROWS: usize = 3001;
    let source = format!(
        r#"@ public
kernel stripe_vec4_write(
    tensor<f32, [{ROWS}]> src,
    mut tensor<vector<f32, size 4>, [{ROWS}]> vec_out,
    mut tensor<f32, [{ROWS}]> scalar_out
) → void {{
    for from src at [i] thread lane let v {{
        vec_out[[i]] ← [v, v + 1.0, v + 2.0, v + 3.0] ↦ vector<f32, size 4>
        scalar_out[[i]] ← v + 4.0
    }}
}}

@ cli {{ name = "cpu-direct-write-stripe" }}
main args args {{
    mut tensor<f32, [{ROWS}]> src ← tf32[{ROWS}] {{}}
    for range 0 ‥ {ROWS} let i {{
        src[[i]] ← (i + 1) ↦ f32
    }}
    mut tensor<vector<f32, size 4>, [{ROWS}]> vec_out ← tensor<vector<f32, size 4>, [{ROWS}]> {{}}
    mut tensor<f32, [{ROWS}]> scalar_out ← tf32[{ROWS}] {{}}
    stripe_vec4_write(src, mut vec_out, mut scalar_out)
    for range 0 ‥ {ROWS} let i {{
        let vector<f32, size 4> vec ← vec_out[[i]]
        print vec[0]
        print vec[1]
        print vec[2]
        print vec[3]
        print scalar_out[[i]]
    }}
}}
"#
    );

    let package = tempfile::tempdir().expect("temporary package");
    std::fs::create_dir_all(package.path().join("src")).expect("source directory");
    std::fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"cpu-direct-write-stripe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(package.path().join("src/main.fab"), source).expect("source");

    let expected_lines: Vec<Vec<u8>> = (0..ROWS)
        .flat_map(|row| {
            let base = row + 1;
            (0..5).map(move |offset| format!("{}.0", base + offset).into_bytes())
        })
        .collect();

    let mut first: Option<Vec<Vec<u8>>> = None;
    for workers in [1_u32, 2, 7, 8] {
        let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
        req.cpu_workers = Some(workers);
        let run = run_package(req);
        assert_eq!(
            run.exit_status, 0,
            "CPU run with {workers} workers: {}",
            run.stderr
        );
        let receipt = run
            .runtime_receipt
            .as_ref()
            .expect("CPU run emitted runtime receipt");
        assert!(
            receipt.kir_chunk_direct_calls > 0,
            "run_kir_chunk lent the live buffers at {workers} workers"
        );
        let bytes = run
            .stdout_lines
            .into_iter()
            .map(String::into_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            bytes, expected_lines,
            "the direct path stores exactly the kernel's values at {workers} workers"
        );
        if let Some(first) = &first {
            assert_eq!(bytes, *first, "byte-identical output at {workers} workers");
        } else {
            first = Some(bytes);
        }
    }
}

/// Integer and float identity sum scans both run on the native CPU device.
#[test]
fn integer_sum_scans_run_on_the_cpu_device() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    const SOURCE: &str = r#"@ public
kernel float_scan(tensor<f32, [2048]> src) → tensor<f32, [2048]> {
    return scan via sum from src at [i] order asc thread lane let v {
        return v
    }
}

@ public
kernel integer_scan(tensor<i32, [2048]> src) → tensor<i32, [2048]> {
    return scan via sum from src at [i] order asc thread lane let v {
        return v
    }
}

main {
    mut tensor<f32, [2048]> floats ← tf32[2048] {}
    mut tensor<i32, [2048]> integers ← tensor<i32, [2048]> {}
    for range 0 ‥ 2048 let i {
        floats[[i]] ← 1.0
        if i ≡ 0 { floats[[i]] ← 100000000.0 }
        if i ≡ 2047 { floats[[i]] ← -100000000.0 }
        integers[[i]] ← 1
    }
    let tensor<f32, [2048]> float_out ← float_scan(floats)
    let tensor<i32, [2048]> int_out ← integer_scan(integers)
    print float_out[[2047]]
    print int_out[[2047]]
}
"#;
    let package = tempfile::tempdir().expect("temporary scan package");
    std::fs::create_dir_all(package.path().join("src")).expect("source directory");
    std::fs::write(
        package.path().join("faber.toml"),
        r#"[package]
name = "scan-worker-order"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("manifest");
    std::fs::write(package.path().join("src/main.fab"), SOURCE).expect("source");

    let mut req = request(package.path(), ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(2);
    let stdout = run_package(req)
        .into_stdout_or_err()
        .expect("native sum scans run");
    assert_eq!(stdout, ["2046.0", "2048"]);
}

#[test]
fn grid_chunk_lanes_are_a_contiguous_clamped_range() {
    assert_eq!(grid_chunk_lanes(0..0, 16), Ok(0..0));
    assert_eq!(grid_chunk_lanes(8..16, 16), Ok(8..16));
    assert_eq!(grid_chunk_lanes(4..12, 12), Ok(4..12));
    assert_eq!(grid_chunk_lanes(4..12, 10), Ok(4..10));
    assert_eq!(grid_chunk_lanes(12..16, 10), Ok(10..10));
    // A chunk cut inside a workgroup keeps its own interval.
    assert_eq!(grid_chunk_lanes(5..7, 10), Ok(5..7));
}

#[test]
fn grid_chunk_lanes_validate_the_last_included_lane() {
    let boundary = u64::from(u32::MAX);
    assert_eq!(
        grid_chunk_lanes(boundary..boundary + 1, boundary + 1),
        Ok(boundary..boundary + 1)
    );
    assert_eq!(
        grid_chunk_lanes(boundary + 1..boundary + 2, boundary + 2),
        Err("lane index exceeds 32 bits".to_owned())
    );
    assert_eq!(grid_chunk_lanes(boundary + 1..boundary + 2, 0), Ok(0..0));
}

#[test]
fn independent_launch_snapshots_have_independent_fault_commit_orders() {
    let order = LaunchOrder::default();
    // Separate CpuRuntime instances both issue local launch ID 1. Their immutable
    // snapshots must not share a fault-order report table.
    let first_snapshot = 101;
    let second_snapshot = 102;
    let mut first = order.join(first_snapshot, 0, 2);
    let mut second = order.join(second_snapshot, 0, 2);
    second.report(true);
    assert!(!first.commit(false));
    assert!(!second.commit(true));
    let mut first_later = order.join(first_snapshot, 1, 2);
    let mut second_later = order.join(second_snapshot, 1, 2);
    assert!(
        !first_later.commit(false),
        "another runtime's earlier fault cannot stop this snapshot"
    );
    assert!(
        second_later.commit(false),
        "this snapshot retains its own earlier fault"
    );
    drop((first, second, first_later, second_later));
    assert!(order.lock().is_empty());
}

/// A package of two lane kernels launched in a loop: `bump` computes a value
/// per lane, `guarded` throws a constant text at every lane above 700. Each
/// launch after the first of an entry runs on a priced lane.
const LANE_CUT_PACKAGE: &str = r#"@ public
kernel bump<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v * 1.5 + (i ↦ f32)
    }
}

@ public
kernel guarded<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) → void ⇥ string {
    for from src at [i] thread lane let v {
        if v ≻ 700.0 {
            throw "too big"
        }
        dst[[i]] ← v + 2.0
    }
}

main {
    let size N ← 1000
    mut tensor<f32, [size N]> src ← tf32[size N] {}
    for range 0 ‥ 1000 let i {
        src[[i]] ← i ↦ f32
    }
    mut tensor<f32, [size N]> a ← tf32[size N] {}
    mut tensor<f32, [size N]> b ← tf32[size N] {}
    for range 0 ‥ 4 let k {
        bump(src, mut a)
        do {
            guarded(src, mut b)
        }
        catch err {
            print err
        }
    }
    for range 0 ‥ 1000 let i {
        print a[[i]]
        print b[[i]]
    }
}
"#;

const LANE_CUT_MANIFEST: &str = r#"[package]
name = "lane-cut"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#;

/// The lane-cut package prints the sequential host interpreter's oracle, but its throwing
/// `guarded` kernel has no native CPU lane executor (`assignment to undeclared slot`), so the CPU
/// device refuses the package by kernel name before it runs instead of interpreting that kernel.
/// (Cut launches of natively compiled kernels are covered by the native lane tests.)
#[test]
fn the_lane_cut_package_preserves_the_reference_prefix_on_compiled_cpu_chunks() {
    use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};

    let temp = tempfile::tempdir().expect("temporary package directory");
    std::fs::create_dir_all(temp.path().join("src")).expect("create source directory");
    std::fs::write(temp.path().join("faber.toml"), LANE_CUT_MANIFEST).expect("write manifest");
    std::fs::write(temp.path().join("src/main.fab"), LANE_CUT_PACKAGE).expect("write package");

    let mut single_req = request(temp.path(), ClifTestTarget::Cpu, &[]);
    single_req.cpu_workers = Some(1);
    let reference = run_package(single_req)
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("single-worker CPU baseline failed: {err}"));
    assert_eq!(reference.len(), 4 + 2000, "four faults, then both tensors");
    assert!(reference[..4].iter().all(|line| line == "too big"));

    let mut req = request(temp.path(), ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(2);
    req.cpu_lane_split_min_chunk_ns = Some(0);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "native lane-cut execution failed: {}",
        run.stderr
    );
    assert_eq!(
        run.stdout_lines, reference,
        "native chunks preserve the exact pre-fault prefix"
    );
    let receipt = run.runtime_receipt.as_ref().expect("CPU work counters");
    assert!(receipt.cpu_native_evaluations > 0);
    assert_eq!(
        receipt.cpu_native_evaluations,
        receipt.cpu_evaluator_invocations
    );
}
