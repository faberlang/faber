//! End-to-end CPU KIR execution tests for bounded scalar field views (`#4459`).
//!
//! Exercises:
//! - masked field read/write and admitted zero vs masked hole preservation on CPU KIR
//! - compatibility with an equivalent direct tensor kernel result
//! - resident mirror reuse across repeated steps with zero in-loop host reads
//! - buffer swap updating both semantic versions without re-uploading or copying
//! - pre-dispatch rejection of stale descriptors, missing backings, shape mismatch,
//!   domain mismatch, and mask mismatch
//! - immutable snapshot preservation across subsequent writes and buffer swaps

use super::{FieldLaunchArg, SessionKernelDispatcher};
use crate::device::{CpuLaneEngine, KirRowUnits};
use radix_device_core::backend::DeviceClass;
use radix_device_core::error::{E_DEVICE_INVALID_HANDLE, E_INVALID_ARGS};
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::session::DeviceSession;
use radix_device_cpu::CpuRuntime;
use radix_hir::DefId;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::Expr;
use radix_kir::printer::Printer;
use radix_kir::{Access, KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_clif::kir::ClifPrinter;
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan, KernelUnit,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::{ScalarFieldViewDescriptor, ScalarFieldViewError};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunctionId, MirProgram, MirType, MirValidationContext, ValidatedMir};
use radix_mir_values::Value;
use radix_mir_values::dense::{DenseKind, DenseStorage};
use radix_mir_values::value::TensorValue;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr,
};
use radix_types::{
    FieldLayout, IndexExpr, NumericWidth, Primitive, SpaceRef, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::rc::Rc;

const ENTRY: &str = "masked_step";
const CAP: u64 = 4;

fn register_masked_grid(types: &mut TypeTable, def_raw: u32, axis_raw: u32) -> SpaceRef {
    // 4-element domain [10, 20, 30, 40] with hole at 20 -> active positions [0, 2, 3].
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    let u_ty = types.primitive(Primitive::Unsigned);
    let extent = types.intern_index(IndexExpr::Literal(CAP));
    types.register_space_domain(
        def,
        SpaceDomainSpec {
            space_def_id: def,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + axis_raw),
                origin: None,
                name: Symbol(axis_raw),
                order: 0,
                ty: u_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Int(10),
                    SpaceAxisValue::Int(20),
                    SpaceAxisValue::Int(30),
                    SpaceAxisValue::Int(40),
                ]),
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
            },
        },
    );
    SpaceRef::Named(def)
}

/// Build the CPU KIR program:
/// `if valid[lane] { dst[lane] = prev[lane] + 10.0 }`
fn build_masked_step_kir() -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new(ENTRY, &target, KernelTier::Default);
    let mut kb = KernelBuilder::new(ENTRY);
    kb.lane_domain();
    let prev = kb.buffer("b0", ScalarType::F32, Access::Read);
    let dst = kb.buffer("b1", ScalarType::F32, Access::Write);
    let valid = kb.buffer("b2", ScalarType::Bool, Access::Read);
    let lane = kb.bind(expr::add(
        expr::mul(
            expr::group_id(radix_kir::ir::Axis::X),
            expr::group_size(radix_kir::ir::Axis::X),
        ),
        expr::thread_id(radix_kir::ir::Axis::X),
    ));
    let is_valid = valid.load(lane.clone());
    kb.if_then(is_valid, |b| {
        let old = prev.load(lane.clone());
        let next = expr::add(old, Expr::f32(10.0));
        b.store(dst.at(lane), next);
    });
    let kernel = kb.finish();
    pb.stage(kernel, Launch::linear(Size::lit(CAP), Size::lit(1)));
    pb.build()
}

fn f32_tensor(values: &[f32]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Float(f64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::F32));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("f32 tensor"),
    ))
}

fn bool_tensor(values: &[bool]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&b| Value::Bool(b)).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::Bool));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("bool tensor"),
    ))
}

fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn make_cpu_kir_dispatcher(
    types: &mut TypeTable,
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    KernelUnit,
    Vec<super::KirClass>,
    MirFunctionId,
) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let fn_id = MirFunctionId(1);
    let make_res = |id: u32, name: &str, role, access, elem_ty| DeviceResource {
        buffer: BufferIdentity {
            id: BufferId(id),
            name: name.to_owned(),
            role,
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerProgram,
        },
        version: BufferVersion {
            version: 1,
            element_ty: elem_ty,
            element_count: CAP,
            shape: Some(vec![CAP]),
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: id,
        },
        access,
    };
    let unit = KernelUnit {
        function: fn_id,
        entry: ENTRY.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![
            make_res(
                0,
                "prev",
                BufferRole::Input,
                MirKernelResourceAccess::Read,
                f32_ty,
            ),
            make_res(
                1,
                "dst",
                BufferRole::Output,
                MirKernelResourceAccess::Write,
                f32_ty,
            ),
            make_res(
                2,
                "valid",
                BufferRole::Input,
                MirKernelResourceAccess::Read,
                bool_ty,
            ),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: CAP, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: CAP, y: 1, z: 1 },
        },
    };

    let kir_program = build_masked_step_kir();
    let target = Target::cranelift();
    let printed = ClifPrinter
        .print(&kir_program, &target)
        .expect("print CPU KIR");
    let (record, chunks) =
        crate::device::cpu_kir::print_cpu_class_from_printed(&kir_program, &target, &printed)
            .expect("compile CPU KIR stage");

    let empty_mir = MirProgram::default();
    let empty_types = TypeTable::new();
    let validation = MirValidationContext::new(&empty_types);
    let validated = ValidatedMir::new(empty_mir, validation).expect("empty validated mir");
    let cpu = std::sync::Arc::new(
        crate::device::cpu_engine::cpu_image(&validated, Vec::new(), Interner::new())
            .expect("cpu image"),
    );
    let mut stages = BTreeMap::new();
    let mut served = BTreeSet::new();
    let stage_entries: Vec<String> = chunks.iter().map(|(e, _)| e.clone()).collect();
    for (stage_entry, mut chunk) in chunks {
        chunk.set_kernel(ENTRY);
        stages.insert(stage_entry, std::sync::Arc::new(chunk));
    }
    served.insert(ENTRY.to_owned());
    cpu.install_kir(crate::device::native_clif::KirTable { stages, served })
        .expect("install KIR table");
    let engine = CpuLaneEngine::shared();
    engine.install(&cpu);

    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        engine,
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Cpu),
        MemoryBudget::new(4 << 20),
    )
    .expect("CPU session");
    let mut kir_owned = BTreeSet::new();
    kir_owned.insert(ENTRY.to_owned());
    let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
        session,
        cpu.artifact(),
        vec![unit.clone()],
        &kir_owned,
        types,
        HashMap::new(),
    )
    .expect("dispatcher");
    let mut units = KirRowUnits::default();
    units.units.insert(
        ENTRY.to_owned(),
        crate::device::kir_target::KirPrinted {
            function: fn_id,
            classes: vec![(record, 0)],
        },
    );
    units.modules = vec![radix_device_core::runtime::ModuleSource::new(
        cpu.artifact(),
        stage_entries,
    )];
    units.cpu_image = Some(cpu);
    dispatcher.borrow_mut().set_kir_units(units);
    let classes = dispatcher
        .borrow()
        .kir
        .get(ENTRY)
        .expect("installed KIR class")
        .as_ref()
        .clone();
    (dispatcher, unit, classes, fn_id)
}

#[test]
fn masked_scalar_field_cpu_kir_lifecycle_reuse_swap_snapshot_and_rejections() {
    let _ = DenseKind::F32;
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_ty = types.primitive(Primitive::Bool);
    let domain = register_masked_grid(&mut types, 300, 301);
    let other_domain = register_masked_grid(&mut types, 302, 303);

    let (dispatcher, unit, classes, fn_id) = make_cpu_kir_dispatcher(&mut types);

    // Admitted zero at pos 0, excluded hole sentinel 999.0 at pos 1, values 20.0 & 30.0 at pos 2,3.
    let buf_a = f32_tensor(&[0.0, 999.0, 20.0, 30.0]);
    let buf_b = f32_tensor(&[-1.0, -2.0, -3.0, -4.0]);
    let mask_tensor = bool_tensor(&[true, false, true, true]);
    let mask_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &domain,
        bool_ty,
        FieldLayout::Compact,
        99,
        1,
        false,
    )
    .expect("mask descriptor");
    let mut full_mask_desc = mask_desc.clone();
    full_mask_desc.shape = vec![CAP];
    full_mask_desc.capacity = CAP;
    full_mask_desc.active_count = CAP;

    let desc_a_v1 = ScalarFieldViewDescriptor::from_domain(
        &types,
        &domain,
        f32_ty,
        FieldLayout::Masked,
        1,
        1,
        true,
    )
    .expect("field A v1");
    let desc_b_v1 = ScalarFieldViewDescriptor::from_domain(
        &types,
        &domain,
        f32_ty,
        FieldLayout::Masked,
        2,
        1,
        true,
    )
    .expect("field B v1");

    // Pre-dispatch shape mismatch (equal capacity [2, 2] vs [4]) is rejected before any upload.
    let wrong_shape_vals: Vec<Value> = vec![Value::Float(0.0); 4];
    let wrong_shape = Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(
            DenseStorage::from_values(wrong_shape_vals, Some(DenseKind::F32)),
            vec![2, 2],
        )
        .expect("wrong shape tensor"),
    ));
    let shape_err = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &desc_a_v1,
                backing: &wrong_shape,
                valid_mask: Some(&[true, false, true, true]),
                require_resident: false,
            },
            Span::default(),
        )
        .expect_err("shape mismatch must reject");
    assert_eq!(shape_err.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().field_transfer_stats().uploads, 0);

    // Pre-dispatch mask disagreement is rejected before any upload.
    let mask_err = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &desc_a_v1,
                backing: &buf_a,
                valid_mask: Some(&[true, true, true, true]),
                require_resident: false,
            },
            Span::default(),
        )
        .expect_err("mask mismatch must reject");
    assert_eq!(mask_err.issue, E_INVALID_ARGS);
    assert_eq!(dispatcher.borrow().field_transfer_stats().uploads, 0);

    // Pre-dispatch missing backing is rejected before any upload.
    let missing_err = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &desc_a_v1,
                backing: &buf_a,
                valid_mask: Some(&[true, false, true, true]),
                require_resident: true,
            },
            Span::default(),
        )
        .expect_err("missing backing must reject");
    assert_eq!(missing_err.issue, E_DEVICE_INVALID_HANDLE);
    assert_eq!(dispatcher.borrow().field_transfer_stats().uploads, 0);

    // Bind mask once and execute hot step 1: dst(B) = masked(prev(A) + 10.0).
    let mask_bound = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &full_mask_desc,
                backing: &mask_tensor,
                valid_mask: None,
                require_resident: false,
            },
            Span::default(),
        )
        .expect("mask bind");
    let shapes = vec![vec![CAP], vec![CAP], vec![CAP]];
    let mask_slot = super::LaunchSlot::Buffer {
        id: mask_bound.handle.id(),
        offset: 0,
        span_bytes: mask_bound.byte_len,
    };

    let outcome1 = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &desc_a_v1,
                    backing: &buf_a,
                    valid_mask: Some(&[true, false, true, true]),
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v1,
                    backing: &buf_b,
                    valid_mask: Some(&[true, false, true, true]),
                    require_resident: false,
                },
            ],
            &[mask_slot.clone()],
            Span::default(),
        )
        .expect("step 1 succeeds");
    assert!(!outcome1.bindings[0].reused_mirror);
    assert!(!outcome1.bindings[1].reused_mirror);
    let desc_a_v2 = outcome1.updated_descriptors[0].clone();
    let desc_b_v2 = outcome1.updated_descriptors[1].clone();
    assert_eq!(desc_a_v2.semantic_version, 2);
    assert_eq!(desc_b_v2.semantic_version, 2);

    // Zero host reads during the hot loop so far!
    let stats_after_step1 = dispatcher.borrow().field_transfer_stats();
    assert_eq!(stats_after_step1.uploads, 3, "A, B, and mask uploaded once");
    assert_eq!(stats_after_step1.downloads, 0, "no host read in hot loop");

    // Stale descriptor (v1 when live stamp is v2) is rejected BEFORE dispatch.
    let stale_err = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &desc_a_v1,
                    backing: &buf_a,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v2,
                    backing: &buf_b,
                    valid_mask: None,
                    require_resident: true,
                },
            ],
            &[mask_slot.clone()],
            Span::default(),
        )
        .expect_err("stale descriptor must reject before dispatch");
    assert_eq!(stale_err.issue, E_INVALID_ARGS);
    assert!(
        stale_err
            .args
            .iter()
            .any(|(k, v)| k == "reason" && v == "stale_field_descriptor")
    );

    // Domain mismatch (equal extent/mask, different space identity) is rejected.
    let mut wrong_domain_desc = desc_a_v2.clone();
    let other_meta = ScalarFieldViewDescriptor::from_domain(
        &types,
        &other_domain,
        f32_ty,
        FieldLayout::Masked,
        1,
        2,
        true,
    )
    .expect("other domain desc");
    wrong_domain_desc.domain_digest = other_meta.domain_digest;
    let domain_err = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &wrong_domain_desc,
                    backing: &buf_a,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v2,
                    backing: &buf_b,
                    valid_mask: None,
                    require_resident: true,
                },
            ],
            &[mask_slot.clone()],
            Span::default(),
        )
        .expect_err("domain mismatch must reject");
    assert_eq!(domain_err.issue, E_INVALID_ARGS);

    // Swap buffers A <-> B in hot loop: zero uploads, zero downloads, both versions bump to 3.
    let (desc_a_v3, desc_b_v3) = dispatcher
        .borrow_mut()
        .swap_field_views(&desc_a_v2, &desc_b_v2, Span::default())
        .expect("buffer swap succeeds");
    assert_eq!(desc_a_v3.semantic_version, 3);
    assert_eq!(desc_b_v3.semantic_version, 3);
    let stats_after_swap = dispatcher.borrow().field_transfer_stats();
    assert_eq!(stats_after_swap.uploads, 3, "swap does not re-upload");
    assert_eq!(stats_after_swap.downloads, 0, "swap does not read back");

    // Step 2 reuses resident mirrors with zero new uploads and zero host reads.
    let outcome2 = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &desc_a_v3,
                    backing: &buf_a,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v3,
                    backing: &buf_b,
                    valid_mask: None,
                    require_resident: true,
                },
            ],
            &[mask_slot.clone()],
            Span::default(),
        )
        .expect("step 2 reuses resident mirrors");
    assert!(outcome2.bindings[0].reused_mirror);
    assert!(outcome2.bindings[1].reused_mirror);
    let desc_a_v4 = outcome2.updated_descriptors[0].clone();
    let desc_b_v4 = outcome2.updated_descriptors[1].clone();
    assert_eq!(desc_a_v4.semantic_version, 4);
    assert_eq!(desc_b_v4.semantic_version, 4);
    let stats_after_step2 = dispatcher.borrow().field_transfer_stats();
    assert_eq!(stats_after_step2.uploads, 3, "no re-uploads in step 2");
    assert_eq!(
        stats_after_step2.downloads, 0,
        "still zero host reads in hot loop"
    );

    // Capture an immutable snapshot of B (v4) BEFORE writing again.
    let snap_b_v4 = dispatcher
        .borrow_mut()
        .snapshot_field_view(&desc_b_v4, Span::default())
        .expect("snapshot B v4");
    assert_eq!(snap_b_v4.semantic_version(), 4);
    assert!(snap_b_v4.is_active_position(0));
    assert!(!snap_b_v4.is_active_position(1));
    let snap_vals = snap_b_v4.as_f32_values().expect("f32 snapshot values");
    // Step 1 wrote [10.0, hole(-2.0), 30.0, 40.0] into original B.
    // Swap made A point to original B, B point to original A.
    // Step 2 wrote A+10.0 into B => [20.0, hole(999.0), 40.0, 50.0].
    assert_eq!(snap_vals[0], 20.0);
    assert_eq!(snap_vals[1], 999.0, "hole position untouched");
    assert_eq!(snap_vals[2], 40.0);
    assert_eq!(snap_vals[3], 50.0);

    // Swap and run step 3 to overwrite B's live backing.
    let (desc_a_v5, desc_b_v5) = dispatcher
        .borrow_mut()
        .swap_field_views(&desc_a_v4, &desc_b_v4, Span::default())
        .expect("swap 2");
    let outcome3 = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &desc_a_v5,
                    backing: &buf_a,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v5,
                    backing: &buf_b,
                    valid_mask: None,
                    require_resident: true,
                },
            ],
            &[mask_slot],
            Span::default(),
        )
        .expect("step 3 succeeds");
    let desc_b_v6 = outcome3.updated_descriptors[1].clone();
    let live_b_v6 = decode_f32_le(
        &dispatcher
            .borrow_mut()
            .read_field_view_bytes(&desc_b_v6, Span::default())
            .expect("read live B v6"),
    );
    assert_eq!(live_b_v6[0], 30.0);
    assert_eq!(live_b_v6[2], 50.0);
    assert_eq!(live_b_v6[3], 60.0);

    // Retained snapshot MUST NOT observe step 3's write!
    assert_eq!(snap_b_v4.as_f32_values().unwrap(), snap_vals);
    assert_eq!(snap_b_v4.semantic_version(), 4);

    // Verify compatible direct tensor expectation (same admitted values).
    assert_eq!(
        [live_b_v6[0], live_b_v6[2], live_b_v6[3]],
        [0.0_f32 + 30.0, 20.0 + 30.0, 30.0 + 30.0]
    );

    // Dropping the resident backing rejects subsequent bind before dispatch.
    dispatcher
        .borrow_mut()
        .drop_field_backing_for_test(desc_b_v6.field_id);
    let dropped_err = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &desc_b_v6,
                backing: &buf_b,
                valid_mask: None,
                require_resident: true,
            },
            Span::default(),
        )
        .expect_err("dropped backing must reject");
    assert_eq!(dropped_err.issue, E_DEVICE_INVALID_HANDLE);

    // Confirm zero semantic version stays rejected by descriptor construction.
    assert_eq!(
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &domain,
            f32_ty,
            FieldLayout::Masked,
            10,
            0,
            true,
        ),
        Err(ScalarFieldViewError::InvalidSemanticVersion)
    );
}
