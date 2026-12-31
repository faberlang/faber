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

fn register_range_space_rt(
    types: &mut TypeTable,
    def_raw: u32,
    axis_raw: u32,
    count: u64,
) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    let u_ty = types.primitive(Primitive::Unsigned);
    let extent = types.intern_index(IndexExpr::Literal(count));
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
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(i128::from(count)),
                    inclusive: false,
                    step: 1,
                },
                extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
        },
    );
    SpaceRef::Named(def)
}

fn register_mapping_space_rt(
    types: &mut TypeTable,
    def_raw: u32,
    domain: SpaceRef,
    codomain: SpaceRef,
) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    types.register_space_mapping(
        def,
        radix_types::space::SpaceMappingSpec {
            type_param_names: Vec::new(),
            domain,
            codomain,
            alias: None,
        },
    );
    SpaceRef::Named(def)
}

fn u8_tensor(values: &[u8]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Int(i64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::U8));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("u8 tensor"),
    ))
}

fn u32_tensor(values: &[u32]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Int(i64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::U32));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("u32 tensor"),
    ))
}

fn u64_tensor(values: &[u64]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::UInt(v)).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::U64));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("u64 tensor"),
    ))
}

fn build_reverse_gather_kir(entry: &str, cell: ScalarType, count: u64) -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new(entry, &target, KernelTier::Default);
    let mut kb = KernelBuilder::new(entry);
    kb.lane_domain();
    let prev = kb.buffer("b0", cell, Access::Read);
    let dst = kb.buffer("b1", cell, Access::Write);
    let lane = kb.bind(expr::add(
        expr::mul(
            expr::group_id(radix_kir::ir::Axis::X),
            expr::group_size(radix_kir::ir::Axis::X),
        ),
        expr::thread_id(radix_kir::ir::Axis::X),
    ));
    let src_idx = expr::sub(expr::lit_u32((count - 1) as u32), lane.clone());
    let gathered = prev.load(src_idx);
    kb.store(dst.at(lane), gathered);
    let kernel = kb.finish();
    pb.stage(kernel, Launch::linear(Size::lit(count), Size::lit(1)));
    pb.build()
}

fn build_board_digit_extract_kir(entry: &str, count: u64) -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new(entry, &target, KernelTier::Default);
    let mut kb = KernelBuilder::new(entry);
    kb.lane_domain();
    let boards = kb.buffer("b0", ScalarType::U8, Access::Read);
    let msb_out = kb.buffer("b1", ScalarType::U8, Access::Write);
    let lsb_out = kb.buffer("b2", ScalarType::U8, Access::Write);
    let lane = kb.bind(expr::add(
        expr::mul(
            expr::group_id(radix_kir::ir::Axis::X),
            expr::group_size(radix_kir::ir::Axis::X),
        ),
        expr::thread_id(radix_kir::ir::Axis::X),
    ));
    let b = kb.bind(boards.load(lane.clone()));
    // LastInputFastest: input 0 is bit 7 (highest digit); input 7 is bit 0 (lowest digit).
    let msb = expr::bit_and(
        expr::shr(b.clone(), expr::lit_int(ScalarType::U8, 7)),
        expr::lit_int(ScalarType::U8, 1),
    );
    let lsb = expr::bit_and(b, expr::lit_int(ScalarType::U8, 1));
    kb.store(msb_out.at(lane.clone()), msb);
    kb.store(lsb_out.at(lane), lsb);
    let kernel = kb.finish();
    pb.stage(kernel, Launch::linear(Size::lit(count), Size::lit(1)));
    pb.build()
}

fn make_mapping_dispatcher(
    types: &mut TypeTable,
    entry: &str,
    kir_program: &Program,
    resource_elems: &[MirType],
    resource_access: &[MirKernelResourceAccess],
    count: u64,
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    KernelUnit,
    Vec<super::KirClass>,
    MirFunctionId,
    String,
) {
    assert_eq!(resource_elems.len(), resource_access.len());
    let fn_id = MirFunctionId(1);
    let resources: Vec<DeviceResource> = resource_elems
        .iter()
        .zip(resource_access.iter())
        .enumerate()
        .map(|(i, (&elem_ty, &access))| {
            let id = i as u32;
            let role = if access == MirKernelResourceAccess::Read {
                BufferRole::Input
            } else {
                BufferRole::Output
            };
            DeviceResource {
                buffer: BufferIdentity {
                    id: BufferId(id),
                    name: format!("b{id}"),
                    role,
                    storage: MirTensorStorageLayout::DeviceHandle,
                    lifetime: BufferLifetime::PerProgram,
                },
                version: BufferVersion {
                    version: 1,
                    element_ty: elem_ty,
                    element_count: count,
                    shape: Some(vec![count]),
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: id,
                },
                access,
            }
        })
        .collect();
    let unit = KernelUnit {
        function: fn_id,
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources,
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: count,
                y: 1,
                z: 1,
            },
            workgroup_count: MirKernelWorkgroupCount {
                x: count,
                y: 1,
                z: 1,
            },
        },
    };
    let target = Target::cranelift();
    let printed = ClifPrinter
        .print(kir_program, &target)
        .expect("print CPU KIR mapping program");
    let clif_text = match &printed.artifact {
        radix_kir::printer::Artifact::Text(t) => t.clone(),
        _ => String::new(),
    };
    let (record, chunks) =
        crate::device::cpu_kir::print_cpu_class_from_printed(kir_program, &target, &printed)
            .expect("compile CPU KIR mapping stage");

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
        chunk.set_kernel(entry);
        stages.insert(stage_entry, std::sync::Arc::new(chunk));
    }
    served.insert(entry.to_owned());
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
    kir_owned.insert(entry.to_owned());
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
        entry.to_owned(),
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
        .get(entry)
        .expect("installed KIR class")
        .as_ref()
        .clone();
    (dispatcher, unit, classes, fn_id, clif_text)
}

#[test]
fn mapping_point_all_256_boards_round_trip_gather_swap_and_highest_digit_on_cpu_kir() {
    use radix_types::space_count::SpaceCount;
    use radix_types::space_mapping_device::MappingSource;
    use radix_types::space_mapping_point::output_ordinal;

    const BOARDS: u64 = 256;
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u8_mir = MirType::semantic(u8_ty);

    let lane_dom = register_range_space_rt(&mut types, 500, 501, BOARDS);
    let bit = register_range_space_rt(&mut types, 502, 503, 2);
    let cell8 = register_range_space_rt(&mut types, 504, 505, 8);
    let board_space = register_mapping_space_rt(&mut types, 506, cell8, bit);
    let board_pt = types.point(board_space);

    let desc_a_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        101,
        1,
        true,
    )
    .expect("Board field A v1");
    let desc_b_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane_dom,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        102,
        1,
        true,
    )
    .expect("Board field B v1");

    let all_256: Vec<u8> = (0u8..=255).collect();
    let zeros_256 = vec![0u8; 256];
    let buf_a = u8_tensor(&all_256);
    let buf_b = u8_tensor(&zeros_256);

    // Inspect emitted KIR & CLIF load/store widths for u8 carrier.
    let gather_kir = build_reverse_gather_kir("board_gather", ScalarType::U8, BOARDS);
    let kir_dump = radix_kir::dump::dump(&gather_kir);
    eprintln!("=== KIR DUMP (U8 Board) ===\n{kir_dump}");
    assert!(
        kir_dump.contains("b0: u8"),
        "KIR dump missing u8 read buffer:\n{kir_dump}"
    );
    assert!(
        kir_dump.contains("b1: u8"),
        "KIR dump missing u8 write buffer:\n{kir_dump}"
    );
    assert!(
        kir_dump.contains("load(global:b0["),
        "KIR dump missing load:\n{kir_dump}"
    );
    assert!(
        kir_dump.contains("store global:b1["),
        "KIR dump missing store:\n{kir_dump}"
    );

    let (dispatcher, unit, classes, fn_id, clif_text) = make_mapping_dispatcher(
        &mut types,
        "board_gather",
        &gather_kir,
        &[u8_mir, u8_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        BOARDS,
    );
    eprintln!(
        "=== CLIF LOAD/STORE (U8 Board) ===\n{}",
        clif_text
            .lines()
            .filter(|l| l.contains("load.") || l.contains("store."))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        clif_text.contains("load.i8"),
        "CLIF missing 8-bit load:\n{clif_text}"
    );
    assert!(
        clif_text.contains("ireduce.i8") && clif_text.contains("store "),
        "CLIF missing 8-bit store:\n{clif_text}"
    );
    assert!(
        !clif_text.contains("load.i16"),
        "unexpected 16-bit load:\n{clif_text}"
    );

    let shapes = vec![vec![BOARDS], vec![BOARDS]];
    // Step 1: gather next[lane] = prev[255 - lane] across all 256 boards.
    let out1 = dispatcher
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
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &desc_b_v1,
                    backing: &buf_b,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("gather step 1 succeeds");
    assert_eq!(dispatcher.borrow().field_transfer_stats().downloads, 0);
    let desc_a_v2 = out1.updated_descriptors[0].clone();
    let desc_b_v2 = out1.updated_descriptors[1].clone();

    // Capture snapshot after step 1 (exact reversed boards 255..=0).
    let snap_step1 = dispatcher
        .borrow_mut()
        .snapshot_field_view(&desc_b_v2, Span::default())
        .expect("snapshot after step 1");
    let reversed_expected: Vec<u8> = (0u8..=255).rev().collect();
    assert_eq!(snap_step1.as_u8_values().unwrap(), reversed_expected);

    // Swap A <-> B (zero upload, zero download) and run step 2 to round-trip back to 0..=255.
    let (desc_a_v3, desc_b_v3) = dispatcher
        .borrow_mut()
        .swap_field_views(&desc_a_v2, &desc_b_v2, Span::default())
        .expect("swap A <-> B succeeds");
    let out2 = dispatcher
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
            &[],
            Span::default(),
        )
        .expect("gather step 2 reuses resident mirrors");
    assert!(out2.bindings[0].reused_mirror);
    assert!(out2.bindings[1].reused_mirror);
    let desc_b_v4 = out2.updated_descriptors[1].clone();
    let round_tripped = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&desc_b_v4, Span::default())
        .expect("read round-tripped 256 boards");
    assert_eq!(round_tripped, all_256);
    // Snapshot from step 1 remains untouched.
    assert_eq!(snap_step1.as_u8_values().unwrap(), reversed_expected);

    // Verify highest digit (input 0 -> bit 7) and lowest digit (input 7 -> bit 0)
    // across all 256 boards on CPU KIR vs radix_types::space_mapping_point::output_ordinal.
    let digits_kir = build_board_digit_extract_kir("board_digits", BOARDS);
    let (d_disp, d_unit, d_classes, d_fn, d_clif) = make_mapping_dispatcher(
        &mut types,
        "board_digits",
        &digits_kir,
        &[u8_mir, u8_mir, u8_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
            MirKernelResourceAccess::Write,
        ],
        BOARDS,
    );
    assert!(
        d_clif.contains("load.i8"),
        "digits CLIF missing load.i8:\n{d_clif}"
    );
    assert!(
        d_clif.contains("ireduce.i8") && d_clif.contains("store "),
        "digits CLIF missing 8-bit store:\n{d_clif}"
    );
    let msb_buf = u8_tensor(&zeros_256);
    let lsb_buf = u8_tensor(&zeros_256);
    let ro_boards = desc_a_v1.as_snapshot();
    let msb_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &lane_dom,
        u8_ty,
        FieldLayout::Compact,
        103,
        1,
        true,
    )
    .expect("msb desc");
    let lsb_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &lane_dom,
        u8_ty,
        FieldLayout::Compact,
        104,
        1,
        true,
    )
    .expect("lsb desc");
    let d_out = d_disp
        .borrow_mut()
        .dispatch_field_kir(
            d_fn,
            &d_unit,
            &d_classes,
            &[vec![BOARDS], vec![BOARDS], vec![BOARDS]],
            &[
                FieldLaunchArg {
                    descriptor: &ro_boards,
                    backing: &buf_a,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &msb_desc,
                    backing: &msb_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &lsb_desc,
                    backing: &lsb_buf,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("board digit extraction succeeds");
    let actual_msb = d_disp
        .borrow_mut()
        .read_field_view_bytes(&d_out.updated_descriptors[1], Span::default())
        .expect("read msb");
    let actual_lsb = d_disp
        .borrow_mut()
        .read_field_view_bytes(&d_out.updated_descriptors[2], Span::default())
        .expect("read lsb");
    for board in 0u64..256 {
        let exp_msb = output_ordinal(
            &SpaceCount::from(8u128),
            &SpaceCount::from(2u128),
            &SpaceCount::from(u128::from(board)),
            &SpaceCount::from(0u128),
        )
        .unwrap()
        .to_u128()
        .unwrap() as u8;
        let exp_lsb = output_ordinal(
            &SpaceCount::from(8u128),
            &SpaceCount::from(2u128),
            &SpaceCount::from(u128::from(board)),
            &SpaceCount::from(7u128),
        )
        .unwrap()
        .to_u128()
        .unwrap() as u8;
        assert_eq!(
            actual_msb[board as usize], exp_msb,
            "highest digit mismatch at board {board}"
        );
        assert_eq!(
            actual_lsb[board as usize], exp_lsb,
            "lowest digit mismatch at board {board}"
        );
    }
    // Spot-check bit 7 vs bit 0 explicitly (LastInputFastest).
    assert_eq!((actual_msb[128], actual_lsb[128]), (1, 0));
    assert_eq!((actual_msb[1], actual_lsb[1]), (0, 1));
}

#[test]
fn mapping_point_rejections_and_u32_u64_widths_on_cpu_kir() {
    use radix_types::space_mapping_device::MappingSource;

    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let u8_mir = MirType::semantic(u8_ty);
    let u32_mir = MirType::semantic(u32_ty);
    let u64_mir = MirType::semantic(u64_ty);

    let lane4 = register_range_space_rt(&mut types, 600, 601, 4);
    let bit = register_range_space_rt(&mut types, 602, 603, 2);
    let trit = register_range_space_rt(&mut types, 604, 605, 3);
    let cell3 = register_range_space_rt(&mut types, 606, 607, 3);
    let cell8 = register_range_space_rt(&mut types, 608, 609, 8);
    let cell9 = register_range_space_rt(&mut types, 610, 611, 9);
    let cell40 = register_range_space_rt(&mut types, 612, 613, 40);

    let tri_space = register_mapping_space_rt(&mut types, 620, cell3, trit);
    let board_space = register_mapping_space_rt(&mut types, 621, cell8, bit.clone());
    let nine_space = register_mapping_space_rt(&mut types, 622, cell9, bit.clone());
    let forty_space = register_mapping_space_rt(&mut types, 623, cell40, bit);

    let tri_pt = types.point(tri_space);
    let board_pt = types.point(board_space);
    let nine_pt = types.point(nine_space);
    let forty_pt = types.point(forty_space);

    let tri_a_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        tri_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        201,
        1,
        true,
    )
    .unwrap();
    let tri_b_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        tri_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        202,
        1,
        true,
    )
    .unwrap();
    let board_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        201,
        1,
        true,
    )
    .unwrap();

    // U8 TriMap execution + rejections.
    let u8_kir = build_reverse_gather_kir("tri_gather", ScalarType::U8, 4);
    let (disp, unit, classes, fn_id, _) = make_mapping_dispatcher(
        &mut types,
        "tri_gather",
        &u8_kir,
        &[u8_mir, u8_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        4,
    );
    let shapes = vec![vec![4], vec![4]];

    // 1. Noncanonical ordinal (27 >= 27) rejected BEFORE any upload!
    let bad_tri = u8_tensor(&[0, 12, 26, 27]);
    let good_dst = u8_tensor(&[0, 0, 0, 0]);
    let err = disp
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &tri_a_v1,
                    backing: &bad_tri,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &tri_b_v1,
                    backing: &good_dst,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect_err("noncanonical TriMap ordinal must fail");
    assert_eq!(err.issue, E_INVALID_ARGS);
    assert!(
        err.args
            .iter()
            .any(|(k, v)| k == "reason" && v == "noncanonical_mapping_payload")
    );
    assert_eq!(disp.borrow().field_transfer_stats().uploads, 0);

    // 2. Carrier width mismatch (u32 tensor backing for u8 mapping field) rejected.
    let wrong_width_buf = u32_tensor(&[0, 1, 2, 3]);
    let width_err = disp
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &tri_a_v1,
                backing: &wrong_width_buf,
                valid_mask: None,
                require_resident: false,
            },
            Span::default(),
        )
        .expect_err("mismatched carrier backing must fail");
    assert_eq!(width_err.issue, E_INVALID_ARGS);
    assert!(
        width_err
            .args
            .iter()
            .any(|(k, v)| k == "reason" && v == "field_element_mismatch")
    );

    // 3. Valid TriMap binds and executes.
    let good_tri = u8_tensor(&[0, 5, 13, 26]);
    let out = disp
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &tri_a_v1,
                    backing: &good_tri,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &tri_b_v1,
                    backing: &good_dst,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("canonical TriMap executes");
    let tri_a_v2 = out.updated_descriptors[0].clone();
    let tri_b_v2 = out.updated_descriptors[1].clone();
    assert_eq!(
        disp.borrow_mut()
            .read_field_view_bytes(&tri_b_v2, Span::default())
            .unwrap(),
        vec![26, 13, 5, 0]
    );

    // 4. Stale version rejected before dispatch.
    let stale_err = disp
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &tri_a_v1,
                    backing: &good_tri,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &tri_b_v2,
                    backing: &good_dst,
                    valid_mask: None,
                    require_resident: true,
                },
            ],
            &[],
            Span::default(),
        )
        .expect_err("stale TriMap descriptor must fail");
    assert!(
        stale_err
            .args
            .iter()
            .any(|(k, v)| k == "reason" && v == "stale_field_descriptor")
    );

    // 5. Wrong payload digest (Board descriptor on resident TriMap slot) rejected.
    let mut board_v2 = board_desc;
    board_v2.semantic_version = 2;
    let payload_err = disp
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &board_v2,
                backing: &good_tri,
                valid_mask: None,
                require_resident: true,
            },
            Span::default(),
        )
        .expect_err("wrong payload contract must fail");
    assert!(payload_err.args.iter().any(
        |(k, v)| k == "reason" && v == "field_domain_mismatch" || v == "field_payload_mismatch"
    ));

    // Swap between TriMap and Board (same u8 carrier & shape!) must fail cleanly.
    let mut board_other = board_v2.clone();
    board_other.field_id = 203;
    board_other.semantic_version = 1;
    let board_buf = u8_tensor(&[1, 2, 3, 4]);
    let _ = disp
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &board_other,
                backing: &board_buf,
                valid_mask: None,
                require_resident: false,
            },
            Span::default(),
        )
        .expect("bind distinct Board field");
    let swap_err = disp
        .borrow_mut()
        .swap_field_views(&tri_a_v2, &board_other, Span::default())
        .expect_err("swap between incompatible mapping payloads must fail");
    assert_eq!(swap_err.issue, E_INVALID_ARGS);

    // 6. Phase 1 VersionOverflow rejects before launch without advancing the other field's stamp.
    let mut max_desc = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        tri_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        299,
        u64::MAX,
        true,
    )
    .unwrap();
    let max_buf = u8_tensor(&[0, 1, 2, 3]);
    let ov_err = disp
        .borrow_mut()
        .dispatch_field_kir(
            fn_id,
            &unit,
            &classes,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &tri_a_v2,
                    backing: &good_tri,
                    valid_mask: None,
                    require_resident: true,
                },
                FieldLaunchArg {
                    descriptor: &max_desc,
                    backing: &max_buf,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect_err("version overflow must reject in Phase 1");
    assert!(
        ov_err
            .args
            .iter()
            .any(|(k, v)| k == "reason" && v == "field_version_overflow")
    );
    // Confirm tri_a_v2 was NOT advanced!
    assert!(
        disp.borrow_mut()
            .bind_field_view(
                &FieldLaunchArg {
                    descriptor: &tri_a_v2,
                    backing: &good_tri,
                    valid_mask: None,
                    require_resident: true,
                },
                Span::default(),
            )
            .is_ok()
    );
    max_desc.writable = false;

    // 7. U32 carrier (9-bit mapping, limit 512) round-trip + exact load.i32/store.i32 inspection.
    let u32_kir = build_reverse_gather_kir("nine_gather", ScalarType::U32, 4);
    let u32_dump = radix_kir::dump::dump(&u32_kir);
    assert!(
        u32_dump.contains("b0: u32"),
        "KIR dump missing u32:\n{u32_dump}"
    );
    assert!(
        u32_dump.contains("b1: u32"),
        "KIR dump missing u32:\n{u32_dump}"
    );
    let (d32, u32_unit, c32, f32_id, clif32) = make_mapping_dispatcher(
        &mut types,
        "nine_gather",
        &u32_kir,
        &[u32_mir, u32_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        4,
    );
    assert!(
        clif32.contains("load.i32"),
        "CLIF missing 32-bit load:\n{clif32}"
    );
    assert!(
        clif32.contains("ireduce.i32") && clif32.contains("store "),
        "CLIF missing 32-bit store:\n{clif32}"
    );
    eprintln!(
        "=== CLIF LOAD/STORE (U32 NineBit) ===\n{}",
        clif32
            .lines()
            .filter(|l| l.contains("load.") || l.contains("store."))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let nine_a = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        nine_pt,
        Some(u32_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        301,
        1,
        true,
    )
    .unwrap();
    let nine_b = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        nine_pt,
        Some(u32_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        302,
        1,
        true,
    )
    .unwrap();
    let bad_nine = u32_tensor(&[0, 1, 511, 512]);
    let zero_u32 = u32_tensor(&[0, 0, 0, 0]);
    assert!(
        d32.borrow_mut()
            .bind_field_view(
                &FieldLaunchArg {
                    descriptor: &nine_a,
                    backing: &bad_nine,
                    valid_mask: None,
                    require_resident: false,
                },
                Span::default(),
            )
            .is_err()
    );
    let good_nine = u32_tensor(&[0, 128, 256, 511]);
    let o32 = d32
        .borrow_mut()
        .dispatch_field_kir(
            f32_id,
            &u32_unit,
            &c32,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &nine_a,
                    backing: &good_nine,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &nine_b,
                    backing: &zero_u32,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("u32 9-bit mapping executes");
    let snap32 = d32
        .borrow_mut()
        .snapshot_field_view(&o32.updated_descriptors[1], Span::default())
        .unwrap();
    assert_eq!(snap32.as_u32_values().unwrap(), vec![511, 256, 128, 0]);

    // 8. U64 carrier (40-bit mapping, limit 1<<40) round-trip + exact load.i64/store.i64 inspection.
    let u64_kir = build_reverse_gather_kir("forty_gather", ScalarType::U64, 4);
    let u64_dump = radix_kir::dump::dump(&u64_kir);
    assert!(
        u64_dump.contains("b0: u64"),
        "KIR dump missing u64:\n{u64_dump}"
    );
    assert!(
        u64_dump.contains("b1: u64"),
        "KIR dump missing u64:\n{u64_dump}"
    );
    let (d64, u64_unit, c64, f64_id, clif64) = make_mapping_dispatcher(
        &mut types,
        "forty_gather",
        &u64_kir,
        &[u64_mir, u64_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        4,
    );
    assert!(
        clif64.contains("load.i64"),
        "CLIF missing 64-bit load:\n{clif64}"
    );
    assert!(
        clif64.contains("store "),
        "CLIF missing 64-bit store:\n{clif64}"
    );
    eprintln!(
        "=== CLIF LOAD/STORE (U64 FortyBit) ===\n{}",
        clif64
            .lines()
            .filter(|l| l.contains("load.") || l.contains("store."))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let forty_a = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        forty_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        401,
        1,
        true,
    )
    .unwrap();
    let forty_b = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &lane4,
        forty_pt,
        Some(u64_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        402,
        1,
        true,
    )
    .unwrap();
    let bad_forty = u64_tensor(&[0, 1, (1_u64 << 40) - 1, 1_u64 << 40]);
    let zero_u64 = u64_tensor(&[0, 0, 0, 0]);
    assert!(
        d64.borrow_mut()
            .bind_field_view(
                &FieldLaunchArg {
                    descriptor: &forty_a,
                    backing: &bad_forty,
                    valid_mask: None,
                    require_resident: false,
                },
                Span::default(),
            )
            .is_err()
    );
    let good_forty = u64_tensor(&[0, 1_u64 << 31, 1_u64 << 39, (1_u64 << 40) - 1]);
    let o64 = d64
        .borrow_mut()
        .dispatch_field_kir(
            f64_id,
            &u64_unit,
            &c64,
            &shapes,
            &[
                FieldLaunchArg {
                    descriptor: &forty_a,
                    backing: &good_forty,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &forty_b,
                    backing: &zero_u64,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("u64 40-bit mapping executes");
    let snap64 = d64
        .borrow_mut()
        .snapshot_field_view(&o64.updated_descriptors[1], Span::default())
        .unwrap();
    assert_eq!(
        snap64.as_u64_values().unwrap(),
        vec![(1_u64 << 40) - 1, 1_u64 << 39, 1_u64 << 31, 0]
    );
}
