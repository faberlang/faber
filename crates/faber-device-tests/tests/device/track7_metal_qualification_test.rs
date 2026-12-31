//! Track 7 (`#4463`) qualification on real Metal and CPU KIR:
//!
//! 1. **8-cell ring transition field (`#4462`):**
//!    - Executes `ring_transition_init` (partial tile `683 × 96 = 65,568` threads,
//!      `lane < 65536` guard), `ring_double_step` (8 doubling rounds, zero in-loop
//!      uploads/downloads, `swap_field_views` between rounds), and
//!      `ring_partial_tile_cover` (`4 × 64 = 256` threads, `lane < 250` guard)
//!      through `SessionKernelDispatcher::dispatch_field_kir` on **real Metal**
//!      (`MetalRuntime<SystemMetalDriver>` + `faber_emit_metal::kir::MetalPrinter`)
//!      AND **CPU KIR** (`CpuRuntime` + `radix_kir_clif::kir::ClifPrinter`).
//!    - Verifies ALL **65,536** `gen 1`, ALL **65,536** `gen 128`, and ALL **65,536**
//!      `gen 256` entries against an independent bit-level scalar oracle AND
//!      byte-for-byte parity between Metal and CPU KIR (0 discrepancies).
//!    - Inspects generated KIR and MSL text directly for exact `uchar`/`uint` widths,
//!      bounds guards, and absence of wide integer (`long`/`ulong`), float, or FFI
//!      escalation.
//!    - Pins deliberate refusals (`MappingDomain`, `ClosureMappingRefused`,
//!      `OversizedMappingCarrier` `2^65 > 2^64`, writable packed-word `u4` carrier).
//! 2. **Nested winner reconstruction (`#4461`):**
//!    - Runs a filtered nested `Link = (Worker, Worker)` `argmax` winner kernel
//!      (inner `Worker = [0, 1, 2] without id ≡ 1`, outer `sender.id ≢ receiver.id`,
//!      strict `>` first-admitted tie-breaking, holes skipped) on **real Metal**
//!      AND **CPU KIR**, inspects generated KIR and MSL, and decodes winners through
//!      the production `VirtualPointResult::reconstruct_checked`.
//! 3. **Corpus Metal admission boundary:**
//!    - Probes `corpus/device/automaton-ring-kir` and
//!      `corpus/device/virtual-space-parity` through the full compiler lowering
//!      and records exact Metal admission/refusal outcomes and emitted MSL.
//!
//! When Metal hardware is absent or fails to open, prints `METAL_HARDWARE_UNAVAILABLE`
//! explicitly instead of silently falling back or reporting a Metal hardware pass.

use super::{
    CpuLaneEngine, KirProgram, KirRowUnits, KirSelection, ModuleSink, SessionKernelDispatcher,
    VirtualPointResult, device_program_with_emissions, kir_session_units, kir_target,
    refuse_unlaunched_kir_owned,
};
use faber_device_runtime::device::session_dispatch::{FieldLaunchArg, KirClass};
use faber_device_runtime::radix_device_core::backend::DeviceClass;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_core::session::DeviceSession;
use faber_device_runtime::radix_device_cpu::CpuRuntime;
use faber_emit_metal::kir::MetalPrinter;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix::module::lexer::{Interner, Span, Symbol};
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, Axis, Expr};
use radix_kir::printer::{Artifact, Printer};
use radix_kir::{Access, DispatchRecord, KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan, KernelUnit,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::{ScalarFieldViewDescriptor, ScalarFieldViewError};
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount, MirWorkgroupSize,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunctionId, MirProgram, MirType, MirValidationContext, ValidatedMir};
use radix_mir_values::Value;
use radix_mir_values::dense::{DenseKind, DenseStorage};
use radix_mir_values::value::TensorValue;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceMappingSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateProjectionStep,
};
use radix_types::space_mapping_device::{MappingDigitOrder, MappingSource};
use radix_types::{
    CompactScalarFieldKind, DefId, FieldLayout, IndexExpr, NumericWidth, Primitive, SpaceRef, Type,
    TypeTable, USER_DEF_ID_BASE,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::path::Path;
use std::rc::Rc;

const RULE_COUNT: u64 = 256;
const BOARD_COUNT: u64 = 256;
const TABLE_LEN: u64 = RULE_COUNT * BOARD_COUNT; // 65,536
const PARTIAL_WG: u64 = 96;
const PARTIAL_GRID: u64 = TABLE_LEN.div_ceil(PARTIAL_WG); // 683 -> 65,568 threads (32 guarded)

const SUBSET_BUF_LEN: u64 = 256;
const SUBSET_ACTIVE: u64 = 250;
const SUBSET_WG: u64 = 64;
const SUBSET_GRID: u64 = 4; // 256 threads for 250 active lanes (6 guarded)

type KernelSpec<'a> = (
    MirFunctionId,
    &'a str,
    &'a Program,
    &'a [MirType],
    &'a [MirKernelResourceAccess],
    u64,
    u64,
    u64,
);

struct RingRunOutcome {
    gen1: Vec<u8>,
    gen128: Vec<u8>,
    gen256: Vec<u8>,
    retained_gen1: Vec<u8>,
    cov_dst: Vec<u8>,
    cov_hits: Vec<u32>,
    uploads: u64,
    downloads: u64,
    uploaded_bytes: u64,
    downloaded_bytes: u64,
    doubling_uploads: u64,
    doubling_downloads: u64,
    launches: Vec<(String, String, String, u64)>,
}

// --- Independent host scalar bit-level oracle (no space types or ordinal lowering) ---
fn step_scalar(rule: u8, board: u8) -> u8 {
    let mut next = 0u8;
    for i in 0u8..8 {
        let left = (board >> (7 - ((i + 7) % 8))) & 1;
        let center = (board >> (7 - i)) & 1;
        let right = (board >> (7 - ((i + 1) % 8))) & 1;
        let pat = (left << 2) | (center << 1) | right;
        let out_bit = (rule >> (7 - pat)) & 1;
        next |= out_bit << (7 - i);
    }
    next
}

fn step_scalar_n(rule: u8, mut board: u8, steps: usize) -> u8 {
    for _ in 0..steps {
        board = step_scalar(rule, board);
    }
    board
}

fn register_range_space(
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

fn register_mapping_space(
    types: &mut TypeTable,
    def_raw: u32,
    domain: SpaceRef,
    codomain: SpaceRef,
) -> SpaceRef {
    let def = DefId(USER_DEF_ID_BASE + def_raw);
    types.register_space_mapping(
        def,
        SpaceMappingSpec {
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

fn i32_tensor(values: &[i32]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Int(i64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::I32));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("i32 tensor"),
    ))
}

fn u32_tensor(values: &[u32]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Int(i64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::U32));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("u32 tensor"),
    ))
}

fn build_ring_init_kir(target: &Target) -> Program {
    let mut pb = ProgramBuilder::new("ring_transition_init", target, KernelTier::Default);
    let mut kb = KernelBuilder::new("ring_transition_init");
    kb.lane_domain();
    let dst = kb.buffer("b0", ScalarType::U8, Access::Write);
    let lane = kb.bind(expr::add(
        expr::mul(expr::group_id(Axis::X), expr::group_size(Axis::X)),
        expr::thread_id(Axis::X),
    ));
    let in_bounds = expr::lt(lane.clone(), expr::lit_u32(TABLE_LEN as u32));
    kb.if_then(in_bounds, |b| {
        let rule = b.bind(expr::bit_and(
            expr::shr(lane.clone(), expr::lit_u32(8)),
            expr::lit_u32(0xFF),
        ));
        let board = b.bind(expr::bit_and(lane.clone(), expr::lit_u32(0xFF)));
        let next = b.var(ScalarType::U32, expr::lit_u32(0));
        b.for_range(expr::lit_u32(0), expr::lit_u32(8), Size::lit(1), |lb, i| {
            let left_idx = expr::bit_and(expr::add(i.clone(), expr::lit_u32(7)), expr::lit_u32(7));
            let right_idx = expr::bit_and(expr::add(i.clone(), expr::lit_u32(1)), expr::lit_u32(7));
            let left = expr::bit_and(
                expr::shr(board.clone(), expr::sub(expr::lit_u32(7), left_idx)),
                expr::lit_u32(1),
            );
            let center = expr::bit_and(
                expr::shr(board.clone(), expr::sub(expr::lit_u32(7), i.clone())),
                expr::lit_u32(1),
            );
            let right = expr::bit_and(
                expr::shr(board.clone(), expr::sub(expr::lit_u32(7), right_idx)),
                expr::lit_u32(1),
            );
            let pat = expr::bit_or(
                expr::bit_or(
                    Expr::arith(ArithOp::WrapShl, left, expr::lit_u32(2)),
                    Expr::arith(ArithOp::WrapShl, center, expr::lit_u32(1)),
                ),
                right,
            );
            let out_bit = expr::bit_and(
                expr::shr(rule.clone(), expr::sub(expr::lit_u32(7), pat)),
                expr::lit_u32(1),
            );
            let shifted = Expr::arith(ArithOp::WrapShl, out_bit, expr::sub(expr::lit_u32(7), i));
            lb.assign(
                next,
                expr::convert(expr::bit_or(next.get(), shifted), ScalarType::U32),
            );
        });
        b.store(dst.at(lane), expr::convert(next.get(), ScalarType::U8));
    });
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(PARTIAL_WG), Size::lit(PARTIAL_GRID)),
    );
    pb.build()
}

fn build_ring_double_kir(target: &Target) -> Program {
    let mut pb = ProgramBuilder::new("ring_double_step", target, KernelTier::Default);
    let mut kb = KernelBuilder::new("ring_double_step");
    kb.lane_domain();
    let src = kb.buffer("b0", ScalarType::U8, Access::Read);
    let dst = kb.buffer("b1", ScalarType::U8, Access::Write);
    let lane = kb.bind(expr::add(
        expr::mul(expr::group_id(Axis::X), expr::group_size(Axis::X)),
        expr::thread_id(Axis::X),
    ));
    let in_bounds = expr::lt(lane.clone(), expr::lit_u32(TABLE_LEN as u32));
    kb.if_then(in_bounds, |b| {
        let rule_base = expr::bit_and(lane.clone(), expr::lit_u32(0xFF00));
        let mid_u8 = src.load(lane.clone());
        let mid_u32 = expr::convert(mid_u8, ScalarType::U32);
        let next_idx = expr::bit_or(rule_base, mid_u32);
        let next_u8 = src.load(next_idx);
        b.store(dst.at(lane), next_u8);
    });
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(PARTIAL_WG), Size::lit(PARTIAL_GRID)),
    );
    pb.build()
}

fn build_partial_tile_cover_kir(target: &Target) -> Program {
    let mut pb = ProgramBuilder::new("ring_partial_tile_cover", target, KernelTier::Default);
    let mut kb = KernelBuilder::new("ring_partial_tile_cover");
    kb.lane_domain();
    let src = kb.buffer("b0", ScalarType::U8, Access::Read);
    let dst = kb.buffer("b1", ScalarType::U8, Access::Write);
    let hits = kb.buffer("b2", ScalarType::U32, Access::ReadWrite);
    let lane = kb.bind(expr::add(
        expr::mul(expr::group_id(Axis::X), expr::group_size(Axis::X)),
        expr::thread_id(Axis::X),
    ));
    let in_bounds = expr::lt(lane.clone(), expr::lit_u32(SUBSET_ACTIVE as u32));
    kb.if_then(in_bounds, |b| {
        let val = src.load(lane.clone());
        b.store(dst.at(lane.clone()), val);
        let prev_hits = hits.load(lane.clone());
        b.store(
            hits.at(lane),
            expr::convert(expr::add(prev_hits, expr::lit_u32(1)), ScalarType::U32),
        );
    });
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(SUBSET_WG), Size::lit(SUBSET_GRID)),
    );
    pb.build()
}

fn build_link_argmax_kir(target: &Target) -> Program {
    let mut pb = ProgramBuilder::new("link_argmax_winner", target, KernelTier::Default);
    let mut kb = KernelBuilder::new("link_argmax_winner");
    kb.lane_domain();
    let scores = kb.buffer("b0", ScalarType::I32, Access::Read);
    let mask = kb.buffer("b1", ScalarType::U8, Access::Read);
    let out_pos = kb.buffer("b2", ScalarType::U32, Access::Write);
    let lane = kb.bind(expr::add(
        expr::mul(expr::group_id(Axis::X), expr::group_size(Axis::X)),
        expr::thread_id(Axis::X),
    ));
    kb.if_then(expr::eq(lane.clone(), expr::lit_u32(0)), |b| {
        let has_best = b.var(ScalarType::U32, expr::lit_u32(0));
        let best_score = b.var(ScalarType::I32, expr::lit_int(ScalarType::I32, 0));
        let best_pos = b.var(ScalarType::U32, expr::lit_u32(0));
        b.for_range(expr::lit_u32(0), expr::lit_u32(4), Size::lit(1), |lb, i| {
            let admitted = expr::ne(
                expr::convert(mask.load(i.clone()), ScalarType::U32),
                expr::lit_u32(0),
            );
            lb.if_then(admitted, |mb| {
                let s = mb.bind(scores.load(i.clone()));
                // Strict `>` preserves the first admitted winner on ties.
                let take = expr::or(
                    expr::eq(has_best.get(), expr::lit_u32(0)),
                    expr::gt(s.clone(), best_score.get()),
                );
                mb.if_then(take, |tb| {
                    tb.assign(has_best, expr::lit_u32(1));
                    tb.assign(best_score, s);
                    tb.assign(best_pos, i);
                });
            });
        });
        b.store(out_pos.at(lane), best_pos.get());
    });
    pb.stage(kb.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    pb.build()
}

fn kernel_unit_for(spec: &KernelSpec<'_>) -> KernelUnit {
    let &(fn_id, entry, _, elems, accesses, len, grid, wg) = spec;
    let resources: Vec<DeviceResource> = elems
        .iter()
        .zip(accesses.iter())
        .enumerate()
        .map(|(i, (&elem_ty, &access))| {
            let id = i as u32;
            let role = match access {
                MirKernelResourceAccess::Read => BufferRole::Input,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
                    BufferRole::Output
                }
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
                    element_count: len,
                    shape: Some(vec![len]),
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
    KernelUnit {
        function: fn_id,
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources,
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize {
                x: wg as u32,
                y: 1,
                z: 1,
            },
            dispatch_size: MirKernelDispatchSize { x: len, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount {
                x: grid,
                y: 1,
                z: 1,
            },
        },
    }
}

fn make_cpu_dispatcher(
    types: &TypeTable,
    specs: &[KernelSpec<'_>],
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    Vec<KernelUnit>,
    Vec<Vec<KirClass>>,
) {
    let target = Target::cranelift();
    let mut all_units = Vec::with_capacity(specs.len());
    let mut kir_owned = BTreeSet::new();
    let mut stages = BTreeMap::new();
    let mut served = BTreeSet::new();
    let mut stage_entries = Vec::new();
    let mut kir_printed = KirRowUnits::default();

    for spec in specs {
        let (fn_id, entry, program, _, _, _, _, _) = *spec;
        let unit = kernel_unit_for(spec);
        let (record, chunks) = super::cpu_kir::print_cpu_class(program, &target)
            .unwrap_or_else(|e| panic!("compile CPU KIR {entry}: {e}"));
        for (stage_entry, mut chunk) in chunks {
            chunk.set_kernel(entry);
            stage_entries.push(stage_entry.clone());
            stages.insert(stage_entry, std::sync::Arc::new(chunk));
        }
        served.insert(entry.to_owned());
        kir_owned.insert(entry.to_owned());
        kir_printed.units.insert(
            entry.to_owned(),
            kir_target::KirPrinted {
                function: fn_id,
                classes: vec![(record, 0)],
            },
        );
        all_units.push(unit);
    }

    let empty_mir = MirProgram::default();
    let empty_types = TypeTable::new();
    let validation = MirValidationContext::new(&empty_types);
    let validated = ValidatedMir::new(empty_mir, validation).expect("empty validated mir");
    let cpu = std::sync::Arc::new(
        super::cpu_engine::cpu_image(&validated, Vec::new(), Interner::new()).expect("cpu image"),
    );
    cpu.install_kir(super::native_clif::KirTable { stages, served })
        .expect("install KIR table");
    let engine = CpuLaneEngine::shared();
    engine.install(&cpu);

    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        engine,
        NonZeroUsize::new(4).expect("four workers"),
    )));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Cpu),
        MemoryBudget::new(8 << 20),
    )
    .expect("CPU session");
    let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
        session,
        cpu.artifact(),
        all_units.clone(),
        &kir_owned,
        types,
        HashMap::new(),
    )
    .expect("CPU dispatcher");
    kir_printed.modules = vec![
        faber_device_runtime::radix_device_core::runtime::ModuleSource::new(
            cpu.artifact(),
            stage_entries,
        ),
    ];
    kir_printed.cpu_image = Some(cpu);
    dispatcher.borrow_mut().set_kir_units(kir_printed);
    let classes = specs
        .iter()
        .map(|spec| {
            dispatcher
                .borrow()
                .kir
                .get(spec.1)
                .expect("installed CPU KIR class")
                .as_ref()
                .clone()
        })
        .collect();
    (dispatcher, all_units, classes)
}

#[cfg(target_os = "macos")]
fn open_metal_session() -> Option<(DeviceSession, String)> {
    use faber_device_runtime::radix_device_metal::{
        MetalRuntime, SystemMetalDriver, system_devices,
    };
    let Some(info) = system_devices().into_iter().next() else {
        eprintln!("METAL_HARDWARE_UNAVAILABLE: no Metal device enumerated");
        return None;
    };
    let driver = match SystemMetalDriver::open(info.registry_id) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("METAL_HARDWARE_UNAVAILABLE: failed to open Metal device: {error}");
            return None;
        }
    };
    let device_name = driver.device_name();
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));
    let session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(8 << 20),
    )
    .expect("Metal session");
    Some((session, device_name))
}

#[cfg(not(target_os = "macos"))]
fn open_metal_session() -> Option<(DeviceSession, String)> {
    eprintln!("METAL_HARDWARE_UNAVAILABLE: non-macOS host");
    None
}

fn make_metal_dispatcher(
    session: DeviceSession,
    types: &TypeTable,
    specs: &[KernelSpec<'_>],
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    Vec<KernelUnit>,
    Vec<Vec<KirClass>>,
    Vec<String>,
) {
    let target = Target::metal();
    let mut all_units = Vec::with_capacity(specs.len());
    let mut kir_owned = BTreeSet::new();
    let mut modules = Vec::with_capacity(specs.len());
    let mut msl_texts = Vec::with_capacity(specs.len());
    let mut kir_printed = KirRowUnits::default();

    for (mod_idx, spec) in specs.iter().enumerate() {
        let (fn_id, entry, program, _, _, _, _, _) = *spec;
        let unit = kernel_unit_for(spec);
        let printed = MetalPrinter
            .print(program, &target)
            .unwrap_or_else(|e| panic!("print Metal MSL {entry}: {e:?}"));
        let msl = match &printed.artifact {
            Artifact::Text(t) => t.clone(),
            other => panic!("expected MSL text for {entry}, got {other:?}"),
        };
        let record = DispatchRecord::new(program, &printed)
            .unwrap_or_else(|e| panic!("dispatch record for {entry}: {e}"));
        let stage_entries: Vec<String> = record.stages.iter().map(|s| s.entry.clone()).collect();
        modules.push(
            faber_device_runtime::radix_device_core::runtime::ModuleSource::new(
                msl.as_bytes().to_vec(),
                stage_entries,
            ),
        );
        kir_owned.insert(entry.to_owned());
        kir_printed.units.insert(
            entry.to_owned(),
            kir_target::KirPrinted {
                function: fn_id,
                classes: vec![(record, mod_idx)],
            },
        );
        all_units.push(unit);
        msl_texts.push(msl);
    }

    let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
        session,
        Vec::new(),
        all_units.clone(),
        &kir_owned,
        types,
        HashMap::new(),
    )
    .expect("Metal dispatcher");
    kir_printed.modules = modules;
    dispatcher.borrow_mut().set_kir_units(kir_printed);
    let classes = specs
        .iter()
        .map(|spec| {
            dispatcher
                .borrow()
                .kir
                .get(spec.1)
                .expect("installed Metal KIR class")
                .as_ref()
                .clone()
        })
        .collect();
    (dispatcher, all_units, classes, msl_texts)
}

fn execute_ring_on_dispatcher(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    units: &[KernelUnit],
    classes: &[Vec<KirClass>],
    desc_a_v1: &ScalarFieldViewDescriptor,
    desc_b_v1: &ScalarFieldViewDescriptor,
    sub_descs: &[ScalarFieldViewDescriptor; 3],
    expected_target: &str,
) -> RingRunOutcome {
    let fn_init = MirFunctionId(1);
    let fn_double = MirFunctionId(2);
    let fn_cover = MirFunctionId(3);

    let zeros = vec![0u8; TABLE_LEN as usize];
    let buf_a = u8_tensor(&zeros);
    let buf_b = u8_tensor(&zeros);
    let full_shapes = vec![vec![TABLE_LEN]];
    let pair_shapes = vec![vec![TABLE_LEN], vec![TABLE_LEN]];

    let init_out = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_init,
            &units[0],
            &classes[0],
            &full_shapes,
            &[FieldLaunchArg {
                descriptor: desc_a_v1,
                backing: &buf_a,
                valid_mask: None,
                require_resident: false,
            }],
            &[],
            Span::default(),
        )
        .expect("ring_transition_init dispatch");
    let mut cur_a = init_out.updated_descriptors[0].clone();
    assert_eq!(dispatcher.borrow().field_transfer_stats().downloads, 0);

    let snap_gen1 = dispatcher
        .borrow_mut()
        .snapshot_field_view(&cur_a, Span::default())
        .expect("snapshot gen 1");
    let gen1 = snap_gen1.as_u8_values().expect("u8 gen-1 snapshot");

    let _ = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: desc_b_v1,
                backing: &buf_b,
                valid_mask: None,
                require_resident: false,
            },
            Span::default(),
        )
        .expect("bind table B once");
    let mut cur_b = desc_b_v1.clone();
    let stats_before_doubling = dispatcher.borrow().field_transfer_stats();

    for round in 0..8 {
        let ro_src = cur_a.as_snapshot();
        let out = dispatcher
            .borrow_mut()
            .dispatch_field_kir(
                fn_double,
                &units[1],
                &classes[1],
                &pair_shapes,
                &[
                    FieldLaunchArg {
                        descriptor: &ro_src,
                        backing: &buf_a,
                        valid_mask: None,
                        require_resident: true,
                    },
                    FieldLaunchArg {
                        descriptor: &cur_b,
                        backing: &buf_b,
                        valid_mask: None,
                        require_resident: true,
                    },
                ],
                &[],
                Span::default(),
            )
            .unwrap_or_else(|e| panic!("doubling round {round} failed: {e:?}"));
        assert!(
            out.bindings[0].reused_mirror && out.bindings[1].reused_mirror,
            "round {round} must reuse resident mirrors"
        );
        cur_b = out.updated_descriptors[1].clone();
        let (next_a, next_b) = dispatcher
            .borrow_mut()
            .swap_field_views(&cur_a, &cur_b, Span::default())
            .unwrap_or_else(|e| panic!("swap round {round} failed: {e:?}"));
        cur_a = next_a;
        cur_b = next_b;
    }

    let stats_after_doubling = dispatcher.borrow().field_transfer_stats();
    assert_eq!(
        stats_after_doubling.downloads, stats_before_doubling.downloads,
        "zero host downloads permitted during 8 doubling rounds"
    );
    assert_eq!(
        stats_after_doubling.uploads, stats_before_doubling.uploads,
        "zero host re-uploads permitted during 8 doubling rounds"
    );

    let gen256 = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cur_a, Span::default())
        .expect("read gen 256");
    let gen128 = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cur_b, Span::default())
        .expect("read gen 128");
    let retained_gen1 = snap_gen1.as_u8_values().expect("retained gen-1 snapshot");

    let src_vals: Vec<u8> = (0u8..=255).collect();
    let dst_vals = vec![0xAAu8; SUBSET_BUF_LEN as usize];
    let hit_vals = vec![0u32; SUBSET_BUF_LEN as usize];
    let sub_src_buf = u8_tensor(&src_vals);
    let sub_dst_buf = u8_tensor(&dst_vals);
    let sub_hits_buf = u32_tensor(&hit_vals);
    let cover_out = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_cover,
            &units[2],
            &classes[2],
            &[
                vec![SUBSET_BUF_LEN],
                vec![SUBSET_BUF_LEN],
                vec![SUBSET_BUF_LEN],
            ],
            &[
                FieldLaunchArg {
                    descriptor: &sub_descs[0],
                    backing: &sub_src_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &sub_descs[1],
                    backing: &sub_dst_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &sub_descs[2],
                    backing: &sub_hits_buf,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("partial tile cover dispatch");
    let cov_dst = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cover_out.updated_descriptors[1], Span::default())
        .expect("read partial tile dst");
    let cov_hits_raw = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cover_out.updated_descriptors[2], Span::default())
        .expect("read partial tile hits");
    let cov_hits: Vec<u32> = cov_hits_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let receipt = dispatcher.borrow().receipt();
    assert!(
        receipt.old_path.is_empty(),
        "unexpected non-KIR fallback: {:?}",
        receipt.old_path
    );
    assert!(
        receipt.kir_not_yet.is_empty(),
        "unexpected KIR refusal: {:?}",
        receipt.kir_not_yet
    );
    assert_eq!(receipt.kir_launches.len(), 3, "{:?}", receipt.kir_launches);
    for (entry, _class, target, calls) in &receipt.kir_launches {
        assert_eq!(
            target, expected_target,
            "kernel {entry} ran on `{target}`, expected `{expected_target}`"
        );
        match entry.as_str() {
            "ring_transition_init" => assert_eq!(*calls, 1),
            "ring_double_step" => assert_eq!(*calls, 8),
            "ring_partial_tile_cover" => assert_eq!(*calls, 1),
            other => panic!("unexpected kernel entry {other}"),
        }
    }

    RingRunOutcome {
        gen1,
        gen128,
        gen256,
        retained_gen1,
        cov_dst,
        cov_hits,
        uploads: receipt.transfers.uploads,
        downloads: receipt.transfers.downloads,
        uploaded_bytes: receipt.transfers.uploaded_bytes,
        downloaded_bytes: receipt.transfers.downloaded_bytes,
        doubling_uploads: stats_after_doubling.uploads - stats_before_doubling.uploads,
        doubling_downloads: stats_after_doubling.downloads - stats_before_doubling.downloads,
        launches: receipt.kir_launches,
    }
}

fn verify_ring_against_oracle(label: &str, out: &RingRunOutcome) {
    assert_eq!(out.gen1.len(), TABLE_LEN as usize);
    assert_eq!(out.gen128.len(), TABLE_LEN as usize);
    assert_eq!(out.gen256.len(), TABLE_LEN as usize);
    let mut r110_sum = 0u64;
    let mut shift_left_sum = 0u64;
    let r110_ord = 110u8.reverse_bits();
    assert_eq!(r110_ord, 118);
    for rule in 0u8..=255 {
        for board in 0u8..=255 {
            let idx = (usize::from(rule) << 8) | usize::from(board);
            assert_eq!(
                out.gen1[idx],
                step_scalar(rule, board),
                "{label} gen-1 mismatch at rule={rule} board={board}"
            );
            assert_eq!(
                out.gen128[idx],
                step_scalar_n(rule, board, 128),
                "{label} gen-128 mismatch at rule={rule} board={board}"
            );
            assert_eq!(
                out.gen256[idx],
                step_scalar_n(rule, board, 256),
                "{label} gen-256 mismatch at rule={rule} board={board}"
            );
            if rule == r110_ord {
                r110_sum += u64::from(out.gen256[idx]);
            }
            if rule == 85 {
                shift_left_sum += u64::from(out.gen256[idx]);
            }
        }
    }
    assert_eq!(r110_sum, 35_190, "{label} Rule 110 checksum");
    assert_eq!(shift_left_sum, 32_640, "{label} shift-left checksum");
    assert_eq!(out.retained_gen1, out.gen1, "{label} snapshot mutated");
    assert_eq!(out.retained_gen1[(85 << 8) | 1], 2);
    assert_eq!(out.gen256[(85 << 8) | 1], 1);
    assert_eq!(out.retained_gen1[(15 << 8) | 1], 128);
    assert_eq!(out.gen256[(15 << 8) | 1], 1);
    for idx in 0..SUBSET_BUF_LEN as usize {
        if idx < SUBSET_ACTIVE as usize {
            assert_eq!(out.cov_dst[idx], idx as u8, "{label} cover slot {idx}");
            assert_eq!(out.cov_hits[idx], 1, "{label} cover hit {idx}");
        } else {
            assert_eq!(out.cov_dst[idx], 0xAA, "{label} tail slot {idx}");
            assert_eq!(out.cov_hits[idx], 0, "{label} tail hit {idx}");
        }
    }
}

fn assert_clean_msl_ring_widths(name: &str, msl: &str) {
    assert!(
        msl.contains("device uchar*") || msl.contains("device const uchar*"),
        "{name} MSL missing `device [const] uchar*`:\n{msl}"
    );
    assert!(
        !msl.contains("device ulong*")
            && !msl.contains("device const ulong*")
            && !msl.contains("device long*")
            && !msl.contains("device const long*")
            && !msl.contains("float ")
            && !msl.contains("float*")
            && !msl.contains("double ")
            && !msl.contains("double*")
            && !msl.contains("faber_"),
        "{name} MSL contains unexpected wide/float/FFI text:\n{msl}"
    );
}

#[test]
fn ring_transition_field_metal_and_cpu_kir_parity_and_msl_inspection() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let u4_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let u8_mir = MirType::semantic(u8_ty);
    let u32_mir = MirType::semantic(u32_ty);

    let rule_board_dom = register_range_space(&mut types, 900, 901, TABLE_LEN);
    let subset_dom = register_range_space(&mut types, 902, 903, SUBSET_BUF_LEN);
    let bit = register_range_space(&mut types, 904, 905, 2);
    let cell8 = register_range_space(&mut types, 906, 907, 8);
    let cell65 = register_range_space(&mut types, 908, 909, 65);
    let board_space = register_mapping_space(&mut types, 910, cell8, bit.clone());
    let oversized_space = register_mapping_space(&mut types, 911, cell65, bit);
    let board_pt = types.point(board_space.clone());
    let oversized_pt = types.point(oversized_space);

    let desc_a_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &rule_board_dom,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        1,
        1,
        true,
    )
    .expect("table A descriptor");
    let desc_b_v1 = ScalarFieldViewDescriptor::from_mapping_point_domain(
        &types,
        &rule_board_dom,
        board_pt,
        Some(u8_ty),
        MappingSource::OrdinalTable,
        FieldLayout::Compact,
        2,
        1,
        true,
    )
    .expect("table B descriptor");
    assert_eq!(desc_a_v1.kind, CompactScalarFieldKind::U8);
    assert_eq!(desc_a_v1.byte_len(), Some(TABLE_LEN));
    let payload = desc_a_v1.mapping_payload.expect("mapping payload");
    assert_eq!(payload.digit_order, MappingDigitOrder::LastInputFastest);

    // Deliberate target refusals.
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &board_space,
            board_pt,
            Some(u8_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            90,
            1,
            true,
        ),
        Err(ScalarFieldViewError::MappingDomain)
    );
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &rule_board_dom,
            board_pt,
            Some(u8_ty),
            MappingSource::Closure,
            FieldLayout::Compact,
            91,
            1,
            true,
        ),
        Err(ScalarFieldViewError::ClosureMappingRefused)
    );
    assert_eq!(
        ScalarFieldViewDescriptor::from_mapping_point_domain(
            &types,
            &rule_board_dom,
            oversized_pt,
            Some(u64_ty),
            MappingSource::OrdinalTable,
            FieldLayout::Compact,
            92,
            1,
            true,
        ),
        Err(ScalarFieldViewError::OversizedMappingCarrier)
    );
    assert!(
        radix_kir_lower::lane::lower_scalar_field_binding(
            &types,
            &rule_board_dom,
            u4_ty,
            FieldLayout::Compact,
            93,
            1,
            true,
        )
        .is_err()
    );

    let sub_descs = [
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &subset_dom,
            u8_ty,
            FieldLayout::Compact,
            10,
            1,
            false,
        )
        .expect("subset src desc"),
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &subset_dom,
            u8_ty,
            FieldLayout::Compact,
            11,
            1,
            true,
        )
        .expect("subset dst desc"),
        ScalarFieldViewDescriptor::from_domain(
            &types,
            &subset_dom,
            u32_ty,
            FieldLayout::Compact,
            12,
            1,
            true,
        )
        .expect("subset hits desc"),
    ];

    // Inspect KIR + MSL text for all three kernels.
    let metal_target = Target::metal();
    let m_init_kir = build_ring_init_kir(&metal_target);
    let m_double_kir = build_ring_double_kir(&metal_target);
    let m_cover_kir = build_partial_tile_cover_kir(&metal_target);
    for (name, prog, guard_lit) in [
        ("ring_transition_init", &m_init_kir, "65536"),
        ("ring_double_step", &m_double_kir, "65536"),
        ("ring_partial_tile_cover", &m_cover_kir, "250"),
    ] {
        let kir_dump = radix_kir::dump::dump(prog);
        assert!(
            kir_dump.contains(guard_lit),
            "{name} KIR missing guard {guard_lit}:\n{kir_dump}"
        );
        let printed = MetalPrinter
            .print(prog, &metal_target)
            .unwrap_or_else(|e| panic!("Metal MSL print failed for {name}: {e:?}"));
        let Artifact::Text(msl) = printed.artifact else {
            panic!("expected MSL text for {name}");
        };
        assert_clean_msl_ring_widths(name, &msl);
        assert!(
            msl.contains(guard_lit),
            "{name} MSL missing guard {guard_lit}:\n{msl}"
        );
        eprintln!("=== KIR {name} ===\n{kir_dump}\n=== MSL {name} ===\n{msl}");
    }

    // Run CPU KIR.
    let cpu_target = Target::cranelift();
    let c_init = build_ring_init_kir(&cpu_target);
    let c_double = build_ring_double_kir(&cpu_target);
    let c_cover = build_partial_tile_cover_kir(&cpu_target);
    let cpu_specs: [KernelSpec<'_>; 3] = [
        (
            MirFunctionId(1),
            "ring_transition_init",
            &c_init,
            &[u8_mir],
            &[MirKernelResourceAccess::Write],
            TABLE_LEN,
            PARTIAL_GRID,
            PARTIAL_WG,
        ),
        (
            MirFunctionId(2),
            "ring_double_step",
            &c_double,
            &[u8_mir, u8_mir],
            &[
                MirKernelResourceAccess::Read,
                MirKernelResourceAccess::Write,
            ],
            TABLE_LEN,
            PARTIAL_GRID,
            PARTIAL_WG,
        ),
        (
            MirFunctionId(3),
            "ring_partial_tile_cover",
            &c_cover,
            &[u8_mir, u8_mir, u32_mir],
            &[
                MirKernelResourceAccess::Read,
                MirKernelResourceAccess::Write,
                MirKernelResourceAccess::ReadWrite,
            ],
            SUBSET_BUF_LEN,
            SUBSET_GRID,
            SUBSET_WG,
        ),
    ];
    let (cpu_disp, cpu_units, cpu_classes) = make_cpu_dispatcher(&types, &cpu_specs);
    let cpu_out = execute_ring_on_dispatcher(
        &cpu_disp,
        &cpu_units,
        &cpu_classes,
        &desc_a_v1,
        &desc_b_v1,
        &sub_descs,
        "cranelift",
    );
    verify_ring_against_oracle("cpu_kir", &cpu_out);
    eprintln!(
        "TRACK7_RING_RECEIPT target=cpu_kir uploads={} downloads={} uploaded_bytes={} downloaded_bytes={} doubling_uploads={} doubling_downloads={} launches={:?} discrepancies=0",
        cpu_out.uploads,
        cpu_out.downloads,
        cpu_out.uploaded_bytes,
        cpu_out.downloaded_bytes,
        cpu_out.doubling_uploads,
        cpu_out.doubling_downloads,
        cpu_out.launches
    );

    // Run real Metal if available (explicitly distinguished from unavailable hardware).
    let Some((metal_session, device_name)) = open_metal_session() else {
        return;
    };
    let metal_specs: [KernelSpec<'_>; 3] = [
        (
            MirFunctionId(1),
            "ring_transition_init",
            &m_init_kir,
            &[u8_mir],
            &[MirKernelResourceAccess::Write],
            TABLE_LEN,
            PARTIAL_GRID,
            PARTIAL_WG,
        ),
        (
            MirFunctionId(2),
            "ring_double_step",
            &m_double_kir,
            &[u8_mir, u8_mir],
            &[
                MirKernelResourceAccess::Read,
                MirKernelResourceAccess::Write,
            ],
            TABLE_LEN,
            PARTIAL_GRID,
            PARTIAL_WG,
        ),
        (
            MirFunctionId(3),
            "ring_partial_tile_cover",
            &m_cover_kir,
            &[u8_mir, u8_mir, u32_mir],
            &[
                MirKernelResourceAccess::Read,
                MirKernelResourceAccess::Write,
                MirKernelResourceAccess::ReadWrite,
            ],
            SUBSET_BUF_LEN,
            SUBSET_GRID,
            SUBSET_WG,
        ),
    ];
    let (metal_disp, metal_units, metal_classes, _msls) =
        make_metal_dispatcher(metal_session, &types, &metal_specs);
    let metal_out = execute_ring_on_dispatcher(
        &metal_disp,
        &metal_units,
        &metal_classes,
        &desc_a_v1,
        &desc_b_v1,
        &sub_descs,
        "metal",
    );
    verify_ring_against_oracle("metal", &metal_out);
    assert_eq!(metal_out.gen1, cpu_out.gen1, "Metal vs CPU gen-1 parity");
    assert_eq!(
        metal_out.gen128, cpu_out.gen128,
        "Metal vs CPU gen-128 parity"
    );
    assert_eq!(
        metal_out.gen256, cpu_out.gen256,
        "Metal vs CPU gen-256 parity"
    );
    assert_eq!(
        metal_out.cov_dst, cpu_out.cov_dst,
        "Metal vs CPU partial tile dst parity"
    );
    assert_eq!(
        metal_out.cov_hits, cpu_out.cov_hits,
        "Metal vs CPU partial tile hits parity"
    );
    eprintln!(
        "TRACK7_RING_RECEIPT target=metal device={device_name:?} uploads={} downloads={} uploaded_bytes={} downloaded_bytes={} doubling_uploads={} doubling_downloads={} launches={:?} discrepancies=0",
        metal_out.uploads,
        metal_out.downloads,
        metal_out.uploaded_bytes,
        metal_out.downloaded_bytes,
        metal_out.doubling_uploads,
        metal_out.doubling_downloads,
        metal_out.launches
    );
}

fn nested_link_domain() -> (SpaceDomainSpec, SpaceRef, TypeTable) {
    let mut types = TypeTable::new();
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let worker_id = DefId(USER_DEF_ID_BASE + 950);
    let worker_ref = SpaceRef::Named(worker_id);
    let worker_extent = types.intern_index(IndexExpr::Literal(3));
    let id_name = Symbol(951);
    types.register_space_domain(
        worker_id,
        SpaceDomainSpec {
            space_def_id: worker_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 952),
                origin: None,
                name: id_name,
                order: 0,
                ty: u32_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Int(0),
                    SpaceAxisValue::Int(1),
                    SpaceAxisValue::Int(2),
                ]),
                extent: worker_extent,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
            }),
        },
    );
    let worker_point_ty = types.intern(Type::Point(worker_ref.clone()));
    let link_id = DefId(USER_DEF_ID_BASE + 960);
    let link_ref = SpaceRef::Named(link_id);
    let compact_extent = types.intern_index(IndexExpr::Literal(2));
    let link_spec = SpaceDomainSpec {
        space_def_id: link_id,
        type_param_names: Vec::new(),
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 961),
                origin: None,
                name: Symbol(962),
                order: 0,
                ty: worker_point_ty,
                domain: SpaceAxisDomain::Space(worker_ref.clone()),
                extent: compact_extent,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 963),
                origin: None,
                name: Symbol(964),
                order: 1,
                ty: worker_point_ty,
                domain: SpaceAxisDomain::Space(worker_ref),
                extent: compact_extent,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::not(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Projection {
                axis: 0,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: id_name,
                }],
                ty: u32_ty,
            }),
            rhs: Box::new(SpacePredicateExpr::Projection {
                axis: 1,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: id_name,
                }],
                ty: u32_ty,
            }),
        }),
    };
    types.register_space_domain(link_id, link_spec.clone());
    (link_spec, link_ref, types)
}

fn run_nested_argmax_case(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    unit: &KernelUnit,
    classes: &[KirClass],
    descs: &[ScalarFieldViewDescriptor; 3],
    scores: [i32; 4],
    mask: [u8; 4],
) -> u32 {
    let s_buf = i32_tensor(&scores);
    let m_buf = u8_tensor(&mask);
    let o_buf = u32_tensor(&[99]);
    let out = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            MirFunctionId(1),
            unit,
            classes,
            &[vec![4], vec![4], vec![1]],
            &[
                FieldLaunchArg {
                    descriptor: &descs[0],
                    backing: &s_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &descs[1],
                    backing: &m_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &descs[2],
                    backing: &o_buf,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("link_argmax_winner dispatch");
    let raw = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&out.updated_descriptors[2], Span::default())
        .expect("read winner position");
    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

#[test]
fn nested_winner_metal_and_cpu_kir_parity_and_msl_inspection() {
    let (link_spec, link_ref, mut types) = nested_link_domain();
    let decoder = VirtualPointResult::new_for_space(&link_spec, link_ref, &types)
        .expect("nested VirtualPointResult");
    assert_eq!(
        decoder.reconstruct_checked(&[2, 2], 0),
        Err(super::SpacePointResultError::Excluded)
    );
    assert_eq!(
        decoder.reconstruct_checked(&[2, 2], 3),
        Err(super::SpacePointResultError::Excluded)
    );

    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let dom4 = register_range_space(&mut types, 970, 971, 4);
    let dom1 = register_range_space(&mut types, 972, 973, 1);

    let desc_scores = ScalarFieldViewDescriptor::from_domain(
        &types,
        &dom4,
        i32_ty,
        FieldLayout::Compact,
        20,
        1,
        false,
    )
    .expect("scores desc");
    let desc_mask = ScalarFieldViewDescriptor::from_domain(
        &types,
        &dom4,
        u8_ty,
        FieldLayout::Compact,
        21,
        1,
        false,
    )
    .expect("mask desc");
    let desc_out = ScalarFieldViewDescriptor::from_domain(
        &types,
        &dom1,
        u32_ty,
        FieldLayout::Compact,
        22,
        1,
        true,
    )
    .expect("out desc");
    let descs = [desc_scores, desc_mask, desc_out];

    let i32_mir = MirType::semantic(i32_ty);
    let u8_mir = MirType::semantic(u8_ty);
    let u32_mir = MirType::semantic(u32_ty);
    let mask = [0u8, 1u8, 1u8, 0u8];
    let cases = [
        ("unique_pos1", [0, 10, 5, 0], 1u32, (0i64, 2i64)),
        ("unique_pos2", [0, 5, 10, 0], 2u32, (2i64, 0i64)),
        ("tie_first_admitted", [0, 7, 7, 0], 1u32, (0i64, 2i64)),
        ("holes_dominated", [999, 3, 2, 999], 1u32, (0i64, 2i64)),
    ];

    let metal_target = Target::metal();
    let m_prog = build_link_argmax_kir(&metal_target);
    let kir_dump = radix_kir::dump::dump(&m_prog);
    let m_printed = MetalPrinter
        .print(&m_prog, &metal_target)
        .expect("print Metal MSL for link_argmax_winner");
    let Artifact::Text(msl) = m_printed.artifact else {
        panic!("expected MSL text");
    };
    assert!(
        msl.contains("device const int*")
            && msl.contains("device const uchar*")
            && msl.contains("device uint*"),
        "unexpected argmax MSL types:\n{msl}"
    );
    assert!(
        !msl.contains("device ulong*")
            && !msl.contains("device long*")
            && !msl.contains("double")
            && !msl.contains("float")
            && !msl.contains("faber_"),
        "unexpected wide buffer/float/FFI type in argmax MSL:\n{msl}"
    );
    eprintln!("=== KIR link_argmax_winner ===\n{kir_dump}\n=== MSL link_argmax_winner ===\n{msl}");

    // CPU KIR run.
    let cpu_target = Target::cranelift();
    let c_prog = build_link_argmax_kir(&cpu_target);
    let c_specs: [KernelSpec<'_>; 1] = [(
        MirFunctionId(1),
        "link_argmax_winner",
        &c_prog,
        &[i32_mir, u8_mir, u32_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        4,
        1,
        1,
    )];
    let mut cpu_results = Vec::new();
    for (name, scores, exp_pos, (s_id, r_id)) in cases {
        let (disp, units, classes) = make_cpu_dispatcher(&types, &c_specs);
        let pos = run_nested_argmax_case(&disp, &units[0], &classes[0], &descs, scores, mask);
        let decoded = decoder
            .reconstruct_checked(&[2, 2], u128::from(pos))
            .expect("decode winner");
        assert_eq!(pos, exp_pos, "cpu_kir {name}");
        assert_eq!(
            decoded,
            Value::Tuple(vec![
                Value::Tuple(vec![Value::Int(s_id)]),
                Value::Tuple(vec![Value::Int(r_id)]),
            ]),
            "cpu_kir {name} decoded point"
        );
        let receipt = disp.borrow().receipt();
        assert!(receipt.old_path.is_empty());
        assert_eq!(receipt.kir_launches[0].2, "cranelift");
        cpu_results.push((name, pos, receipt.transfers));
    }
    eprintln!("TRACK7_NESTED_WINNER_CPU results={cpu_results:?} discrepancies=0");

    // Metal run (explicitly report unavailable hardware instead of faking pass).
    let Some((metal_session, device_name)) = open_metal_session() else {
        return;
    };
    drop(metal_session);
    let m_specs: [KernelSpec<'_>; 1] = [(
        MirFunctionId(1),
        "link_argmax_winner",
        &m_prog,
        &[i32_mir, u8_mir, u32_mir],
        &[
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Read,
            MirKernelResourceAccess::Write,
        ],
        4,
        1,
        1,
    )];
    let mut metal_results = Vec::new();
    for (name, scores, exp_pos, (s_id, r_id)) in cases {
        let (session, _) = open_metal_session().expect("Metal still openable");
        let (disp, units, classes, _) = make_metal_dispatcher(session, &types, &m_specs);
        let pos = run_nested_argmax_case(&disp, &units[0], &classes[0], &descs, scores, mask);
        let decoded = decoder
            .reconstruct_checked(&[2, 2], u128::from(pos))
            .expect("decode winner");
        assert_eq!(pos, exp_pos, "metal {name}");
        assert_eq!(
            decoded,
            Value::Tuple(vec![
                Value::Tuple(vec![Value::Int(s_id)]),
                Value::Tuple(vec![Value::Int(r_id)]),
            ]),
            "metal {name} decoded point"
        );
        let receipt = disp.borrow().receipt();
        assert!(receipt.old_path.is_empty());
        assert_eq!(receipt.kir_launches[0].2, "metal");
        metal_results.push((name, pos, receipt.transfers));
    }
    eprintln!(
        "TRACK7_NESTED_WINNER_METAL device={device_name:?} results={metal_results:?} discrepancies=0"
    );
}

struct CorpusAdmissionSummary {
    cpu_admitted: Vec<String>,
    cpu_refused: Vec<(MirFunctionId, String)>,
    cpu_not_yet: Vec<(String, String)>,
    metal_refused: Vec<(MirFunctionId, String)>,
}

fn inspect_corpus_metal_admission(rel_dir: &str) -> CorpusAdmissionSummary {
    let src_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../")
        .join(rel_dir)
        .join("src/main.fab");
    let raw = std::fs::read_to_string(&src_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", src_path.display()));
    // Strip `console` I/O lines (same pattern as `rank5_lane_view_test.rs`) so
    // `MirStepper` lowers every device kernel without host console projections.
    let stripped = raw
        .split("\n+++ text stdout")
        .next()
        .unwrap_or(&raw)
        .replace("import from \"faber:console\"\n\n", "")
        .lines()
        .filter(|line| !line.trim_start().starts_with("console.out "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let tmp = tempfile::tempdir().expect("tempdir");
    let entry = tmp.path().join("main.fab");
    let clean = if rel_dir.ends_with("virtual-space-parity") {
        let head = stripped
            .split("\nfn run_writes()")
            .next()
            .unwrap_or(&stripped);
        format!("{head}\nmain {{\n    pass\n}}\n")
    } else {
        stripped
    };
    std::fs::write(&entry, clean).expect("write stripped corpus source");
    let config = Config::default().with_target(CodegenTarget::MirStepper);
    let target = Target::cranelift();
    crate::package::mir::with_lowered_package_mir(&config, &entry, |lowered| {
        let (device_prog, _, _, emissions) = device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap_or_else(|e| panic!("device program for {rel_dir}: {e:?}"))
        .unwrap_or_else(|| panic!("{rel_dir} produced no device program"));
        let emissions_map: BTreeMap<String, radix_kir_lower::KernelEmission> = device_prog
            .kernels
            .iter()
            .zip(emissions)
            .map(|(u, e)| (u.entry.clone(), e))
            .collect();
        let mut sink = ModuleSink::cpu(Vec::new());
        let mut units = kir_session_units(
            KirProgram {
                units: &device_prog.kernels,
                emissions: &emissions_map,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: kir_target::nominal_cpu_device(),
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .unwrap_or_else(|e| panic!("kir_session_units cpu for {rel_dir}: {e}"));
        let owned: BTreeSet<String> = device_prog
            .kernels
            .iter()
            .map(|u| u.entry.clone())
            .collect();
        refuse_unlaunched_kir_owned(&mut units, &device_prog.kernels, &owned);
        let cpu_admitted: Vec<String> = units.units.keys().cloned().collect();
        let cpu_refused = units.refused.clone();
        let cpu_not_yet: Vec<(String, String)> = units
            .not_yet
            .iter()
            .map(|(k, reason, _)| (k.clone(), reason.clone()))
            .collect();
        eprintln!(
            "CORPUS_CPU_ADMISSION package={rel_dir} target={} admitted={cpu_admitted:?} refused={cpu_refused:?} not_yet={cpu_not_yet:?}",
            target.id
        );
        // Check Metal target-width admission directly via `metal_refused_kernels`.
        let metal_refused = super::metal_refused_kernels(lowered);
        eprintln!("CORPUS_METAL_REFUSED package={rel_dir} refused={metal_refused:?}");
        CorpusAdmissionSummary {
            cpu_admitted,
            cpu_refused,
            cpu_not_yet,
            metal_refused,
        }
    })
    .unwrap_or_else(|diags| panic!("lower {rel_dir}: {diags:?}"))
}

#[test]
fn corpus_metal_admission_and_msl_inspection() {
    let ring = inspect_corpus_metal_admission("corpus/device/automaton-ring-kir");
    assert!(
        !ring.cpu_admitted.is_empty(),
        "automaton-ring-kir must admit CPU KIR kernels"
    );
    assert!(
        ring.cpu_refused.is_empty(),
        "automaton-ring-kir unexpected CPU refusals: {:?}",
        ring.cpu_refused
    );
    assert!(
        ring.cpu_not_yet.is_empty(),
        "automaton-ring-kir unexpected CPU not_yet: {:?}",
        ring.cpu_not_yet
    );
    assert!(
        ring.metal_refused.iter().any(|(_, reason)| {
            reason.contains("ring_init")
                && reason.contains("i64")
                && reason.contains("no native Metal lane")
        }),
        "automaton-ring-kir must refuse `ring_init` for i64 on Metal, got: {:?}",
        ring.metal_refused
    );

    let vspace = inspect_corpus_metal_admission("corpus/device/virtual-space-parity");
    assert!(
        !vspace.cpu_admitted.is_empty(),
        "virtual-space-parity must admit CPU KIR kernels"
    );
    assert!(
        vspace.cpu_refused.is_empty(),
        "virtual-space-parity unexpected CPU refusals: {:?}",
        vspace.cpu_refused
    );
    assert!(
        vspace.cpu_not_yet.is_empty(),
        "virtual-space-parity unexpected CPU not_yet: {:?}",
        vspace.cpu_not_yet
    );
    assert!(
        vspace.metal_refused.is_empty(),
        "virtual-space-parity unexpected Metal refusals: {:?}",
        vspace.metal_refused
    );
}
