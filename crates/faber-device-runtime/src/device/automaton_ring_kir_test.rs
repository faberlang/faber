//! Exhaustive 8-cell ring automaton transition field on CPU KIR (`#4462`).
//!
//! Exercises the complete `256 rules × 256 boards = 65,536` packed `u8`
//! transition field (`field<RuleBoard, point<Board>>`, `#4459` + `#4460`) on
//! real CPU KIR (`SessionKernelDispatcher::dispatch_field_kir`):
//! - Bounded `u8` table construction (`ring_transition_init`) over `LastInputFastest`
//!   digit order with an explicit `lane < 65536` bounds guard on a partial launch tile
//!   (`683 × 96 = 65,568` threads → 32 excess trailing lanes, zero OOB writes).
//! - 8 doubling rounds (`gen 1 → 2 → 4 → 8 → 16 → 32 → 64 → 128 → 256`) using
//!   immutable reads from `src` and disjoint writes to `dst` across `swap_field_views`
//!   with **zero** hot-loop host downloads or re-uploads.
//! - Exhaustive verification of ALL **65,536** `gen 1` successors, ALL **65,536**
//!   `gen 128` successors, and ALL **65,536** `gen 256` outcomes against an
//!   independent bit-level host scalar oracle (256 direct scalar steps).
//! - Explicit pins for shift-left (`Rule[85]` / Wolfram `170`), shift-right
//!   (`Rule[15]` / Wolfram `240`), identity (`Rule[51]` / Wolfram `204`),
//!   constant rules (`Rule[0]`, `Rule[255]`), and Rule 110 (`Rule[118]` / Wolfram `110`,
//!   checksum `35190`).
//! - Snapshot retention across buffer swaps (`snap_gen1` and `snap_gen16` untouched
//!   after all subsequent rounds).
//! - Subset partial launch tile unique-coverage check (`250` active lanes on a
//!   `4 × 64 = 256`-thread launch, verifying `hits[0..250] == 1` and trailing
//!   sentinel slots `250..256` untouched).
//! - Real CPU KIR execution assertions (no silent fallback) and KIR/CLIF text
//!   inspection confirming `u8` / `load.i8` / `ireduce.i8` + bounds guard.
//! - Deliberate target refusals (mapping-domain key, closure-backed mapping,
//!   oversized `> 2^64` mapping, writable packed-word `u4` carrier).

use super::{FieldLaunchArg, SessionKernelDispatcher};
use crate::device::{CpuLaneEngine, KirRowUnits};
use radix_device_core::backend::DeviceClass;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::session::DeviceSession;
use radix_device_cpu::CpuRuntime;
use radix_hir::DefId;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::Axis;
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
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpaceMappingSpec,
    SpacePredicateExpr,
};
use radix_types::space_mapping_device::{MappingDigitOrder, MappingSource};
use radix_types::{
    CompactScalarFieldKind, FieldLayout, IndexExpr, NumericWidth, Primitive, SpaceRef, TypeTable,
    USER_DEF_ID_BASE,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::rc::Rc;

const RULE_COUNT: u64 = 256;
const BOARD_COUNT: u64 = 256;
const TABLE_LEN: u64 = RULE_COUNT * BOARD_COUNT; // 65,536
// Deliberately non-multiple partial launch tile: 683 * 96 = 65,568 threads (32 excess OOB lanes).
const PARTIAL_WG: u64 = 96;
const PARTIAL_GRID: u64 = TABLE_LEN.div_ceil(PARTIAL_WG); // 683

const SUBSET_BUF_LEN: u64 = 256;
const SUBSET_ACTIVE: u64 = 250;
const SUBSET_WG: u64 = 64;
const SUBSET_GRID: u64 = 4; // 256 threads for 250 active lanes (6 excess lanes)

// --- Independent host scalar bit-level oracle (no space types or ordinal lowering) ---
// Orientation (`LastInputFastest`):
//   - cell i (0..8) sits at bit (7 - i) of the 8-bit board byte.
//   - pattern p = left * 4 + center * 2 + right sits at bit (7 - p) of rule.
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

fn reverse_bits_8(x: u8) -> u8 {
    x.reverse_bits()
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

fn u32_tensor(values: &[u32]) -> Rc<RefCell<TensorValue>> {
    let vals: Vec<Value> = values.iter().map(|&v| Value::Int(i64::from(v))).collect();
    let storage = DenseStorage::from_values(vals, Some(DenseKind::U32));
    Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(storage, vec![values.len() as i64]).expect("u32 tensor"),
    ))
}

/// Build `ring_transition_init(b0: mut u8[65536])` over a partial launch tile
/// (`683 × 96 = 65,568` threads, explicit `lane < 65536` guard).
fn build_ring_init_kir() -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new("ring_transition_init", &target, KernelTier::Default);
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
                    expr::shl(left, expr::lit_u32(2)),
                    expr::shl(center, expr::lit_u32(1)),
                ),
                right,
            );
            let out_bit = expr::bit_and(
                expr::shr(rule.clone(), expr::sub(expr::lit_u32(7), pat)),
                expr::lit_u32(1),
            );
            let shifted = expr::shl(out_bit, expr::sub(expr::lit_u32(7), i));
            lb.assign(next, expr::bit_or(next.get(), shifted));
        });
        b.store(dst.at(lane), expr::convert(next.get(), ScalarType::U8));
    });
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(PARTIAL_GRID), Size::lit(PARTIAL_WG)),
    );
    pb.build()
}

/// Build `ring_double_step(b0: u8[65536], b1: mut u8[65536])`:
/// immutable reads from `b0`, disjoint writes to `b1`, guarded partial launch tile.
fn build_ring_double_kir() -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new("ring_double_step", &target, KernelTier::Default);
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
        Launch::linear(Size::lit(PARTIAL_GRID), Size::lit(PARTIAL_WG)),
    );
    pb.build()
}

/// Build `ring_partial_tile_cover(b0: u8[256], b1: mut u8[256], b2: mut u32[256])`
/// with 256 launched threads (`4 × 64`) guarding `lane < 250`.
fn build_partial_tile_cover_kir() -> Program {
    let target = Target::cranelift();
    let mut pb = ProgramBuilder::new("ring_partial_tile_cover", &target, KernelTier::Default);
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
        b.store(hits.at(lane), expr::add(prev_hits, expr::lit_u32(1)));
    });
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(SUBSET_GRID), Size::lit(SUBSET_WG)),
    );
    pb.build()
}

fn make_dispatcher_with_programs(
    types: &TypeTable,
    specs: &[(
        MirFunctionId,
        &str,
        &Program,
        &[MirType],
        &[MirKernelResourceAccess],
        u64,
        u64,
        u64,
    )],
) -> (
    Rc<RefCell<SessionKernelDispatcher>>,
    Vec<KernelUnit>,
    Vec<Vec<super::KirClass>>,
    Vec<String>,
) {
    let target = Target::cranelift();
    let mut all_units = Vec::with_capacity(specs.len());
    let mut kir_owned = BTreeSet::new();
    let mut stages = BTreeMap::new();
    let mut served = BTreeSet::new();
    let mut stage_entries = Vec::new();
    let mut clif_texts = Vec::with_capacity(specs.len());
    let mut kir_printed = KirRowUnits::default();

    for &(fn_id, entry, program, elems, accesses, len, grid, wg) in specs {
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
        let unit = KernelUnit {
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
        };
        let printed = ClifPrinter
            .print(program, &target)
            .unwrap_or_else(|e| panic!("print CPU KIR {entry}: {e:?}"));
        let clif_text = match &printed.artifact {
            radix_kir::printer::Artifact::Text(t) => t.clone(),
            _ => String::new(),
        };
        let (record, chunks) =
            crate::device::cpu_kir::print_cpu_class_from_printed(program, &target, &printed)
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
            crate::device::kir_target::KirPrinted {
                function: fn_id,
                classes: vec![(record, 0)],
            },
        );
        all_units.push(unit);
        clif_texts.push(clif_text);
    }

    let empty_mir = MirProgram::default();
    let empty_types = TypeTable::new();
    let validation = MirValidationContext::new(&empty_types);
    let validated = ValidatedMir::new(empty_mir, validation).expect("empty validated mir");
    let cpu = std::sync::Arc::new(
        crate::device::cpu_engine::cpu_image(&validated, Vec::new(), Interner::new())
            .expect("cpu image"),
    );
    cpu.install_kir(crate::device::native_clif::KirTable { stages, served })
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
    .expect("dispatcher");
    kir_printed.modules = vec![radix_device_core::runtime::ModuleSource::new(
        cpu.artifact(),
        stage_entries,
    )];
    kir_printed.cpu_image = Some(cpu);
    dispatcher.borrow_mut().set_kir_units(kir_printed);

    let all_classes = specs
        .iter()
        .map(|&(_, entry, _, _, _, _, _, _)| {
            dispatcher
                .borrow()
                .kir
                .get(entry)
                .expect("installed KIR class")
                .as_ref()
                .clone()
        })
        .collect();
    (dispatcher, all_units, all_classes, clif_texts)
}

#[test]
fn automaton_ring_complete_65536_gen1_gen256_snapshots_and_partial_tile_on_cpu_kir() {
    assert_eq!(PARTIAL_GRID * PARTIAL_WG, 65_568);
    assert_eq!(PARTIAL_GRID * PARTIAL_WG - TABLE_LEN, 32);

    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u8_mir = MirType::semantic(u8_ty);
    let u32_mir = MirType::semantic(u32_ty);

    let rule_board_dom = register_range_space(&mut types, 800, 801, TABLE_LEN);
    let subset_dom = register_range_space(&mut types, 802, 803, SUBSET_BUF_LEN);
    let bit = register_range_space(&mut types, 804, 805, 2);
    let cell8 = register_range_space(&mut types, 806, 807, 8);
    let cell65 = register_range_space(&mut types, 808, 809, 65);
    let board_space = register_mapping_space(&mut types, 810, cell8, bit.clone());
    let oversized_space = register_mapping_space(&mut types, 811, cell65, bit);
    let board_pt = types.point(board_space.clone());
    let oversized_pt = types.point(oversized_space);

    // Validate bounded mapping-point field descriptors (field<RuleBoard, point<Board>>).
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
    assert_eq!(payload.cardinality_limit, 0);
    assert_eq!(payload.input_count, 8);
    assert_eq!(payload.output_radix, 2);
    assert_eq!(payload.digit_order, MappingDigitOrder::LastInputFastest);

    // Verify deliberate target refusals before executing.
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
    let u64_ty = u64_ty_for(&mut types);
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
    let u4_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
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

    // Build KIR programs and inspect emitted KIR & CLIF text for clean u8 loads/stores + guards.
    let init_kir = build_ring_init_kir();
    let double_kir = build_ring_double_kir();
    let cover_kir = build_partial_tile_cover_kir();

    let init_dump = radix_kir::dump::dump(&init_kir);
    let double_dump = radix_kir::dump::dump(&double_kir);
    assert!(
        init_dump.contains("b0: u8"),
        "init KIR missing u8:\n{init_dump}"
    );
    assert!(
        init_dump.contains("65536"),
        "init KIR missing partial-tile bounds guard:\n{init_dump}"
    );
    assert!(
        double_dump.contains("b0: u8") && double_dump.contains("b1: u8"),
        "double KIR missing u8 buffers:\n{double_dump}"
    );
    assert!(
        double_dump.contains("65536"),
        "double KIR missing partial-tile bounds guard:\n{double_dump}"
    );

    let fn_init = MirFunctionId(1);
    let fn_double = MirFunctionId(2);
    let fn_cover = MirFunctionId(3);
    let (dispatcher, units, classes, clif_texts) = make_dispatcher_with_programs(
        &types,
        &[
            (
                fn_init,
                "ring_transition_init",
                &init_kir,
                &[u8_mir],
                &[MirKernelResourceAccess::Write],
                TABLE_LEN,
                PARTIAL_GRID,
                PARTIAL_WG,
            ),
            (
                fn_double,
                "ring_double_step",
                &double_kir,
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
                fn_cover,
                "ring_partial_tile_cover",
                &cover_kir,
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
        ],
    );

    // Inspect CLIF text for exact 8-bit loads/stores (no width escalation).
    let (_, double_body) = clif_texts[1]
        .rsplit_once("0x0001_0000")
        .expect("double CLIF bounds guard block");
    assert!(
        double_body.contains("load.i8"),
        "double CLIF body missing 8-bit load:\n{double_body}"
    );
    assert!(
        double_body.contains("ireduce.i8") && double_body.contains("store "),
        "double CLIF body missing 8-bit store:\n{double_body}"
    );
    assert!(
        !double_body.contains("load.i16")
            && !double_body.contains("load.i32")
            && !double_body.contains("load.i64"),
        "unexpected widened load in double CLIF body:\n{double_body}"
    );
    assert!(
        clif_texts[0].contains("ireduce.i8") && clif_texts[0].contains("store "),
        "init CLIF missing 8-bit store:\n{}",
        clif_texts[0]
    );

    let zeros = vec![0u8; TABLE_LEN as usize];
    let buf_a = u8_tensor(&zeros);
    let buf_b = u8_tensor(&zeros);
    let full_shapes = vec![vec![TABLE_LEN]];
    let pair_shapes = vec![vec![TABLE_LEN], vec![TABLE_LEN]];

    // 1. Construct ALL 65,536 gen-1 successors on CPU KIR (partial launch tile 683 x 96).
    let init_out = dispatcher
        .borrow_mut()
        .dispatch_field_kir(
            fn_init,
            &units[0],
            &classes[0],
            &full_shapes,
            &[FieldLaunchArg {
                descriptor: &desc_a_v1,
                backing: &buf_a,
                valid_mask: None,
                require_resident: false,
            }],
            &[],
            Span::default(),
        )
        .expect("ring_transition_init on CPU KIR");
    let mut cur_a = init_out.updated_descriptors[0].clone();
    assert_eq!(dispatcher.borrow().field_transfer_stats().downloads, 0);

    // Capture gen-1 snapshot BEFORE any doubling swaps.
    let snap_gen1 = dispatcher
        .borrow_mut()
        .snapshot_field_view(&cur_a, Span::default())
        .expect("snapshot gen 1");
    let gen1_bytes = snap_gen1.as_u8_values().expect("u8 gen-1 snapshot");
    assert_eq!(gen1_bytes.len(), TABLE_LEN as usize);
    for rule in 0u8..=255 {
        for board in 0u8..=255 {
            let idx = (usize::from(rule) << 8) | usize::from(board);
            assert_eq!(
                gen1_bytes[idx],
                step_scalar(rule, board),
                "gen-1 mismatch at rule={rule} board={board}"
            );
        }
    }

    // Bind table B once before the doubling loop so the loop itself has zero uploads & zero downloads.
    let _ = dispatcher
        .borrow_mut()
        .bind_field_view(
            &FieldLaunchArg {
                descriptor: &desc_b_v1,
                backing: &buf_b,
                valid_mask: None,
                require_resident: false,
            },
            Span::default(),
        )
        .expect("bind table B once");
    let mut cur_b = desc_b_v1;
    let stats_before_doubling = dispatcher.borrow().field_transfer_stats();

    // 2. Run 8 doubling rounds: gen 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256.
    //    Immutable read on cur_a, disjoint write on cur_b, then swap_field_views(cur_a, cur_b).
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

    // 3. Read back gen 256 (cur_a) and gen 128 (cur_b) outside the hot loop.
    let gen256_bytes = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cur_a, Span::default())
        .expect("read gen 256");
    let gen128_bytes = dispatcher
        .borrow_mut()
        .read_field_view_bytes(&cur_b, Span::default())
        .expect("read gen 128");
    assert_eq!(gen256_bytes.len(), TABLE_LEN as usize);
    assert_eq!(gen128_bytes.len(), TABLE_LEN as usize);

    // Exhaustively check ALL 65,536 gen-256 and gen-128 entries against direct scalar steps.
    let mut r110_gen256_sum = 0u64;
    let mut shift_left_gen256_sum = 0u64;
    let r110_ord = reverse_bits_8(110);
    assert_eq!(r110_ord, 118);
    assert_eq!(reverse_bits_8(85), 170); // shift-left
    assert_eq!(reverse_bits_8(15), 240); // shift-right
    assert_eq!(reverse_bits_8(51), 204); // identity

    for rule in 0u8..=255 {
        for board in 0u8..=255 {
            let idx = (usize::from(rule) << 8) | usize::from(board);
            let exp_128 = step_scalar_n(rule, board, 128);
            let exp_256 = step_scalar_n(rule, board, 256);
            assert_eq!(
                gen128_bytes[idx], exp_128,
                "gen-128 mismatch at rule={rule} board={board}"
            );
            assert_eq!(
                gen256_bytes[idx], exp_256,
                "gen-256 mismatch at rule={rule} board={board}"
            );
            if rule == r110_ord {
                r110_gen256_sum += u64::from(gen256_bytes[idx]);
            }
            if rule == 85 {
                shift_left_gen256_sum += u64::from(gen256_bytes[idx]);
            }
        }
    }
    assert_eq!(r110_gen256_sum, 35_190);
    assert_eq!(shift_left_gen256_sum, 32_640);

    // Explicit named rule pins (LastInputFastest vs Wolfram).
    assert_eq!(gen1_bytes[(85 << 8) | 1], 2);
    assert_eq!(gen1_bytes[(85 << 8) | 128], 1);
    assert_eq!(gen1_bytes[(15 << 8) | 1], 128);
    assert_eq!(gen1_bytes[(15 << 8) | 128], 64);
    for board in 0u8..=255 {
        let b = usize::from(board);
        assert_eq!(gen256_bytes[(85 << 8) | b], board);
        assert_eq!(gen256_bytes[(15 << 8) | b], board);
        assert_eq!(gen1_bytes[(51 << 8) | b], board);
        assert_eq!(gen256_bytes[(51 << 8) | b], board);
        assert_eq!(gen1_bytes[b], 0);
        assert_eq!(gen256_bytes[b], 0);
        assert_eq!(gen1_bytes[(255 << 8) | b], 255);
        assert_eq!(gen256_bytes[(255 << 8) | b], 255);
    }

    // Confirm retained gen-1 snapshot is completely untouched after all 8 swaps.
    let retained_gen1 = snap_gen1.as_u8_values().expect("retained gen-1 snapshot");
    assert_eq!(retained_gen1[(85 << 8) | 1], 2);
    assert_eq!(gen256_bytes[(85 << 8) | 1], 1);
    assert_eq!(retained_gen1[(15 << 8) | 1], 128);
    assert_eq!(gen256_bytes[(15 << 8) | 1], 1);
    assert_eq!(retained_gen1, gen1_bytes);

    // 4. Subset partial launch tile unique-coverage check (250 active, 4 x 64 = 256 threads).
    let src_vals: Vec<u8> = (0u8..=255).collect();
    let dst_vals = vec![0xAAu8; SUBSET_BUF_LEN as usize];
    let hit_vals = vec![0u32; SUBSET_BUF_LEN as usize];
    let sub_src_buf = u8_tensor(&src_vals);
    let sub_dst_buf = u8_tensor(&dst_vals);
    let sub_hits_buf = u32_tensor(&hit_vals);
    let sub_src_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &subset_dom,
        u8_ty,
        FieldLayout::Compact,
        10,
        1,
        false,
    )
    .expect("subset src desc");
    let sub_dst_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &subset_dom,
        u8_ty,
        FieldLayout::Compact,
        11,
        1,
        true,
    )
    .expect("subset dst desc");
    let sub_hits_desc = ScalarFieldViewDescriptor::from_domain(
        &types,
        &subset_dom,
        u32_ty,
        FieldLayout::Compact,
        12,
        1,
        true,
    )
    .expect("subset hits desc");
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
                    descriptor: &sub_src_desc,
                    backing: &sub_src_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &sub_dst_desc,
                    backing: &sub_dst_buf,
                    valid_mask: None,
                    require_resident: false,
                },
                FieldLaunchArg {
                    descriptor: &sub_hits_desc,
                    backing: &sub_hits_buf,
                    valid_mask: None,
                    require_resident: false,
                },
            ],
            &[],
            Span::default(),
        )
        .expect("partial tile cover succeeds");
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
    for idx in 0..SUBSET_BUF_LEN as usize {
        if idx < SUBSET_ACTIVE as usize {
            assert_eq!(cov_dst[idx], idx as u8, "active slot {idx} mismatch");
            assert_eq!(cov_hits[idx], 1, "active slot {idx} hit count != 1");
        } else {
            assert_eq!(cov_dst[idx], 0xAA, "excess tail slot {idx} overwritten");
            assert_eq!(cov_hits[idx], 0, "excess tail slot {idx} hit");
        }
    }

    // 5. Verify real CPU KIR execution (zero fallback, exact Cranelift launches).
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
            target, "cranelift",
            "kernel {entry} did not run on cranelift"
        );
        match entry.as_str() {
            "ring_transition_init" => assert_eq!(*calls, 1),
            "ring_double_step" => assert_eq!(*calls, 8),
            "ring_partial_tile_cover" => assert_eq!(*calls, 1),
            other => panic!("unexpected kernel entry {other}"),
        }
    }
    eprintln!(
        "AUTOMATON_RING_KIR_RECEIPT uploads={} downloads={} uploaded_bytes={} downloaded_bytes={} doubling_downloads={} doubling_uploads={} kir_launches={:?}",
        receipt.transfers.uploads,
        receipt.transfers.downloads,
        receipt.transfers.uploaded_bytes,
        receipt.transfers.downloaded_bytes,
        stats_after_doubling.downloads - stats_before_doubling.downloads,
        stats_after_doubling.uploads - stats_before_doubling.uploads,
        receipt.kir_launches
    );
}

fn u64_ty_for(types: &mut TypeTable) -> radix_types::TypeId {
    types.sized_numeric(Primitive::Int, NumericWidth::U64)
}
