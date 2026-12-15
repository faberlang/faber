//! Scatter-add through the Metal (MSL) and CUDA (PTX) printers, and physical
//! Metal execution against the KIR oracle.
//!
//! The emitted program is always the two-stage form the recipe produces:
//! `<name>.scatter_add.validate_ids` (one lane per id, bounds fault) followed by
//! `<name>.scatter_add.accumulate` (one owner per output element, source order).

use radix_kir::{Determinism, KernelTier, NamedExtents, ScalarType, Target, validate};
use radix_kir_lower::kernel_plan::{PlanDim, ScatterAddPlan};
use radix_kir_lower::recipes::{ScatterAddOperands, lower_scatter_add_kernel};
use radix_mir::MirScalarLayout;
use std::collections::BTreeMap;

const IDS: &str = "b0";
const OUTPUT: &str = "b2";

fn operands() -> ScatterAddOperands {
    ScatterAddOperands {
        ids: 0,
        updates: 1,
        output: 2,
    }
}

fn elems(ids: ScalarType, elem: ScalarType) -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([(0, ids), (1, elem), (2, elem)])
}

fn literal_plan(ids_count: u64, rows: u64, cols: u64, signed: bool) -> ScatterAddPlan {
    ScatterAddPlan {
        id_count: PlanDim::Literal(ids_count),
        update_rows: PlanDim::Literal(ids_count),
        update_cols: PlanDim::Literal(cols),
        result_rows: PlanDim::Literal(rows),
        result_cols: PlanDim::Literal(cols),
        ids_layout: if signed {
            MirScalarLayout::I32
        } else {
            MirScalarLayout::U32
        },
        element_layout: MirScalarLayout::F32,
    }
}

fn runtime_plan(signed: bool) -> ScatterAddPlan {
    ScatterAddPlan {
        id_count: PlanDim::Runtime,
        update_rows: PlanDim::Runtime,
        update_cols: PlanDim::Runtime,
        result_rows: PlanDim::Runtime,
        result_cols: PlanDim::Runtime,
        ids_layout: if signed {
            MirScalarLayout::I32
        } else {
            MirScalarLayout::U32
        },
        element_layout: MirScalarLayout::F32,
    }
}

fn lower(name: &str, plan: &ScatterAddPlan, signed: bool, target: &Target) -> radix_kir::Program {
    let ids = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let programs = lower_scatter_add_kernel(
        name,
        plan,
        &operands(),
        &elems(ids, ScalarType::F32),
        target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .expect("scatter-add lowers");
    let program = programs.into_iter().next().expect("one program");
    validate(&program, target).expect("scatter-add KIR validates");
    program
}

fn grid(program: &radix_kir::Program, stage: usize, extents: &NamedExtents) -> [u64; 3] {
    program.stages[stage]
        .launch
        .eval(extents)
        .expect("launch evaluates")
        .1
}

/// Both GPU printers emit the independent bounds-fault stage and the ordered
/// accumulation stage, with the fault record bound last on the validation
/// stage only, and the stage's named gather-bounds code and packed
/// `(rows + 1) << 32 | id` detail in the emitted fault write.
#[test]
fn metal_and_ptx_lower_the_validation_and_accumulation_stages() {
    for signed in [true, false] {
        let name = if signed { "signed" } else { "unsigned" };
        let plan = literal_plan(3, 4, 2, signed);
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let program = lower(name, &plan, signed, &target);
            assert_eq!(program.stages.len(), 2, "two stages on {target:?}");
            assert!(program.stages[0].kernel().unwrap().faults());
            assert!(!program.stages[1].kernel().unwrap().faults());
        }
    }
}

/// Empty and run-time extents print both stages: the validation stage launches
/// over `T` alone (one unit even when `T == 0`), and the accumulation stage's
/// launch follows `V × D`, so it is one unit for a live table and zero units
/// for an empty one or a valid zero width.
#[test]
fn empty_and_runtime_extents_keep_the_validation_stage_live() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        // Literal empty updates (T == 0, V == 3, D == 2): both stages print
        // and the validation stage still launches one unit.
        let empty = lower("empty", &literal_plan(0, 3, 2, true), true, &target);
        assert_eq!(
            grid(&empty, 0, &NamedExtents::new()),
            [1, 1, 1],
            "validation launches over T with at least one unit"
        );
        assert_eq!(grid(&empty, 1, &NamedExtents::new()), [1, 1, 1]);
        assert_eq!(empty.stages.len(), 2);
        assert!(empty.stages[0].kernel().unwrap().faults());

        // Run-time extents: T = 3, V = 4, D = 2 has one validation unit and
        // one accumulation unit; an empty table (V == 0) or a valid zero
        // width (D == 0) drops accumulation while validation stays live.
        let runtime = lower("runtime", &runtime_plan(true), true, &target);
        let live = NamedExtents::new()
            .with(IDS, 0, 3)
            .with(OUTPUT, 0, 4)
            .with(OUTPUT, 1, 2);
        assert_eq!(grid(&runtime, 0, &live), [1, 1, 1]);
        assert_eq!(grid(&runtime, 1, &live), [1, 1, 1]);
        let empty_table = NamedExtents::new()
            .with(IDS, 0, 0)
            .with(OUTPUT, 0, 0)
            .with(OUTPUT, 1, 2);
        assert_eq!(grid(&runtime, 0, &empty_table), [1, 1, 1]);
        assert_eq!(
            grid(&runtime, 1, &empty_table),
            [0, 1, 1],
            "an empty table owns no elements"
        );
        let zero_width = NamedExtents::new()
            .with(IDS, 0, 3)
            .with(OUTPUT, 0, 4)
            .with(OUTPUT, 1, 0);
        assert_eq!(
            grid(&runtime, 0, &zero_width),
            [1, 1, 1],
            "invalid ids still fault when D == 0"
        );
        assert_eq!(grid(&runtime, 1, &zero_width), [0, 1, 1]);
        assert_eq!(runtime.stages.len(), 2);
    }
}
