//! Dispatch records: made from a program and its printed artifact, ordered
//! into total class lists, selected by extents, and serialized.
use crate::common::*;
use radix_kir::printer::{Artifact, Binding, BindingSource, PrintedStage};
use radix_kir::{
    BoundParam, ClassPredicate, DispatchRecord, ExtentBindings, Launch, Printed, Program,
    RecordError, Scratch, ScratchInit, Size, SizeError, StageSpan, Target, Type, check_classes,
    select_resolved,
};

fn class(name: &str, selection: Option<ClassPredicate>, workgroup: u64) -> (Program, Printed) {
    let mut program = program_with_launch(
        &Target::metal(),
        io_params(),
        vec![],
        Launch::linear(Size::lit(workgroup), Size::extent("in", 0)),
    );
    name.clone_into(&mut program.name);
    program.selection = selection;
    program.stages[0].span = StageSpan::Replicate;
    let stages = program
        .stages
        .iter()
        .map(|stage| PrintedStage {
            entry: format!("kir_{name}"),
            launch: stage.launch.clone(),
            bindings: {
                let mut bindings: Vec<_> = stage
                    .params()
                    .iter()
                    .filter_map(BoundParam::of)
                    .enumerate()
                    .map(|(slot, param)| Binding {
                        slot: u32::try_from(slot).unwrap(),
                        source: BindingSource::Param(param),
                    })
                    .collect();
                let block =
                    radix_kir::ConstantsBlock::layout(stage.name(), stage.params()).unwrap();
                bindings.push(Binding {
                    slot: u32::try_from(bindings.len()).unwrap(),
                    source: BindingSource::Constants(block),
                });
                bindings
            },
        })
        .collect();
    let printed = Printed {
        artifact: Artifact::Text(String::new()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    };
    (program, printed)
}

fn record(name: &str, selection: Option<ClassPredicate>, workgroup: u64) -> DispatchRecord {
    let (program, printed) = class(name, selection, workgroup);
    DispatchRecord::new(&program, &printed).unwrap()
}

fn narrow() -> ClassPredicate {
    ClassPredicate::Compare {
        lhs: Size::extent("in", 0),
        op: radix_kir::ir::CompareOp::Le,
        rhs: Size::lit(256),
    }
}

#[test]
fn a_record_carries_the_stage_entry_launch_bindings_and_span() {
    let r = record("narrow", Some(narrow()), 32);
    assert_eq!(r.selection, narrow());
    assert_eq!(r.stages[0].entry, "kir_narrow");
    assert_eq!(r.stages[0].span, StageSpan::Replicate);
    assert_eq!(r.stages[0].bindings.len(), 3);
    assert!(matches!(
        &r.stages[0].bindings[2].source,
        BindingSource::Constants(_)
    ));
    // A program with no selection is `Always`.
    assert_eq!(record("any", None, 128).selection, ClassPredicate::Always);
    // A printed launch that is not the program's is refused.
    let (program, mut printed) = class("bad", None, 32);
    printed.stages[0].launch = Launch::linear(Size::lit(64), Size::lit(1));
    assert_eq!(
        DispatchRecord::new(&program, &printed),
        Err(RecordError::Mismatch("launch"))
    );
}

#[test]
fn class_lists_are_total_and_selected_in_order() {
    let classes = vec![
        record("narrow", Some(narrow()), 32),
        record("standard", None, 128),
    ];
    check_classes(&classes).unwrap();
    let mut slot_of = |name: &str| (name == "in").then_some(0u32);
    let classes: Vec<_> = classes
        .iter()
        .map(|class| class.resolve(&mut slot_of))
        .collect();
    let mut small = ExtentBindings::new();
    small.set_slot(0, &[100]);
    let mut large = ExtentBindings::new();
    large.set_slot(0, &[1000]);
    assert_eq!(select_resolved(&classes, &small).unwrap(), Some(0));
    assert_eq!(select_resolved(&classes, &large).unwrap(), Some(1));

    assert_eq!(check_classes(&[]), Err(RecordError::NoClasses));
    assert!(matches!(
        check_classes(&[record("narrow", Some(narrow()), 32)]),
        Err(RecordError::NotTotal { .. })
    ));
    assert!(matches!(
        check_classes(&[record("a", None, 32), record("b", None, 128)]),
        Err(RecordError::Unreachable { .. })
    ));
}

#[test]
fn a_resolved_class_selects_and_evaluates_from_slot_keyed_extents() {
    let scratch = Scratch {
        name: "partials".into(),
        elem: Type::Scalar(radix_kir::ScalarType::F32),
        len: Size::extent("in", 0),
        init: ScratchInit::Zero,
    };
    let mut narrow_class = record("narrow", Some(narrow()), 32);
    let mut standard = record("standard", None, 128);
    narrow_class.scratch.push(scratch.clone());
    standard.scratch.push(scratch);

    let mut slot_of = |name: &str| (name == "in").then_some(0u32);
    let classes = [
        narrow_class.resolve(&mut slot_of),
        standard.resolve(&mut slot_of),
    ];

    let mut small = ExtentBindings::new();
    small.set_slot(0, &[100]);
    let mut large = ExtentBindings::new();
    large.set_slot(0, &[1000]);
    assert_eq!(select_resolved(&classes, &small).unwrap(), Some(0));
    assert_eq!(select_resolved(&classes, &large).unwrap(), Some(1));

    // The grid and the scratch length follow the same slot-keyed extents.
    let (workgroup, grid) = classes[1].stages[0].launch.eval(&small).unwrap();
    assert_eq!(workgroup, [128, 1, 1]);
    assert_eq!(grid, [100, 1, 1]);
    assert_eq!(classes[1].scratch[0].eval(&small), Ok(100));

    let mut wide = ExtentBindings::new();
    wide.set_slot(0, &[65536, 65536]);
    assert_eq!(
        classes[0]
            .check_index_domain(&wide)
            .map_err(|error| error.buffer),
        Err("in".to_owned())
    );

    // A name the slot map does not know fails only when evaluated.
    let unresolved = record("narrow", Some(narrow()), 32).resolve(&mut |_name| None);
    assert_eq!(
        select_resolved(&[unresolved], &small),
        Err(SizeError::UnboundExtent {
            buffer: "in".into(),
            axis: 0
        })
    );
}

#[test]
fn records_round_trip_through_serialization() {
    let classes = vec![
        record("narrow", Some(narrow()), 32),
        record("standard", None, 128),
    ];
    let text = serde_json::to_string(&classes).unwrap();
    let back: Vec<DispatchRecord> = serde_json::from_str(&text).unwrap();
    assert_eq!(back, classes);
}

#[test]
fn a_record_names_a_tensor_outside_the_index_domain() {
    use radix_kir::printer::{Binding, BindingSource};
    let mut class = record("wide", None, 32);
    class.stages.push(radix_kir::StageRecord {
        wide_buffers: Vec::new(),
        no_buffer_reads: false,
        entry: "k".into(),
        launch: radix_kir::Launch::linear(Size::lit(1), Size::lit(1)),
        bindings: vec![Binding {
            slot: 0,
            source: BindingSource::Param(radix_kir::BoundParam::buffer(
                "in",
                radix_kir::ScalarType::F32,
                radix_kir::Access::Read,
            )),
        }],
        span: StageSpan::Replicate,
    });
    let class = class.resolve(&mut |name| (name == "in").then_some(0u32));
    let mut fits = ExtentBindings::new();
    fits.set_slot(0, &[65536, 65535]);
    assert_eq!(class.check_index_domain(&fits), Ok(()));
    let mut wide = ExtentBindings::new();
    wide.set_slot(0, &[65536, 65536]);
    assert_eq!(
        class.check_index_domain(&wide).map_err(|e| e.buffer),
        Err("in".to_owned())
    );
}

#[test]
fn a_stage_record_holding_a_constants_block_round_trips() {
    use radix_kir::printer::ConstantsBlock;
    let mut class = record("constants", None, 32);
    let block = ConstantsBlock::layout(
        "k_constants",
        &[
            radix_kir::Param::Extent {
                buffer: "in".into(),
                axis: 0,
            },
            radix_kir::Param::Range {
                name: "window".into(),
            },
        ],
    )
    .unwrap();
    class.stages.push(radix_kir::StageRecord {
        wide_buffers: Vec::new(),
        no_buffer_reads: false,
        entry: "k".into(),
        launch: radix_kir::Launch::linear(Size::lit(1), Size::lit(1)),
        bindings: vec![Binding {
            slot: 0,
            source: BindingSource::Constants(block),
        }],
        span: StageSpan::Replicate,
    });
    let text = serde_json::to_string(&class).unwrap();
    let back: radix_kir::DispatchRecord = serde_json::from_str(&text).unwrap();
    assert_eq!(back, class);
}

#[test]
fn resolved_stage_collects_every_constants_block_extent() {
    let mut class = record("constants", None, 32);
    let block = radix_kir::ConstantsBlock::layout(
        "k_constants",
        &[
            radix_kir::Param::Extent {
                buffer: "in".into(),
                axis: 0,
            },
            radix_kir::Param::Range {
                name: "window".into(),
            },
            radix_kir::Param::Extent {
                buffer: "other".into(),
                axis: 1,
            },
        ],
    )
    .unwrap();
    class.stages[0].bindings = vec![Binding {
        slot: 0,
        source: BindingSource::Constants(block),
    }];
    let resolved = class.resolve(&mut |name| (name == "in").then_some(3));
    assert_eq!(
        resolved.stages[0].extents,
        vec![
            radix_kir::SlotSize::Extent {
                slot: Some(3),
                buffer: "in".into(),
                axis: 0
            },
            radix_kir::SlotSize::Extent {
                slot: None,
                buffer: "other".into(),
                axis: 1
            },
        ]
    );
}

#[test]
fn tiled_stride_resolves_by_binding_slot() {
    let mut record = record("tiled", None, 32);
    record.stages[0].span = StageSpan::SplitWorkgroupsTiled {
        range: "window".into(),
        workgroups_per_unit: 1,
        tile: radix_kir::WriteTile {
            rows: 4,
            columns: 2,
            stride_bytes: Size::extent("in", 0),
        },
        owned: Vec::new(),
        reads: Vec::new(),
    };
    let resolved = record.resolve(&mut |name| (name == "in").then_some(3));
    let mut extents = ExtentBindings::new();
    extents.set_slot(3, &[20]);
    assert_eq!(
        resolved.stages[0]
            .tile_stride
            .as_ref()
            .unwrap()
            .eval(&extents)
            .unwrap(),
        20
    );
    let mut missing = ExtentBindings::new();
    missing.set_slot(0, &[20]);
    assert!(
        resolved.stages[0]
            .tile_stride
            .as_ref()
            .unwrap()
            .eval(&missing)
            .is_err()
    );
}

#[test]
fn record_proves_absence_of_reads_conservatively() {
    use radix_kir::ir::{Expr, Stmt};
    use radix_kir::program::StageWork;
    let (mut program, printed) = class("reads", None, 32);
    let StageWork::Kernel(kernel) = &mut program.stages[0].work else {
        unreachable!()
    };
    kernel.body = vec![store_f32("out", thread_x(), Expr::f32(0.0))];
    assert!(DispatchRecord::new(&program, &printed).unwrap().stages[0].no_buffer_reads);
    let StageWork::Kernel(kernel) = &mut program.stages[0].work else {
        unreachable!()
    };
    kernel.domain = radix_kir::program::KernelDomain::Lane;
    kernel.params.push(radix_kir::Param::Scalar {
        name: "index".into(),
        ty: radix_kir::ScalarType::I64.into(),
    });
    kernel.body = vec![Stmt::If {
        cond: Expr::compare(radix_kir::ir::CompareOp::Eq, thread_x(), lit(0)),
        then_block: vec![store_f32(
            "out",
            thread_x(),
            load_f32("in", Expr::ScalarOf("index".into())),
        )],
        else_block: vec![],
    }];
    assert!(!DispatchRecord::new(&program, &printed).unwrap().stages[0].no_buffer_reads);
    assert!(radix_kir::lane_read_windows(&program.stages[0]).is_empty());
    let StageWork::Kernel(kernel) = &mut program.stages[0].work else {
        unreachable!()
    };
    kernel.body = vec![Stmt::Atomic {
        op: radix_kir::ir::AtomicOp::Add,
        target: buf("out", thread_x()),
        value: lit(1),
        expected: None,
        scope: radix_kir::ir::Scope::Device,
        order: radix_kir::ir::MemoryOrder::Relaxed,
        result: None,
    }];
    assert!(!DispatchRecord::new(&program, &printed).unwrap().stages[0].no_buffer_reads);
    let mut serialized =
        serde_json::to_value(DispatchRecord::new(&program, &printed).unwrap()).unwrap();
    serialized["stages"][0]
        .as_object_mut()
        .unwrap()
        .remove("no_buffer_reads");
    let old: DispatchRecord = serde_json::from_value(serialized).unwrap();
    assert!(!old.stages[0].no_buffer_reads);
}
