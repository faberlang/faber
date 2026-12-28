//! The span proof per kernel plan (rule 18).

use super::*;

const LINEAR: LaunchGeometry = LaunchGeometry::new([4, 1, 1], [64, 1, 1]);

fn lane_grid() -> CollectionKernelPlan {
    CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 1,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    }
}

/// A call over a 256-lane `f32` domain at slot 0 writing slot 1.
fn facts<'a>(
    plan: &'a CollectionKernelPlan,
    shapes: &'a [Vec<u64>],
    written: &'a [WrittenBinding],
    geometries: &'a [LaunchGeometry],
) -> SpanFacts<'a> {
    SpanFacts {
        plan,
        lane_range: Some(3),
        shapes,
        written,
        write_maps: None,
        scalar_args: &[],
        record: Some((2, 16)),
        partials: None,
        prefixes: None,
        scan: None,
        geometries,
    }
}

fn full_write(argument: usize, len_bytes: u64) -> BindingWriteRange {
    BindingWriteRange {
        argument,
        offset_bytes: 0,
        len_bytes,
    }
}

fn written(slot: usize, span_bytes: u64) -> WrittenBinding {
    WrittenBinding {
        position: slot,
        binding: slot as u32,
        slot,
        span_bytes,
        width: 4,
    }
}

#[test]
fn a_lane_local_lane_grid_kernel_splits() {
    let plan = lane_grid();
    let shapes = [vec![16, 16], vec![16, 16]];
    let writes = [written(1, 256 * 4)];
    let mut span_facts = facts(&plan, &shapes, &writes, &[LINEAR]);
    let maps = [LaneWriteMap {
        binding: 1,
        prefix: vec![],
    }];
    span_facts.write_maps = Some(&maps);
    let spans = launch_spans(&span_facts);
    assert_eq!(
        spans,
        vec![LaunchSpan::Split {
            lane_range_arg: radix_device_core::runtime::InlineWord {
                argument: 3,
                offset_bytes: 0
            },
            lanes: 256,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: vec![2],
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        }]
    );
}

#[test]
fn a_missing_lane_write_map_never_guesses_whole_shape_ownership() {
    let plan = lane_grid();
    let shapes = [vec![4, 4], vec![4, 4]];
    let writes = [written(1, 16 * 4)];
    let expected = vec![LaunchSpan::First {
        written: vec![full_write(1, 16 * 4), full_write(2, 16)],
        local: Vec::new(),
        reason: SpanFallback::WritesNotLaneLocal,
    }];
    assert_eq!(
        launch_spans(&facts(&plan, &shapes, &writes, &[LINEAR])),
        expected
    );
    let mut not_a_lane_slice = facts(&plan, &shapes, &writes, &[LINEAR]);
    not_a_lane_slice.write_maps = Some(&[]);
    assert_eq!(launch_spans(&not_a_lane_slice), expected);
}

#[test]
fn a_lane_grid_write_off_the_lane_domain_runs_on_one_partition() {
    let plan = lane_grid();
    let shapes = [vec![16, 16], vec![512]];
    let writes = [written(1, 512 * 4)];
    let spans = launch_spans(&facts(&plan, &shapes, &writes, &[LINEAR]));
    assert_eq!(
        spans,
        vec![LaunchSpan::First {
            written: vec![full_write(1, 512 * 4), full_write(2, 16)],
            local: Vec::new(),
            reason: SpanFallback::WritesNotLaneLocal,
        }]
    );
}

#[test]
fn a_lane_grid_kernel_without_a_lane_range_or_linear_grid_does_not_split() {
    let plan = lane_grid();
    let shapes = [vec![256], vec![256]];
    let writes = [written(1, 256 * 4)];
    let mut no_range = facts(&plan, &shapes, &writes, &[LINEAR]);
    no_range.lane_range = None;
    assert!(matches!(
        launch_spans(&no_range)[..],
        [LaunchSpan::First {
            reason: SpanFallback::NoLaneRange,
            ..
        }]
    ));
    let square = [LaunchGeometry::new([4, 4, 1], [8, 8, 1])];
    assert!(matches!(
        launch_spans(&facts(&plan, &shapes, &writes, &square))[..],
        [LaunchSpan::First {
            reason: SpanFallback::NotLinear,
            ..
        }]
    ));
}

#[test]
fn a_single_lane_kernel_replicates() {
    let plan = CollectionKernelPlan::SingleLane;
    let shapes = [vec![8], vec![1]];
    let writes = [written(1, 4)];
    let one = [LaunchGeometry::new([1, 1, 1], [1, 1, 1])];
    assert_eq!(
        launch_spans(&facts(&plan, &shapes, &writes, &one)),
        vec![LaunchSpan::Replicate]
    );
}

#[test]
fn a_recipe_runs_on_one_partition_and_broadcasts_its_writes() {
    let plan = CollectionKernelPlan::Elementwise;
    let shapes = [vec![256], vec![256]];
    let writes = [written(1, 256 * 4)];
    assert_eq!(
        launch_spans(&facts(&plan, &shapes, &writes, &[LINEAR])),
        vec![LaunchSpan::First {
            written: vec![full_write(1, 256 * 4), full_write(2, 16)],
            local: Vec::new(),
            reason: SpanFallback::Recipe,
        }]
    );
}

#[test]
fn a_staged_launch_keeps_its_partials_local_until_the_last_stage() {
    let plan = lane_grid();
    let shapes = [vec![256], vec![1]];
    let writes = [written(1, 4)];
    let mut staged = facts(&plan, &shapes, &writes, &[LINEAR, LINEAR]);
    staged.partials = Some(4);
    assert_eq!(
        launch_spans(&staged),
        vec![
            LaunchSpan::First {
                written: Vec::new(),
                local: vec![4],
                reason: SpanFallback::Staged,
            },
            LaunchSpan::First {
                written: vec![full_write(1, 4), full_write(2, 16)],
                local: Vec::new(),
                reason: SpanFallback::Staged,
            },
        ]
    );
}

/// A `reduce via max` over a rank-2 `f32` source: a 16-byte partial (value,
/// two coordinates, seen).
fn grid_reduce() -> CollectionKernelPlan {
    CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: 2,
        group_shape: None,
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout {
            value_bytes: 4,
            coordinates: 2,
            seen: true,
        },
    }
}

/// The facts of a grid reduction call with `workgroups` first-stage workgroups:
/// source at slot 0, destination at slot 1, partials at position 2, the
/// range at position 3, no fault record.
fn grid_reduce_facts<'a>(
    plan: &'a CollectionKernelPlan,
    shapes: &'a [Vec<u64>],
    written: &'a [WrittenBinding],
    geometries: &'a [LaunchGeometry],
) -> SpanFacts<'a> {
    SpanFacts {
        plan,
        lane_range: Some(3),
        shapes,
        written,
        write_maps: None,
        scalar_args: &[],
        record: None,
        partials: Some(2),
        prefixes: None,
        scan: None,
        geometries,
    }
}

fn grid_reduce_stages(workgroups: u32) -> [LaunchGeometry; 2] {
    [
        LaunchGeometry::new([workgroups, 1, 1], [256, 1, 1]),
        LaunchGeometry::new([1, 1, 1], [256, 1, 1]),
    ]
}

#[test]
fn a_grid_reduction_splits_stage_one_by_workgroup_and_replicates_stage_two() {
    let plan = grid_reduce();
    let shapes = [vec![600, 500], vec![4]];
    let writes = [written(1, 16)];
    let stages = grid_reduce_stages(1024);
    assert_eq!(
        launch_spans(&grid_reduce_facts(&plan, &shapes, &writes, &stages)),
        vec![
            LaunchSpan::SplitWorkgroups {
                range_arg: radix_device_core::runtime::InlineWord {
                    argument: 3,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 2,
                    base_bytes: 0,
                    bytes_per_unit: 16,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: Vec::new(),
                slab_bindings: Vec::new(),
            },
            LaunchSpan::Replicate,
        ]
    );
}

/// Fewer workgroups than partitions is the runtime's to share out (the extra
/// partitions take empty shares): the plan does not depend on the count.
#[test]
fn a_grid_reduction_with_one_workgroup_still_splits_and_replicates() {
    let plan = grid_reduce();
    let shapes = [vec![3, 5], vec![4]];
    let writes = [written(1, 16)];
    let stages = grid_reduce_stages(1);
    assert!(matches!(
        launch_spans(&grid_reduce_facts(&plan, &shapes, &writes, &stages))[..],
        [LaunchSpan::SplitWorkgroups { .. }, LaunchSpan::Replicate]
    ));
}

#[test]
fn a_grid_reduction_without_a_range_input_runs_on_one_partition() {
    let plan = grid_reduce();
    let shapes = [vec![600, 500], vec![4]];
    let writes = [written(1, 16)];
    let stages = grid_reduce_stages(1024);
    let mut no_range = grid_reduce_facts(&plan, &shapes, &writes, &stages);
    no_range.lane_range = None;
    assert_eq!(
        launch_spans(&no_range),
        vec![
            LaunchSpan::First {
                written: Vec::new(),
                local: vec![2],
                reason: SpanFallback::NoLaneRange,
            },
            LaunchSpan::First {
                written: vec![full_write(1, 16)],
                local: Vec::new(),
                reason: SpanFallback::NoLaneRange,
            },
        ]
    );
}

fn grouped_grid_reduce() -> CollectionKernelPlan {
    CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: 1,
        group_shape: Some(vec![4]),
        workgroup: 4,
        partials_cap: 8,
        partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout {
            value_bytes: 4,
            coordinates: 0,
            seen: false,
        },
    }
}

fn grouped_grid_reduce_facts<'a>(
    plan: &'a CollectionKernelPlan,
    shapes: &'a [Vec<u64>],
    written: &'a [WrittenBinding],
    geometries: &'a [LaunchGeometry],
) -> SpanFacts<'a> {
    SpanFacts {
        plan,
        lane_range: Some(5),
        shapes,
        written,
        write_maps: None,
        scalar_args: &[],
        record: Some((4, 16)),
        partials: Some(3),
        prefixes: None,
        scan: None,
        geometries,
    }
}

#[test]
fn a_grouped_grid_reduction_splits_flattened_source_bucket_partials() {
    let plan = grouped_grid_reduce();
    let shapes = [vec![9], vec![9], vec![4]];
    let writes = [written(2, 4 * 4)];
    let stages = [
        LaunchGeometry::new([12, 1, 1], [4, 1, 1]),
        LaunchGeometry::new([4, 1, 1], [4, 1, 1]),
    ];

    assert_eq!(
        launch_spans(&grouped_grid_reduce_facts(&plan, &shapes, &writes, &stages,)),
        vec![
            LaunchSpan::SplitWorkgroups {
                range_arg: radix_device_core::runtime::InlineWord {
                    argument: 5,
                    offset_bytes: 0,
                },
                workgroups_per_unit: 1,
                own_writes: vec![UnitWrite {
                    argument: 3,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![4],
                slab_bindings: Vec::new(),
            },
            LaunchSpan::Replicate,
        ]
    );
}

// The static part of the decision, as `faber check --device` reads it.

#[test]
fn plan_span_names_the_static_decision_of_each_plan() {
    assert_eq!(
        plan_span(&lane_grid(), 1, true, false),
        PlanSpan::LaneGrid { source_resource: 0 }
    );
    assert_eq!(
        plan_span(&lane_grid(), 1, false, false),
        PlanSpan::First(SpanFallback::NoLaneRange)
    );
    assert_eq!(
        plan_span(&lane_grid(), 2, true, false),
        PlanSpan::First(SpanFallback::Staged)
    );
    assert_eq!(
        plan_span(&CollectionKernelPlan::SingleLane, 1, false, false),
        PlanSpan::Replicate
    );
    assert_eq!(
        plan_span(&CollectionKernelPlan::Elementwise, 1, true, false),
        PlanSpan::First(SpanFallback::Recipe)
    );
    assert_eq!(
        plan_span(&grid_reduce(), 2, true, true),
        PlanSpan::GridReduce { partial_bytes: 16 }
    );
    assert_eq!(
        plan_span(&grid_reduce(), 2, false, true),
        PlanSpan::First(SpanFallback::NoLaneRange)
    );
    assert_eq!(
        plan_span(&grid_reduce(), 1, true, true),
        PlanSpan::First(SpanFallback::Staged)
    );
}

#[test]
fn virtual_grid_reduction_stays_on_first_partition_with_separate_partials() {
    let mut plan = grid_reduce();
    let CollectionKernelPlan::GridReduce {
        source_resource,
        virtual_extents,
        ..
    } = &mut plan
    else {
        panic!("grid reduction fixture");
    };
    *source_resource = None;
    *virtual_extents = Some(vec![600, 500]);

    for stages in [1, 2, 3] {
        assert_eq!(
            plan_span(&plan, stages, true, true),
            PlanSpan::First(SpanFallback::Staged)
        );
    }
    let shapes = [vec![600, 500], vec![4]];
    let writes = [written(1, 16)];
    let stages = grid_reduce_stages(1024);
    assert_eq!(
        launch_spans(&grid_reduce_facts(&plan, &shapes, &writes, &stages)),
        vec![
            LaunchSpan::First {
                written: Vec::new(),
                local: vec![2],
                reason: SpanFallback::Staged,
            },
            LaunchSpan::First {
                written: vec![full_write(1, 16)],
                local: Vec::new(),
                reason: SpanFallback::Staged,
            },
        ]
    );
}

#[test]
fn shapes_match_by_known_extent_and_named_extent() {
    use Extent::{Known, Size, Unknown};
    let same =
        |a: &[Extent<u8>], b: &[Extent<u8>]| shapes_match(a.iter().copied(), b.iter().copied());
    assert_eq!(
        same(&[Known(4), Size(1)], &[Known(4), Size(1)]),
        ShapeMatch::Same
    );
    assert_eq!(same(&[Known(4)], &[Known(5)]), ShapeMatch::Differ);
    assert_eq!(same(&[Size(1)], &[Size(1), Size(2)]), ShapeMatch::Differ);
    assert_eq!(same(&[Size(1)], &[Size(2)]), ShapeMatch::Unknown);
    assert_eq!(same(&[Size(1)], &[Known(4)]), ShapeMatch::Unknown);
    assert_eq!(same(&[Unknown], &[Unknown]), ShapeMatch::Unknown);
}

#[test]
fn a_lane_grid_writing_the_declared_lane_domain_splits_statically() {
    use Extent::{Known, Size};
    let shapes = [Some(vec![Size(1), Size(2)]), Some(vec![Size(1), Size(2)])];
    assert_eq!(
        static_span(&lane_grid(), true, &shapes, &[1]),
        StaticSpan::Splits
    );
    let literal = [
        Some(vec![Known(2), Known(8)]),
        Some(vec![Known(2), Known(8)]),
    ];
    assert_eq!(
        static_span::<u8>(&lane_grid(), true, &literal, &[1]),
        StaticSpan::Splits
    );
}

#[test]
fn a_lane_grid_writing_off_its_declared_domain_does_not_split() {
    use Extent::{Known, Size};
    let shapes = [Some(vec![Size(1), Size(2)]), Some(vec![Known(24)])];
    assert_eq!(
        static_span(&lane_grid(), true, &shapes, &[1]),
        StaticSpan::First(SpanFallback::WritesNotLaneLocal)
    );
}

#[test]
fn a_lane_grid_whose_writes_only_bound_shapes_decide_is_not_guessed() {
    use Extent::Size;
    let shapes = [Some(vec![Size(1)]), Some(vec![Size(2)])];
    assert_eq!(
        static_span(&lane_grid(), true, &shapes, &[1]),
        StaticSpan::DependsOnShapes
    );
    let undeclared: [Option<Vec<Extent<u8>>>; 2] = [Some(vec![Size(1)]), None];
    assert_eq!(
        static_span(&lane_grid(), true, &undeclared, &[1]),
        StaticSpan::DependsOnShapes
    );
}

#[test]
fn static_span_follows_the_plan_for_every_other_kernel() {
    let none: [Option<Vec<Extent<u8>>>; 0] = [];
    assert_eq!(
        static_span(&CollectionKernelPlan::SingleLane, false, &none, &[]),
        StaticSpan::Replicates
    );
    assert_eq!(
        static_span(&CollectionKernelPlan::Elementwise, false, &none, &[]),
        StaticSpan::First(SpanFallback::Recipe)
    );
    assert_eq!(
        static_span(&grid_reduce(), true, &none, &[]),
        StaticSpan::Splits
    );
    assert_eq!(
        static_span(&grid_reduce(), false, &none, &[]),
        StaticSpan::First(SpanFallback::NoLaneRange)
    );
    assert_eq!(
        static_span(&lane_grid(), false, &none, &[]),
        StaticSpan::First(SpanFallback::NoLaneRange)
    );
}

fn partial_row_facts<'a>(
    plan: &'a CollectionKernelPlan,
    shapes: &'a [Vec<u64>],
    written: &'a [WrittenBinding],
    write_maps: &'a [LaneWriteMap],
    scalar_args: &'a [Value],
    geometries: &'a [LaunchGeometry],
) -> SpanFacts<'a> {
    SpanFacts {
        plan,
        lane_range: Some(4),
        shapes,
        written,
        write_maps: Some(write_maps),
        scalar_args,
        record: Some((3, 16)),
        partials: None,
        prefixes: None,
        scan: None,
        geometries,
    }
}

#[test]
fn a_scalar_row_prefix_splits_only_the_lane_domain_slice() {
    let plan = lane_grid();
    let shapes = [vec![4], vec![3, 4]];
    let writes = [written(1, 3 * 4 * 4)];
    let maps = [LaneWriteMap {
        binding: 1,
        prefix: vec![LaneWriteSelector::Argument(2)],
    }];
    let scalar_args = [Value::Int(0), Value::Int(0), Value::Int(1)];
    let geometry = [LaunchGeometry::new([1, 1, 1], [64, 1, 1])];

    assert_eq!(
        launch_spans(&partial_row_facts(
            &plan,
            &shapes,
            &writes,
            &maps,
            &scalar_args,
            &geometry,
        )),
        vec![LaunchSpan::Split {
            lane_range_arg: radix_device_core::runtime::InlineWord {
                argument: 4,
                offset_bytes: 0
            },
            lanes: 4,
            own_writes: vec![UnitWrite {
                argument: 1,
                base_bytes: 16,
                bytes_per_unit: 4,
                extent: UnitExtent::Whole,
            }],
            min_nonzero_u32: vec![3],
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        }]
    );
}

#[test]
fn an_invalid_scalar_row_prefix_falls_back_without_clamping() {
    let plan = lane_grid();
    let shapes = [vec![4], vec![3, 4]];
    let writes = [written(1, 3 * 4 * 4)];
    let maps = [LaneWriteMap {
        binding: 1,
        prefix: vec![LaneWriteSelector::Argument(2)],
    }];
    let geometry = [LaunchGeometry::new([1, 1, 1], [64, 1, 1])];

    for position in [-1, 3] {
        let scalar_args = [Value::Int(0), Value::Int(0), Value::Int(position)];
        assert_eq!(
            launch_spans(&partial_row_facts(
                &plan,
                &shapes,
                &writes,
                &maps,
                &scalar_args,
                &geometry,
            )),
            vec![LaunchSpan::First {
                written: vec![full_write(1, 3 * 4 * 4), full_write(3, 16)],
                local: Vec::new(),
                reason: SpanFallback::WritesNotLaneLocal,
            }]
        );
    }
}

fn own_write(argument: usize) -> UnitWrite {
    UnitWrite {
        argument,
        base_bytes: 0,
        bytes_per_unit: 4,
        extent: UnitExtent::Whole,
    }
}

/// A lane-grid call's spans: split, one own write, a fault record.
fn split_spans(faults: bool) -> Vec<LaunchSpan> {
    vec![LaunchSpan::Split {
        lane_range_arg: radix_device_core::runtime::InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
        lanes: 256,
        own_writes: vec![own_write(1)],
        min_nonzero_u32: if faults { vec![4] } else { Vec::new() },
        fault_records: Vec::new(),
        slab_bindings: Vec::new(),
    }]
}

/// A whole-grid reduction's spans: partials split, combine replicated.
fn reduce_spans() -> Vec<LaunchSpan> {
    vec![
        LaunchSpan::SplitWorkgroups {
            range_arg: radix_device_core::runtime::InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
            workgroups_per_unit: 1,
            own_writes: vec![own_write(2)],
            min_nonzero_u32: Vec::new(),
            slab_bindings: Vec::new(),
        },
        LaunchSpan::Replicate,
    ]
}

/// The audit's classification is the dispatcher's: a lane grid then the
/// reduction over what it wrote reads `UnboundedRead` for the lane grid (no
/// read set) and `FusableWithPrevious` for the reduction, per entry.
#[test]
fn a_reduction_over_the_previous_lane_grids_write_is_fusable() {
    let mut audit = SpanAudit::default();
    audit.observe("stage2", &lane_grid(), None, vec![10], &split_spans(false));
    audit.observe(
        "wave_speed",
        &grid_reduce(),
        Some(10),
        vec![11],
        &reduce_spans(),
    );
    assert_eq!(
        audit.rows(),
        vec![
            ("stage2".to_owned(), Avoidable::UnboundedRead),
            (
                "wave_speed".to_owned(),
                Avoidable::FusableWithPrevious {
                    into_entry: "stage2".to_owned()
                }
            ),
        ]
    );
}

#[test]
fn a_reduction_is_not_fusable_unless_it_immediately_follows_the_write() {
    // Another buffer.
    let mut other = SpanAudit::default();
    other.observe("stage2", &lane_grid(), None, vec![10], &split_spans(false));
    other.observe(
        "wave_speed",
        &grid_reduce(),
        Some(99),
        vec![11],
        &reduce_spans(),
    );
    assert!(other.rows().iter().all(|(entry, _)| entry != "wave_speed"));
    // A call in between.
    let mut between = SpanAudit::default();
    between.observe("stage2", &lane_grid(), None, vec![10], &split_spans(false));
    between.observe(
        "advance",
        &CollectionKernelPlan::SingleLane,
        None,
        vec![12],
        &[LaunchSpan::Replicate],
    );
    between.observe(
        "wave_speed",
        &grid_reduce(),
        Some(10),
        vec![11],
        &reduce_spans(),
    );
    assert!(
        between
            .rows()
            .iter()
            .all(|(entry, _)| entry != "wave_speed")
    );
    // The previous call was a reduction, not a lane grid.
    let mut reduces = SpanAudit::default();
    reduces.observe("sum", &grid_reduce(), Some(1), vec![10], &reduce_spans());
    reduces.observe("max", &grid_reduce(), Some(10), vec![11], &reduce_spans());
    assert!(reduces.rows().is_empty());
}

#[test]
fn first_launches_and_fault_records_are_classified_from_their_spans() {
    let first = [LaunchSpan::First {
        written: vec![BindingWriteRange {
            argument: 0,
            offset_bytes: 0,
            len_bytes: 16,
        }],
        local: Vec::new(),
        reason: SpanFallback::Recipe,
    }];
    assert_eq!(
        span_avoidables(&first),
        vec![Avoidable::FirstFallback(SpanFallback::Recipe)]
    );
    // A first launch that writes nothing broadcasts nothing.
    let silent = [LaunchSpan::First {
        written: Vec::new(),
        local: vec![0],
        reason: SpanFallback::Staged,
    }];
    assert!(span_avoidables(&silent).is_empty());
    assert_eq!(
        span_avoidables(&split_spans(true)),
        vec![Avoidable::UnboundedRead]
    );
    assert!(span_avoidables(&[LaunchSpan::Replicate]).is_empty());
}

/// Each class names the sync kind it describes and spells itself stably.
#[test]
fn avoidable_classes_name_their_kind_and_spelling() {
    use radix_device_core::runtime::SpanSyncKind;
    let fusable = Avoidable::FusableWithPrevious {
        into_entry: "k3".to_owned(),
    };
    let table = [
        (
            Avoidable::UnboundedRead,
            SpanSyncKind::OwnWriteGather,
            "unbounded-read",
            "no read set",
        ),
        (
            fusable,
            SpanSyncKind::PartialsAllGather,
            "fusable-with-previous",
            "k3",
        ),
        (
            Avoidable::FirstFallback(SpanFallback::Unstated),
            SpanSyncKind::FirstBroadcast,
            "first-fallback",
            "unstated",
        ),
        (
            Avoidable::WholeReadOfSlabCandidate {
                entry: "k4".to_owned(),
                binding: 1,
            },
            SpanSyncKind::OwnWriteGather,
            "whole-read-of-slab-candidate",
            "k4 binding 1",
        ),
        (
            Avoidable::LayoutConflict {
                first_entry: "k1".to_owned(),
                second_entry: "k2".to_owned(),
            },
            SpanSyncKind::Relayout,
            "layout-conflict",
            "k1 then k2",
        ),
        (
            Avoidable::OutputGatherForNextReader {
                next_entry: "k5".to_owned(),
            },
            SpanSyncKind::OwnWriteGather,
            "output-gather-for-next-reader",
            "k5",
        ),
    ];
    for (class, kind, name, detail) in table {
        assert_eq!(class.kind(), kind);
        assert_eq!(class.name(), name);
        assert_eq!(class.detail().as_str(), detail);
    }
}

/// An owned output the next call reads whole is gathered for it; a read of
/// anything else, or by a call that does not follow, is not.
#[test]
fn an_owned_output_read_whole_by_the_next_call_is_gathered_for_it() {
    let writer = AuditCall::new("fill", &lane_grid(), None, vec!["t", "u"])
        .with_roles(vec!["t"], Vec::new());
    let reader = AuditCall::new("bump", &CollectionKernelPlan::SingleLane, None, Vec::new())
        .with_roles(Vec::new(), vec!["t"]);
    assert_eq!(
        output_gather_for_next_reader(Some(&writer), &reader),
        Some(Avoidable::OutputGatherForNextReader {
            next_entry: "bump".to_owned()
        })
    );
    let other = AuditCall::new("bump", &CollectionKernelPlan::SingleLane, None, Vec::new())
        .with_roles(Vec::new(), vec!["u"]);
    assert_eq!(output_gather_for_next_reader(Some(&writer), &other), None);
    assert_eq!(output_gather_for_next_reader(None, &reader), None);
}

/// A relayout is recorded under the entry whose binding asked for it, once.
#[test]
fn a_layout_conflict_is_recorded_once_under_the_second_entry() {
    let mut audit = SpanAudit::default();
    audit.layout_conflict("k1", "k2");
    audit.layout_conflict("k1", "k2");
    assert_eq!(
        audit.rows(),
        vec![(
            "k2".to_owned(),
            Avoidable::LayoutConflict {
                first_entry: "k1".to_owned(),
                second_entry: "k2".to_owned()
            }
        )]
    );
}

#[test]
fn alignment_units_combine_by_least_common_multiple() {
    assert_eq!(
        [
            checked_lcm(1, 8),
            checked_lcm(8, 1),
            checked_lcm(4, 6),
            checked_lcm(8, 8)
        ],
        [Some(8), Some(8), Some(12), Some(8)]
    );
    assert_eq!(checked_lcm(u64::MAX, 2), None);
}

/// Every slab role has a launch form: `LaneOutput` through `LaunchSpan::Split`, the
/// matmul roles through `LaunchSpan::SplitWorkgroups` with `slab_bindings`.
#[test]
fn every_slab_role_has_a_launch_form() {
    for role in [
        SlabRole::LaneOutput,
        SlabRole::MatmulRows,
        SlabRole::MatmulOutputRows,
    ] {
        assert!(role.launchable(), "{role:?}");
    }
}

// ---------------------------------------------------------------------------
// Replica-versus-slab policy: a buffer is a replica unless its full replica
// plus the halo plus the launch's reserved working set exceeds the smallest
// partition's budget, the chosen lane shares coincide
// with the slab's aligned owned rows, and the budget is known.
// ---------------------------------------------------------------------------

fn limits(min_budget: Option<u64>) -> PlacementLimits {
    PlacementLimits {
        min_budget,
        partitions: 2,
    }
}

#[test]
fn a_slab_candidate_that_fits_the_smallest_budget_stays_a_replica() {
    assert_eq!(
        slab_policy(1, limits(Some(4096)), 16, 2048, 0, 0),
        ChosenLayout::Replica {
            reason: "fits per-partition budget (2048 <= 4096 bytes)".to_owned(),
        }
    );
}

#[test]
fn a_slab_candidate_over_the_smallest_budget_becomes_a_slab() {
    assert_eq!(
        slab_policy(1, limits(Some(4096)), 16, 8192, 0, 0),
        ChosenLayout::Slab
    );
}

/// The launch's reserved working set counts toward the budget: a candidate
/// that would fit alone becomes a slab once the bytes already placed before it
/// in binding order push the launch's need past the smallest partition's
/// budget, and one whose need plus reservation still fits names the whole
/// need in its replica reason.
#[test]
fn the_reserved_working_set_pushes_a_fitting_candidate_onto_a_slab() {
    assert_eq!(
        slab_policy(1, limits(Some(4096)), 16, 2048, 0, 4096),
        ChosenLayout::Slab,
        "2048 alone fits 4096, but 2048 + 4096 reserved does not"
    );
    assert_eq!(
        slab_policy(1, limits(Some(4096)), 16, 2048, 0, 1024),
        ChosenLayout::Replica {
            reason: "fits per-partition budget (3072 <= 4096 bytes)".to_owned(),
        }
    );
}

/// A settled binding counts at its full replica size when the policy keeps it
/// a replica, and at its widest share plus the halo when it became a slab; a
/// binding without a plan occupies its backing as the plain replica it
/// allocates as. The slab side is the runtime's own arithmetic: whole
/// alignment units, and a halo past each edge, so an interior partition's
/// share counts two halos where an edge partition's counts one.
#[test]
fn a_settled_layout_occupies_its_replica_or_widest_slab_share() {
    use radix_device_core::runtime::{Layout, SlabSpec};
    assert_eq!(
        layout_occupancy_bytes(Some(&Layout::replica()), 8192, 2),
        8192,
        "a kept replica counts at replica size, not at its alone-fitting need"
    );
    assert_eq!(
        layout_occupancy_bytes(None, 8192, 2),
        8192,
        "no plan allocates a plain replica"
    );
    let slab = Layout::Slab(SlabSpec {
        row_bytes: 8,
        align_rows: 1,
        halo_bytes: 16,
    });
    assert_eq!(
        layout_occupancy_bytes(Some(&slab), 8192, 2),
        4096 + 16,
        "the widest of two even shares plus the halo"
    );
    assert_eq!(
        layout_occupancy_bytes(Some(&slab), 8184, 3),
        2728 + 32,
        "an interior share holds a halo on both edges"
    );
    assert_eq!(
        layout_occupancy_bytes(Some(&slab), 8192, 0),
        8192,
        "no partitions cannot shard, so the whole buffer is the share and its halo is clamped"
    );
    let aligned = Layout::Slab(SlabSpec {
        row_bytes: 4,
        align_rows: 4,
        halo_bytes: 8,
    });
    // 384 rows are 96 units of four rows, dealt 32/32/32 over three partitions: every share
    // owns 128 rows (512 B), and the interior share holds a halo on each side.
    assert_eq!(
        layout_occupancy_bytes(Some(&aligned), 1536, 3),
        512 + 2 * 8,
        "an alignment unit is four rows, not one: a share owns 32 units of rows"
    );
}

#[test]
fn an_unknown_budget_keeps_a_slab_candidate_a_replica() {
    let expected = ChosenLayout::Replica {
        reason: "budget unknown".to_owned(),
    };
    assert_eq!(slab_policy(1, limits(None), 16, 8192, 0, 0), expected);
    assert_eq!(slab_policy(1, limits(Some(0)), 16, 8192, 0, 0), expected);
    assert_eq!(
        slab_policy(
            1,
            PlacementLimits {
                min_budget: Some(4096),
                partitions: 1,
            },
            16,
            8192,
            0,
            0
        ),
        ChosenLayout::Replica {
            reason: "single partition".to_owned(),
        }
    );
}

#[test]
fn misaligned_lane_shares_keep_a_slab_candidate_a_replica() {
    // 10 lanes at align 2 over 3 partitions: the slab owns 4/4/2 rows, the
    // launch takes 4/3/3 lanes.
    assert!(!lane_shares_coincide(10, 2, 3));
    assert_eq!(
        slab_policy(
            2,
            PlacementLimits {
                min_budget: Some(4096),
                partitions: 3,
            },
            10,
            8192,
            0,
            0
        ),
        ChosenLayout::Replica {
            reason: "lane shares misaligned (10 lanes, align 2 rows, 3 partitions)".to_owned(),
        }
    );
    // 8 lanes at align 2 over 4 partitions: both own 2 rows per partition.
    assert!(lane_shares_coincide(8, 2, 4));
    assert_eq!(
        slab_policy(
            2,
            PlacementLimits {
                min_budget: Some(4096),
                partitions: 4,
            },
            8,
            8192,
            0,
            0
        ),
        ChosenLayout::Slab
    );
}

// ---------------------------------------------------------------------------
// Direct GEMV placement: slot 0 is the [rows, K] weight, slot 1 the [K]
// vector, slot 2 the [rows] output. The launch splits workgroups on whole
// output rows, so the weight and the output are row slabs aligned to the
// stage's rows per workgroup and the vector stays a whole matmul operand.
// ---------------------------------------------------------------------------

/// A direct single-product GEMV unit: read weight, read vector, write output,
/// with origins reflected for the weight and the output buffers.
fn gemv_unit(rows: u64, k: u64, rows_per_workgroup: u32) -> KernelUnit {
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan,
    };
    use radix_kir_lower::kernel_plan::{
        F32_ELEMENT_BYTE_WIDTH, MATMUL_SHARED_A_BUFFER_NAME, MATMUL_SHARED_B_BUFFER_NAME,
        MATMUL_TILE, MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy,
        SharedMemoryLayout,
    };
    use radix_mir::MirFunctionId;
    use radix_mir::MirScalarLayout;
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_types::{NumericWidth, Primitive, TypeTable};
    let mut types = TypeTable::new();
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let slots = |name: &str| SharedMemoryLayout {
        element_byte_width: F32_ELEMENT_BYTE_WIDTH,
        slot_count: MATMUL_TILE * MATMUL_TILE,
        buffer_name: name.to_owned(),
    };
    let resource =
        |index: usize, id: u32, access: MirKernelResourceAccess, count: u64, shape: Vec<u64>| {
            DeviceResource {
                buffer: BufferIdentity {
                    id: BufferId(id),
                    name: format!("b{id}"),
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
                    element_count: count,
                    shape: Some(shape),
                    reduced_projection: None,
                },
                binding: Binding {
                    group: 0,
                    binding: u32::try_from(index).expect("small index"),
                },
                access,
            }
        };
    KernelUnit {
        function: MirFunctionId(7),
        entry: "gemv".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::TiledMatMul(MatMulPlan {
            dims: MatMulDims::Runtime {
                class: MatMulClass::Gemv,
            },
            m: 0,
            k: 0,
            n: 0,
            left_layout: MirScalarLayout::F32,
            right_layout: MirScalarLayout::F32,
            // A stale tile: the GEMV launch form must override it with the
            // stage's rows per workgroup.
            tile: 16,
            workgroup_x: 16,
            workgroup_y: 1,
            shared_memory: MatMulSharedMemory {
                shared_a: slots(MATMUL_SHARED_A_BUFFER_NAME),
                shared_b: slots(MATMUL_SHARED_B_BUFFER_NAME),
            },
            barriers: Vec::new(),
            oob_padding: OobPaddingPolicy::ZeroFill,
            batch: 1,
            right_batch: 1,
            right_transposed: false,
            right_view: None,
        }),
        resources: vec![
            resource(0, 0, MirKernelResourceAccess::Read, rows * k, vec![rows, k]),
            resource(1, 1, MirKernelResourceAccess::Read, k, vec![k]),
            resource(2, 2, MirKernelResourceAccess::Write, rows, vec![rows]),
        ],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 32, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize {
                x: rows / u64::from(rows_per_workgroup),
                y: 1,
                z: 1,
            },
            workgroup_count: MirKernelWorkgroupCount {
                x: rows / u64::from(rows_per_workgroup),
                y: 1,
                z: 1,
            },
        },
    }
}

fn gemv_kernel<'a>(
    unit: &'a KernelUnit,
    origins: &'a [(u32, InlineWord)],
    rows_per_workgroup: Option<u64>,
) -> PlacementKernel<'a> {
    PlacementKernel {
        name: "gemv",
        unit,
        span: StaticSpan::Splits,
        slab_origins: origins,
        rows_per_workgroup,
        read_windows: None,
    }
}

/// The GEMV slab roles: the weight and the output cut on rows per workgroup,
/// the vector stays a whole matmul operand. The stale tiled tile (16) must not
/// leak into the alignment.
#[test]
fn a_gemv_splits_roles_on_rows_per_workgroup() {
    let unit = gemv_unit(64, 64, 4);
    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 0,
            },
        ),
    ];
    let kernel = gemv_kernel(&unit, &origins, Some(4));
    let roles = binding_roles(&kernel);
    assert_eq!(
        roles,
        vec![
            Role::Slab {
                role: SlabRole::MatmulRows,
                align_rows: 4,
            },
            Role::Whole(WholeReason::MatmulOperand),
            Role::Slab {
                role: SlabRole::MatmulOutputRows,
                align_rows: 4,
            },
        ]
    );
}

/// A GEMV whose weight and output both exceed the per-partition budget gets
/// one `Slab` layout each, aligned to the launch's rows per workgroup.
#[test]
fn a_gemv_weight_over_the_per_partition_budget_slabs_weight_and_output() {
    let unit = gemv_unit(64, 64, 4);
    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels = [gemv_kernel(&unit, &origins, Some(4))];
    let limits = PlacementLimits {
        min_budget: Some(128),
        partitions: 2,
    };
    let plan = PlacementPlan::build(&kernels, &[], |_| true, limits);
    // 64 rows of f32 = 256 output bytes and a 16384-byte weight: both over 128.
    assert_eq!(
        plan.buffers[&BufferId(0)].verdict,
        Verdict::Slab {
            align_rows: 4,
            halo_bytes: 0
        },
        "the stale tiled tile (16) must not leak into the alignment"
    );
    assert_eq!(
        plan.buffers[&BufferId(2)].verdict,
        Verdict::Slab {
            align_rows: 4,
            halo_bytes: 0
        }
    );
    let limits = PlacementLimits {
        min_budget: Some(128),
        partitions: 2,
    };
    let weight = &plan.buffers[&BufferId(0)];
    assert_eq!(
        plan.chosen_layout(weight, 64, 64 * 64 * 4, 0, false),
        ChosenLayout::Slab
    );
    let output = &plan.buffers[&BufferId(2)];
    assert_eq!(
        plan.chosen_layout(output, 64, 64 * 4, 0, false),
        ChosenLayout::Slab
    );
    assert_eq!(limits.partitions, 2, "the split runs over two partitions");
}

#[test]
fn a_misaligned_slab_origin_word_does_not_authorize_a_slab_role() {
    let unit = gemv_unit(64, 64, 4);
    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 4,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 16,
            },
        ),
    ];
    let roles = binding_roles(&gemv_kernel(&unit, &origins, Some(4)));
    assert_eq!(roles[0], Role::Whole(WholeReason::NoSlabOrigin));
    assert_eq!(
        roles[2],
        Role::Slab {
            role: SlabRole::MatmulOutputRows,
            align_rows: 4,
        }
    );
}

/// Under budget, zero-halo GEMV weights and outputs prefer aligned slabs.
#[test]
fn a_small_gemv_weight_and_output_prefer_slabs() {
    let unit = gemv_unit(64, 64, 4);
    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 0,
            },
        ),
    ];
    let kernels = [gemv_kernel(&unit, &origins, Some(4))];
    for partitions in [2, 4, 8] {
        let plan = PlacementPlan::build(
            &kernels,
            &[],
            |_| true,
            PlacementLimits {
                min_budget: Some(32768),
                partitions,
            },
        );
        for (id, bytes) in [(0, 64 * 64 * 4), (2, 64 * 4)] {
            let buffer = &plan.buffers[&BufferId(id)];
            assert_eq!(
                buffer.verdict,
                Verdict::Slab {
                    align_rows: 4,
                    halo_bytes: 0
                }
            );
            assert_eq!(
                plan.chosen_layout(buffer, 64, bytes, 0, false),
                ChosenLayout::Slab
            );
            assert_eq!(
                plan.chosen_layout(buffer, 64, bytes, 1024, false),
                ChosenLayout::Slab
            );
        }
        let weight = &plan.buffers[&BufferId(0)];
        for (lanes, bytes) in [
            (0, 16384),
            (2, 16384),
            (60, 15360),
            (63, 16384),
            (64, 16385),
        ] {
            assert!(matches!(
                plan.chosen_layout(weight, lanes, bytes, 0, false),
                ChosenLayout::Replica { .. }
            ));
        }
    }
    for budget in [None, Some(0)] {
        let plan = PlacementPlan::build(
            &kernels,
            &[],
            |_| true,
            PlacementLimits {
                min_budget: budget,
                partitions: 2,
            },
        );
        assert!(matches!(
            plan.chosen_layout(&plan.buffers[&BufferId(0)], 64, 16384, 0, false),
            ChosenLayout::Replica { .. }
        ));
    }
    let plan = PlacementPlan::build(
        &kernels,
        &[],
        |_| true,
        PlacementLimits {
            min_budget: Some(32768),
            partitions: 1,
        },
    );
    assert!(matches!(
        plan.chosen_layout(&plan.buffers[&BufferId(0)], 64, 16384, 0, false),
        ChosenLayout::Replica { .. }
    ));
}

/// The GEMV's vector operand never proposes a slab: its buffer keeps a
/// plain replica verdict with nothing forcing it.
#[test]
fn a_gemv_vector_operand_stays_whole_as_a_matmul_operand() {
    let unit = gemv_unit(64, 64, 4);
    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 0,
            },
        ),
    ];
    let kernel = gemv_kernel(&unit, &origins, Some(4));
    let roles = binding_roles(&kernel);
    assert_eq!(roles[1], Role::Whole(WholeReason::MatmulOperand));
    let kernels = [kernel];
    let plan = PlacementPlan::build(&kernels, &[], |_| true, PlacementLimits::unknown());
    assert_eq!(
        plan.buffers[&BufferId(1)].verdict,
        Verdict::Replica { forced_by: None }
    );
}

/// A product over a resident-transposed right operand splits over output
/// columns, whose rows are the physical `[N, K]` weight's rows. The right
/// operand (the second read-only resource, after the left operand) is the row
/// slab the launch form aligns; the left operand is read whole by every
/// partition, so it stays a whole matmul operand even at slot zero.
#[test]
fn a_transposed_right_operand_is_the_row_slab() {
    let mut unit = gemv_unit(64, 64, 4);
    let CollectionKernelPlan::TiledMatMul(plan) = &mut unit.plan else {
        panic!("the gemv unit is a tiled product");
    };
    plan.right_transposed = true;
    // The left operand is one row of `K`; every partition reads all of it.
    if let Some(shape) = unit.resources[0].version.shape.as_mut() {
        *shape = vec![1, 64];
    }
    let origins = [
        (
            1,
            InlineWord {
                argument: 4,
                offset_bytes: 0,
            },
        ),
        (
            2,
            InlineWord {
                argument: 5,
                offset_bytes: 0,
            },
        ),
    ];
    let kernel = gemv_kernel(&unit, &origins, Some(4));
    assert_eq!(
        binding_roles(&kernel),
        vec![
            Role::Whole(WholeReason::MatmulOperand),
            Role::Slab {
                role: SlabRole::MatmulRows,
                align_rows: 4,
            },
            Role::Slab {
                role: SlabRole::MatmulOutputRows,
                align_rows: 4,
            },
        ]
    );
}

/// A transposed product whose right operand reflects no slab origin keeps the
/// weight whole: the role names the missing origin rather than guessing one.
#[test]
fn a_transposed_right_operand_without_an_origin_stays_whole() {
    let mut unit = gemv_unit(64, 64, 4);
    let CollectionKernelPlan::TiledMatMul(plan) = &mut unit.plan else {
        panic!("the gemv unit is a tiled product");
    };
    plan.right_transposed = true;
    let origins = [(
        2,
        InlineWord {
            argument: 5,
            offset_bytes: 0,
        },
    )];
    let kernel = gemv_kernel(&unit, &origins, Some(4));
    assert_eq!(
        binding_roles(&kernel)[1],
        Role::Whole(WholeReason::NoSlabOrigin)
    );
}

// ---------------------------------------------------------------------------
// Lane read windows: a reader with a static relative window slabs with the
// halo it states; a reader with no proven window keeps the buffer whole.
// ---------------------------------------------------------------------------

/// A single-resource lane-grid unit over `buffer` with the given access.
pub(crate) fn lane_read_unit(access: MirKernelResourceAccess, entry: &str) -> KernelUnit {
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::device_program::{
        Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion,
        DeviceResource, KernelLaunchPlan,
    };
    use radix_mir::MirFunctionId;
    use radix_mir::MirType;
    use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
    use radix_mir::layout::MirTensorStorageLayout;
    use radix_types::{NumericWidth, Primitive, TypeTable};
    let mut types = TypeTable::new();
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    KernelUnit {
        function: MirFunctionId(7),
        entry: entry.to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: lane_grid(),
        resources: vec![DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(0),
                name: "b0".to_owned(),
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
                element_count: 16,
                shape: Some(vec![16]),
                reduced_projection: None,
            },
            binding: Binding {
                group: 0,
                binding: 0,
            },
            access,
        }],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 32, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn lane_read_window(before: u64, after: u64) -> radix_kir::program::ReadWindow {
    radix_kir::program::ReadWindow {
        target: radix_kir::WriteTarget::Buffer("b0".to_owned()),
        relative: Some(radix_kir::program::RelativeRead {
            bytes_per_unit: radix_kir::Size::lit(4),
            before_bytes: radix_kir::Size::lit(before),
            after_bytes: radix_kir::Size::lit(after),
            align_rows: 1,
        }),
        absolute: None,
    }
}

/// A lane reader that states a literal relative window becomes a lane halo slab,
/// and the settled verdict carries the larger side as its halo.
#[test]
fn a_haloed_lane_reader_slabs_with_its_halo() {
    let unit = lane_read_unit(MirKernelResourceAccess::Read, "smooth");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let mut window = lane_read_window(4, 8);
    // Real shift views can also prove a broad absolute window. The relative
    // proof must win, otherwise the placement loses its halo.
    window.absolute = Some((radix_kir::Size::lit(0), radix_kir::Size::lit(4096)));
    let windows = [(0, window)];
    let kernel = PlacementKernel {
        name: "smooth",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows),
    };
    assert_eq!(
        binding_roles(&kernel),
        vec![Role::Slab {
            role: SlabRole::LaneHaloRead,
            align_rows: 1,
        }]
    );
    let plan = PlacementPlan::build(&[kernel], &[], |_| true, PlacementLimits::unknown());
    assert_eq!(
        plan.buffers[&BufferId(0)].verdict,
        Verdict::Slab {
            align_rows: 1,
            halo_bytes: 8,
        }
    );
}

/// A zero-halo intermediate with a lane writer and reader remains owned under budget.
#[test]
fn zero_halo_lane_intermediate_prefers_a_slab_under_budget() {
    let writer = lane_read_unit(MirKernelResourceAccess::Write, "fill");
    let reader = lane_read_unit(MirKernelResourceAccess::Read, "consume");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let windows = [(0, lane_read_window(0, 0))];
    let kernels = [
        PlacementKernel {
            name: "fill",
            unit: &writer,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
        PlacementKernel {
            name: "consume",
            unit: &reader,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&windows),
        },
    ];
    for partitions in [2, 4, 8] {
        let plan = PlacementPlan::build(
            &kernels,
            &[],
            |_| true,
            PlacementLimits {
                min_budget: Some(4096),
                partitions,
            },
        );
        let buffer = &plan.buffers[&BufferId(0)];
        assert_eq!(
            buffer.verdict,
            Verdict::Slab {
                align_rows: 1,
                halo_bytes: 0
            }
        );
        assert_eq!(
            plan.chosen_layout(buffer, 16, 64, 0, true),
            ChosenLayout::Slab
        );
    }
}

/// Absolute readers stay replicated when they fit, but do not prevent independent local slabs.
#[test]
fn under_budget_gather_reader_stays_replica_beside_local_slab() {
    let writer = lane_read_unit(MirKernelResourceAccess::Write, "fill");
    let reader = lane_read_unit(MirKernelResourceAccess::Read, "broadcast");
    let mut weight = lane_read_unit(MirKernelResourceAccess::Read, "weight");
    weight.resources[0].buffer.id = BufferId(1);
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let gather = [(
        0,
        radix_kir::program::ReadWindow {
            target: radix_kir::WriteTarget::Buffer("b0".to_owned()),
            relative: None,
            absolute: Some((radix_kir::Size::lit(0), radix_kir::Size::lit(8_589_934_592))),
        },
    )];
    let local = [(0, lane_read_window(0, 0))];
    let kernels = [
        PlacementKernel {
            name: "fill",
            unit: &writer,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
        PlacementKernel {
            name: "broadcast",
            unit: &reader,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&gather),
        },
        PlacementKernel {
            name: "weight",
            unit: &weight,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&local),
        },
    ];
    for partitions in [2, 4, 8] {
        let plan = PlacementPlan::build(
            &kernels,
            &[],
            |_| true,
            PlacementLimits {
                min_budget: Some(2_000_000),
                partitions,
            },
        );
        let activation = &plan.buffers[&BufferId(0)];
        assert!(matches!(
            plan.chosen_layout(activation, 16384, 65536, 0, true),
            ChosenLayout::Replica { .. }
        ));
        assert_eq!(
            plan.chosen_layout(&plan.buffers[&BufferId(1)], 16384, 1_048_576, 0, true),
            ChosenLayout::Slab
        );
        // A real memory-pressure decision remains distinct from the under-budget preference.
        assert_eq!(
            plan.chosen_layout(activation, 16384, 65536, 2_000_000, true),
            ChosenLayout::Slab
        );
    }
}

/// An under-budget rank-one stencil with a matching writer prefers a slab;
/// missing or mismatched proofs retain the existing conservative policy.
#[test]
fn bounded_lane_pipeline_prefers_a_slab_under_budget() {
    let writer = lane_read_unit(MirKernelResourceAccess::Write, "fill");
    let mut reader = lane_read_unit(MirKernelResourceAccess::Read, "smooth");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let decide = |reader: &KernelUnit,
                  window: Option<radix_kir::program::ReadWindow>,
                  device_limits: PlacementLimits,
                  rank_one: bool| {
        let windows: Vec<_> = window.into_iter().map(|w| (0, w)).collect();
        let kernels = [
            PlacementKernel {
                name: "fill",
                unit: &writer,
                span: StaticSpan::Splits,
                slab_origins: &origins,
                rows_per_workgroup: None,
                read_windows: None,
            },
            PlacementKernel {
                name: "smooth",
                unit: reader,
                span: StaticSpan::Splits,
                slab_origins: &origins,
                rows_per_workgroup: None,
                read_windows: Some(&windows),
            },
        ];
        let plan = PlacementPlan::build(&kernels, &[], |_| true, device_limits);
        plan.chosen_layout(&plan.buffers[&BufferId(0)], 16, 64, 0, rank_one)
    };
    assert_eq!(
        decide(
            &reader,
            Some(lane_read_window(4, 4)),
            limits(Some(4096)),
            true
        ),
        ChosenLayout::Slab
    );
    reader.resources[0].version.shape = None;
    assert_eq!(
        decide(
            &reader,
            Some(lane_read_window(4, 4)),
            limits(Some(4096)),
            true
        ),
        ChosenLayout::Slab,
        "runtime-sized rank-one bindings do not need literal axes"
    );
    reader.resources[0].version.shape = Some(vec![16]);
    assert!(matches!(
        decide(&reader, None, limits(Some(4096)), true),
        ChosenLayout::Replica { .. }
    ));
    let mut wrong_stride = lane_read_window(4, 4);
    wrong_stride.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::lit(8);
    assert!(matches!(
        decide(&reader, Some(wrong_stride), limits(Some(4096)), true),
        ChosenLayout::Replica { .. }
    ));
    reader.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    assert!(matches!(
        decide(
            &reader,
            Some(lane_read_window(4, 4)),
            limits(Some(4096)),
            true
        ),
        ChosenLayout::Replica { .. }
    ));
    reader.plan = lane_grid();
    assert!(matches!(
        decide(
            &reader,
            Some(lane_read_window(64, 64)),
            limits(Some(4096)),
            true
        ),
        ChosenLayout::Replica { .. }
    ));
    for (device_limits, rank_one) in [
        (limits(None), true),
        (
            PlacementLimits {
                min_budget: Some(4096),
                partitions: 1,
            },
            true,
        ),
        (limits(Some(4096)), false),
    ] {
        assert!(matches!(
            decide(
                &reader,
                Some(lane_read_window(4, 4)),
                device_limits,
                rank_one
            ),
            ChosenLayout::Replica { .. }
        ));
    }
}

/// Read-write bindings cannot use read-only halo or gather slab proofs.
#[test]
fn read_write_lane_windows_force_replica() {
    let writer = lane_read_unit(MirKernelResourceAccess::Write, "fill");
    let inout = lane_read_unit(MirKernelResourceAccess::ReadWrite, "inout");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let relative = lane_read_window(4, 8);
    let mut absolute = lane_read_window(0, 0);
    absolute.relative = None;
    absolute.absolute = Some((radix_kir::Size::lit(0), radix_kir::Size::lit(4)));
    for window in [relative, absolute] {
        let windows = [(0, window)];
        let kernels = [
            PlacementKernel {
                name: "fill",
                unit: &writer,
                span: StaticSpan::Splits,
                slab_origins: &origins,
                rows_per_workgroup: None,
                read_windows: None,
            },
            PlacementKernel {
                name: "inout",
                unit: &inout,
                span: StaticSpan::Splits,
                slab_origins: &origins,
                rows_per_workgroup: None,
                read_windows: Some(&windows),
            },
        ];
        assert_eq!(
            binding_roles(&kernels[1]),
            vec![Role::Whole(WholeReason::UnboundedRead)]
        );
        let plan = PlacementPlan::build(&kernels, &[], |_| true, PlacementLimits::unknown());
        assert_eq!(
            plan.buffers[&BufferId(0)].verdict,
            Verdict::Replica {
                forced_by: Some(ForcedBy {
                    entry: "inout".to_owned(),
                    kernel: "inout".to_owned(),
                    binding: 0,
                    reason: WholeReason::UnboundedRead
                }),
            }
        );
    }
}

/// A lane reader whose window is not stated leaves the buffer whole and forces a
/// replica by name, even though another kernel proposes a slab write.
#[test]
fn an_unproven_lane_reader_forces_a_replica() {
    let writer = lane_read_unit(MirKernelResourceAccess::Write, "fill");
    let reader = lane_read_unit(MirKernelResourceAccess::Read, "smooth");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let kernels = [
        PlacementKernel {
            name: "fill",
            unit: &writer,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
        PlacementKernel {
            name: "smooth",
            unit: &reader,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
    ];
    let plan = PlacementPlan::build(&kernels, &[], |_| true, PlacementLimits::unknown());
    let placement = &plan.buffers[&BufferId(0)];
    assert_eq!(
        placement.verdict,
        Verdict::Replica {
            forced_by: Some(ForcedBy {
                entry: "smooth".to_owned(),
                kernel: "smooth".to_owned(),
                binding: 0,
                reason: WholeReason::UnboundedRead,
            }),
        }
    );
    assert_eq!(
        plan.role_of(BufferId(0), "fill", 0),
        Some(Role::Slab {
            role: SlabRole::LaneOutput,
            align_rows: 1,
        })
    );
}

#[test]
fn tiled_lane_reader_carries_alignment_into_placement() {
    let unit = lane_read_unit(MirKernelResourceAccess::Read, "tiled");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let mut window = lane_read_window(0, 0);
    window.relative.as_mut().unwrap().align_rows = 32;
    window.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::lit(64);
    let windows = [(0, window)];
    let kernel = PlacementKernel {
        name: "tiled",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows),
    };
    let plan = PlacementPlan::build(&[kernel], &[], |_| true, limits(Some(1)));
    let placement = &plan.buffers[&BufferId(0)];
    assert_eq!(
        placement.verdict,
        Verdict::Slab {
            align_rows: 32,
            halo_bytes: 0
        }
    );
    assert_eq!(
        plan.chosen_layout(placement, 256, 16384, 0, true),
        ChosenLayout::Slab
    );
    assert!(matches!(
        plan.chosen_layout(placement, 63, 4032, 0, true),
        ChosenLayout::Replica { .. }
    ));
    assert!(lane_shares_coincide(63, 32, 2));
    assert!(!lane_shares_coincide(96, 32, 2));
    assert!(lane_shares_coincide(256, 32, 2));
}

#[test]
fn reader_lane_share_exceeding_slab_extent_stays_replica() {
    // Models a 256-element block-reduction reader (lane_read_stride = 1024 B, 1 block) reading
    // a 256-element f32 output buffer (backing_bytes = 1024 B, lanes = 256) on P = 2 partitions:
    // partition 0's reader share [0, 1024) exceeds partition 0's slab extent [0, 512), so the
    // buffer must remain a Replica instead of failing runtime slab preflight.
    let unit = lane_read_unit(MirKernelResourceAccess::Read, "reduce_blocks");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let mut window = lane_read_window(0, 0);
    window.relative.as_mut().unwrap().align_rows = 1;
    window.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::lit(1024);
    let windows = [(0, window)];
    let kernel = PlacementKernel {
        name: "reduce_blocks",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows),
    };
    let plan2 = PlacementPlan::build(&[kernel], &[], |_| true, limits(Some(1_000_000)));
    let placement = &plan2.buffers[&BufferId(0)];
    assert!(matches!(
        plan2.chosen_layout(placement, 256, 1024, 0, true),
        ChosenLayout::Replica { ref reason } if reason.contains("exceeds slab extent")
    ));
    // With 4096 particles (backing_bytes = 16384 B, 16 blocks of 1024 B), every partition on
    // P = 2 owns whole 1024 B reduction blocks and stays Slab.
    assert_eq!(
        plan2.chosen_layout(placement, 4096, 16384, 0, true),
        ChosenLayout::Slab
    );
}

#[test]
fn dynamic_or_zero_lane_read_stride_fails_closed_to_replica() {
    let unit = lane_read_unit(MirKernelResourceAccess::Read, "dynamic_reader");
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    // Parametric (non-literal) bytes_per_unit -> lane_read_stride == None.
    let mut dynamic_window = lane_read_window(0, 0);
    dynamic_window.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::Extent {
        buffer: "b0".to_owned(),
        axis: 1,
    };
    let dynamic_windows = [(0, dynamic_window)];
    let dynamic_kernel = PlacementKernel {
        name: "dynamic_reader",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&dynamic_windows),
    };
    let plan = PlacementPlan::build(&[dynamic_kernel], &[], |_| true, limits(Some(1_000_000)));
    let placement = &plan.buffers[&BufferId(0)];
    assert!(matches!(
        plan.chosen_layout(placement, 256, 1024, 0, true),
        ChosenLayout::Replica { ref reason } if reason.contains("exceeds slab extent")
    ));

    // Zero literal bytes_per_unit must also fail closed to Replica.
    let mut zero_window = lane_read_window(0, 0);
    zero_window.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::lit(0);
    let zero_windows = [(0, zero_window)];
    let zero_kernel = PlacementKernel {
        name: "dynamic_reader",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&zero_windows),
    };
    let zero_plan = PlacementPlan::build(&[zero_kernel], &[], |_| true, limits(Some(1_000_000)));
    let zero_placement = &zero_plan.buffers[&BufferId(0)];
    assert!(matches!(
        zero_plan.chosen_layout(zero_placement, 256, 1024, 0, true),
        ChosenLayout::Replica { ref reason } if reason.contains("exceeds slab extent")
    ));
}

#[test]
fn explicit_reader_lane_count_smaller_than_backing_over_stride_stays_replica() {
    // Reader launches over resource 1 (shape [2]) while reading resource 0 (backing 4096 B,
    // stride 1024 B -> backing/stride = 4). On P = 2, slab owns [0, 2048) and [2048, 4096),
    // but partition 1 runs lane 1 reading [1024, 2048) which lies outside partition 1's slab.
    let mut unit = lane_read_unit(MirKernelResourceAccess::Read, "partial_reduce");
    let mut out_resource = unit.resources[0].clone();
    out_resource.buffer.id = BufferId(1);
    out_resource.buffer.name = "out".to_owned();
    out_resource.buffer.role = radix_kir_lower::device_program::BufferRole::Output;
    out_resource.version.element_count = 2;
    out_resource.version.shape = Some(vec![2]);
    out_resource.binding.binding = 1;
    out_resource.access = MirKernelResourceAccess::Write;
    unit.resources[0].version.element_count = 1024;
    unit.resources[0].version.shape = Some(vec![1024]);
    unit.resources.push(out_resource);
    unit.plan = CollectionKernelPlan::LaneGrid {
        source_resource: Some(1),
        rank: 1,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };

    let origins = [
        (
            0,
            InlineWord {
                argument: 3,
                offset_bytes: 0,
            },
        ),
        (
            1,
            InlineWord {
                argument: 4,
                offset_bytes: 0,
            },
        ),
    ];
    let mut window = lane_read_window(0, 0);
    window.relative.as_mut().unwrap().bytes_per_unit = radix_kir::Size::lit(1024);
    let windows = [(0, window)];
    let kernel = PlacementKernel {
        name: "partial_reduce",
        unit: &unit,
        span: StaticSpan::Splits,
        slab_origins: &origins,
        rows_per_workgroup: None,
        read_windows: Some(&windows),
    };
    let plan = PlacementPlan::build(&[kernel], &[], |_| true, limits(Some(1_000_000)));
    let placement = &plan.buffers[&BufferId(0)];
    assert_eq!(placement.bindings[0].reader_lanes, Some(2));
    assert!(matches!(
        plan.chosen_layout(placement, 1024, 4096, 0, true),
        ChosenLayout::Replica { ref reason } if reason.contains("exceeds slab extent")
    ));
}

#[test]
fn two_large_slab_candidates_promote_together_to_avoid_replica_plus_slab_oom() {
    // Budget is 8000 B across P = 2 partitions; each buffer is 6000 B (slab share 3000 B).
    // Greedy per-binding evaluation would place binding 0 as Replica (6000 <= 8000) and
    // binding 1 as Slab (6000 + 6000 > 8000), occupying 6000 + 3000 = 9000 B > 8000 B (OOM).
    // Two-pass aggregate budget check promotes both to Slab together (3000 + 3000 = 6000 <= 8000).
    let pair = [
        SlabCandidate {
            align_rows: 1,
            lanes: 16,
            backing_bytes: 6000,
            halo_bytes: 0,
        },
        SlabCandidate {
            align_rows: 1,
            lanes: 16,
            backing_bytes: 6000,
            halo_bytes: 0,
        },
    ];
    assert_eq!(
        slab_policy_batch(&pair, limits(Some(8000)), 0),
        vec![ChosenLayout::Slab, ChosenLayout::Slab]
    );
    // When both replicas fit together (12000 <= 16000), both remain replicas.
    assert_eq!(
        slab_policy_batch(&pair, limits(Some(16_000)), 0),
        vec![
            ChosenLayout::Replica {
                reason: "fits per-partition budget (12000 <= 16000 bytes)".to_owned(),
            },
            ChosenLayout::Replica {
                reason: "fits per-partition budget (12000 <= 16000 bytes)".to_owned(),
            },
        ]
    );

    // Exercise the same two-pass behavior through PlacementPlan::choose_layouts with two
    // budget-gated GatherRead slab candidates (plus a trailing forced Replica).
    let reader_a = lane_read_unit(MirKernelResourceAccess::Read, "gather_a");
    let mut reader_b = lane_read_unit(MirKernelResourceAccess::Read, "gather_b");
    reader_b.resources[0].buffer.id = BufferId(1);
    let mut fixed_c = lane_read_unit(MirKernelResourceAccess::Read, "whole_c");
    fixed_c.resources[0].buffer.id = BufferId(2);
    let origins = [(
        0,
        InlineWord {
            argument: 3,
            offset_bytes: 0,
        },
    )];
    let gather = [(
        0,
        radix_kir::program::ReadWindow {
            target: radix_kir::WriteTarget::Buffer("b0".to_owned()),
            relative: None,
            absolute: Some((radix_kir::Size::lit(0), radix_kir::Size::lit(6000))),
        },
    )];
    let kernels = [
        PlacementKernel {
            name: "gather_a",
            unit: &reader_a,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&gather),
        },
        PlacementKernel {
            name: "gather_b",
            unit: &reader_b,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: Some(&gather),
        },
        PlacementKernel {
            name: "whole_c",
            unit: &fixed_c,
            span: StaticSpan::Splits,
            slab_origins: &origins,
            rows_per_workgroup: None,
            read_windows: None,
        },
    ];
    let plan = PlacementPlan::build(&kernels, &[], |_| true, limits(Some(8000)));
    let a = &plan.buffers[&BufferId(0)];
    let b = &plan.buffers[&BufferId(1)];
    let c = &plan.buffers[&BufferId(2)];

    assert_eq!(
        plan.choose_layouts(
            &[
                LayoutCandidate {
                    placement: a,
                    lanes: 16,
                    backing_bytes: 6000,
                    rank_one: true,
                },
                LayoutCandidate {
                    placement: b,
                    lanes: 16,
                    backing_bytes: 6000,
                    rank_one: true,
                },
            ],
            0,
        ),
        vec![ChosenLayout::Slab, ChosenLayout::Slab]
    );
    // A trailing forced Replica (4000 B) is counted in Pass 1 so the preceding 6000 B
    // slab candidate promotes to Slab (3000 + 4000 = 7000 <= 8000).
    let mixed = plan.choose_layouts(
        &[
            LayoutCandidate {
                placement: a,
                lanes: 16,
                backing_bytes: 6000,
                rank_one: true,
            },
            LayoutCandidate {
                placement: c,
                lanes: 16,
                backing_bytes: 4000,
                rank_one: true,
            },
        ],
        0,
    );
    assert_eq!(mixed[0], ChosenLayout::Slab);
    assert!(matches!(mixed[1], ChosenLayout::Replica { .. }));
}
