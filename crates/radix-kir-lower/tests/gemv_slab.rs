//! A direct GEMV with slab origins, run per workgroup share over
//! partition-local storage: each partition's output rows equal the unsplit
//! run's rows bit for bit at one, two and four partitions, and the replica
//! origin `[0, 0]` reproduces the unsplit bits. The lowering reflects the
//! weight and output origins only for the single-product form, so that is the
//! form under test; the four-wide dot body and the scalar `K % 4` tail body
//! both take origins.
//!
//! The program is built by `radix-kir-lower`'s GEMV lowering (the oracle crate
//! cannot see it); the oracle is the reference. The row split is in workgroup
//! units through the `rows` window: unit `u = first + group` owns rows
//! `u * R .. u * R + R`, so a share's weight slab holds exactly its own rows
//! and its origin word is `first_row * K` elements.
//!
//! The inputs are integer-valued, so every partial sum is an exact integer
//! below 2^24 and the bits cannot depend on a fold order.

use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, StageSpan, Target};
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build};
use radix_kir_oracle::{Buffer, Execution, Memory, OracleError, run};

/// The row window parameter the split rewrites per partition.
const ROW_WINDOW: &str = "rows";

/// Rows per workgroup on [`Target::nvptx_sm80`]: the workgroup's 128 lanes
/// over the warp's 32-lane subgroups.
const ROWS_PER_GROUP: u64 = 4;

/// The matrix height: 16 workgroups, which divide evenly at two and four
/// partitions.
const ROWS: u64 = 64;

fn spec(k: u64) -> GemvSpec {
    GemvSpec {
        name: "gemv".into(),
        input: ("x".into(), ScalarType::F32),
        width: Size::lit(k),
        products: vec![GemvProduct {
            weight: ("w0".into(), ScalarType::F32),
            output: ("y0".into(), ScalarType::F32),
            rows: Size::lit(ROWS),
        }],
        cross_lane: CrossLaneFold::Defined,
        determinism: Determinism::Bounded,
        scaled: None,
    }
}

/// The single-product form splits whole workgroups over its output rows.
fn program(k: u64) -> Program {
    let program =
        build(&spec(k), &Target::nvptx_sm80(), KernelTier::Default).expect("the gemv spec builds");
    assert!(
        matches!(program.stages[0].span, StageSpan::SplitWorkgroups { .. }),
        "a single-product gemv splits workgroups: {:?}",
        program.stages[0].span
    );
    program
}

/// Integer-valued f32 patterns: the weight stays in `[-5, 5]`, the vector in
/// `[-3, 3]`, so a row's sum stays below `64 * 15` and every partial is exact.
fn weight_of(row: u64, column: u64) -> f32 {
    (((row * 7 + column * 3) % 11) as i64 - 5) as f32
}

fn vector_of(column: u64) -> f32 {
    ((column % 7) as i64 - 3) as f32
}

fn weight_buffer(k: u64, first_row: u64, rows: u64) -> Buffer {
    let mut values = Vec::with_capacity(usize::try_from(rows * k).expect("a small share"));
    for row in first_row..first_row + rows {
        for column in 0..k {
            values.push(weight_of(row, column));
        }
    }
    Buffer::from_f32(&values)
}

fn vector_buffer(k: u64) -> Buffer {
    let values: Vec<f32> = (0..k).map(vector_of).collect();
    Buffer::from_f32(&values)
}

/// The unsplit run: whole buffers, the origins left unbound, the whole
/// workgroup range. Its output words are the reference.
fn unsplit(program: &Program, k: u64) -> Result<Vec<u32>, OracleError> {
    let mut memory = Memory::new()
        .with_buffer("x", vector_buffer(k))
        .with_buffer("w0", weight_buffer(k, 0, ROWS))
        .with_buffer(
            "y0",
            Buffer::zeroed(
                ScalarType::F32,
                usize::try_from(ROWS).expect("a small height"),
            ),
        )
        .with_range(ROW_WINDOW, 0, u32::MAX);
    run_split(program, &mut memory)
}

/// Run one partition: its workgroup window, the whole vector, a weight slab
/// holding only its own rows, an output slab holding only its own rows, and
/// the `[origin, stride]` words of both slabs in elements.
fn run_share(
    program: &Program,
    k: u64,
    (first_group, end_group): (u64, u64),
) -> Result<(Vec<u32>, Execution), OracleError> {
    let first_row = first_group * ROWS_PER_GROUP;
    let owned_rows = (end_group - first_group) * ROWS_PER_GROUP;
    let mut memory = Memory::new()
        .with_buffer("x", vector_buffer(k))
        .with_buffer("w0", weight_buffer(k, first_row, owned_rows))
        .with_buffer(
            "y0",
            Buffer::zeroed(
                ScalarType::F32,
                usize::try_from(owned_rows).expect("a small share"),
            ),
        )
        .with_range(
            ROW_WINDOW,
            u32::try_from(first_group).expect("a small group"),
            u32::try_from(end_group).expect("a small group"),
        )
        .with_slab_origin("w0", first_row * k, 0)
        .with_slab_origin("y0", first_row, 0);
    let execution = run(program, &mut memory)?;
    assert_eq!(
        execution.fault, None,
        "share [{first_group}, {end_group}) faults: {:?}",
        execution.fault
    );
    let words = memory
        .buffer("y0")
        .expect("the output slab")
        .bytes()
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    Ok((words, execution))
}

fn run_split(program: &Program, memory: &mut Memory) -> Result<Vec<u32>, OracleError> {
    let execution = run(program, memory)?;
    assert_eq!(execution.fault, None, "the whole run faults: {execution:?}");
    Ok(memory
        .buffer("y0")
        .expect("the output")
        .bytes()
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

/// `groups` split into `count` contiguous workgroup windows; `count` divides
/// `groups`, so every share owns whole rows.
fn shares(groups: u64, count: u64) -> Vec<(u64, u64)> {
    let share = groups / count;
    (0..count)
        .map(|index| (index * share, (index + 1) * share))
        .collect()
}

/// Run `partitions` workgroup shares over local storage and reassemble the
/// output by each share's own first row.
fn run_partitioned(program: &Program, k: u64, partitions: u64) -> Result<Vec<u32>, OracleError> {
    let mut output = vec![0u32; usize::try_from(ROWS).expect("a small height")];
    for window in shares(ROWS / ROWS_PER_GROUP, partitions) {
        let (words, _) = run_share(program, k, window)?;
        let first = usize::try_from(window.0 * ROWS_PER_GROUP).expect("a small row");
        output[first..first + words.len()].copy_from_slice(&words);
    }
    Ok(output)
}

#[test]
fn a_gemv_run_per_workgroup_share_matches_the_unsplit_run_bit_for_bit() {
    for k in [64u64, 130] {
        let program = program(k);
        let reference = unsplit(&program, k).expect("the unsplit run");
        assert_eq!(
            reference.len(),
            usize::try_from(ROWS).expect("a small height")
        );
        for partitions in [1u64, 2, 4] {
            let actual = run_partitioned(&program, k, partitions).expect("the partitioned run");
            assert_eq!(
                actual, reference,
                "k={k} partitions={partitions}: the shares' rows differ from the unsplit run"
            );
        }
    }
}

/// The replica origin `[0, 0]` — what a partition that owns everything is
/// given — reproduces the unsplit run's bits exactly.
#[test]
fn the_replica_origin_reproduces_the_unsplit_bits() {
    for k in [64u64, 130] {
        let program = program(k);
        let reference = unsplit(&program, k).expect("the unsplit run");
        let mut memory = Memory::new()
            .with_buffer("x", vector_buffer(k))
            .with_buffer("w0", weight_buffer(k, 0, ROWS))
            .with_buffer(
                "y0",
                Buffer::zeroed(
                    ScalarType::F32,
                    usize::try_from(ROWS).expect("a small height"),
                ),
            )
            .with_range(ROW_WINDOW, 0, u32::MAX)
            .with_slab_origin("w0", 0, 0)
            .with_slab_origin("y0", 0, 0);
        let replica = run_split(&program, &mut memory).expect("the replica-origin run");
        assert_eq!(
            replica, reference,
            "k={k}: the [0, 0] origin changed the bits"
        );
    }
}

#[test]
fn a_partial_last_workgroup_reads_only_its_local_weight_slab() {
    for k in [64, 130] {
        let mut ragged = spec(k);
        ragged.products[0].rows = Size::lit(65);
        let program = build(&ragged, &Target::nvptx_sm80(), KernelTier::Default).unwrap();
        let mut memory = Memory::new()
            .with_buffer("x", vector_buffer(k))
            .with_buffer("w0", weight_buffer(k, 64, 1))
            .with_buffer("y0", Buffer::zeroed(ScalarType::F32, 1))
            .with_range(ROW_WINDOW, 16, 17)
            .with_slab_origin("w0", 64 * k, 0)
            .with_slab_origin("y0", 64, 0);
        let execution = run(&program, &mut memory).expect("partial slab must be addressable");
        assert_eq!(execution.fault, None);
        let expected: f32 = (0..k)
            .map(|column| weight_of(64, column) * vector_of(column))
            .sum();
        assert_eq!(memory.buffer("y0").unwrap().bytes(), expected.to_le_bytes());
    }
}

#[test]
fn a_partial_workgroup_remaps_large_slab_origins() {
    const K: u64 = 4;
    for first_group in [1u64, 1 << 27, (1 << 28) - 1, 1 << 28, (1 << 28) + 1] {
        let first_row = first_group * ROWS_PER_GROUP;
        let mut ragged = spec(K);
        ragged.products[0].rows = Size::lit(first_row + 1);
        let mut program = build(&ragged, &Target::nvptx_sm80(), KernelTier::Default).unwrap();
        // This is the one-workgroup geometry dispatched for the final share.
        program.stages[0].launch.grid[0] = Size::lit(1);
        let mut memory = Memory::new()
            .with_buffer("x", vector_buffer(K))
            .with_buffer("w0", weight_buffer(K, first_row, 1))
            .with_buffer("y0", Buffer::zeroed(ScalarType::F32, 1))
            .with_range(ROW_WINDOW, first_group as u32, first_group as u32 + 1)
            .with_slab_origin("w0", first_row * K, 0)
            .with_slab_origin("y0", first_row, 0);
        let execution = run(&program, &mut memory).expect("large origin must remap");
        assert_eq!(execution.fault, None);
        let expected: f32 = (0..K)
            .map(|column| weight_of(first_row, column) * vector_of(column))
            .sum();
        assert_eq!(memory.buffer("y0").unwrap().bytes(), expected.to_le_bytes());
    }
}

#[test]
fn a_wide_weight_slab_checks_each_axis_and_the_full_byte_extent() {
    use radix_kir::{ExtentBindings, NamedExtents};
    let target = Target::nvptx_sm80();
    let mut spec = spec(4);
    spec.width = Size::extent("w0", 1);
    spec.products[0].rows = Size::extent("w0", 0);
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    let named = |rows, width| NamedExtents::new().with("w0", 0, rows).with("w0", 1, width);
    // A 1 TiB f32 weight matrix, with individual axes still representable.
    assert_eq!(program.check_index_domain(&named(1 << 20, 1 << 18)), Ok(()));
    assert!(program.check_index_domain(&named(1 << 32, 1)).is_err());
    assert!(
        program
            .check_index_domain(&named(1 << 31, 1 << 31))
            .is_err()
    );

    // The dispatch shape guard must carry the same exception from KIR.
    use radix_kir::printer::{Artifact, Binding, BindingSource, Printed, PrintedStage};
    let mut extents = ExtentBindings::new();
    extents.set_slot(0, &[1 << 20, 1 << 18]);
    let stages = program
        .stages
        .iter()
        .map(|stage| {
            let bindings = stage
                .kernel()
                .map(|k| {
                    k.params
                        .iter()
                        .filter_map(|p| match p {
                            radix_kir::Param::Buffer {
                                name,
                                elem,
                                access,
                                align,
                            } => Some(BindingSource::Param(radix_kir::BoundParam::Buffer {
                                name: name.clone(),
                                elem: elem.clone(),
                                access: *access,
                                align: *align,
                            })),
                            _ => None,
                        })
                        .enumerate()
                        .map(|(slot, source)| Binding {
                            slot: slot as u32,
                            source,
                        })
                        .collect()
                })
                .unwrap_or_default();
            PrintedStage {
                entry: stage.name().to_owned(),
                launch: stage.launch.clone(),
                bindings,
            }
        })
        .collect();
    let printed = Printed {
        artifact: Artifact::Text(String::new()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    };
    let record = radix_kir::DispatchRecord::new(&program, &printed).unwrap();
    let resolved = record.resolve(&mut |name| (name == "w0").then_some(0));
    assert_eq!(resolved.check_index_domain(&extents), Ok(()));
    extents.set_slot(0, &[1 << 31, 1 << 31]);
    assert!(resolved.check_index_domain(&extents).is_err());
}
