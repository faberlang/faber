//! Read windows of cooperative grid splits whose column edge map names
//! another extent than the row stride, or an empty one.
use crate::common::*;
use radix_kir::Expr;
use radix_kir::build::expr::{
    add, div, extract, ge, lt, mul, range_of, rem, select, sub, thread_x,
};
use radix_kir::param::Access;
use radix_kir::program::{OwnedWrite, ReadWindow, RelativeRead, StageSpan, UnitOrder, WriteTarget};
use radix_kir::{
    Launch, Param, Program, ScalarType, Size, Stmt, Target, ValidationError, grid_read_windows,
    validate,
};

fn bytes(size: &Size) -> u64 {
    size.literal().unwrap().unwrap()
}

/// `c` wrapped down by `mag` on an axis of `extent` cells, the lowering's
/// form: `step = mag % extent`,
/// `select(c >= step, select(c >= step, c, step) - step, select(c >= step, 0, c) + extent - step)`.
fn wrap_down(c: Expr, mag: u32, extent: u32) -> Expr {
    let step = rem(lit(mag), lit(extent));
    let fits = ge(c.clone(), step.clone());
    let floor = select(fits.clone(), c.clone(), step.clone());
    let safe = select(fits.clone(), lit(0), c);
    select(
        fits,
        sub(floor, step.clone()),
        add(safe, sub(lit(extent), step)),
    )
}

/// `c` wrapped up by `mag` on an axis of `extent` cells, the lowering's form:
/// `step = mag % extent`,
/// `select(step < extent - c, c + select(step < extent - c, step, 0),
///        select(step < extent - c, extent - c, step) - (extent - c))`.
fn wrap_up(c: Expr, mag: u32, extent: u32) -> Expr {
    let step = rem(lit(mag), lit(extent));
    let room = sub(lit(extent), c.clone());
    let fits = lt(step.clone(), room.clone());
    select(
        fits.clone(),
        add(c, select(fits.clone(), step.clone(), lit(0))),
        sub(
            select(fits.clone(), room.clone(), step.clone()),
            room.clone(),
        ),
    )
}

/// A split whose lanes each write four cells of a `rows x cols` grid and, for
/// cell `p = 4 * lane` under the guard `p < rows * cols`, load `b0` at
/// `row' * cols + col'`. `row` and `col` map the kept coordinates `p / cols`
/// and `p % cols`; a wrapped row wraps up by one over `rows` cells.
fn grid_program(
    rows: u32,
    cols: u32,
    wrap_row: bool,
    col: impl Fn(Expr) -> Expr,
    reads: Vec<ReadWindow>,
) -> Program {
    let cell = mul(add(extract(range_of("lanes"), 0), thread_x()), lit(4));
    let row = |r: Expr| if wrap_row { wrap_up(r, 1, rows) } else { r };
    let load = Stmt::Let {
        var: v(0),
        value: load_f32(
            "b0",
            add(
                mul(row(div(cell.clone(), lit(cols))), lit(cols)),
                col(rem(cell.clone(), lit(cols))),
            ),
        ),
    };
    let mut p = program_with_launch(
        &Target::metal(),
        vec![
            Param::buffer("b0", ScalarType::F32, Access::Read),
            Param::buffer("b1", ScalarType::F32, Access::ReadWrite),
            Param::Range {
                name: "lanes".into(),
            },
        ],
        vec![Stmt::If {
            cond: lt(cell.clone(), lit(rows * cols)),
            then_block: vec![load, store_f32("b1", cell, var(0))],
            else_block: Vec::new(),
        }],
        Launch::linear(Size::lit(16), Size::lit(1)),
    );
    p.stages[0].span = StageSpan::SplitLanes {
        range: "lanes".into(),
        lanes: Size::lit(16),
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("b1".into()),
            order: UnitOrder::Ascending,
            bytes_per_unit: Size::lit(16),
            total_bytes: Size::lit(u64::from(rows * cols) * 4),
        }],
        reads,
    };
    p
}

fn windows(program: &Program) -> Vec<ReadWindow> {
    grid_read_windows(&program.stages[0])
}

/// The validator's read-window errors for the stated windows.
fn unproven(program: &Program) -> Vec<String> {
    match validate(program, &Target::metal()) {
        Ok(_) => Vec::new(),
        Err(errors) => errors
            .iter()
            .filter(|error| matches!(error, ValidationError::ReadWindowUnproven { .. }))
            .map(|error| format!("{error:?}"))
            .collect(),
    }
}

fn halo(before: u64, after: u64) -> Vec<ReadWindow> {
    vec![ReadWindow {
        target: WriteTarget::Buffer("b0".into()),
        relative: Some(RelativeRead {
            bytes_per_unit: Size::lit(16),
            before_bytes: Size::lit(before),
            after_bytes: Size::lit(after),
            align_rows: 1,
        }),
        absolute: None,
    }]
}

#[test]
fn column_wrapped_by_the_row_stride_states_its_halo() {
    let program = grid_program(9, 7, false, |c| wrap_down(c, 1, 7), Vec::new());
    let [window] = &windows(&program)[..] else {
        panic!("{:?}", windows(&program))
    };
    // Column `c` wraps to `c - 1`, or to 6 from 0: six cells on either side
    // of the column, so six before the lane's four and three after them.
    let relative = window.relative.as_ref().expect("a local halo");
    assert_eq!(bytes(&relative.bytes_per_unit), 16);
    assert_eq!(bytes(&relative.before_bytes), 24);
    assert_eq!(bytes(&relative.after_bytes), 12);
    assert_eq!(window.absolute, None);
    let stated = grid_program(9, 7, false, |c| wrap_down(c, 1, 7), halo(24, 12));
    assert_eq!(unproven(&stated), Vec::<String>::new());
}

#[test]
fn column_wrapped_by_another_extent_states_no_window() {
    // `p % 7` wrapped by 100 moves from column 0 to column 99: outside any
    // halo of the row, and past the last row of the whole domain.
    for wrap_row in [false, true] {
        let program = grid_program(9, 7, wrap_row, |c| wrap_down(c, 1, 100), Vec::new());
        let derived = windows(&program);
        assert!(derived.is_empty(), "wrapped row {wrap_row}: {derived:?}");
    }
    let stated = grid_program(9, 7, false, |c| wrap_down(c, 1, 100), halo(24, 12));
    assert_eq!(unproven(&stated).len(), 1);
}

#[test]
fn empty_column_axis_states_no_window() {
    // `C = 0` divides no cell into a row: the guard excludes every load, and
    // the proof states nothing rather than dividing by the extent.
    for wrap_row in [true, false] {
        let program = grid_program(9, 0, wrap_row, |c| c, Vec::new());
        let derived = windows(&program);
        assert!(derived.is_empty(), "wrapped row {wrap_row}: {derived:?}");
    }
}

/// The whole domain of a `rows x cols` grid, in `f32` bytes.
fn domain(rows: u32, cols: u32) -> Vec<ReadWindow> {
    vec![ReadWindow {
        target: WriteTarget::Buffer("b0".into()),
        relative: None,
        absolute: Some((Size::lit(0), Size::lit(u64::from(rows * cols) * 4))),
    }]
}

#[test]
fn wrapped_row_over_kept_cells_states_the_whole_domain() {
    // The wrapped row reaches any row, and the kept column and the guarded
    // cell stay inside the same `9 x 7` domain: the union is that domain.
    let program = grid_program(9, 7, true, |c| c, Vec::new());
    let derived = windows(&program);
    assert_eq!(derived, domain(9, 7));
    let stated = grid_program(9, 7, true, |c| c, domain(9, 7));
    assert_eq!(unproven(&stated), Vec::<String>::new());
    // A halo alone, or a domain of another shape, does not cover the loads.
    let halo_only = grid_program(9, 7, true, |c| c, halo(24, 12));
    assert_eq!(unproven(&halo_only).len(), 1);
    let short = grid_program(9, 7, true, |c| c, domain(8, 7));
    assert_eq!(unproven(&short).len(), 1);
}
