//! The Metal fatal index fault on a physical device.
//!
//! `corpus/device/c4-index-fault` runs `shifted`, a lane kernel reading `other` at
//! `[i, j + shift]`. The compiler cannot prove that column in range, so the
//! kernel carries a PER-AXIS bounds compare (`0 <= j + shift < cols`) and a
//! fault site. At shape [7, 5] (flat lane = `i * 5 + j`):
//!
//! - shift 1: the last column of every row reads one past the row end. Lane 4
//!   (`other[0, 5]`) is the lowest; it reads the NEXT ROW on a flat buffer, so
//!   only a per-axis compare catches it.
//! - shift 3: columns 2, 3 and 4 fault; the lowest lane is 2.
//! - shift -1: column 0 reads coordinate -1; lane 0 faults.
//! - shift 0: every read is in range; the output equals `--device cpu`.
//!
//! The host runner checks each axis too, so both devices stop on the same
//! cell. A fourth operand of 1 runs `gather`, a read of a vector-element
//! tensor at indexes taken from data (`pick[i] = shift + i`, five rows): an
//! index outside `[0, 5)` faults at the lowest such lane. Skips without Metal.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-index-fault")
}

fn have_metal() -> bool {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("metal spelling"),
        MemoryBudget::new(1 << 30),
    )
    .is_ok()
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run.
fn run_on(device: &str, args: &[&str]) -> Result<Vec<String>, Vec<String>> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected device spelling {other}"),
    };
    run_package(request(&acceptance_package(), target, args)).into_stdout_or_debug_lines()
}

/// The lowest faulting flat lane of `other[[i, j + shift]]` over `rows x cols`:
/// the first lane whose COLUMN coordinate leaves `[0, cols)`.
fn lowest_faulting_lane(rows: usize, cols: usize, shift: i64) -> Option<usize> {
    (0..rows * cols).find(|lane| {
        let column = i64::try_from(lane % cols).expect("column fits") + shift;
        column < 0 || column >= i64::try_from(cols).expect("cols fit")
    })
}

/// The lowest faulting lane of `table[shift + lane]` over `lanes` lanes and
/// `rows` table rows.
fn lowest_faulting_gather_lane(lanes: usize, rows: usize, shift: i64) -> Option<usize> {
    (0..lanes).find(|lane| {
        let row = i64::try_from(*lane).expect("lane fits") + shift;
        row < 0 || row >= i64::try_from(rows).expect("rows fit")
    })
}

#[test]
fn the_expected_faulting_lane_follows_the_column_coordinate() {
    assert_eq!(lowest_faulting_lane(7, 5, 0), None);
    assert_eq!(lowest_faulting_lane(7, 5, 1), Some(4));
    assert_eq!(lowest_faulting_lane(7, 5, 3), Some(2));
    assert_eq!(lowest_faulting_lane(7, 5, -1), Some(0));
    assert_eq!(lowest_faulting_gather_lane(3, 5, 0), None);
    assert_eq!(lowest_faulting_gather_lane(3, 5, 3), Some(2));
    assert_eq!(lowest_faulting_gather_lane(3, 5, -1), Some(0));
}

fn assert_fault_text(errors: Vec<String>, lane: usize) {
    let text = errors.join("\n");
    assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
    // The fault names the compiler-owned neutral entry `k<function id>`
    // (ruling ca2499dc); the source spelling is decoration only.
    assert!(text.contains("kernel `k"), "neutral kernel entry: {text}");
    assert!(
        text.contains(&format!("(lane {lane})")),
        "lowest faulting lane {lane}: {text}"
    );
}

fn assert_fault(shift: i64) {
    let lane = lowest_faulting_lane(7, 5, shift).expect("this shift faults");
    let shift = shift.to_string();
    let errors = run_on("metal", &["7", "5", &shift, "0"]).expect_err("the run must fault");
    assert_fault_text(errors, lane);
}

#[test]
fn a_read_past_the_row_end_faults_at_the_first_such_lane() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    assert_fault(1);
}

#[test]
fn several_faulting_lanes_report_the_lowest() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    assert_fault(3);
}

#[test]
fn an_in_range_stencil_runs_clean_and_matches_the_cpu() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let args = ["7", "5", "0", "0"];
    let metal = run_on("metal", &args).unwrap_or_else(|e| panic!("metal run failed: {e:?}"));
    let cpu = run_on("cpu", &args).unwrap_or_else(|e| panic!("cpu run failed: {e:?}"));
    assert_eq!(metal, cpu);
    assert_eq!(metal.len(), 5, "{metal:?}");
}

#[test]
fn the_faulting_program_also_stops_on_the_cpu() {
    let errors = run_on("cpu", &["7", "5", "1", "0"]).expect_err("the runner stops on the index");
    assert!(!errors.is_empty());
}

#[test]
fn a_read_before_the_row_start_faults_on_a_negative_coordinate() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    assert_fault(-1);
}

#[test]
fn a_gather_from_a_vector_element_tensor_faults_on_an_out_of_range_index() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    for shift in [3_i64, -1] {
        let lane = lowest_faulting_gather_lane(3, 5, shift).expect("this shift faults");
        let shift = shift.to_string();
        let errors = run_on("metal", &["7", "5", &shift, "1"]).expect_err("the gather must fault");
        assert_fault_text(errors, lane);
    }
}

#[test]
fn an_in_range_gather_runs_clean_and_matches_the_cpu() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let args = ["7", "5", "0", "1"];
    let metal = run_on("metal", &args).unwrap_or_else(|e| panic!("metal run failed: {e:?}"));
    let cpu = run_on("cpu", &args).unwrap_or_else(|e| panic!("cpu run failed: {e:?}"));
    assert_eq!(metal, cpu);
    assert_eq!(metal.len(), 2, "{metal:?}");
}

fn gather_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-vector-gather-fault")
}

/// Run the vector-gather package on Metal, which reads the lane in the same
/// expression (`table[[row]][0]`, an `[Index, VectorLane]` place).
fn run_lane_gather(shift: &str) -> Result<Vec<String>, Vec<String>> {
    run_package(request(&gather_package(), ClifTestTarget::Metal, &[shift]))
        .into_stdout_or_debug_lines()
}

#[test]
fn a_lane_gather_from_a_vector_element_tensor_is_guarded() {
    if !have_metal() {
        eprintln!("no Metal device: skipped");
        return;
    }
    run_lane_gather("0").unwrap_or_else(|e| panic!("in-range gather failed: {e:?}"));
    for (shift, lane) in [("3", 2), ("-1", 0)] {
        let errors = run_lane_gather(shift).expect_err("the gather must fault");
        assert_fault_text(errors, lane);
    }
}
