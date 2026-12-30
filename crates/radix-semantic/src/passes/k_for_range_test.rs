//! KFOR: a counted range loop (`itera ab a‥b fixum j`) inside a `filum` body.
//!
//! The independence pass proves the range loop like the `while` loop: its
//! bounds are evaluated once per lane and read nothing a lane writes, its
//! binder is iteration-local, and its body meets the same rules as the lane
//! body. The lockstep form keeps its decline. Every assertion is on the
//! diagnostic code, issue and named reason arguments, never message text.

use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

const CODE: &str = "SEM010";

fn accepted(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn accepted_en(source: &str) {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(source, config);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn rejected(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors.iter().all(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
            && crate::semantic_spec(d.kind).code == CODE),
        "not independence errors: {errors:?}"
    );
    assert!(
        errors.iter().any(|d| d
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

fn refused_with_id(source: &str, id: DiagnosticId, code: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.diagnostic_id == Some(id)
                && crate::semantic_spec(diagnostic.kind).code == code
        }),
        "missing {code}:{id:?}: {:?}",
        result.diagnostics
    );
}

/// A generic row kernel: lane `i` owns `out[i]`, `w` and `x` are read-only,
/// `n` is a lane-invariant scalar, `tmp` is a second written tensor and
/// `lens` is a written integer tensor a bound may not read.
fn kernel(body: &str) -> String {
    format!(
        r"@ nucleum
@ publica
functio gemv<magnitudo N, magnitudo K>(
    de tensor<f32, [N]> dom,
    de tensor<f32, [N, K]> w,
    de tensor<f32, [K]> x,
    varia tensor<f32, [N]> out,
    varia tensor<f32, [N, K]> scratch,
    varia tensor<f32, [K]> tmp,
    varia tensor<i32, [N]> lens,
    i32 n
) → vacuum {{
    itera ex dom apud [i] filum lane sit e {{
        {body}
    }}
}}
"
    )
}

/// The same lane body with an outer scalar the lane may not carry state in.
fn kernel_outer(body: &str) -> String {
    format!(
        r"@ nucleum
@ publica
functio gemv<magnitudo N, magnitudo K>(
    de tensor<f32, [N]> dom,
    de tensor<f32, [N, K]> w,
    de tensor<f32, [K]> x,
    varia tensor<f32, [N]> out
) → vacuum {{
    varia f32 total ← 0.0
    itera ex dom apud [i] filum lane sit e {{
        {body}
    }}
}}
"
    )
}

#[test]
fn single_range_lane_writes_its_binder_coordinate() {
    accepted(
        r"@ nucleum
@ publica
functio line_lane(varia tensor<f32, [4]> out) → vacuum {
    itera ab 0‥4 filum lane sit i { out[[i]] ← 1.0 }
}
",
    );
}

#[test]
fn range_product_lane_writes_every_coordinate() {
    accepted(
        r"@ nucleum
@ publica
functio grid_lane<magnitudo N, magnitudo M>(varia tensor<f32, [N, M]> grid) → vacuum {
    itera ab 0‥N, ab 0‥M filum lane sit i, j { grid[[i, j]] ← 1.0 }
}
",
    );
}

#[test]
fn implied_zero_origin_range_lane_is_accepted() {
    accepted_en(
        r"@ kernel
fn line_lane(mut tensor<f32, [16]> out) → void {
    for exclusive 16 thread lane let i { out[[i]] ← 1.0 }
}
",
    );
}

#[test]
fn range_product_lane_rejects_a_missing_coordinate() {
    rejected(
        r"@ nucleum
@ publica
functio grid_lane<magnitudo N, magnitudo M>(varia tensor<f32, [N, M]> grid) → vacuum {
    itera ab 0‥N, ab 0‥M filum lane sit i, j { grid[[i, 0]] ← 1.0 }
}
",
        "write_not_own_coordinate",
    );
}

#[test]
fn range_lane_bound_can_read_storage_without_panicking() {
    accepted(
        r"@ nucleum
@ publica
functio bounded_lane(de tensor<i32, [4]> limits, varia tensor<i32, [4]> out) → vacuum {
    itera ab 0‥limits[[0]] filum lane sit i { out[[i]] ← i }
}
",
    );
}

#[test]
fn thread_range_requires_literal_zero_origin_and_no_step() {
    refused_with_id(
        r"@ nucleum
@ publica
functio bad_origin(varia tensor<f32, [4]> out) → vacuum {
    itera ab 1‥4 filum lane sit i { out[[i]] ← 1.0 }
}
",
        DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin,
        "SEM008",
    );
    refused_with_id(
        r"@ nucleum
@ publica
functio bad_step(varia tensor<f32, [8]> out) → vacuum {
    itera ab 0‥8 per 2 filum lane sit i { out[[i]] ← 1.0 }
}
",
        DiagnosticId::ForLoopLaneRangeRequiresZeroOrigin,
        "SEM008",
    );
}

#[test]
fn serial_row_dot_with_a_range_loop_accepted() {
    accepted(&kernel(
        "varia f32 acc ← 0.0
        itera ab 0‥n sit j {
            acc ← acc + w[[i, j]] * x[[j]]
        }
        out[[i]] ← acc",
    ));
}

#[test]
fn nested_range_inside_a_range_accepted() {
    accepted(&kernel(
        "varia f32 acc ← 0.0
        itera ab 0‥n sit j {
            itera ab 0‥n sit k {
                acc ← acc + w[[i, j]] * x[[k]]
            }
        }
        out[[i]] ← acc",
    ));
}

#[test]
fn literal_generic_and_scalar_parameter_bounds_accepted() {
    accepted(&kernel(
        "varia f32 acc ← 0.0
        itera ab 0‥3 sit a {
            acc ← acc + w[[i, a]]
        }
        itera ab 1‥n sit b {
            acc ← acc + x[[b]]
        }
        out[[i]] ← acc",
    ));
}

#[test]
fn nested_range_clause_reaches_lane_checks() {
    let result = analyze_source_la(&kernel(
        "varia f32 acc ← 0.0
        itera ab 0‥n, ab 0‥n sit a, b {
            acc ← acc + w[[i, a]] * x[[b]]
        }
        out[[i]] ← acc",
    ));
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.kind == crate::SemanticErrorKind::LoweringError),
        "nested clauses must reach later checks: {:?}",
        result.diagnostics
    );
}

#[test]
fn iteration_local_scratch_inside_the_range_accepted() {
    accepted(&kernel(
        "varia f32 acc ← 0.0
        itera ab 0‥n sit j {
            sit f32 term ← w[[i, j]] * x[[j]]
            acc ← acc + term
        }
        out[[i]] ← acc",
    ));
}

#[test]
fn lane_owned_scratch_row_with_inner_range_accepted() {
    accepted(&kernel(
        "itera ab 0‥n sit j {
            scratch[[i, j]] ← w[[i, j]]
        }",
    ));
}

#[test]
fn row_writes_two_constant_fields_accepted() {
    accepted(&kernel(
        "scratch[[i, 0]] ← 1.0
        scratch[[i, 1]] ← 2.0",
    ));
    // Reads are compared with the whole write set, not just the last store:
    // a same-row cell rides the row certificate, a cross-row cell is refused.
    accepted(&kernel(
        "scratch[[i, 0]] ← 1.0
        scratch[[i, 1]] ← 2.0
        out[[i]] ← scratch[[i, 0]] + scratch[[i, 1]]",
    ));
    rejected(
        &kernel(
            "scratch[[i, 0]] ← 1.0
            scratch[[i, 1]] ← 2.0
            out[[i]] ← scratch[[i + 1, 2]]",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn shifted_row_write_is_still_rejected() {
    rejected(
        &kernel(
            "scratch[[i, 0]] ← 1.0
            scratch[[i + 1, 1]] ← 2.0",
        ),
        "inconsistent_written_coordinate",
    );
}

#[test]
fn scratch_write_with_non_lane_leading_coordinate_rejected() {
    rejected(
        &kernel(
            "itera ab 0‥n sit j {
                scratch[[j, 0]] ← w[[i, j]]
            }",
        ),
        "write_not_own_coordinate",
    );
}

#[test]
fn owned_row_may_not_reuse_the_lane_coordinate_inside() {
    // The lane's own coordinate owns the row only when it appears once:
    // reusing it in an inner slot is not row ownership.
    rejected(
        &kernel(
            "itera ab 0‥n sit j {
                scratch[[i, i]] ← w[[i, j]]
            }",
        ),
        "write_not_own_coordinate",
    );
    rejected(
        &kernel(
            "itera ab 0‥n sit j {
                scratch[[i, i + 1]] ← w[[i, j]]
            }",
        ),
        "write_not_own_coordinate",
    );
}

#[test]
fn owned_row_inner_coordinates_may_be_anything() {
    // Inner coordinates only pick cells inside the lane's own row: a
    // lane-local def names a cell as well as a loop binder does.
    accepted(&kernel(
        "itera ab 0‥n sit j {
            sit i32 q ← j + 1
            scratch[[i, q]] ← w[[i, j]]
        }",
    ));
}

#[test]
fn bound_reading_a_lane_written_tensor_rejected() {
    // `lens` is written by the lane (at a constant cell), so its value is not a
    // lane-invariant bound.
    rejected(
        &kernel(
            "lens[[0]] ← 2
        itera ab 0‥lens[[0]] sit j {
            out[[i]] ← x[[j]]
        }",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn bound_reading_the_lanes_own_written_cell_rejected() {
    rejected(
        &kernel(
            "lens[[i]] ← 2
        itera ab 0‥lens[[i]] sit j {
            out[[i]] ← x[[j]]
        }",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn nested_range_bound_reaches_lane_independence_check() {
    let result = analyze_source_la(&kernel(
        "lens[[i]] ← 2
        itera ab 0‥n, ab 0‥lens[[i]] sit a, b {
            tmp[[a]] ← x[[b]]
        }",
    ));
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.kind == crate::SemanticErrorKind::LoweringError),
        "nested clauses must reach later checks: {:?}",
        result.diagnostics
    );
}

#[test]
fn body_storing_outer_storage_at_a_non_lane_coordinate_rejected() {
    rejected(
        &kernel(
            "itera ab 0‥n sit j {
            out[[j]] ← x[[j]]
        }",
        ),
        "write_not_own_coordinate",
    );
}

#[test]
fn loop_carried_write_to_outer_state_rejected() {
    rejected(
        &kernel_outer(
            "itera ab 0‥3 sit j {
            total ← total + x[[j]]
        }
        out[[i]] ← total",
        ),
        "outer_local_mutation",
    );
}

#[test]
fn lockstep_loop_still_declined() {
    rejected(
        r"incipit {
    varia tensor<f32, [4]> rows ← vacua
    varia tensor<f32, [4]> out ← vacua
    sit lista<f32> xs ← [1.0, 2.0]
    sit lista<f32> ys ← [3.0, 4.0]
    itera ex rows apud [i] filum lane sit e {
        itera ex xs cum ys sit a cum b {
            out[[i]] ← a + b
        }
    }
}",
        "unproved_loop_form",
    );
}

/// A kernel range joins its endpoints by the same rule as the host (ruling 12),
/// so an integer literal beside an `i32`/`u32` scalar parameter takes the
/// parameter's width in both places. A float endpoint cannot join, so the
/// exact-type fallback still rejects it.
#[test]
fn sized_int_range_endpoints_join_like_host() {
    accepted(
        r"@ nucleum
@ publica
functio range_loop(tensor<f32, [8]> x, i32 n) → f32 {
    varia f32 acc ← 0.0
    itera ab 0‥n sit k {
        acc ← acc + x[[k]]
    }
    redde acc
}",
    );
    accepted(
        r"@ nucleum
@ publica
functio range_loop(tensor<f32, [8]> x, u32 n) → f32 {
    varia f32 acc ← 0.0
    si n ≼ 2147483647 {
        itera ab 0‥n sit k {
            acc ← acc + x[[k]]
        }
    }
    redde acc
}",
    );
    crate::test_support::assert_analysis_rejects_with_id_la(
        r"@ nucleum
functio bad(i32 x, f32 f) → vacuum {
    varia f32 acc ← 0.0
    itera ab 0‥f sit i {
        acc ← acc
    }
}",
        radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
    );
}

fn rejected_en(source: &str, reason: &str) {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let result = analyze_source_with_config(source, config);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors.iter().all(
            |d| d.diagnostic_id == Some(DiagnosticId::LaneIndependenceUnproven)
                && crate::semantic_spec(d.kind).code == CODE
        ),
        "not E0884 independence errors: {errors:?}"
    );
    assert!(
        errors.iter().any(|d| d
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

#[test]
fn channel_disjoint_serial_neighbor_read_is_admitted_and_cross_lane_stays_rejected() {
    // Admission: conv_shift_inplace shape — lane binds channel `c`, serial
    // range loop shifts along row `r` within each channel, and trailing write
    // stores into `buf[[site_end - 1, c]]`.
    accepted_en(
        r"@ kernel
fn conv_shift_inplace<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + 1, c]]
            }
            buf[[site_end - 1, c]] ← new_row[[c]]
        }
    }
}
",
    );

    // Admission through a read-only/alias handle sharing the same root.
    accepted_en(
        r"@ kernel
fn conv_shift_alias<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    mut tensor<f32, [T, C]> alias ← buf
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← alias[[r + 1, c]]
            }
            alias[[site_end - 1, c]] ← new_row[[c]]
        }
    }
}
",
    );

    // Admission with multi-axis lane coordinates (`[b, c]`) and a middle serial axis `r`.
    accepted_en(
        r"@ kernel
fn batched_conv_shift<size B, size T, size C>(
    mut tensor<f32, [B, T, C]> buf,
    ref tensor<f32, [B, C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [b, c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[b, r, c]] ← buf[[b, r + 1, c]]
            }
            buf[[b, site_end - 1, c]] ← new_row[[b, c]]
        }
    }
}
",
    );

    // Rejection (E0884): lane-bound axis shifted (`buf[[r, c + 1]]`).
    rejected_en(
        r"@ kernel
fn shifted_channel<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r, c + 1]]
            }
            buf[[site_end - 1, c]] ← new_row[[c]]
        }
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): lane binds both axes (`at [r, c]` reading `buf[[r + 1, c]]`).
    rejected_en(
        r"@ kernel
fn both_axes_lane_bound<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [T, C]> src
) → void {
    for from src at [r, c] thread lane {
        buf[[r, c]] ← buf[[r + 1, c]]
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): lane-bound axis in a different position (`buf[[c, r]]`).
    rejected_en(
        r"@ kernel
fn swapped_axis_read<size C>(
    mut tensor<f32, [C, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← C ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[c, r]]
            }
        }
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): lane-bound axis missing (`buf[[r, 0]]`) or reused (`buf[[r + c, c]]`).
    rejected_en(
        r"@ kernel
fn missing_lane_axis_read<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r, 0]]
            }
        }
    }
}
",
        "written_storage_neighbor_read",
    );
    rejected_en(
        r"@ kernel
fn reused_lane_on_serial_axis_read<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + c, c]]
            }
        }
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): multiple writes with inconsistent lane offsets or swapped axes
    // drop the certificate and refuse both the write conflict and neighbor read.
    rejected_en(
        r"@ kernel
fn inconsistent_channel_writes<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← T ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + 1, c]]
            }
            buf[[site_end - 1, c + 1]] ← new_row[[c]]
        }
    }
}
",
        "written_storage_neighbor_read",
    );
    rejected_en(
        r"@ kernel
fn inconsistent_swapped_writes<size C>(
    mut tensor<f32, [C, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    let i32 max_rows ← C ↦ i32 ⊥ 0
    if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
        for from new_row at [c] thread lane {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + 1, c]]
            }
            buf[[c, site_end - 1]] ← new_row[[c]]
        }
    }
}
",
        "written_storage_neighbor_read",
    );
}

#[test]
fn multi_axis_leading_lane_prefixes_and_rejections() {
    // Admission: 3D lane `[p, kh, d]` writing 4D `part[[p, kh, d, g]]` inside `for exclusive G let g`.
    accepted_en(
        r"@ kernel
fn prefix_3d<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← val
        }
    }
}
",
    );

    // Admission: bijective permutation of all 3 lane coordinates as leading prefix `[kh, p, d, g]`.
    accepted_en(
        r"@ kernel
fn permuted_prefix_3d<size P, size KH, size D, size G>(
    mut tensor<f32, [KH, P, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[kh, p, d, g]] ← val
        }
    }
}
",
    );

    // Admission: 2D leading prefix `[p, kh]` followed by multiple trailing inner-loop axes `[g, d]`.
    accepted_en(
        r"@ kernel
fn prefix_2d_multi_trailing<size P, size KH, size G, size D>(
    mut tensor<f32, [P, KH, G, D]> part,
    ref tensor<f32, [P, KH]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    let i32 d_count ← D ↦ i32 ⊥ 0
    for from dom at [p, kh] thread lane let val {
        for exclusive g_count let g {
            for exclusive d_count let d {
                part[[p, kh, g, d]] ← val
            }
        }
    }
}
",
    );

    // Admission: reading the lane's own prefix slice across trailing indices.
    accepted_en(
        r"@ kernel
fn prefix_3d_own_slice_read<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← val
        }
        if g_count ≻ 1 {
            part[[p, kh, d, 0]] ← part[[p, kh, d, 1]]
        }
    }
}
",
    );

    // Rejection (E0884): missing enclosing lane coordinate (`[p, kh, g]` under `[p, kh, d]`).
    rejected_en(
        r"@ kernel
fn missing_lane_coord<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p, kh, g]] ← val
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): repeated enclosing lane coordinate (`[p, p, d, g]`).
    rejected_en(
        r"@ kernel
fn repeated_lane_coord<size P, size KH, size D, size G>(
    mut tensor<f32, [P, P, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p, p, d, g]] ← val
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): shifted lane coordinate (`[p + 1, kh, d, g]`).
    rejected_en(
        r"@ kernel
fn shifted_lane_prefix<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p + 1, kh, d, g]] ← val
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): cross-lane read (`part[[p + 1, kh, d, g]]`).
    rejected_en(
        r"@ kernel
fn cross_lane_prefix_read<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane {
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← part[[p + 1, kh, d, g]]
        }
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): conflicting prefix permutations on the same root.
    rejected_en(
        r"@ kernel
fn conflicting_prefix_permutations<size N, size G>(
    mut tensor<f32, [N, N, N, G]> part,
    ref tensor<f32, [N, N, N]> dom
) → void {
    let i32 g_count ← G ↦ i32 ⊥ 0
    for from dom at [p, kh, d] thread lane let val {
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← val
            part[[kh, p, d, g]] ← val
        }
    }
}
",
        "inconsistent_written_coordinate",
    );
}

#[test]
fn interleaved_two_axis_writes_and_soundness_rejections() {
    // Exact issue #3161 reproducer: inline `w * 3 + s` with `let w ↦ i32`.
    accepted_en(
        r"@ public
kernel interleave_inline(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
    );

    // Named immutable index local.
    accepted_en(
        r"@ public
kernel interleave_named(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            let i32 col ← w * 3 + s
            dst[[r, col]] ← w + 1
        }
    }
}
",
    );

    // Commuted sum order: `s + w * 3`.
    accepted_en(
        r"@ public
kernel interleave_commuted(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, s + w * 3]] ← w + 1
        }
    }
}
",
    );

    // Stride strictly greater than lane extent (`4 > 3`).
    accepted_en(
        r"@ public
kernel interleave_wider_pitch(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 16]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 4 + s]] ← w + 1
        }
    }
}
",
    );

    // Plain counted loop without conversion tail.
    accepted_en(
        r"@ public
kernel interleave_range(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w {
            dst[[r, w * 3 + s]] ← 1
        }
    }
}
",
    );

    // Rejection (E0884): pitch 2 with 3 lanes collides (`w=0,s=2` == `w=1,s=0`).
    rejected_en(
        r"@ public
kernel interleave_pitch_too_small(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 2 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): omitted lane term.
    rejected_en(
        r"@ public
kernel interleave_missing_lane(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): non-unit lane coefficient.
    rejected_en(
        r"@ public
kernel interleave_scaled_lane(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + 2 * s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): shifted row coordinate.
    rejected_en(
        r"@ public
kernel interleave_shifted_row(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r + 1, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): constant offset on column coordinate.
    rejected_en(
        r"@ public
kernel interleave_offset_col(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s + 1]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): conflicting second store.
    rejected_en(
        r"@ public
kernel interleave_conflicting_second_store(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
        dst[[r, 0]] ← 99
    }
}
",
        "inconsistent_written_coordinate",
    );

    // Rejection (E0884): conflicting second interleaved store with different pitch.
    rejected_en(
        r"@ public
kernel interleave_conflicting_pitch(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 16]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
            dst[[r, w * 4 + s]] ← 0
        }
    }
}
",
        "inconsistent_written_coordinate",
    );

    // Rejection (E0884): column upper bound exceeds destination extent (`4 * 3 - 1 = 11 >= 10`).
    rejected_en(
        r"@ public
kernel interleave_oob_dst(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 10]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): writing into the iteration source (aliasing).
    rejected_en(
        r"@ public
kernel interleave_writes_source(mut tensor<i32, [2, 3]> dst) → void {
    for from dst at [r, s] thread lane {
        for exclusive 1 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): view transform on source or destination.
    rejected_en(
        r"@ public
kernel interleave_source_view(tensor<i32, [3, 2]> src, mut tensor<i32, [2, 12]> dst) → void {
    let tensor<i32, [2, 3]> view ← src.transpose()
    for from view at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let dst_view = analyze_source_with_config(
        r"@ public
kernel interleave_dst_view(tensor<i32, [2, 3]> src, mut tensor<i32, [12, 2]> dst) → void {
    mut tensor<i32, [2, 12]> view ← dst.transpose()
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            view[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        config,
    );
    assert!(
        dst_view.diagnostics.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
            && e.args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == "write_not_own_coordinate")),
        "{:?}",
        dst_view.diagnostics
    );

    // Rejection (E0884): mutable serial loop binder has no proven constant bound.
    rejected_en(
        r"@ public
kernel interleave_mutable_serial(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 mut w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): no widened read permissions on written destination.
    rejected_en(
        r"@ public
kernel interleave_neighbor_read(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [r, s] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← dst[[r, 0]]
        }
    }
}
",
        "written_storage_neighbor_read",
    );

    // Rejection (E0884): non-constant serial loop bound.
    rejected_en(
        r"@ public
kernel interleave_dynamic_bound(tensor<i32, [2, 3]> src, mut tensor<i32, [2, 12]> dst, i32 count) → void {
    for from src at [r, s] thread lane {
        for exclusive count let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );

    // Rejection (E0884): reversed two-axis lane grid (`at [s, r]`).
    rejected_en(
        r"@ public
kernel interleave_reversed_axes(tensor<i32, [3, 2]> src, mut tensor<i32, [2, 12]> dst) → void {
    for from src at [s, r] thread lane {
        for exclusive 4 let w ↦ i32 {
            dst[[r, w * 3 + s]] ← w + 1
        }
    }
}
",
        "write_not_own_coordinate",
    );
}
