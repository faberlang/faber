//! Admission and structured lane-emission pins for ordinary nested ranges.

use super::*;

const INTERIOR_BODY: &str = r#"
    let int value ← source[[row - 1, column]] + source[[row + 1, column]] + source[[row, column - 1]] + source[[row, column + 1]]
    let i32 cell ← value / 4
    destination[[row, column]] ← cell
    total ← total + cell
"#;

fn range_source(outer: &str, inner: &str, body: &str) -> String {
    format!(
        r#"+++
locale = "en"
+++
main {{
    mut int rows ← 3
    mut int cols ← 5
    mut tensor<i32, [3, 5]> source ← ti32[3, 5] {{}}
    mut tensor<i32, [3, 5]> destination ← ti32[3, 5] {{}}
    mut tensor<i32, [3, 5]> other ← ti32[3, 5] {{}}
    mut int total ← 0
    for range {outer} let row {{
        for range {inner} let column {{
            {body}
        }}
    }}
    print total
}}
"#
    )
}

#[test]
fn rank_two_range_admission_rejects_unsupported_bounds() {
    for (outer, inner) in [
        ("0 ‥ (rows - 1)", "1 ‥ (cols - 1)"),
        ("1 … (rows - 1)", "1 ‥ (cols - 1)"),
        ("1 ‥ (rows - 1) step 2", "1 ‥ (cols - 1)"),
        ("1 ‥ (rows - 1)", "1 ‥ (row - 1)"),
        ("1 ‥ (rows - 1)", "1 ‥ (cols - 1) step 2"),
    ] {
        let source = range_source(outer, inner, INTERIOR_BODY);
        // Keep the coordinate-dependent endpoint within the target's supported
        // widths; its dependency, not wide integer support, is under test.
        let source = if inner.contains("row - 1") {
            source.replace("mut int rows ← 3", "mut i32 rows ← 3")
        } else {
            source
        };
        let code = emit_cli_source(&source);
        assert!(
            !code.contains("TensorLoopAccess::try_with("),
            "{outer}; {inner}: {code}"
        );
        assert!(!code.contains("source_get_lane"), "{code}");
        assert!(code.contains(".index_get(&["), "{code}");
    }
}

#[test]
fn narrow_binder_keeps_checked_fallback() {
    let source = range_source("1 ‥ (rows - 1)", "1 ‥ (cols - 1)", INTERIOR_BODY)
        .replace("mut int rows ← 3", "mut i8 rows ← 3")
        .replace("mut int cols ← 5", "mut i8 cols ← 5");
    let code = emit_cli_source(&source);
    assert!(!code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(code.contains(".index_get(&["), "{code}");
}

#[test]
fn explicit_narrowing_index_keeps_checked_fallback() {
    let body = r#"
    let i32 cell ← source[[(row ↦ i8), column]]
    destination[[row, column]] ← cell
    total ← total + cell
"#;
    let code = emit_cli_source(&range_source("1 ‥ (rows - 1)", "1 ‥ (cols - 1)", body));
    assert!(!code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(code.contains(".index_get(&["), "{code}");
}

#[test]
fn admitted_rank_two_range_borrow_row_slices_and_drop_lane_accessors() {
    let code = emit_cli_source(&range_source(
        "1 ‥ (rows - 1)",
        "1 ‥ (cols - 1)",
        INTERIOR_BODY,
    ));
    assert!(
        code.contains("let l_row = l_row as i128;")
            && code.contains("let l_column = l_column as i128;"),
        "fast path and fallback must retain both binder carriers: {code}"
    );
    assert!(
        code.matches("if let Ok(").count() >= 2
            && code.matches("i64::try_from(").count() >= 2
            && code.matches(".to_i128().unwrap() as i128").count() >= 2,
        "fast path declines wide endpoints; fallback retains exact wide binders: {code}"
    );
    // One split before the loops, then the used source rows and the mutable
    // destination row borrowed once per row, between the row and column
    // headers.
    assert!(code.contains(".split_rank_two();"), "{code}");
    assert!(
        code.contains("as usize - 1) * w") && code.contains("as usize + 1) * w"),
        "up and down row slices borrowed per row: {code}"
    );
    assert!(
        code.matches("as usize * w").count() >= 2,
        "mid source row and out destination row borrowed per row: {code}"
    );
    assert!(
        code.contains("= &mut "),
        "out is a mutable row slice: {code}"
    );
    assert!(code.contains("as usize] as i64 + "), "{code}");
    assert!(code.contains("as usize - 1] as i64"), "{code}");
    assert!(code.contains("as usize + 1] as i64"), "{code}");
    // Axis zero picks the up/down row slices; axis one offsets within the
    // mid row: read order is up[c], down[c], mid[c-1], mid[c+1]. The slice
    // letters are the emitter's per-loop temp letters (u/m/n); the column
    // keeps its resolved `l_column` local name.
    assert!(
        code.contains("as usize] as i64 + n") && code.contains(" as i64 + m"),
        "axis-0 offset ±1 reads up/down and axis-1 offset ±1 offsets mid: {code}"
    );
    assert!(
        code.contains("] = l_cell;"),
        "store through the out slice: {code}"
    );
    // No accessor call survives in the admitted body.
    assert!(!code.contains("source_get_lane"), "{code}");
    assert!(!code.contains("destination_set_lane"), "{code}");
    assert!(!code.contains("destination_get_lane"), "{code}");
}

#[test]
fn admitted_neighbour_loop_keeps_shape_guard_and_checked_fallback() {
    let code = emit_cli_source(&range_source(
        "1 ‥ (rows - 1)",
        "1 ‥ (cols - 1)",
        INTERIOR_BODY,
    ));
    for axis in 0..2 {
        assert!(
            code.contains(&format!("is_some_and(|end| end < a0.shape()[{axis}])")),
            "neighbour endpoint must be strictly inside axis {axis}: {code}"
        );
    }
    assert!(
        code.contains(".index_get(&["),
        "fallback must retain checked reads: {code}"
    );
    assert!(
        code.contains(".index_set(&["),
        "fallback must retain checked writes: {code}"
    );
}

#[test]
fn kernel_plain_lane_loop_keeps_the_linear_lane_at_emission() {
    let source = r#"+++
locale = "en"
+++
@ public
kernel mix_lane<size C>(tensor<u32, [size C]> board, tensor<u32, [size C]> extra, mut tensor<u32, [size C]> out) → void {
    for from board at [y] thread lane let cv {
        out[y] ← cv + extra[y]
    }
}

main {
    let size C ← 4
    let list<u32> bl ← [1, 2, 3, 4]
    let tensor<u32, [size C]> board ← bl ↦ tensor<u32, [size C]>
    let tensor<u32, [size C]> extra ← bl ↦ tensor<u32, [size C]>
    mut tensor<u32, [size C]> out ← tensor<u32, [size C]> {}
    mix_lane(board, extra, mut out)
}
"#;
    let code = emit_cli_source(source);
    assert!(
        code.contains(".lane_at("),
        "kernel plain-slice read: {code}"
    );
    assert!(
        code.contains(".set_lane_at("),
        "kernel plain-slice store: {code}"
    );
    assert!(!code.contains("source_get_lane"), "{code}");
}

#[test]
fn plain_non_kernel_tensor_loop_keeps_checked_accessors() {
    let source = r#"+++
locale = "en"
+++
@ public
fn mix_lane<size C>(tensor<u32, [size C]> board, tensor<u32, [size C]> extra, mut tensor<u32, [size C]> out) → void {
    for from board at [y] let cv {
        out[y] ← cv + extra[y]
    }
}

main { }
"#;
    let code = emit_cli_source(source);
    assert!(
        !code.contains(".lane_at("),
        "ordinary loops stay sequential: {code}"
    );
    assert!(
        code.contains(".index_get(&["),
        "ordinary reads keep checked accessors: {code}"
    );
}

const OWN_BODY: &str = r#"
    let i32 cell ← source[[row, column]]
    destination[[row, column]] ← cell
    total ← total + cell
"#;

#[test]
fn zero_start_own_coordinate_range_admits_and_keeps_the_slice_form() {
    let code = emit_cli_source(&range_source("0 ‥ rows", "0 ‥ cols", OWN_BODY));
    assert!(code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(code.contains(".split_rank_two();"), "{code}");
    assert!(code.contains("in 0i64.."), "zero-based loops: {code}");
    // An own-coordinate loop needs only `end <= extent`, not the interior
    // form's strict `<`.
    for axis in 0..2 {
        assert!(
            code.contains(&format!("is_some_and(|end| end <= a0.shape()[{axis}])")),
            "own-coordinate endpoint may equal axis {axis}: {code}"
        );
    }
    assert!(!code.contains("source_get_lane"), "{code}");
}

#[test]
fn zero_start_range_with_a_neighbour_read_declines() {
    let code = emit_cli_source(&range_source("0 ‥ rows", "0 ‥ cols", INTERIOR_BODY));
    assert!(!code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(!code.contains("source_get_lane"), "{code}");
    assert!(code.contains(".index_get(&["), "{code}");
}

fn rank_three_source(body: &str) -> String {
    format!(
        r#"+++
locale = "en"
+++
main {{
    mut int frames ← 2
    mut int rows ← 3
    mut int cols ← 4
    mut tensor<i32, [2, 3, 4]> source ← ti32[2, 3, 4] {{}}
    mut tensor<i32, [2, 3, 4]> destination ← ti32[2, 3, 4] {{}}
    mut int total ← 0
    for range 0 ‥ frames let frame {{
        for range 0 ‥ rows let row {{
            for range 0 ‥ cols let column {{
                {body}
            }}
        }}
    }}
    print total
}}
"#
    )
}

const RANK_THREE_OWN_BODY: &str = r#"
    let i32 cell ← source[[frame, row, column]]
    destination[[frame, row, column]] ← cell
    total ← total + cell
"#;

#[test]
fn rank_three_own_coordinate_range_loops_take_the_plain_linear_form() {
    let code = emit_cli_source(&rank_three_source(RANK_THREE_OWN_BODY));
    assert!(code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(
        code.contains(".shape().len() == 3"),
        "the admitted rank is checked once: {code}"
    );
    // One linear binding per innermost iteration, inlined static extents.
    assert!(
        code.contains(" * 3usize + ") && code.contains(" * 4usize + "),
        "inner strides inline their static extents: {code}"
    );
    assert!(
        code.contains(") * 4usize + ") && code.contains(") * 3usize + "),
        "the row-major offset folds outer to inner, not a sum of products: {code}"
    );
    assert!(code.contains(".lane_at("), "plain source read: {code}");
    assert!(code.contains(".set_lane_at("), "plain store: {code}");
    assert!(!code.contains("source_get_lane"), "{code}");
    assert!(!code.contains("destination_set_lane"), "{code}");
    // The checked loop remains the runtime-decline fallback.
    assert!(code.contains("if !b1 {"), "{code}");
}

#[test]
fn rank_three_neighbour_read_declines_to_the_checked_path() {
    let code = emit_cli_source(&rank_three_source(
        r#"
    let i32 cell ← source[[frame, row - 1, column]]
    destination[[frame, row, column]] ← cell
    total ← total + cell
"#,
    ));
    assert!(!code.contains(".lane_at("), "{code}");
    assert!(!code.contains(".set_lane_at("), "{code}");
    assert!(
        code.contains(".index_get(&["),
        "checked read keeps the trap: {code}"
    );
}

#[test]
fn rank_three_inner_endpoint_reading_an_outer_coordinate_declines() {
    // `row` is hoisted before the `frame` header, where it is unbound, so the
    // triangular nest must keep the checked path.
    let code = emit_cli_source(&rank_three_source(RANK_THREE_OWN_BODY).replace(
        "for range 0 ‥ cols let column",
        "for range 0 ‥ row let column",
    ));
    assert!(!code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(!code.contains(".lane_at("), "{code}");
    assert!(!code.contains(".set_lane_at("), "{code}");
    assert!(
        code.contains(".index_get(&["),
        "checked read keeps the trap: {code}"
    );
}

#[test]
fn lane_region_needs_the_directive_and_names_its_lane_parameter() {
    // The same kernel loop with and without the `thread lane` directive: the
    // directive selects the plain lane-set region and names the linear lane
    // parameter `x<n>` decoded from the coordinate `l_y`; without it the loop
    // keeps the checked accessors.
    let kernel = |directive: &str| {
        format!(
            r#"+++
locale = "en"
+++
@ public
kernel mix_lane<size C>(tensor<u32, [size C]> board, tensor<u32, [size C]> extra, mut tensor<u32, [size C]> out) → void {{
    for from board at [y] {directive}let cv {{
        out[y] ← cv + extra[y]
    }}
}}

main {{
    let size C ← 4
    let list<u32> bl ← [1, 2, 3, 4]
    let tensor<u32, [size C]> board ← bl ↦ tensor<u32, [size C]>
    let tensor<u32, [size C]> extra ← bl ↦ tensor<u32, [size C]>
    mut tensor<u32, [size C]> out ← tensor<u32, [size C]> {{}}
    mix_lane(board, extra, mut out)
}}
"#
        )
    };
    let code = emit_cli_source(&kernel("thread lane "));
    assert!(code.contains(".lane_at("), "{code}");
    assert!(code.contains(".set_lane_at("), "{code}");
    assert!(
        code.contains("let x0 = ((l_y) as usize)"),
        "the linear lane parameter is x<n> over the coordinate l_y:\n{code}"
    );

    let code = emit_cli_source(&kernel(""));
    assert!(
        !code.contains(".lane_at("),
        "without the directive no lane region is selected: {code}"
    );
    assert!(
        !code.contains(".set_lane_at("),
        "without the directive no lane store is selected: {code}"
    );
    assert!(
        code.contains(".index_get(&["),
        "checked accessors stay: {code}"
    );
    assert!(
        code.contains(".index_set"),
        "without the directive stores remain checked: {code}"
    );
}

#[test]
fn rank_three_range_endpoints_use_fallible_guards() {
    let source = rank_three_source(RANK_THREE_OWN_BODY);
    let code = emit_cli_source(&source);
    assert!(code.contains("TensorLoopAccess::try_with("), "{code}");
    assert!(code.matches("if let Ok(").count() >= 3, "{code}");
    assert!(code.matches("i64::try_from(").count() >= 3, "{code}");
    assert!(
        !code.contains("range endpoint exceeds the i64 walk carrier"),
        "{code}"
    );
    assert!(code.contains("if !b1 {"), "{code}");
}
