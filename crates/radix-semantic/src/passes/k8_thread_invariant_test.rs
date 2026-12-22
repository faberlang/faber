//! K8-R lane-invariant index components.
//!
//! A write whose index is the lanes' own coordinates (each once, unchanged)
//! plus components every lane shares (a constant, or a def declared outside
//! the loop) writes distinct cells per lane. Latin fixtures use the test
//! parser's explicit Latin surface.

use crate::test_support::analyze_source_la;

fn accepted(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn rejected(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors
            .iter()
            .all(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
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

/// A matrix row written by one lane loop; `statement` is the lane body.
fn row(statement: &str) -> String {
    format!(
        r"incipit {{
    varia tensor<signatus, [3]> row ← vacua
    varia tensor<signatus, [3, 3]> cache ← vacua
    sit signatus pos ← 1
    itera ex row apud [j] filum lane sit value {{
        {statement}
    }}
}}"
    )
}

/// A cube plane written by a nest of two lane loops.
fn plane(statement: &str) -> String {
    format!(
        r"incipit {{
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia tensor<signatus, [2, 3, 3]> cube ← vacua
    sit signatus pos ← 1
    itera ex rows apud [i] filum lane sit r {{
        itera ex cols apud [j] filum lane sit c {{
            {statement}
        }}
    }}
}}"
    )
}

#[test]
fn flattened_lane_row_needs_a_one_coordinate_lane_domain() {
    // Two lane coordinates name concurrent lanes that share a leading
    // coordinate: `scratch[[k * pitch + j]]` does not distinguish lanes
    // `(k, l1)` and `(k, l2)`, so the flattened-row admission is not theirs.
    rejected(
        r"incipit {
    varia tensor<i32, [3, 3]> grid ← vacua
    varia tensor<i32, [12]> scratch ← vacua
    itera ex grid apud [k, l] filum lane sit value {
        sit i32 hi ← 3
        itera ab 0‥hi sit j {
            scratch[[k * 3 + j]] ← value
        }
    }
}",
        "write_not_own_coordinate",
    );
    // The composed-coordinate proof still admits the same domain when the
    // address names every lane coordinate unchanged.
    accepted(
        r"incipit {
    varia tensor<i32, [3, 3]> grid ← vacua
    varia tensor<i32, [3, 3]> cache ← vacua
    itera ex grid apud [k, l] filum lane sit value {
        sit i32 hi ← 3
        itera ab 0‥hi sit j {
            cache[[k, l]] ← value
        }
    }
}",
    );
}

#[test]
fn flat_lane_offset_without_a_covering_stride_is_refused() {
    rejected(
        r"incipit {
    varia tensor<i32, [3]> lanes ← vacua
    varia tensor<i32, [12]> scratch ← vacua
    itera ex lanes apud [k] filum lane sit value {
        sit i32 hi ← 4
        itera ab 0‥hi sit j {
            scratch[[k + j]] ← value
        }
    }
}",
        "write_not_own_coordinate",
    );
    rejected(
        r"incipit {
    varia tensor<i32, [3]> lanes ← vacua
    varia tensor<i32, [12]> scratch ← vacua
    itera ex lanes apud [k] filum lane sit value {
        sit i32 pitch ← 2
        sit i32 base ← k * pitch
        sit i32 hi ← 4
        itera ab 0‥hi sit j {
            scratch[[base + j]] ← value
        }
    }
}",
        "write_not_own_coordinate",
    );
}

#[test]
fn flat_lane_row_may_not_cross_its_stride_boundary() {
    rejected(
        r"incipit {
    varia tensor<i32, [3]> lanes ← vacua
    varia tensor<i32, [12]> scratch ← vacua
    itera ex lanes apud [k] filum lane sit value {
        sit i32 pitch ← 4
        sit i32 base ← k * pitch
        sit i32 hi ← 5
        itera ab 0‥hi sit j {
            scratch[[base + j]] ← value
        }
    }
}",
        "write_not_own_coordinate",
    );
}

#[test]
fn invariant_components_beside_lane_coordinates_accepted() {
    accepted(&row("cache[[pos, j]] ← value"));
    accepted(&row("cache[[1, j]] ← value"));
    accepted(&row("cache.ponde([pos, j], value)"));
    accepted(&plane("cube[[pos, i, j]] ← r + c"));
    accepted(&plane("cube[[i, pos, j]] ← r + c"));
    accepted(&plane("cube[[i, j, 0]] ← r + c"));
    accepted(&row("cache[[pos, j + 1]] ← value"));
    accepted(&plane("cube[[pos + i, j, 0]] ← r + c"));
}

#[test]
fn injective_offset_writes_accepted_and_racy_variants_rejected() {
    // [N, K] -> [C, K] offset row-write (kv_write_rows pattern).
    accepted(
        r"incipit {
    varia tensor<signatus, [2, 3]> rows ← vacua
    varia tensor<signatus, [4, 3]> cache ← vacua
    sit signatus kwpos ← 1
    itera ex rows apud [n, j] filum lane sit v {
        cache[[kwpos + n, j]] ← v
    }
}",
    );
    accepted(
        r"incipit {
    varia tensor<signatus, [2, 3]> rows ← vacua
    varia tensor<signatus, [4, 3]> cache ← vacua
    sit signatus kwpos ← 1
    itera ex rows apud [n, j] filum lane sit v {
        cache[[n - kwpos, j]] ← v
    }
}",
    );
    // Single-pass per-chunk row ownership with a lane-invariant offset.
    accepted(
        r"incipit {
    varia tensor<i32, [2]> chunks ← vacua
    varia tensor<i32, [4, 3]> out ← vacua
    sit i32 kwpos ← 1
    itera ex chunks apud [c] filum lane sit v {
        itera ab 0‥3 sit m {
            out[[kwpos + c, m]] ← v + m
        }
    }
}",
    );
    // Flattened lane row with a lane-invariant offset.
    accepted(
        r"incipit {
    sit tensor<i32, [2]> lanes ← vacua
    varia tensor<i32, [16]> scratch ← vacua
    sit signatus kwpos ← lanes[0] ↦ signatus
    sit signatus hi ← 4
    itera ex lanes apud [k] filum lane sit v {
        itera ab 0‥hi sit j {
            scratch[[kwpos * 4 + k * 4 + j]] ← v
        }
    }
}",
    );
    // Writing back to the source tensor at an offset is a read/write race.
    rejected(
        r"incipit {
    varia tensor<signatus, [4, 3]> rows ← vacua
    sit signatus kwpos ← 1
    itera ex rows apud [n, j] filum lane sit v {
        rows[[kwpos + n, j]] ← v
    }
}",
        "write_not_own_coordinate",
    );
    // Differing offsets across writes to the same root can collide across lanes.
    rejected(
        r"incipit {
    varia tensor<i32, [2]> lanes ← vacua
    varia tensor<i32, [4, 2]> cache ← vacua
    sit i32 kwpos ← 1
    itera ex lanes apud [n] filum lane sit v {
        cache[[kwpos + n, 0]] ← v
        cache[[kwpos + n + 1, 1]] ← v
    }
}",
        "inconsistent_written_coordinate",
    );
    rejected(
        r"incipit {
    varia tensor<i32, [2]> lanes ← vacua
    varia tensor<i32, [4, 2]> cache ← vacua
    sit i32 pos1 ← 0
    sit i32 pos2 ← 1
    itera ex lanes apud [n] filum lane sit v {
        cache[[pos1 + n, 0]] ← v
        cache[[pos2 + n, 1]] ← v
    }
}",
        "inconsistent_written_coordinate",
    );
}

#[test]
fn non_injective_or_reused_lane_coordinate_rejected() {
    rejected(&row("cache[[j, j]] ← value"), "write_not_own_coordinate");
    rejected(
        &row("cache[[pos, j * 2]] ← value"),
        "write_not_own_coordinate",
    );
    rejected(
        &row("sit signatus q ← value\n cache[[pos, j + q]] ← value"),
        "write_not_own_coordinate",
    );
}

#[test]
fn every_lane_coordinate_is_required() {
    rejected(&row("cache[[pos, 0]] ← value"), "write_not_own_coordinate");
    rejected(&row("cache[[0, 1]] ← value"), "write_not_own_coordinate");
    rejected(
        &plane("cube[[pos, i, 0]] ← r + c"),
        "write_not_own_coordinate",
    );
    rejected(
        &plane("cube[[pos, j, j]] ← r + c"),
        "write_not_own_coordinate",
    );
}

#[test]
fn lane_local_components_are_not_invariant() {
    // A local declared inside the lane body differs per lane.
    rejected(
        &row("sit signatus q ← value\n cache[[q, j]] ← value"),
        "write_not_own_coordinate",
    );
    // So does a value read from the lane's element.
    rejected(
        &row("cache[[value, j]] ← value"),
        "write_not_own_coordinate",
    );
    // The outer lane's local is not shared across the inner nest.
    rejected(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia tensor<signatus, [2, 2, 3]> cube ← vacua
    itera ex rows apud [i] filum lane sit r {
        sit signatus q ← r
        itera ex cols apud [j] filum lane sit c {
            cube[[q, i, j]] ← c
        }
    }
}",
        "write_not_own_coordinate",
    );
}

#[test]
fn outer_local_still_cannot_be_written_in_the_body() {
    rejected(
        &row("pos ← pos + 1\n cache[[pos, j]] ← value")
            .replace("sit signatus pos", "varia signatus pos"),
        "outer_local_mutation",
    );
}

#[test]
fn invariant_write_keeps_the_neighbor_and_consistency_checks() {
    // Reading another cell of the written storage is still a neighbor read.
    rejected(
        &row("cache[[pos, j]] ← cache[[pos, j + 1]]"),
        "written_storage_neighbor_read",
    );
    rejected(
        &row("cache[[pos, j]] ← cache[[0, j]]"),
        "written_storage_neighbor_read",
    );
    // Reading the lane's own cell is fine.
    accepted(&row("cache[[pos, j]] ← cache[[pos, j]] + value"));
    // Two different invariant rows are two addresses of one write set.
    rejected(
        &row("cache[[pos, j]] ← value\n cache[[0, j]] ← value"),
        "inconsistent_written_coordinate",
    );
}
