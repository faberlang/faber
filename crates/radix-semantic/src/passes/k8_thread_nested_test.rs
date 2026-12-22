//! K8-R nested composition and reduction exemption, through parse and the
//! semantic pipeline.
//!
//! Latin fixtures use the test parser's explicit Latin surface. Rejections
//! must be independence diagnostics, never incidental parse/type errors.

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
            .any(|arg| arg.name == "reason" && arg.value.clone() == reason)),
        "missing reason {reason}: {errors:?}"
    );
}

/// A rank-2 grid written by an outer row loop and an inner column loop.
fn nest(inner: &str) -> String {
    format!(
        r"incipit {{
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia tensor<signatus, [2, 3]> grid ← vacua
    itera ex rows apud [i] filum lane sit row {{
        itera ex cols apud [j] filum lane sit col {{
            {inner}
        }}
    }}
}}"
    )
}

#[test]
fn legal_nested_thread_accepted() {
    accepted(&nest("grid[[i, j]] ← row + col"));
    accepted(&nest("grid.ponde([i, j], row + col)"));
    // The outer iteration may also write its own coordinate outside the inner
    // loop, and read what it wrote there.
    accepted(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia tensor<signatus, [2]> sums ← vacua
    varia tensor<signatus, [2, 3]> grid ← vacua
    itera ex rows apud [i] filum lane sit row {
        sums[i] ← row
        itera ex cols apud [j] filum lane sit col {
            grid[[i, j]] ← sums[i] + col
        }
    }
}",
    );
}

#[test]
fn nested_neighbor_write_rejected() {
    // An inner iteration cannot write a non-injective outer-loop coordinate.
    rejected(
        &nest("grid[[i * 2, j]] ← row + col"),
        "write_not_own_coordinate",
    );
    // An injective lane-invariant offset in a nest is accepted.
    accepted(&nest("grid[[i + 1, j]] ← row + col"));
    // Nor a cell every inner iteration shares.
    rejected(
        &nest("grid[[i, 0]] ← row + col"),
        "write_not_own_coordinate",
    );
    // A write at only the outer coordinate repeats across inner iterations.
    rejected(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia tensor<signatus, [2]> sums ← vacua
    itera ex rows apud [i] filum lane sit row {
        itera ex cols apud [j] filum lane sit col {
            sums[i] ← col
        }
    }
}",
        "write_not_own_coordinate",
    );
    // Reading a written neighbor through the nest is the same dependency.
    rejected(
        &nest("grid[[i, j]] ← grid[[i - 1, j]]"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn inner_loop_local_mutation_only_where_independent() {
    // A sequential inner loop may accumulate into its outer iteration's local.
    accepted(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    itera ex rows apud [i] filum lane sit row {
        varia signatus total ← row
        itera ex cols apud [j] sit col {
            total ← total + col
        }
        rows[i] ← total
    }
}",
    );
    // An inner thread iteration owns only the locals its own body declares.
    accepted(&nest(
        "varia signatus local ← col\n local ← local + row\n grid[[i, j]] ← local",
    ));
    // Updating the outer iteration's local from an inner thread is loop-carried.
    rejected(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    itera ex rows apud [i] filum lane sit row {
        varia signatus total ← row
        itera ex cols apud [j] filum lane sit col {
            total ← total + col
        }
        rows[i] ← total
    }
}",
        "outer_local_mutation",
    );
}

#[test]
fn k3_reduction_exempt_from_loop_carried_mutation() {
    // The fold's accumulator is internal to the reduction; only the store
    // into the iteration's own coordinate leaves it.
    accepted(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    itera ex rows apud [i] filum lane sit row {
        rows[i] ← reducta via summa ex cols apud [j] sit s { redde s + row }
    }
}",
    );
    // The reduction's source is read at its own coordinates, so reducing over
    // storage the iteration writes is still a neighbor read.
    rejected(
        r"incipit {
    varia tensor<signatus, [3]> cols ← vacua
    itera ex cols apud [i] filum lane sit col {
        cols[i] ← reducta via summa ex cols apud [j]
    }
}",
        "written_storage_neighbor_read",
    );
    // The exemption is not a license to carry the result in an outer local.
    rejected(
        r"incipit {
    varia tensor<signatus, [2]> rows ← vacua
    varia tensor<signatus, [3]> cols ← vacua
    varia signatus total ← 0
    itera ex rows apud [i] filum lane sit row {
        total ← reducta via summa ex cols apud [j]
    }
}",
        "outer_local_mutation",
    );
}

/// A one-dimensional lane over rows with a scratch tensor whose rows the
/// lane may own privately.
fn row_body(inner: &str) -> String {
    format!(
        r"incipit {{
    varia tensor<signatus, [3]> rows ← vacua
    varia tensor<signatus, [3, 4]> scratch ← vacua
    itera ex rows apud [i] filum lane sit row {{
        {inner}
    }}
}}"
    )
}

/// The same lane shape with the private row flattened into one scratch
/// dimension: lane `i` owns the index run `[i * 5, i * 5 + 5)`, wider than
/// the counted loop's `0 ‥ 4` so a shifted write keeps its residual inside.
fn flattened_body(inner: &str) -> String {
    format!(
        r"incipit {{
    varia tensor<signatus, [3]> rows ← vacua
    varia tensor<signatus, [15]> scratch ← vacua
    itera ex rows apud [i] filum lane sit row {{
        {inner}
    }}
}}"
    )
}

#[test]
fn serial_same_row_shift_accepted() {
    // A serial loop may shift cells across the lane's own row: every write
    // proves the same lane-to-row mapping, and the read's differing
    // coordinate stays inside that row.
    accepted(&row_body(
        "itera ab 0 ‥ 3 sit j {\n            scratch[[i, j + 1]] ← scratch[[i, j]]\n        }",
    ));
    // Reading an own-row cell the lane never wrote is the same single-lane
    // dependence.
    accepted(&row_body(
        "scratch[[i, 0]] ← row\n        sit signatus twin ← scratch[[i, 2]]\n        rows[i] ← twin",
    ));
}

#[test]
fn flattened_serial_same_row_shift_accepted() {
    // The row may be flattened into one dimension: with the run wider than
    // the shift, the write and read residuals stay inside the index run the
    // writes proved (`lane * pitch + residual`, residual max < pitch).
    accepted(&flattened_body(
        "itera ab 0 ‥ 4 sit j {\n            scratch[[i * 5 + j + 1]] ← scratch[[i * 5 + j]]\n        }",
    ));
    accepted(&flattened_body(
        "itera ab 0 ‥ 4 sit j {\n            scratch[[i * 5 + j]] ← scratch[[i * 5 + j + 1]]\n        }",
    ));
}

#[test]
fn flattened_shift_out_of_run_rejected() {
    // A write proves a three-wide run, and a read shifted by two leaves it:
    // its residual max reaches the next lane's run, so the certificate
    // declines the read.
    rejected(
        &r#"incipit {
    varia tensor<signatus, [3]> rows ← vacua
    varia tensor<signatus, [9]> scratch ← vacua
    itera ex rows apud [i] filum lane sit row {
        itera ab 0 ‥ 3 sit j {
            scratch[[i * 3 + j]] ← row
            nota scratch[[i * 3 + j + 2]]
        }
    }
}"#,
        "written_storage_neighbor_read",
    );
}

#[test]
fn cross_row_serial_read_rejected() {
    // The certificate maps the lane to one row: a leading coordinate one row
    // away reads a neighbor lane's row.
    rejected(
        &row_body(
            "itera ab 0 ‥ 3 sit j {\n            scratch[[i, j + 1]] ← scratch[[i + 1, j]]\n        }",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn written_cell_in_a_counted_bound_rejected() {
    // A bound is evaluated once per lane and selects lane control flow, so it
    // must read nothing the lanes wrote — the row certificate does not relax it.
    rejected(
        &row_body(
            "scratch[[i, 0]] ← row\n        itera ab 0 ‥ scratch[[i, 0]] sit j {\n            rows[i] ← j\n        }",
        ),
        "written_storage_neighbor_read",
    );
}

#[test]
fn conflicting_row_certificates_keep_same_row_reads_refused() {
    // Two writes to one root proving different row certificates lose the
    // common certificate, and a same-row read stays refused.
    let source = r"incipit {
    varia tensor<signatus, [3]> rows ← vacua
    varia tensor<signatus, [9]> scratch ← vacua
    itera ex rows apud [i] filum lane sit row {
        scratch[[i]] ← row
        itera ab 0 ‥ 3 sit j {
            scratch[[i * 3 + j]] ← row
        }
        nota scratch[[i * 3]]
    }
}";
    rejected(source, "inconsistent_written_coordinate");
    rejected(source, "written_storage_neighbor_read");
}

#[test]
fn parallel_nested_same_row_shift_rejected() {
    // An inner parallel lane iteration has no row certificate: its writes
    // repeat outer coordinates, and a same-row shift read stays a neighbor
    // read.
    rejected(
        &nest("grid[[i, j + 1]] ← grid[[i, j]]"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn group_outer_composes_coordinates_and_nested_group_is_refused() {
    use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
    use radix_hir::{HirExpression, HirExpressionKind, HirFilumMode};
    use radix_target::Target;

    struct SetGroups {
        count: usize,
        both: bool,
    }
    impl HirVisitorMut for SetGroups {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::For {
                filum: Some(filum), ..
            } = &mut expr.kind
            {
                if self.count == 0 || self.both {
                    filum.mode = HirFilumMode::Group;
                }
                self.count += 1;
            }
            walk_expr_mut(self, expr);
        }
    }

    // The current lowering gate rejects group before the pass runs; start with
    // a fully typed lane nest and change only its authored modes to exercise
    // the independence pass without opening that gate.
    for (body, both, expected) in [
        ("grid[[i, j]] ← row + col", false, None),
        (
            "grid[[i, j]] ← row + col",
            true,
            Some(radix_diagnostics::DiagnosticId::LaneGroupNested),
        ),
        (
            "grid[[i, 0]] ← row + col",
            false,
            Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven),
        ),
    ] {
        let mut fixture = analyze_source_la(&nest(body));
        if expected != Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven) {
            assert!(fixture.success(), "{:?}", fixture.diagnostics);
        } else {
            assert!(fixture.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)));
        }
        let hir = fixture.result.hir.as_mut().expect("typed HIR");
        let mut set = SetGroups { count: 0, both };
        set.visit_program_mut(hir);
        assert_eq!(set.count, 2);
        let findings = super::thread_independence::check(
            fixture.result.hir.as_ref().unwrap(),
            &fixture.result.types,
            &fixture.interner,
            Target::HirRust,
        );
        if let Some(id) = expected {
            assert!(
                findings.iter().any(|f| f.diagnostic_id == Some(id)),
                "{findings:?}"
            );
        } else {
            assert!(findings.is_empty(), "{findings:?}");
        }
        if expected == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven) {
            assert!(
                findings.iter().any(|f| {
                    f.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
                        && f.args.iter().any(|arg| {
                            arg.name == "reason" && arg.value == "write_not_own_coordinate"
                        })
                }),
                "{findings:?}"
            );
        }
    }
}
