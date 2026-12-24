//! K8-I behavioral admission oracle, through parse and the semantic pipeline.
//!
//! Latin fixtures use the test parser's explicit Latin surface. Rejections
//! must be independence diagnostics, never incidental parse/type errors.

use crate::test_support::{analyze_source_for_target_la, analyze_source_la};

use radix_diagnostics::DiagnosticId;
use radix_hir::visit::HirVisitorMut;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_target::Target;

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

fn accepted_lane(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.success(), "{:?}", result.diagnostics);
}

fn rejected_lane(source: &str, reason: &str) {
    rejected(source, reason);
}

fn rejected_any_with_reason(source: &str, reason: &str) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "body unexpectedly certified");
    assert!(
        errors.iter().any(|error| error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
            && error
                .args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == reason)),
        "missing independence reason {reason}: {errors:?}"
    );
}

fn rejected_id(source: &str, expected_id: DiagnosticId) {
    let result = analyze_source_la(source);
    let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
    assert!(!errors.is_empty(), "program unexpectedly accepted");
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(expected_id)),
        "missing diagnostic {expected_id:?}: {errors:?}"
    );
}

fn body(statements: &str) -> String {
    format!(
        "incipit {{\n varia tensor<signatus, [4]> grid ← vacua\n itera ex grid apud [i] filum lane sit value {{\n {statements}\n }}\n }}"
    )
}

#[test]
fn own_coordinate_write_accepted() {
    let source = body("grid[i] ← value + 1");
    // The proof is not hidden behind the Rust borrow gate or a device context.
    for target in Target::ALL {
        let result = analyze_source_for_target_la(&source, *target);
        assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
    }
    accepted(&source.replace("incipit", "functio host() → vacuum"));
    accepted(&body("grid.ponde([i], value + 1)"));
}

#[test]
fn unknown_write_address_is_pinned_for_defensive_hir() {
    // No source lvalue can produce Deref after typechecking; inject one after a valid analysis
    // to exercise the pass's defensive HIR fallback without inventing Faber syntax.
    struct DereferenceAssignmentTarget {
        injected: bool,
    }

    impl HirVisitorMut for DereferenceAssignmentTarget {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if !self.injected
                && let HirExpressionKind::Assign(target, _) = &mut expr.kind
            {
                let original = (**target).clone();
                **target = HirExpression {
                    id: original.id,
                    kind: HirExpressionKind::Deref(Box::new(original.clone())),
                    ty: original.ty,
                    span: original.span,
                };
                self.injected = true;
            }
            radix_hir::visit::walk_expr_mut(self, expr);
        }
    }

    let mut fixture = analyze_source_la(&body("grid[i] ← value"));
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let Some(hir) = fixture.result.hir.as_mut() else {
        panic!("successful analysis must retain HIR");
    };
    let mut injector = DereferenceAssignmentTarget { injected: false };
    injector.visit_program_mut(hir);
    assert!(
        injector.injected,
        "fixture must contain a store in its lane"
    );
    let Some(hir) = fixture.result.hir.as_ref() else {
        panic!("successful analysis must retain HIR");
    };
    let findings = super::thread_independence::check(
        hir,
        &fixture.result.types,
        &fixture.interner,
        Target::HirRust,
    );
    assert!(
        findings.iter().any(|finding| finding.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)
            && finding
                .args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == "unknown_write_address")),
        "missing defensive unknown_write_address refusal: {findings:?}"
    );
}

#[test]
fn multidimensional_lane_permutations_need_an_exact_physical_bijection() {
    let source = r"@ nucleum
functio transpose_store<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v {
        o[[p, i]] ← v
    }
}";
    accepted_lane(source);
    for target in [Target::MirMetal, Target::MirStepper] {
        let result = analyze_source_for_target_la(source, target);
        assert!(result.success(), "{target:?}: {:?}", result.diagnostics);
    }
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o[[p, p]] ← v }
}",
        "write_not_own_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o[[p + 1, i]] ← v }
}",
        "write_not_own_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [N, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o[[p, i]] ← v }
}",
        "write_not_own_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N>(tensor<i32, [N, N]> src,
        varia tensor<i32, [N, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v {
        o[[p, i]] ← v
        o[[i, p]] ← v
    }
}",
        "inconsistent_written_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N>(tensor<i32, [N, N, N]> src,
        varia tensor<i32, [N, N, N]> o) → vacuum {
    itera ex src apud [i, p, q] filum lane sit v {
        o[[p, q, i]] ← v
        o[[q, i, p]] ← v
    }
}",
        "inconsistent_written_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v {
        o[[p, i]] ← v
        sit i32 neighbor ← o[[i, p]]
    }
}",
        "written_storage_neighbor_read",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N>(varia tensor<i32, [N, N]> src) → vacuum {
    itera ex src apud [i, p] filum lane sit v { src[[p, i]] ← v }
}",
        "write_not_own_coordinate",
    );
    rejected_lane(
        r"@ nucleum
functio bad<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N, 1]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o[[p, i, 0]] ← v }
}",
        "write_not_own_coordinate",
    );
}

#[test]
fn lane_permutations_map_views_to_physical_coordinates() {
    let view_store = r"@ nucleum
functio view_store<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o.transpose()[[i, p]] ← v }
}";
    let view_result = analyze_source_la(view_store);
    assert!(
        view_result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::TensorViewReadOnly)),
        "the current view API refuses mutation: {:?}",
        view_result.diagnostics
    );
    assert!(
        !view_result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::LaneIndependenceUnproven)),
        "physical transpose coordinates satisfy the same permutation proof as the direct store: {:?}",
        view_result.diagnostics
    );
    accepted_lane(
        r"@ nucleum
functio direct_store<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o[[p, i]] ← v }
}",
    );
    rejected_id(
        r"@ nucleum
functio slice_store<magnitudo N, magnitudo P>(tensor<i32, [N, P]> src,
        varia tensor<i32, [P + 1, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit v { o.sectio(1, P + 1)[[p, i]] ← v }
}",
        DiagnosticId::TensorViewReadOnly,
    );
    rejected_any_with_reason(
        r"@ nucleum
functio view_read<magnitudo N>(tensor<i32, [N, N]> src,
        varia tensor<i32, [N, N]> o) → vacuum {
    sit tensor<i32, [N, N]> view ← o.transpose()
    itera ex src apud [i, p] filum lane sit v {
        o[[p, i]] ← v
        sit i32 neighbor ← view[[p, i]]
    }
}",
        "written_storage_neighbor_read",
    );
}

#[test]
fn nested_lane_permutations_keep_the_composed_coordinate_rule() {
    rejected_lane(
        r"@ nucleum
functio nested<magnitudo N, magnitudo P>(tensor<signatus, [N, P]> src,
        varia tensor<signatus, [P, N]> o) → vacuum {
    itera ex src apud [i, p] filum lane sit outer {
        itera ex src apud [j, q] filum lane sit inner { o[[q, j]] ← inner }
    }
}",
        "write_not_own_coordinate",
    );
}

#[test]
fn direct_print_in_filum_lane_is_refused() {
    // `nota` is the Latin reader spelling of `print`.
    rejected(&body("nota value"), "unproved_call_effect");
}

#[test]
fn escaping_throw_in_filum_lane_is_admitted() {
    // An error that leaves the lane is not an independence refusal: this pass
    // does not judge error channels. Selection and delivery follow the kernel
    // fault rule (lowest failing lane, then its first throw site in program
    // order, delivered at loop completion, or at the next host read or the
    // `fac gregatim` handler inside it); the corpus pins that rule, not this gate.
    accepted(
        r#"functio implere(tensor<signatus, [4]> fons, varia tensor<signatus, [4]> meta) → vacuum ⇥ textus {
    itera ex fons apud [i] filum lane sit value {
        meta[i] ← value
        si i ≡ 2 { iace "cadit" }
    }
}"#,
    );
}

#[test]
fn escaping_error_from_failable_helper_is_admitted() {
    // The same admission for an error raised in a helper the lane calls: the
    // call's effect scan is clean, so nothing here refuses the escaping error.
    accepted(
        r#"functio iaculans() → vacuum ⇥ textus { iace "auxilium" }
functio implere(tensor<signatus, [4]> fons, varia tensor<signatus, [4]> meta) → vacuum ⇥ textus {
    itera ex fons apud [i] filum lane sit value {
        meta[i] ← value
        si i ≡ 2 { iaculans() }
    }
}"#,
    );
}

#[test]
fn print_after_filum_loop_and_in_plain_loop_is_admitted() {
    accepted(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    itera ex grid apud [i] filum lane sit value { }
    nota 1
    itera ex grid apud [j] sit value { nota value }
}",
    );
}

#[test]
fn non_own_coordinate_write_rejected() {
    rejected(&body("grid[0] ← value"), "write_not_own_coordinate");
    rejected(&body("grid.ponde([0], value)"), "write_not_own_coordinate");
}

#[test]
fn hidden_mutating_call_write_rejected() {
    rejected(
        r"
functio poke(varia tensor<signatus, [4]> target) → vacuum { target[0] ← 9 }
incipit {
    varia tensor<signatus, [4]> grid ← vacua
    itera ex grid apud [i] filum lane sit value {
        grid[i] ← value
        poke(varia grid)
    }
}",
        "write_not_own_coordinate",
    );
    // A user method with a built-in-looking name is not an intrinsic proof.
    rejected(
        r"
genus Counter {
    varia signatus count
    functio accipe(signatus index) → signatus { ego.count ← ego.count + 1
        redde ego.count }
}
incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia Counter counter ← Counter { count = 0 }
    itera ex grid apud [i] filum lane sit value {
        grid[i] ← value
        nota counter.accipe(i)
    }
}",
        "unproved_call_effect",
    );
}

#[test]
fn snapshot_of_a_later_mutated_source_is_not_its_live_alias() {
    // An immutable local keeps the value its initializer read at declaration:
    // `i1` is 0 forever and `i2` is 2 forever, whatever `m` is later. The
    // proof must not reason about either snapshot as the live `m`, or the
    // write through `i1` and the read through `i2` share one address.
    rejected(
        r"incipit {
    varia tensor<signatus, [3]> row ← vacua
    varia tensor<signatus, [3, 3]> cache ← vacua
    varia signatus m ← 0
    sit signatus i1 ← m
    m ← 2
    sit signatus i2 ← m
    itera ex row apud [j] filum lane sit value {
        cache[[i1, j]] ← value
        sit signatus x ← cache.accipe([i2, j])
    }
}",
        "written_storage_neighbor_read",
    );
    // A snapshot taken inside the lane keeps the same rule: the write through
    // it is not a write at the live mutable's address.
    rejected(
        r"incipit {
    varia tensor<signatus, [3]> row ← vacua
    varia tensor<signatus, [3, 3]> cache ← vacua
    varia signatus m ← 0
    m ← 2
    itera ex row apud [j] filum lane sit value {
        sit signatus i ← m
        cache[[i, j]] ← value
    }
}",
        "write_not_own_coordinate",
    );
    // The live mutable itself still names one lane-invariant component, and
    // a snapshot of a value-stable source keeps resolving through it.
    accepted(
        r"incipit {
    varia tensor<signatus, [3]> row ← vacua
    varia tensor<signatus, [3, 3]> cache ← vacua
    varia signatus m ← 2
    itera ex row apud [j] filum lane sit value {
        cache[[m, j]] ← value
        sit signatus jj ← j
        sit signatus x ← cache.accipe([m, jj])
    }
}",
    );
}

#[test]
fn initializer_expansion_work_is_memoized_and_capped() {
    // A chain that names its predecessor twice is exponential when each
    // local is re-expanded (`a₁ ← a₀ + a₀`, …): the assert is on visited
    // nodes, not on a timing. Memoized resolution walks each initializer
    // once, so the whole program stays far below the bound.
    let mut chain = String::from("sit i32 a0 ← k");
    for index in 1..24 {
        chain.push_str(&format!(
            "\n sit i32 a{index} ← a{} + a{}",
            index - 1,
            index - 1
        ));
    }
    let source = format!(
        "incipit {{\n varia tensor<i32, [3]> lanes ← vacua\n varia tensor<i32, [64]> scratch ← vacua\n itera ex lanes apud [k] filum lane sit value {{\n {chain}\n scratch[[a23]] ← value\n }}\n }}"
    );
    super::thread_independence::work::take();
    let result = analyze_source_la(&source);
    let nodes = super::thread_independence::work::take();
    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        nodes < 10_000,
        "initializer expansion visited {nodes} nodes; the memo or the cap regressed"
    );
}

#[test]
fn multiple_fields_through_a_direct_alias_share_the_owned_row() {
    accepted(
        r"incipit {
    varia tensor<signatus, [4, 3]> grid ← vacua
    varia tensor<signatus, [4, 3]> alias ← grid
    varia tensor<signatus, [4]> lanes ← vacua
    itera ex lanes apud [i] filum lane sit value {
        grid[[i, 0]] ← value
        alias[[i, 1]] ← value + 1
        sit signatus total ← grid[[i, 0]] + alias[[i, 1]]
    }
}",
    );
    rejected(
        r"incipit {
    varia tensor<signatus, [4, 3]> grid ← vacua
    varia tensor<signatus, [4, 3]> alias ← grid
    varia tensor<signatus, [4]> lanes ← vacua
    itera ex lanes apud [i] filum lane sit value {
        grid[[i, 0]] ← value
        alias[[i + 1, 1]] ← value + 1
    }
}",
        "inconsistent_written_coordinate",
    );
}

#[test]
fn same_flattened_pitch_row_writes_are_admitted() {
    // Every lane owns one fixed-stride stripe of the flat scratch: the same
    // positive pitch with a counted-loop residual inside [0, pitch) proves a
    // shared flattened row, and a read inside the stripe stays certified.
    accepted(
        r"incipit {
    varia tensor<i32, [3]> lanes ← vacua
    varia tensor<i32, [15]> scratch ← vacua
    itera ex lanes apud [i] filum lane sit value {
        itera ab 0‥4 sit j {
            scratch[[i * 4 + j]] ← value
            scratch[[i * 4 + j]] ← scratch[[i * 4 + j]] + value
        }
        sit signatus caput ← scratch[[i * 4]]
        scratch[[i * 4 + 3]] ← caput
    }
}",
    );
}

#[test]
fn differing_flattened_pitches_cannot_share_a_written_root() {
    rejected(
        r"incipit {
    varia tensor<i32, [3]> lanes ← vacua
    varia tensor<i32, [15]> scratch ← vacua
    itera ex lanes apud [i] filum lane sit value {
        itera ab 0‥4 sit j {
            scratch[[i * 4 + j]] ← 1
            scratch[[i * 5 + j]] ← 2
        }
    }
}",
        "inconsistent_written_coordinate",
    );
}

#[test]
fn same_coordinate_read_write_accepted() {
    accepted(&body("grid[i] ← grid[i] + value"));
    accepted(&body("grid.ponde([i], grid.accipe([i]) + value)"));
}

#[test]
fn pure_value_method_call_is_not_an_access() {
    // A registered value method on a scalar receiver reads no storage: the
    // call must prove, not decline as an unproved effect.
    accepted(&body(
        "sit signatus magnitude ← value.abs()\n grid[i] ← value + magnitude",
    ));
}

#[test]
fn neighbor_read_of_written_tensor_rejected() {
    rejected(
        &body("sit signatus prior ← grid[i + 1]\n grid[i] ← prior"),
        "written_storage_neighbor_read",
    );
    rejected(
        &body("grid[i] ← value\n nota grid[i + 1]"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn direct_alias_neighbor_rejected() {
    rejected(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia tensor<signatus, [4]> alias ← grid
    itera ex grid apud [i] filum lane sit value {
        grid[i] ← alias[i + 1]
    }
}",
        "written_storage_neighbor_read",
    );
    // A later rebind cannot erase a possible storage root, including branches.
    rejected(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia tensor<signatus, [4]> other ← vacua
    varia tensor<signatus, [4]> alias ← other
    si verum { alias ← grid }
    itera ex grid apud [i] filum lane sit value {
        grid[i] ← alias[i + 1]
    }
}",
        "written_storage_neighbor_read",
    );
}

#[test]
fn field_alias_neighbor_rejected() {
    rejected(
        r"
genus Holder { varia tensor<signatus, [4]> data }
incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia Holder holder ← Holder { data = grid }
    varia tensor<signatus, [4]> alias ← holder.data
    itera ex grid apud [i] filum lane sit value {
        grid[i] ← alias[i + 1]
    }
}",
        "written_storage_neighbor_read",
    );
}

#[test]
fn transformed_view_neighbor_rejected() {
    rejected(
        r"incipit {
    varia tensor<signatus, [2, 2]> grid ← vacua
    itera ex grid apud [i, j] filum lane sit value {
        sit signatus neighbor ← grid.transpose().accipe([i, j])
        grid.ponde([i, j], neighbor)
    }
}",
        "written_storage_neighbor_read",
    );
    rejected(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia tensor<signatus, [3]> lanes ← vacua
    itera ex lanes apud [i] filum lane sit value {
        sit signatus neighbor ← grid.sectio(1, 4).accipe([i])
        grid[i] ← neighbor
    }
}",
        "written_storage_neighbor_read",
    );
}

#[test]
fn tensor_source_conversion_keeps_unknown_decline() {
    // A cross-family representation bridge is not a freshness proof.
    rejected(
        r"incipit {
    varia tensor<signatus, [4]> lanes ← vacua
    sit sparsa<signatus, [4]> sparse ← lanes ↦ sparsa<signatus, [4]>
    varia tensor<signatus, [4]> copy ← sparse ↦ tensor<signatus, [4]>
    itera ex lanes apud [i] filum lane sit value {
        copy[i] ← value
    }
}",
        "unknown_storage_identity",
    );
}

#[test]
fn outer_local_update_rejected() {
    rejected(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia signatus total ← 0
    itera ex grid apud [i] filum lane sit value {
        total ← total + value
    }
}",
        "outer_local_mutation",
    );
}

#[test]
fn iteration_local_update_accepted() {
    accepted(&body(
        "varia signatus local ← value\n local ← local + 1\n local ↑\n grid[i] ← local",
    ));
}

#[test]
fn ordinary_non_thread_loop_unchanged() {
    accepted(
        r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia signatus total ← 0
    itera ex grid apud [i] sit value {
        total ← total + grid[i + 1]
        grid[0] ← total
    }
}",
    );
}

#[test]
fn failable_get_with_inline_default_accepted() {
    // The `⊥` default makes the failure local: nothing escapes the lane.
    accepted(&body("grid[i] ← grid.accipe([i]) ⊥ 0"));
    accepted(&body("grid[i] ← grid.accipe([i]) ⊥ value"));
}

#[test]
fn failable_get_with_default_keeps_neighbor_rule() {
    // The default does not excuse a neighbor read of a written tensor.
    rejected(
        &body("grid[i] ← grid.accipe([i + 1]) ⊥ 0"),
        "written_storage_neighbor_read",
    );
}

#[test]
fn module_const_lut_indexed_in_thread_lane_accepted() {
    accepted(
        r"fixum lista<f32, magnitudo 4> LUT = [0.0, 0.5, 1.0, 1.5]
incipit {
    varia tensor<u32, [4]> codes ← vacua
    varia tensor<f32, [4]> out ← vacua
    itera ex codes apud [i] filum lane sit code {
        out[i] ← LUT[code]
    }
}",
    );
}

#[test]
fn group_outer_lane_inner_composes_coordinates_but_nested_group_is_refused() {
    struct SetGroup {
        index: usize,
        seen: usize,
    }
    impl HirVisitorMut for SetGroup {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::For {
                filum: Some(filum), ..
            } = &mut expr.kind
            {
                if self.seen == self.index {
                    filum.mode = radix_hir::HirFilumMode::Group;
                }
                self.seen += 1;
            }
            radix_hir::visit::walk_expr_mut(self, expr);
        }
    }
    let source = r"incipit {
        varia tensor<signatus, [2]> rows ← vacua
        varia tensor<signatus, [3]> cols ← vacua
        varia tensor<signatus, [2, 3]> grid ← vacua
        itera ex rows apud [i] filum lane sit row {
            itera ex cols apud [j] filum lane sit col {
                grid[[i, j]] ← row + col
            }
        }
    }";
    let mut fixture = analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_mut().expect("analyzed HIR");
    let mut outer = SetGroup { index: 0, seen: 0 };
    outer.visit_program_mut(hir);
    assert_eq!(outer.seen, 2);
    let findings = super::thread_independence::check(
        hir,
        &fixture.result.types,
        &fixture.interner,
        Target::HirRust,
    );
    assert!(findings.is_empty(), "{findings:?}");
    let mut inner = SetGroup { index: 1, seen: 0 };
    inner.visit_program_mut(hir);
    assert_eq!(inner.seen, 2);
    let findings = super::thread_independence::check(
        hir,
        &fixture.result.types,
        &fixture.interner,
        Target::HirRust,
    );
    assert!(
        findings.iter().any(|finding| finding.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::LaneGroupNested)),
        "{findings:?}"
    );
}

#[test]
fn propagation_equation_work_scales_with_deep_initializers() {
    fn run(n: usize) -> u64 {
        let mut declarations = String::new();
        for i in 0..n {
            declarations.push_str(&format!("sit i32 a{i} ← (((1 + 2) + 3) + 4)\n"));
        }
        let source = format!(
            "incipit {{\n{declarations}\n varia tensor<i32, [3]> lanes ← vacua\n itera ex lanes apud [k] filum lane sit value {{ lanes[[k]] ← value }}\n}}"
        );
        super::thread_independence::work::take_equations();
        let result = analyze_source_la(&source);
        let work = super::thread_independence::work::take_equations();
        assert!(result.success(), "{:?}", result.diagnostics);
        work
    }
    let n = run(32);
    let twice = run(64);
    assert!(n > 0 && twice <= 3 * n, "{n} vs {twice}");
}

#[test]
fn propagation_reaches_reversed_alias_chain_and_cycle() {
    let prefix = r"incipit {
    varia tensor<signatus, [4]> grid ← vacua
    varia tensor<signatus, [4]> other ← vacua
    varia tensor<signatus, [4]> a ← other
    varia tensor<signatus, [4]> b ← other
    varia tensor<signatus, [4]> c ← other
    a ← b
    b ← c
    c ← a
    c ← grid
";
    accepted(&format!(
        "{prefix}\n itera ex grid apud [i] filum lane sit value {{ grid[i] ← a[i] }}\n}}"
    ));
    rejected(
        &format!(
            "{prefix}\n itera ex grid apud [i] filum lane sit value {{ grid[i] ← a[i + 1] }}\n}}"
        ),
        "written_storage_neighbor_read",
    );
}
