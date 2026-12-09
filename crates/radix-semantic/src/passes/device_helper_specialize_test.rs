//! Unit tests for host-vs-device helper specialization before host float widening.

use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule};
use radix_types::NumericWidth;

use super::{SpecializeContext, SpecializeTables, specialize_for_host_widen};
use crate::passes::{float_widen, kernel_eligibility};
use crate::test_support::{AnalyzedFixture, analyze_source_with_config_la};

fn analyze_eligible_la(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::base();
    config.infer_kernel_helpers = true;
    let fixture = analyze_source_with_config_la(source, config);
    assert!(
        fixture.result.success(),
        "analysis failed: {:?}",
        fixture.result.diagnostics
    );
    fixture
}

fn run_specialize_and_widen(
    fixture: &mut AnalyzedFixture,
    device_roots: &FxHashSet<DefId>,
    external_host_roots: &FxHashSet<DefId>,
    preserve_entryless_helpers: bool,
) -> super::DeviceHelperSpecialization {
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let eligible_helpers = fixture.result.kernel_eligibility.eligible_helpers();
    let empty = FxHashSet::default();
    let spec = specialize_for_host_widen(
        &mut SpecializeTables {
            hir,
            types: &fixture.result.types,
            interner: &mut fixture.interner,
            kernel_eligibility: &mut fixture.result.kernel_eligibility,
            shape_obligations: Some(&mut fixture.result.shape_obligations),
            tensor_edge_policies: Some(&mut fixture.result.tensor_edge_policies),
            provenance: None,
        },
        &SpecializeContext {
            device_roots,
            external_device_helpers: &empty,
            eligible_helpers: &eligible_helpers,
            external_host_roots,
            force_clone_seeds: &empty,
            preserve_entryless_helpers,
        },
    );
    float_widen::widen(
        hir,
        &mut fixture.result.types,
        &fixture.interner,
        &spec.device_callables,
    );
    spec
}

fn find_fn<'a>(fixture: &'a AnalyzedFixture, name: &str) -> (DefId, &'a HirFunction) {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == name => {
                Some((item.def_id, f.as_ref()))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("function `{name}` not found"))
}

fn binary_widths(fixture: &AnalyzedFixture, function: &HirFunction) -> Vec<NumericWidth> {
    struct Widths<'a> {
        types: &'a crate::TypeTable,
        out: Vec<NumericWidth>,
    }
    impl HirVisitor for Widths<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Binary(..))
                && let Some(width) = expr
                    .ty
                    .and_then(|ty| radix_types::effective_width(self.types, ty))
            {
                self.out.push(width);
            }
            walk_expr(self, expr);
        }
    }
    let mut visitor = Widths {
        types: &fixture.result.types,
        out: Vec::new(),
    };
    visitor.visit_function(function);
    visitor.out
}

fn direct_call_targets_in_fn(function: &HirFunction) -> Vec<DefId> {
    struct Calls(Vec<DefId>);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(id) = callee.kind
            {
                self.0.push(id);
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Calls(Vec::new());
    scan.visit_function(function);
    scan.0
}

fn direct_call_targets_in_entry(hir: &HirModule) -> Vec<DefId> {
    struct Calls(Vec<DefId>);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(id) = callee.kind
            {
                self.0.push(id);
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Calls(Vec::new());
    if let Some(entry) = &hir.entry {
        scan.visit_block(entry);
    }
    scan.0
}

#[test]
fn dual_called_helper_splits_host_widened_and_device_declared_width() {
    let mut fixture = analyze_eligible_la(
        r"
functio shared(f32 hi) → f32 ∴ (hi * hi) / hi
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← shared(x) }
}
incipit {
    sit f32 hi ← 1.0e20
    sit f32 h ← shared(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
    nota h
}
",
    );
    let empty = FxHashSet::default();
    let spec = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert_eq!(spec.clones.len(), 1);

    let (shared_id, shared_fn) = find_fn(&fixture, "shared");
    let (dev_id, dev_fn) = find_fn(&fixture, "shared__device");
    let (_, kernel_fn) = find_fn(&fixture, "k");

    assert_eq!(spec.clones, vec![(shared_id, dev_id)]);
    assert_eq!(
        binary_widths(&fixture, shared_fn),
        vec![NumericWidth::F64, NumericWidth::F64],
        "host helper must widen to f64"
    );
    assert_eq!(
        binary_widths(&fixture, dev_fn),
        vec![NumericWidth::F32, NumericWidth::F32],
        "cloned device helper must retain per-op f32 rounding"
    );
    assert_eq!(
        direct_call_targets_in_fn(kernel_fn),
        vec![dev_id],
        "kernel must call the device specialization"
    );
    let entry_calls = direct_call_targets_in_entry(fixture.result.hir.as_ref().expect("hir"));
    assert!(
        entry_calls.contains(&shared_id) && !entry_calls.contains(&dev_id),
        "host main must keep calling the widened host helper: {entry_calls:?}"
    );
    assert_eq!(
        fixture
            .result
            .kernel_eligibility
            .get(dev_id)
            .map(|row| row.status),
        Some(kernel_eligibility::EligibilityStatus::Proven),
        "cloned device helper must inherit Proven eligibility"
    );
}

#[test]
fn transitive_dual_called_chain_clones_wrapper_and_leaf() {
    let mut fixture = analyze_eligible_la(
        r"
functio inner(f32 hi) → f32 ∴ (hi * hi) / hi
functio outer(f32 hi) → f32 ∴ inner(hi)
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← outer(x) }
}
incipit {
    sit f32 hi ← 1.0e20
    sit f32 h ← outer(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
    nota h
}
",
    );
    let empty = FxHashSet::default();
    let spec = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert_eq!(spec.clones.len(), 2);

    let (inner_id, inner_fn) = find_fn(&fixture, "inner");
    let (inner_dev_id, inner_dev_fn) = find_fn(&fixture, "inner__device");
    let (outer_id, outer_fn) = find_fn(&fixture, "outer");
    let (outer_dev_id, outer_dev_fn) = find_fn(&fixture, "outer__device");
    let (_, kernel_fn) = find_fn(&fixture, "k");

    assert_eq!(
        binary_widths(&fixture, inner_fn),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    assert_eq!(
        binary_widths(&fixture, inner_dev_fn),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
    assert_eq!(direct_call_targets_in_fn(outer_fn), vec![inner_id]);
    assert_eq!(direct_call_targets_in_fn(outer_dev_fn), vec![inner_dev_id]);
    assert_eq!(direct_call_targets_in_fn(kernel_fn), vec![outer_dev_id]);
    let entry_calls = direct_call_targets_in_entry(fixture.result.hir.as_ref().expect("hir"));
    assert!(entry_calls.contains(&outer_id) && !entry_calls.contains(&outer_dev_id));
    assert_eq!(
        fixture
            .result
            .kernel_eligibility
            .get(outer_dev_id)
            .map(|row| row.dependencies.clone()),
        Some(vec![inner_dev_id]),
        "cloned wrapper eligibility dependencies must point to cloned leaf"
    );
}

#[test]
fn kernel_only_wrapper_calling_dual_leaf_only_clones_leaf() {
    let mut fixture = analyze_eligible_la(
        r"
functio leaf(f32 hi) → f32 ∴ (hi * hi) / hi
functio kernel_only(f32 hi) → f32 ∴ leaf(hi)
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← kernel_only(x) }
}
incipit {
    sit f32 hi ← 1.0e20
    sit f32 h ← leaf(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
    nota h
}
",
    );
    let empty = FxHashSet::default();
    let spec = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert_eq!(spec.clones.len(), 1);

    let (leaf_id, leaf_fn) = find_fn(&fixture, "leaf");
    let (leaf_dev_id, leaf_dev_fn) = find_fn(&fixture, "leaf__device");
    let (ko_id, ko_fn) = find_fn(&fixture, "kernel_only");
    let (_, kernel_fn) = find_fn(&fixture, "k");

    assert_eq!(spec.clones, vec![(leaf_id, leaf_dev_id)]);
    assert_eq!(
        binary_widths(&fixture, leaf_fn),
        vec![NumericWidth::F64, NumericWidth::F64]
    );
    assert_eq!(
        binary_widths(&fixture, leaf_dev_fn),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
    assert_eq!(direct_call_targets_in_fn(ko_fn), vec![leaf_dev_id]);
    assert_eq!(direct_call_targets_in_fn(kernel_fn), vec![ko_id]);
    assert_eq!(
        fixture
            .result
            .kernel_eligibility
            .get(ko_id)
            .map(|row| row.dependencies.clone()),
        Some(vec![leaf_dev_id])
    );
}

#[test]
fn kernel_only_helper_is_not_cloned_and_stays_f32() {
    let mut fixture = analyze_eligible_la(
        r"
functio only_dev(f32 hi) → f32 ∴ (hi * hi) / hi
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← only_dev(x) }
}
incipit {
    sit tf32[1] xs ↤ [1.0e20]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
}
",
    );
    let empty = FxHashSet::default();
    let spec = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert!(spec.clones.is_empty());

    let (_, only_dev_fn) = find_fn(&fixture, "only_dev");
    assert_eq!(
        binary_widths(&fixture, only_dev_fn),
        vec![NumericWidth::F32, NumericWidth::F32]
    );
}

#[test]
fn specialization_is_idempotent_and_disambiguates_existing_device_name() {
    let mut fixture = analyze_eligible_la(
        r"
functio shared__device(f32 x) → f32 ∴ x + 1.0
functio shared(f32 hi) → f32 ∴ (hi * hi) / hi
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← shared(x) }
}
incipit {
    sit f32 hi ← 1.0e20
    nota shared(hi)
    nota shared__device(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
}
",
    );
    let empty = FxHashSet::default();
    let first = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert_eq!(first.clones.len(), 1);
    let (_, disambiguated) = find_fn(&fixture, "shared__device__1");
    assert_eq!(
        binary_widths(&fixture, disambiguated),
        vec![NumericWidth::F32, NumericWidth::F32]
    );

    let after_first = fixture.result.hir.clone();
    let second = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert!(second.clones.is_empty(), "second pass must not re-clone");
    assert_eq!(
        fixture.result.hir, after_first,
        "second pass must be a no-op"
    );
}

#[test]
fn eligible_region_inside_host_reachable_helper_retargets_device_call_and_keeps_host_call() {
    let mut fixture = analyze_eligible_la(
        r"
functio shared(f32 hi) → f32 ∴ (hi * hi) / hi
functio host_wrapper(f32 hi) → f32 {
    sit f32 a ← shared(hi)
    fac idonea {
        sit f32 b ← shared(hi)
        redde a + b
    }
}
incipit {
    sit f32 hi ← 1.0e20
    sit f32 ? ← host_wrapper(hi)
}
",
    );
    let empty = FxHashSet::default();
    let spec = run_specialize_and_widen(&mut fixture, &empty, &empty, true);
    assert_eq!(spec.clones.len(), 1);

    let (shared_id, shared_fn) = find_fn(&fixture, "shared");
    let (dev_id, dev_fn) = find_fn(&fixture, "shared__device");
    let (_, wrapper_fn) = find_fn(&fixture, "host_wrapper");

    assert_eq!(
        binary_widths(&fixture, shared_fn),
        vec![NumericWidth::F64, NumericWidth::F64],
        "host shared must widen to f64"
    );
    assert_eq!(
        binary_widths(&fixture, dev_fn),
        vec![NumericWidth::F32, NumericWidth::F32],
        "device specialization must keep per-op f32"
    );
    assert_eq!(
        direct_call_targets_in_fn(wrapper_fn),
        vec![shared_id, dev_id],
        "outside `do eligible` must stay on host `shared`, inside `do eligible` must retarget to `shared__device`"
    );
}
