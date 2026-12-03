//! Which ordinary functions a device body may execute decides, with admission, whether float
//! widening keeps per-operation rounding for them. These cases pin the demand side of that law:
//! a plain host call demands nothing, an authored eligibility region demands its transitive
//! callees, and a device body (kernel entry or caller-supplied stage/AIR root) demands its own.

use handroll::FxHashSet;
use radix_hir::{DefId, HirItemKind};

use super::demanded;
use crate::test_support::{AnalyzedFixture, analyze_ok_la};

fn def_id(fixture: &AnalyzedFixture, name: &str) -> DefId {
    fixture
        .result
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(function) if fixture.interner.resolve(function.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("function {name} not found"))
}

fn demanded_names(fixture: &AnalyzedFixture, roots: &FxHashSet<DefId>) -> Vec<String> {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let mut names: Vec<String> = demanded(hir, roots)
        .into_iter()
        .filter_map(|id| {
            hir.items.iter().find_map(|item| match &item.kind {
                HirItemKind::Function(function) if item.def_id == id => {
                    Some(fixture.interner.resolve(function.name).to_owned())
                }
                _ => None,
            })
        })
        .collect();
    names.sort();
    names
}

#[test]
fn plain_host_calls_demand_nothing() {
    let fixture = analyze_ok_la(
        r"
functio intima(f32 a) → f32 { redde a + 1.0 }
functio exterior(f32 a) → f32 { redde intima(a) * 2.0 }
incipit {
    sit f32 a ← 1.0
    nota exterior(a)
}
",
    );
    assert_eq!(
        demanded_names(&fixture, &FxHashSet::default()),
        Vec::<String>::new(),
        "a helper called outside any eligibility region has no device variant"
    );
}

#[test]
fn an_eligibility_region_demands_its_transitive_callees() {
    let fixture = analyze_ok_la(
        r"
functio intima(f32 a) → f32 { redde a + 1.0 }
functio exterior(f32 a) → f32 { redde intima(a) * 2.0 }
functio solum_host(f32 a) → f32 { redde exterior(a) - 1.0 }
incipit {
    sit f32 a ← 1.0
    nota solum_host(a)
    fac idonea {
        nota exterior(a)
    }
}
",
    );
    assert_eq!(
        demanded_names(&fixture, &FxHashSet::default()),
        vec!["exterior".to_owned(), "intima".to_owned()],
        "the region calls `exterior`, which itself calls `intima`; the host-only helper demands nothing"
    );
}

#[test]
fn a_kernel_entry_is_a_device_root_without_a_host_call() {
    // Entry-less on purpose: a device body demands its callees with no host-scope root at all.
    // A plain helper beside it stays host-only.
    let fixture = analyze_ok_la(
        r"
functio solum_host(f32 x) → f32 { redde x * 2.0 }

@ nucleum
functio quadrata(tf32[2, 2] x) → tf32[2, 2] {
    redde x ⊙ x
}
",
    );
    assert_eq!(
        demanded_names(&fixture, &FxHashSet::default()),
        vec!["quadrata".to_owned()],
        "a kernel entry is a device root; an uncalled host helper has no device variant"
    );
}

#[test]
fn caller_supplied_device_roots_demand_their_callees() {
    // Graphics stages and AIR-lane bodies reach this pass as plain definitions plus an explicit
    // root; the scan must follow their calls exactly as it follows a kernel body's.
    let fixture = analyze_ok_la(
        r"
functio gradualis(f32 a) → f32 { redde a * 0.5 }
functio innata(f32 a) → f32 { redde gradualis(a) + 1.0 }
functio solum_host(f32 a) → f32 { redde innata(a) - 1.0 }
",
    );
    let roots: FxHashSet<DefId> = [def_id(&fixture, "innata")].into_iter().collect();
    assert_eq!(
        demanded_names(&fixture, &roots),
        vec!["gradualis".to_owned(), "innata".to_owned()],
        "an explicitly rooted device body demands its transitive callees"
    );
}
