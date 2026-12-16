//! Budget-policy tests: every arm of `usable_budget_bytes` pinned against
//! discovery facts, plus the report ceiling an explicit override must stay
//! under.

use crate::discovery::DeviceMemory;
use crate::policy::{
    BudgetRefusal, BudgetRequest, report_ceiling_bytes, resolve_budget, usable_budget_bytes,
};

fn memory(api_total_bytes: u64, available_bytes: Option<u64>) -> DeviceMemory {
    DeviceMemory {
        tool_report_total_mib: None,
        api_total_bytes,
        available_bytes,
    }
}

/// Arm 1: a reported availability is the budget outright — the reporter
/// already reserved OS/wired memory, so the unified flag changes nothing.
#[test]
fn available_report_is_the_budget_regardless_of_the_unified_flag() {
    let facts = memory(64 * 1024 * 1024 * 1024, Some(1_000_000));
    assert_eq!(usable_budget_bytes(&facts, false), 1_000_000);
    assert_eq!(usable_budget_bytes(&facts, true), 1_000_000);
}

/// Arm 2: a discrete device with no availability report reserves 10 %.
#[test]
fn discrete_without_availability_reserves_a_tenth() {
    let facts = memory(1000, None);
    assert_eq!(usable_budget_bytes(&facts, false), 900);
}

/// Arm 3: a unified device with no availability report reserves 25 %.
#[test]
fn unified_without_availability_reserves_a_quarter() {
    let facts = memory(1000, None);
    assert_eq!(usable_budget_bytes(&facts, true), 750);
}

/// Division floors before the multiplication, so a non-round total is not
/// rounded up (1009 / 10 * 9 == 900, never 909; 1009 / 4 * 3 == 756, never
/// 757).
#[test]
fn budget_floor_divides_before_multiplying() {
    assert_eq!(usable_budget_bytes(&memory(1009, None), false), 900);
    assert_eq!(usable_budget_bytes(&memory(1009, None), true), 756);
}

/// A zero report yields a zero budget: fail-closed, nothing allocates.
#[test]
fn zero_report_yields_zero_budget() {
    assert_eq!(usable_budget_bytes(&memory(0, None), false), 0);
    assert_eq!(usable_budget_bytes(&memory(0, None), true), 0);
    assert_eq!(usable_budget_bytes(&memory(0, Some(0)), false), 0);
}

/// A large total must not overflow: floor division keeps the product inside
/// `u64` (u64::MAX / 10 * 9 < u64::MAX).
#[test]
fn large_total_does_not_overflow() {
    let facts = memory(u64::MAX, None);
    assert_eq!(usable_budget_bytes(&facts, false), u64::MAX / 10 * 9);
    assert_eq!(usable_budget_bytes(&facts, true), u64::MAX / 4 * 3);
}

/// The ceiling is the API report total, unreserved, so an explicit override
/// has a bound above the default budget.
#[test]
fn report_ceiling_mirrors_the_api_total() {
    let facts = memory(1000, None);
    assert_eq!(report_ceiling_bytes(&facts), 1000);
    assert_eq!(report_ceiling_bytes(&memory(0, Some(1_000_000))), 0);
    assert!(report_ceiling_bytes(&facts) >= usable_budget_bytes(&facts, false));
}

/// Derived requests preserve each arm of the standard budget policy.
#[test]
fn resolve_derived_matches_usable_budget_bytes() {
    let available = memory(2_000, Some(500));
    let discrete = memory(2_000, None);
    let unified = memory(2_000, None);

    assert_eq!(
        resolve_budget(BudgetRequest::Derived, &available, false),
        Ok(500)
    );
    assert_eq!(
        resolve_budget(BudgetRequest::Derived, &discrete, false),
        Ok(1_800)
    );
    assert_eq!(
        resolve_budget(BudgetRequest::Derived, &unified, true),
        Ok(1_500)
    );
}

/// A declared budget below the report ceiling is retained exactly.
#[test]
fn declared_below_the_ceiling_is_returned_unchanged() {
    assert_eq!(
        resolve_budget(BudgetRequest::Declared(999), &memory(1_000, None), false),
        Ok(999)
    );
}

/// The report ceiling is inclusive for declared budgets.
#[test]
fn declared_at_the_ceiling_is_returned_unchanged() {
    assert_eq!(
        resolve_budget(BudgetRequest::Declared(1_000), &memory(1_000, None), false),
        Ok(1_000)
    );
}

/// An explicit budget above the report total returns both policy facts.
#[test]
fn declared_above_the_ceiling_is_refused() {
    assert_eq!(
        resolve_budget(BudgetRequest::Declared(1_001), &memory(1_000, None), false),
        Err(BudgetRefusal {
            requested_bytes: 1_001,
            ceiling_bytes: 1_000,
        })
    );
}
