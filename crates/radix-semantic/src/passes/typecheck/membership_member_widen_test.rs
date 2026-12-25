//! Collection membership retypes a narrowed integer member to the element slot.
//!
//! The range rule types `pull() % 400009` as `u32`, and a collection's
//! membership call is built at the element carrier, so `check_membership_rhs`
//! retypes a losslessly widening same-family integer member to the element or
//! map key before unification. The member HIR then leaves typecheck at the
//! slot's type, which is what lowering and every backend read. Non-lossless
//! crossings keep the authored type and are still diagnosed.

use super::test_support;
use crate::PassConfig;
use crate::locale::LocalePack;
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind};
use radix_target::Target;
use radix_types::NumericWidth;
use radix_types::TypeTable;
use radix_types::numeric_width::numerus_integer_width;

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    test_support::analyze_source_with_config(source, config)
}

/// The checked width of every collection membership's member operand.
struct Members<'a> {
    types: &'a TypeTable,
    widths: Vec<Option<NumericWidth>>,
}

impl HirVisitor for Members<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Binary(HirBinOp::Between | HirBinOp::NotBetween, member, _) =
            &expr.kind
        {
            self.widths.push(
                member
                    .ty
                    .and_then(|ty| numerus_integer_width(self.types, ty)),
            );
        }
        walk_expr(self, expr);
    }
}

fn member_widths(source: &str) -> Vec<Option<NumericWidth>> {
    let fixture = analyze_en(source);
    assert!(
        fixture.success(),
        "membership fixture failed: {:?}",
        fixture.err().map(<[_]>::to_vec)
    );
    let hir = fixture.hir.as_ref().expect("hir");
    let mut visitor = Members {
        types: &fixture.types,
        widths: Vec::new(),
    };
    walk_program(&mut visitor, hir);
    visitor.widths
}

const NARROWED_MEMBERS: &str = r#"fn pull() → signed {
    return 987654
}
main {
    let set<signed> seen ← [1, 2, 3]
    print pull() % 400009 ∈ seen
    print pull() % 400009 ∉ seen
    let map<signed, string> codes ← empty
    print pull() % 400009 ∈ codes
}"#;

#[test]
fn set_and_map_members_carry_the_slot_width() {
    assert_eq!(
        member_widths(NARROWED_MEMBERS),
        vec![Some(NumericWidth::I64); 3],
        "the narrowed u32 member is retyped to the element and key slot width"
    );
}

#[test]
fn equal_width_membership_is_untouched() {
    // `pull() % 400009` is typed u32 and a `set<u32>` stores that width, so
    // the member keeps its own type and the membership still checks clean.
    let source = r#"fn pull() → signed {
    return 987654
}
main {
    let set<u32> seen ← [1, 2, 3]
    print pull() % 400009 ∈ seen
}"#;
    assert_eq!(
        member_widths(source),
        vec![Some(NumericWidth::U32)],
        "a member at the slot's own width keeps its type"
    );
}

#[test]
fn narrowing_member_is_still_diagnosed() {
    // A plain `int` member does not fit a `set<i32>` slot: no retyping,
    // and the ordinary element unification diagnoses the mismatch.
    let source = r#"main {
    let set<i32> seen ← [1, 2, 3]
    let signed x ← 7
    print x ∈ seen
}"#;
    let fixture = analyze_en(source);
    let ids: Vec<DiagnosticId> = fixture
        .err()
        .unwrap_or(&[])
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    assert!(
        ids.contains(&DiagnosticId::MembershipOperandTypeMismatch),
        "a non-lossless member crossing keeps its diagnosis: {ids:?}"
    );
}

#[test]
fn mut_string_member_in_list_analyzes_clean() {
    // Mirrors native/norma/src/hir/body.fab:1325: a reassigned `mut string`
    // parameter tested against a string-literal list peels its access marker.
    let source = r#"fn check_mode(mut string detail) → bool {
    detail ← "from"
    return detail ∉ ["from", "ref", "range"]
}"#;
    let fixture = analyze_en(source);
    assert!(
        fixture.success(),
        "mut string membership against list<string> should analyze clean: {:?}",
        fixture.err().map(<[_]>::to_vec)
    );
}

#[test]
fn mut_string_member_in_map_analyzes_clean() {
    let source = r#"fn has_key(mut string key, map<string, signed> index) → bool {
    key ← "alpha"
    return key ∈ index
}"#;
    let fixture = analyze_en(source);
    assert!(
        fixture.success(),
        "mut string membership against map<string, signed> should analyze clean: {:?}",
        fixture.err().map(<[_]>::to_vec)
    );
}

#[test]
fn mut_member_payload_mismatch_and_narrowing_still_diagnosed() {
    let mismatch_source = r#"fn bad_set(mut string s) → bool {
    let set<signed> nums ← [1, 2, 3]
    return s ∈ nums
}"#;
    let mismatch_fixture = analyze_en(mismatch_source);
    let mismatch_ids: Vec<DiagnosticId> = mismatch_fixture
        .err()
        .unwrap_or(&[])
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    assert!(
        mismatch_ids.contains(&DiagnosticId::MembershipOperandTypeMismatch),
        "mut string ∈ set<signed> must still emit E0962: {mismatch_ids:?}"
    );

    let narrowing_source = r#"fn bad_narrow(mut signed x) → bool {
    let set<i32> nums ← [1, 2, 3]
    return x ∈ nums
}"#;
    let narrowing_fixture = analyze_en(narrowing_source);
    let narrowing_ids: Vec<DiagnosticId> = narrowing_fixture
        .err()
        .unwrap_or(&[])
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    assert!(
        narrowing_ids.contains(&DiagnosticId::MembershipOperandTypeMismatch),
        "mut signed ∈ set<i32> narrowing must still emit E0962: {narrowing_ids:?}"
    );
}
