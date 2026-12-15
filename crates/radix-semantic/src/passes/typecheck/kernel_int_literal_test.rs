//! Kernel integer literal defaults and coordinate/size/reduction `i32` typing
//! (remediation of prior work).
//!
//! Assertions check structured `WarningKind` / `issue` and HIR `Type`s, never
//! diagnostic prose.

use crate::test_support::{analyze_source_la, assert_accepts_la};
use crate::{SemanticErrorKind, Type, WarningKind};
use radix_hir::visit::{HirVisitor, walk_stmt};
use radix_hir::{HirStatement, HirStatementKind};
use radix_types::{NumericWidth, Primitive, TypeId};

fn collect_local_types(source: &str) -> (Vec<(String, Type)>, Vec<crate::SemanticError>) {
    let fixture = analyze_source_la(source);
    struct Collector<'a> {
        interner: &'a radix_lexer::Interner,
        out: Vec<(String, TypeId)>,
    }
    impl HirVisitor for Collector<'_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Local(local) = &stmt.kind
                && let Some(ty) = local.ty
            {
                self.out
                    .push((self.interner.resolve(local.name).to_owned(), ty));
            }
            walk_stmt(self, stmt);
        }
    }
    let mut collector = Collector {
        interner: &fixture.interner,
        out: Vec::new(),
    };
    collector.visit_program(fixture.hir.as_ref().expect("hir"));
    let mapped = collector
        .out
        .into_iter()
        .map(|(name, ty)| (name, fixture.types.get(ty).clone()))
        .collect();
    (mapped, fixture.diagnostics.clone())
}

fn untyped_int_warnings(diags: &[crate::SemanticError]) -> usize {
    diags
        .iter()
        .filter(|diag| {
            diag.kind == SemanticErrorKind::Warning(WarningKind::NucleumUntypedIntLiteral)
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::KernelUntypedIntLiteral)
        })
        .count()
}

#[test]
fn untyped_int_literal_in_kernel_defaults_to_i32_with_warning() {
    let source = r"
@ nucleum
@ publica
functio k() → vacuum {
    sit _ k ← 3
}
";
    let (locals, diags) = collect_local_types(source);
    assert!(diags.iter().all(|d| !d.is_error()), "{diags:?}");
    assert_eq!(untyped_int_warnings(&diags), 1, "{diags:?}");
    assert_eq!(
        locals,
        vec![(
            "k".to_owned(),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
        )]
    );
}

#[test]
fn typed_peer_and_explicit_slot_literals_emit_no_warning() {
    let source = r"
@ nucleum
@ publica
functio k<magnitudo N>(tensor<f32, [N]> src, varia tensor<i32, [N]> out) → vacuum {
    sit i64 wide ← 3
    itera ex src apud [i] filum lane sit v {
        sit _ next ← i + 1
        out[[i]] ← next
    }
}
";
    let (locals, diags) = collect_local_types(source);
    assert!(diags.iter().all(|d| !d.is_error()), "{diags:?}");
    assert_eq!(untyped_int_warnings(&diags), 0, "{diags:?}");
    assert!(
        locals.iter().any(|(name, ty)| {
            name == "next" && *ty == Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
        }),
        "{locals:?}"
    );
    assert!(
        locals.iter().any(|(name, ty)| {
            name == "wide" && *ty == Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
        }),
        "{locals:?}"
    );
}

#[test]
fn coordinate_lane_size_reduction_and_scan_type_as_i32() {
    let source = r"
@ nucleum
@ publica
functio k<magnitudo N>(tensor<f32, [N]> src, varia tensor<i32, [N]> out) → i32 {
    sit i32 n ← N
    itera ex src apud [i] filum lane sit v {
        out[[i]] ← i
    }
    sit _ cnt ← reducta via numeratio ex src sit v {
        redde v ≻ 0.0
    }
    redde n + cnt
}
";
    assert_accepts_la(source);
    let fixture = analyze_source_la(source);
    assert_eq!(untyped_int_warnings(&fixture.diagnostics), 0);
}

#[test]
fn literal_index_and_literal_range_bound_in_kernel_emit_no_warning() {
    let source = r"
@ nucleum
@ publica
functio k(tensor<i32, [4, 4]> src, varia tensor<i32, [4]> out) → vacuum {
    out[0] ← 1
    out[[1]] ← src[[0, 1]]
    itera ab 0 ‥ 4 sit i {
        out[[i]] ← i
    }
}
";
    assert_accepts_la(source);
    let fixture = analyze_source_la(source);
    assert_eq!(
        untyped_int_warnings(&fixture.diagnostics),
        0,
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn host_untyped_int_literal_stays_int_without_kernel_warning() {
    let source = r"
functio h() → vacuum {
    sit _ k ← 3
}
";
    let (locals, diags) = collect_local_types(source);
    assert!(diags.iter().all(|d| !d.is_error()), "{diags:?}");
    assert_eq!(untyped_int_warnings(&diags), 0, "{diags:?}");
    assert_eq!(
        locals,
        vec![("k".to_owned(), Type::Primitive(Primitive::Int))]
    );
}
