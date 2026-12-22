//! Capacity holes use an explicit `size`/`magnitudo` marker in every count slot.

use super::*;
use crate::passes::collect;
use crate::passes::resolve::resolve;
use crate::{IndexExpr, Resolver, TypeTable};
use radix_lexer::Interner;
use radix_parser::parse;
use radix_target::Target;

fn latin_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

fn resolve_alias(source: &str) -> (TypeTable, crate::TypeId) {
    let mut parsed = parse(radix_lexer::lex_with_locale_pack(source, &latin_pack()));
    assert!(
        parsed.errors.is_empty(),
        "parse errors: {:?}",
        parsed.errors
    );
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let program = parsed.program.as_ref().expect("program");
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    resolve(program, &mut resolver, &parsed.interner, &mut types).expect("resolve");
    let alias = parsed.interner.intern("X");
    let def_id = resolver.lookup(alias).expect("alias def");
    let ty = resolver
        .get_symbol(def_id)
        .and_then(|s| s.ty)
        .expect("alias type");
    (types, ty)
}

fn interned_capacity_is_infer(types: &TypeTable, ty: crate::TypeId) -> bool {
    match types.get(ty) {
        Type::BoundedAscii { capacity }
        | Type::BoundedString { capacity }
        | Type::BoundedBytes { capacity } => {
            matches!(types.get_index(*capacity), IndexExpr::Infer(_))
        }
        Type::BoundedArray { capacity, .. } => {
            matches!(types.get_index(*capacity), IndexExpr::Infer(_))
        }
        _ => false,
    }
}

#[test]
fn resolve_interns_capacity_holes() {
    let (types, ty) = resolve_alias("typus X = ascii<magnitudo _>");
    assert!(
        interned_capacity_is_infer(&types, ty),
        "ascii<magnitudo _> must intern Infer capacity, got {:?}",
        types.get(ty)
    );

    let (types, ty) = resolve_alias("typus X = textus<magnitudo _>");
    assert!(
        interned_capacity_is_infer(&types, ty),
        "textus<magnitudo _>"
    );

    let (types, ty) = resolve_alias("typus X = lista<b8, magnitudo _>");
    assert!(
        interned_capacity_is_infer(&types, ty),
        "octeti<magnitudo _>"
    );

    let (types, ty) = resolve_alias("typus X = lista<signatus, magnitudo _>");
    assert!(
        interned_capacity_is_infer(&types, ty),
        "lista<signatus, magnitudo _>"
    );
}

#[test]
fn resolve_interns_bracketed_capacity_holes_and_bounds() {
    for source in [
        "typus X = ascii[_]",
        "typus X = textus[_]",
        "typus X = lista<b8, [_]>",
        "typus X = lista<signatus, [_]>",
    ] {
        let (types, ty) = resolve_alias(source);
        assert!(
            interned_capacity_is_infer(&types, ty),
            "{source} must intern Infer capacity, got {:?}",
            types.get(ty)
        );
    }

    let (types, ty) = resolve_alias("typus X = queue<signatus, [_]>");
    assert!(matches!(
        types.get(ty),
        Type::BoundedQueue { capacity, .. }
            if matches!(types.get_index(*capacity), IndexExpr::Infer(_))
    ));

    let (types, ty) = resolve_alias("typus X = stack<signatus, [_]>");
    assert!(matches!(
        types.get(ty),
        Type::BoundedStack { capacity, .. }
            if matches!(types.get_index(*capacity), IndexExpr::Infer(_))
    ));

    let (types, ty) = resolve_alias("typus X = vector<f32, [_]>");
    assert!(matches!(
        types.get(ty),
        Type::Vector(_, width) if matches!(types.get_index(*width), IndexExpr::Infer(_))
    ));

    let (types, ty) = resolve_alias("typus X = lista<signatus, [1 … 8]>");
    assert!(matches!(
        types.get(ty),
        Type::RangedArray {
            min: 1,
            max: Some(8),
            ..
        }
    ));

    let (types, ty) = resolve_alias("typus X = lista<signatus, [1 ‥ 8]>");
    assert!(matches!(
        types.get(ty),
        Type::RangedArray {
            min: 1,
            max: Some(7),
            ..
        }
    ));

    let (types, ty) = resolve_alias("fixum magnitudo N = 7\ntypus X = textus[N + 1]");
    assert!(matches!(
        types.get(ty),
        Type::BoundedString { capacity }
            if matches!(types.get_index(*capacity), IndexExpr::Literal(8))
    ));
}

#[test]
fn list_element_and_capacity_holes() {
    let (types, ty) = resolve_alias("typus X = lista<_, magnitudo _>");
    assert!(
        matches!(
            types.get(ty),
            Type::BoundedArray { element, capacity }
                if matches!(types.get(*element), Type::Infer(_))
                    && matches!(types.get_index(*capacity), IndexExpr::Infer(_))
        ),
        "lista<_, magnitudo _> is element Infer + capacity Infer, got {:?}",
        types.get(ty)
    );
}

#[test]
fn harness_twins_unify_same_family() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let n4 = checker.types.intern_index(IndexExpr::Literal(4));
    let hole = {
        let var = checker.types.fresh_index_infer_var();
        checker.types.intern_index(IndexExpr::Infer(var))
    };
    let dest = checker.types.bounded_textus(hole);
    let src = checker.types.bounded_textus(n4);
    let span = radix_lexer::Span::default();
    let unified = checker.unify_assign_issue(
        src,
        dest,
        span,
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
    assert!(
        checker.errors.is_empty(),
        "textus<magnitudo 4> → textus<magnitudo _> must unify: {:?}",
        checker.errors
    );
    let cap = match checker.types.get(unified) {
        Type::BoundedString { capacity } => *capacity,
        other => panic!("expected BoundedTextus, got {other:?}"),
    };
    let resolved = checker.resolve_index(cap);
    assert!(
        matches!(checker.types.get_index(resolved), IndexExpr::Literal(4)),
        "hole must solve to 4, got {:?}",
        checker.types.get_index(resolved)
    );

    let bytes_dest = {
        let var = checker.types.fresh_index_infer_var();
        let hole = checker.types.intern_index(IndexExpr::Infer(var));
        checker.types.bounded_octeti(hole)
    };
    let bytes_src = checker.types.bounded_octeti(n4);
    let _ = checker.unify_assign_issue(
        bytes_src,
        bytes_dest,
        span,
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
    assert!(
        checker.errors.is_empty(),
        "octeti<4> → octeti<magnitudo _> must unify: {:?}",
        checker.errors
    );

    let number = checker.number_type();
    let list_dest = {
        let var = checker.types.fresh_index_infer_var();
        let hole = checker.types.intern_index(IndexExpr::Infer(var));
        checker.types.bounded_array(number, hole)
    };
    let list_src = checker.types.bounded_array(number, n4);
    let _ = checker.unify_assign_issue(
        list_src,
        list_dest,
        span,
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
    assert!(
        checker.errors.is_empty(),
        "lista<signatus, magnitudo 4> → lista<signatus, magnitudo _> must unify: {:?}",
        checker.errors
    );
}
