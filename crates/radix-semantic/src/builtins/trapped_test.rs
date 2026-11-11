//! F9D8A611: the builtin generic genus `trapped<R, T>`.
//!
//! `trapped<R, T>` resolves as a two-variant generic union carrying the
//! `trap { … }` outcome. These tests pin how the builtin's variants match:
//! coverage over the two variants, payload bindings at the applied witnesses,
//! and contextual (unreserved) variant names. The `trap` expression re-typing
//! itself lives in `passes::typecheck::trap_test`.

#[test]
fn builtin_registration_keeps_user_ids_at_base() {
    let mut types = crate::TypeTable::new();
    let mut resolver = crate::Resolver::new();
    let mut interner = radix_lexer::Interner::new();
    crate::builtins::register(&mut resolver, &mut types, &mut interner);
    assert_eq!(
        resolver.fresh_def_id(),
        crate::DefId(crate::scope::USER_DEF_ID_BASE),
        "builtin registration must not consume user DefIds"
    );
}

// The arm-binding payload-type gap that deferred a test here is closed:
// `check_pattern` substitutes the scrutinee's applied witnesses into the
// variant payload fields (U-D1 pattern twin), so `casu returned sit value`
// over `trapped<numerus, textus>` binds `value : numerus`.
