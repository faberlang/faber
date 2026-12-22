//! `own` call arguments: whole local bindings only, and the name is dead after.
//!
//! Operator rulings 2026-10-08 (R-05, R-06). Assertions are issue slugs only.

use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;

const DEFS: &str = "class Box {\n    mut list<signed> xs\n}\n\
fn eat(own list<signed> xs) → void { print xs.length() }\n\
fn dup(copy list<signed> xs) → void { print xs.length() }\n\
fn peek(list<signed> xs) → void { print xs.length() }\n\
fn make() → list<signed> { return [7, 8, 9] }\n\
class Sink {\n    fn take(own list<signed> xs) → void { print xs.length() }\n}\n\
const list<signed> K = [1, 2]\n";

fn diagnostic_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

fn main_body(body: &str) -> Vec<Option<DiagnosticId>> {
    diagnostic_ids(&format!("{DEFS}main {{\n{body}\n}}\n"))
}

fn func(sig_and_body: &str) -> Vec<Option<DiagnosticId>> {
    diagnostic_ids(&format!("{DEFS}{sig_and_body}\nmain {{ }}\n"))
}

const LOCAL: &str = "    mut list<signed> a ← [1, 2, 3]\n";

#[test]
fn whole_local_fresh_and_exclusive_parameters_are_accepted() {
    assert_eq!(
        main_body(&format!("{LOCAL}    eat(own a)")),
        [] as [Option<DiagnosticId>; 0]
    );
    assert_eq!(
        main_body("    eat(own [1, 2, 3])"),
        [] as [Option<DiagnosticId>; 0]
    );
    assert_eq!(
        main_body("    eat(own make())"),
        [] as [Option<DiagnosticId>; 0]
    );
    assert_eq!(
        func("fn f(own list<signed> p) → void { eat(own p) }"),
        [] as [Option<DiagnosticId>; 0]
    );
    assert_eq!(
        func("fn f(copy list<signed> p) → void { eat(own p) }"),
        [] as [Option<DiagnosticId>; 0]
    );
}

#[test]
fn field_and_element_arguments_are_not_local_bindings() {
    let field = "    let Box b ← Box { xs = [1] }\n    eat(own b.xs)";
    assert_eq!(
        main_body(field),
        [Some(DiagnosticId::OwnArgumentNotLocalBinding)]
    );
    let element = "    mut list<list<signed>> a ← [[1], [2]]\n    eat(own a[0])";
    assert_eq!(
        main_body(element),
        [Some(DiagnosticId::OwnArgumentNotLocalBinding)]
    );
}

#[test]
fn copy_of_a_field_is_accepted_and_does_not_kill_the_name() {
    let body = "    let Box b ← Box { xs = [1] }\n    dup(copy b.xs)\n    dup(copy b.xs)\n    print b.xs.length()";
    assert_eq!(main_body(body), [] as [Option<DiagnosticId>; 0]);
    let local = format!("{LOCAL}    dup(copy a)\n    print a.length()");
    assert_eq!(main_body(&local), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn unmarked_parameter_cannot_be_given_away() {
    assert_eq!(
        func("fn f(list<signed> p) → void { eat(own p) }"),
        [Some(DiagnosticId::OwnArgumentUnmarkedParameter)]
    );
}

#[test]
fn method_arguments_follow_the_same_rules() {
    let ok = format!("    let Sink s ← Sink {{}}\n{LOCAL}    s.take(own a)");
    assert_eq!(main_body(&ok), [] as [Option<DiagnosticId>; 0]);
    let bad = "    let Sink s ← Sink {}\n    let Box b ← Box { xs = [1] }\n    s.take(own b.xs)";
    assert_eq!(
        main_body(bad),
        [Some(DiagnosticId::OwnArgumentNotLocalBinding)]
    );
}

#[test]
fn use_after_own_blames_the_call_for_an_unmarked_source() {
    let body = format!("{LOCAL}    eat(own a)\n    print a.length()");
    assert_eq!(main_body(&body), [Some(DiagnosticId::UseAfterOwn)]);
}

#[test]
fn use_after_own_of_an_exclusive_source_is_use_after_move() {
    assert_eq!(
        func("fn f(own list<signed> p) → void {\n    eat(own p)\n    print p.length()\n}"),
        [Some(DiagnosticId::SemanticUseAfterMove050)]
    );
}

#[test]
fn a_different_name_after_the_move_is_fine() {
    let body = format!("{LOCAL}    mut list<signed> c ← [4]\n    eat(own a)\n    print c.length()");
    assert_eq!(main_body(&body), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn giving_the_same_name_away_twice_is_use_after_own() {
    let body = format!("{LOCAL}    eat(own a)\n    eat(own a)");
    assert_eq!(main_body(&body), [Some(DiagnosticId::UseAfterOwn)]);
}

#[test]
fn assigning_the_name_again_makes_it_live() {
    let body = format!("{LOCAL}    eat(own a)\n    a ← [5]\n    print a.length()");
    assert_eq!(main_body(&body), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn branches_do_not_kill_each_other() {
    let sibling = format!(
        "{LOCAL}    if a.length() ≻ 1 {{\n        eat(own a)\n    }} else {{\n        print a.length()\n    }}"
    );
    assert_eq!(main_body(&sibling), [] as [Option<DiagnosticId>; 0]);
    let joined = format!(
        "{LOCAL}    if a.length() ≻ 1 {{\n        eat(own a)\n    }}\n    print a.length()"
    );
    assert_eq!(main_body(&joined), [Some(DiagnosticId::UseAfterOwn)]);
}

#[test]
fn a_diverging_branch_does_not_kill_the_name_after_the_join() {
    let f = "fn f(list<signed> q) → void {\n    mut list<signed> a ← [1]\n    if q.length() ≻ 1 {\n        eat(own a)\n        return\n    }\n    print a.length()\n}";
    assert_eq!(func(f), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn moving_an_outer_binding_in_a_while_body_is_moved_in_loop() {
    let body = format!(
        "{LOCAL}    mut bool c ← true\n    for ∞ while c {{\n        eat(own a)\n        c ← false\n    }}"
    );
    assert_eq!(main_body(&body), [Some(DiagnosticId::MovedInLoop)]);
    let exclusive = "fn f(own list<signed> p, bool c) → void {\n    for ∞ while c {\n        eat(own p)\n    }\n}";
    assert_eq!(func(exclusive), [Some(DiagnosticId::MovedInLoop)]);
}

#[test]
fn a_loop_that_reassigns_or_leaves_after_the_move_is_fine() {
    let reassign = format!(
        "{LOCAL}    mut bool c ← true\n    for ∞ while c {{\n        eat(own a)\n        a ← [2]\n        c ← false\n    }}"
    );
    assert_eq!(main_body(&reassign), [] as [Option<DiagnosticId>; 0]);
    let leaves = format!(
        "{LOCAL}    mut bool c ← true\n    for ∞ while c {{\n        eat(own a)\n        break\n    }}"
    );
    assert_eq!(main_body(&leaves), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn a_break_in_a_nested_loop_does_not_leave_the_outer_loop() {
    let body = format!(
        "{LOCAL}    mut bool c ← true\n    mut bool d ← true\n    for ∞ while c {{\n        eat(own a)\n        for ∞ while d {{\n            d ← false\n            break\n        }}\n        c ← false\n    }}"
    );
    assert_eq!(main_body(&body), [Some(DiagnosticId::MovedInLoop)]);
}

#[test]
fn a_return_inside_a_closure_does_not_leave_the_loop() {
    let body = format!(
        "{LOCAL}    mut bool c ← true\n    for ∞ while c {{\n        eat(own a)\n        let () → signed f ← fn () → signed {{\n            return 1\n        }}\n        print f()\n        c ← false\n    }}"
    );
    assert_eq!(main_body(&body), [Some(DiagnosticId::MovedInLoop)]);
}

#[test]
fn a_return_in_a_nested_loop_still_leaves_the_function() {
    let body = "fn f(own list<signed> p, bool c, bool d) → void {\n    for ∞ while c {\n        eat(own p)\n        for ∞ while d {\n            return\n        }\n    }\n}";
    assert_eq!(func(body), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn a_closure_called_after_its_captured_name_was_given_away_is_rejected() {
    let body = format!(
        "{LOCAL}    let () → signed f ← fn () → signed ∴ a.length()\n    eat(own a)\n    print f()"
    );
    assert_eq!(
        main_body(&body),
        [Some(DiagnosticId::MovedNameCapturedByClosure)]
    );
}

#[test]
fn a_closure_called_before_the_move_is_fine() {
    let body = format!(
        "{LOCAL}    let () → signed f ← fn () → signed ∴ a.length()\n    print f()\n    eat(own a)"
    );
    assert_eq!(main_body(&body), [] as [Option<DiagnosticId>; 0]);
}

#[test]
fn bind_form_own_from_unmarked_behaves_as_before() {
    let dead =
        "    let list<signed> a ← [1, 2, 3]\n    let list<signed> b ← own a\n    print b.length()";
    assert_eq!(main_body(dead), [] as [Option<DiagnosticId>; 0]);
    let live = "    let list<signed> a ← [1, 2, 3]\n    let list<signed> b ← own a\n    print a.length()\n    print b.length()";
    assert_eq!(main_body(live), [Some(DiagnosticId::UnmarkedIntoOwn)]);
}

#[test]
fn an_element_read_of_a_live_source_after_bind_form_own_is_unmarked_into_own() {
    let live = "    let list<signed, size 4> a ← [1, 2]\n    let list<signed, size 4> b ← own a\n    print a[0]\n    print b[0]";
    assert_eq!(main_body(live), [Some(DiagnosticId::UnmarkedIntoOwn)]);
}

#[test]
fn never_call_keeps_consumption_only_if_the_error_recovers() {
    for (handler, expected) in [
        ("", vec![]),
        (
            "catch err { print err }",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
    ] {
        assert_eq!(
            func(&format!(
                "fn stop(own list<signed> values) → never ⇥ string {{ throw \"stop\" }}
             fn check(bool condition) → signed ⇥ string {{
                 mut list<signed> values ← [1]
                 if condition {{ stop(own values) }} {handler}
                 return values.length()
             }}",
            )),
            expected
        );
    }
}

#[test]
fn catch_joins_ownership_at_error_sites_before_reassignment() {
    for (body, catch_body, after, expected) in [
        (
            "risky()\n        eat(own a)\n        risky()\n        a ← [2]\n        risky()",
            "print a.length()",
            "",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "eat(own a)\n        risky()\n        a ← [2]",
            "print err",
            "print a.length()",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "eat(own a)\n        let _ parsed ← \"invalid\" ↦ signed\n        a ← [2]",
            "print a.length()",
            "",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "eat(own a)\n        a ← replacement()",
            "print a.length()",
            "",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "eat(own a)\n        throw \"stop\"",
            "a ← [2]",
            "print a.length()",
            vec![],
        ),
        (
            "do { eat(own a)\n            risky() } catch inner { print inner }\n        a ← [2]\n        risky()",
            "print a.length()",
            "",
            vec![],
        ),
        (
            "do { eat(own a)\n            risky() } catch inner { throw inner }\n        a ← [2]",
            "print a.length()",
            "",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "eat(own a)\n        let _ caught ← trap { risky_value() }\n        a ← [2]\n        risky()",
            "print a.length()",
            "",
            vec![],
        ),
        (
            "eat(own a)\n        print risky_value() ⊥ risky_value()\n        a ← [2]",
            "print a.length()",
            "",
            vec![Some(DiagnosticId::UseAfterOwn)],
        ),
        (
            "risky()\n        eat(own a)\n        a ← [2]\n        risky()",
            "print a.length()",
            "print a.length()",
            vec![],
        ),
        (
            "risky()\n        eat(own a)",
            "print a.length()",
            "",
            vec![],
        ),
    ] {
        assert_eq!(
            func(&format!(
                "fn risky() → void ⇥ string {{ throw \"stop\" }}
                 fn replacement() → list<signed> ⇥ string {{ throw \"stop\" }}
                 fn risky_value() → signed ⇥ string {{ throw \"stop\" }}
                 fn check() → void {{
                     {LOCAL}
                     do {{
                         {body}
                     }} catch err {{
                         {catch_body}
                     }}
                     {after}
                 }}",
            )),
            expected,
            "protected body: {body}; catch: {catch_body}; continuation: {after}",
        );
    }
}

#[test]
fn catch_keeps_exclusive_moves_from_failable_method_arguments() {
    assert_eq!(
        func(
            "class Receiver {
                 fn risky(own list<signed> moved) → void ⇥ string {
                     eat(own moved)
                     throw \"stop\"
                 }
             }
             fn check(own list<signed> values) → void {
                 let Receiver receiver ← Receiver {}
                 do {
                     receiver.risky(own values)
                     values ← [2]
                 } catch err {
                     print values.length()
                 }
             }",
        ),
        [Some(DiagnosticId::SemanticUseAfterMove050)],
    );
}

#[test]
fn catch_preserves_the_exclusive_move_site_across_loop_iterations() {
    assert_eq!(
        func(
            "fn risky() → void ⇥ string { throw \"stop\" }
             fn check(own list<signed> values, bool again) → void {
                 for ∞ while again {
                     do {
                         eat(own values)
                         risky()
                         values ← [2]
                     } catch err {
                         print err
                     }
                 }
             }",
        ),
        [Some(DiagnosticId::MovedInLoop)],
    );
}

#[test]
fn mut_param_rebind_from_wrapper_field_inside_do_catch_is_not_self_conflict() {
    assert_eq!(
        func(
            "class Inner {
                 mut list<signed> xs
             }
             class Wrapper {
                 mut Inner kv
             }
             fn work(mut Wrapper w) → signed ⇥ string {
                 w.kv.xs.append(1)
                 return w.kv.xs.length()
             }
             fn wrap_and_restore(mut Inner sess) → signed ⇥ string {
                 mut Wrapper hs ← Wrapper { kv = sess }
                 do {
                     let signed n ← work(mut hs)
                     sess ← hs.kv
                     return n
                 } catch err {
                     sess ← hs.kv
                     throw err
                 }
             }",
        ),
        [] as [Option<DiagnosticId>; 0],
    );
}
