//! A `mut` record argument must not leak its borrow onto independent sibling
//! arguments. Field provenance is recorded only for fields whose
//! declared type shares storage (aliasing containers and tensors): a
//! copy-typed field stores a fresh value, so its row names no outside place
//! and a whole-record borrow cannot reach unrelated bindings. Genuine uses of
//! the borrowed record, and provenance through aliasing fields, still report
//! `E1534` with the borrowed root's name.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::{DiagnosticId, parse_arg_value};

const USE_WHILE_MUTABLY_BORROWED: DiagnosticId = DiagnosticId::UseWhileMutablyBorrowed;

const CONFIG_PRELUDE: &str = r#"
class GlobalConfig {
    mut string api_url = "https://api.airmada.ai"
    mut string token = ""
}

fn apply_overrides(mut GlobalConfig cfg, string url_override, string tok_override) → void {
    if url_override.trim() ≢ "" then cfg.api_url ← url_override.trim()
    if tok_override.trim() ≢ "" then cfg.token ← tok_override.trim()
}
"#;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn error_diagnostics(source: &str) -> Vec<crate::SemanticError> {
    analyze_en(source)
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .cloned()
        .collect()
}

fn use_while_borrowed_diagnostics(source: &str) -> Vec<crate::SemanticError> {
    error_diagnostics(source)
        .into_iter()
        .filter(|diagnostic| diagnostic.diagnostic_id == Some(USE_WHILE_MUTABLY_BORROWED))
        .collect()
}

fn assert_clean(source: &str) {
    let found = error_diagnostics(source);
    assert!(
        found.is_empty(),
        "expected no error diagnostics, got: {found:?}"
    );
}

fn assert_borrowed_name(source: &str, expected_name: &str) {
    let found = use_while_borrowed_diagnostics(source);
    assert!(
        !found.is_empty(),
        "expected E1534 UseWhileMutablyBorrowed naming `{expected_name}`, got no such diagnostic; all errors: {:?}",
        error_diagnostics(source)
    );
    let named = found.iter().any(|diagnostic| {
        parse_arg_value(&diagnostic.args, "name").as_deref() == Some(expected_name)
    });
    assert!(
        named,
        "expected E1534 naming `{expected_name}`, got: {found:?}"
    );
}

fn assert_borrowed_span(source: &str, span_text: &str) {
    let found = use_while_borrowed_diagnostics(source);
    let hit = found.iter().any(|diagnostic| {
        let start = diagnostic.span.start as usize;
        let end = diagnostic.span.end as usize;
        source.get(start..end) == Some(span_text)
    });
    assert!(hit, "expected E1534 spanning `{span_text}`, got: {found:?}");
}

fn program(functions: &str, body: &str) -> String {
    format!("{functions}\nmain {{\n{body}\n}}\n")
}

// =============================================================================
// Accepted: independent siblings beside a `mut` record argument
// =============================================================================

#[test]
fn issue_repro_without_field_provenance_is_accepted() {
    assert_clean(&program(
        &format!(
            "{CONFIG_PRELUDE}\nfn resolve_config(string flag_url, string flag_token) → GlobalConfig {{\n    mut GlobalConfig cfg ← GlobalConfig {{}}\n    apply_overrides(mut cfg, flag_url, flag_token)\n    return cfg\n}}\n"
        ),
        "    let GlobalConfig c ← resolve_config(\"u\", \"t\")\n    print c.api_url",
    ));
}

#[test]
fn copy_typed_field_write_keeps_sibling_arguments_accepted() {
    // `cfg.api_url ← file_url` stores a fresh string copy: the row must not
    // tie `cfg`'s storage to `file_url`, so reading `flag_url` beside
    // `mut cfg` stays legal.
    assert_clean(&program(
        &format!(
            "{CONFIG_PRELUDE}\nfn resolve_config(string flag_url, string flag_token, string file_url) → GlobalConfig {{\n    mut GlobalConfig cfg ← GlobalConfig {{}}\n    cfg.api_url ← file_url\n    apply_overrides(mut cfg, flag_url, flag_token)\n    return cfg\n}}\n"
        ),
        "    let GlobalConfig c ← resolve_config(\"u\", \"t\", \"f\")\n    print c.api_url",
    ));
}

#[test]
fn copy_typed_field_construction_binding_keeps_sibling_arguments_accepted() {
    assert_clean(&program(
        &format!(
            "{CONFIG_PRELUDE}\nfn resolve_config(string flag_url, string flag_token, string file_url) → GlobalConfig {{\n    mut GlobalConfig cfg ← GlobalConfig {{ api_url ← file_url }}\n    apply_overrides(mut cfg, flag_url, flag_token)\n    return cfg\n}}\n"
        ),
        "    let GlobalConfig c ← resolve_config(\"u\", \"t\", \"f\")\n    print c.api_url",
    ));
}

#[test]
fn sibling_arguments_after_mut_argument_order_independent_accepted() {
    // Field write from one parameter, `mut cfg` last: the sibling reads run
    // before the borrow is acquired and stay legal.
    assert_clean(&program(
        &format!(
            "{CONFIG_PRELUDE}\nfn apply_last(string url_override, string tok_override, mut GlobalConfig cfg) → void {{\n    cfg.api_url ← url_override\n    cfg.token ← tok_override\n}}\nfn resolve_config(string flag_url, string flag_token, string file_url) → GlobalConfig {{\n    mut GlobalConfig cfg ← GlobalConfig {{}}\n    cfg.api_url ← file_url\n    apply_last(flag_url, flag_token, mut cfg)\n    return cfg\n}}\n"
        ),
        "    let GlobalConfig c ← resolve_config(\"u\", \"t\", \"f\")\n    print c.api_url",
    ));
}

// =============================================================================
// Rejected: a genuine use of the mutably borrowed record still reports E1534
// =============================================================================

#[test]
fn nested_literal_copy_typed_field_keeps_sibling_arguments_accepted() {
    // The nested literal's own fields resolve against the nested record: a
    // copy-typed field two levels deep stays fresh beside `mut outer`.
    let functions = r#"
class Inner {
    mut string name = ""
}

class Outer {
    mut Inner inner
}

fn apply(mut Outer outer, string tag) → void {
    outer.inner.name ← tag
}

fn resolve(string flag_url, string file_url) → Outer {
    mut Outer outer ← Outer { inner ← Inner { name ← file_url } }
    apply(mut outer, flag_url)
    return outer
}
"#;
    assert_clean(&program(
        functions,
        "    let Outer o ← resolve(\"u\", \"f\")\n    print o.inner.name",
    ));
}

#[test]
fn nested_literal_aliasing_field_still_conflicts_with_sibling_read() {
    let functions = r#"
class Inner {
    mut list<string> items = []
}

class Outer {
    mut Inner inner
}

fn apply(mut Outer outer, list<string> tags) → void {
    outer.inner.items.extend(tags)
}

fn resolve(list<string> base_items, list<string> extra) → Outer {
    mut Outer outer ← Outer { inner ← Inner { items ← base_items } }
    apply(mut outer, extra)
    return outer
}
"#;
    assert_borrowed_name(
        &program(
            functions,
            "    let Outer o ← resolve([], [\"t\"])\n    print o.inner.items.length()",
        ),
        "outer",
    );
}

#[test]
fn reading_borrowed_record_in_same_call_is_rejected() {
    assert_borrowed_name(
        &program(
            &format!(
                "{CONFIG_PRELUDE}\nfn resolve_config(string flag_url) → GlobalConfig {{\n    mut GlobalConfig cfg ← GlobalConfig {{}}\n    apply_overrides(mut cfg, cfg.api_url, \"t\")\n    return cfg\n}}\n"
            ),
            "    let GlobalConfig c ← resolve_config(\"u\")\n    print c.api_url",
        ),
        "cfg",
    );
}

#[test]
fn aliasing_field_provenance_still_conflicts_with_sibling_read() {
    // A `list` field shares the source's storage, so the whole-record borrow
    // covers it; reading a distinct non-exclusive parameter that may name the
    // same caller storage still reports E1534.
    let functions = r#"
class Store {
    mut list<string> items = []
}

fn apply(mut Store s, list<string> tags) → void {
    s.items.extend(tags)
}

fn resolve(list<string> base_items, list<string> extra) → Store {
    mut Store s ← Store {}
    s.items ← base_items
    apply(mut s, extra)
    return s
}
"#;
    assert_borrowed_name(
        &program(
            functions,
            "    let Store s ← resolve([], [\"t\"])\n    print s.items.length()",
        ),
        "s",
    );
}

const APPLIED_BOX: &str = r#"
class Box<T> { mut T value }
class Store { mut Box<signed> item }
fn apply(mut Store s, Box<signed> other) → void {
    s.item.value ← other.value
}
"#;

#[test]
fn applied_class_field_construction_rejects_child() {
    let functions = format!(
        "{APPLIED_BOX}\nfn resolve(Box<signed> child) → Store {{\n    mut Store s ← Store {{ item = child }}\n    apply(mut s, child)\n    return s\n}}\n"
    );
    let source = program(
        &functions,
        "    let Store s ← resolve(Box { value = 1 })\n    print s.item.value",
    );
    assert_borrowed_span(&source, "child");
}

#[test]
fn applied_class_field_write_rejects_child() {
    let functions = format!(
        "{APPLIED_BOX}\nfn resolve(Box<signed> child) → Store {{\n    mut Store s ← Store {{ item = Box {{ value = 0 }} }}\n    s.item ← child\n    apply(mut s, child)\n    return s\n}}\n"
    );
    let source = program(
        &functions,
        "    let Store s ← resolve(Box { value = 1 })\n    print s.item.value",
    );
    assert_borrowed_span(&source, "child");
}

#[test]
fn fresh_applied_class_beside_mut_record_is_accepted() {
    let functions = format!(
        "{APPLIED_BOX}\nfn resolve(Box<signed> child) → Store {{\n    mut Store s ← Store {{ item = child }}\n    apply(mut s, Box {{ value = 2 }})\n    return s\n}}\n"
    );
    assert_clean(&program(
        &functions,
        "    let Store s ← resolve(Box { value = 1 })\n    print s.item.value",
    ));
}

fn assert_borrowed_at(source: &str, needle: &str) {
    let found = use_while_borrowed_diagnostics(source);
    assert!(
        !found.is_empty(),
        "expected E1534 at `{needle}`, got no such diagnostic; all errors: {:?}",
        error_diagnostics(source)
    );
    let named = found.iter().any(|diagnostic| {
        let start = diagnostic.span.start as usize;
        let end = diagnostic.span.end as usize;
        source.get(start..end) == Some(needle)
    });
    assert!(named, "expected E1534 spanning `{needle}`, got: {found:?}");
}

// A generic field instantiated with `list<string>` keeps the stored list.
// The same field instantiated with `string` stores a fresh copy.

#[test]
fn generic_list_field_construction_conflicts_with_sibling_read() {
    let functions = r#"
class Store<T> {
    mut T items
}

fn apply(mut Store<list<string>> s, list<string> tags) → void {
    s.items.extend(tags)
}

fn resolve(list<string> base_items) → Store<list<string>> {
    mut Store<list<string>> s ← Store { items ← base_items }
    apply(mut s, base_items)
    return s
}
"#;
    assert_borrowed_at(
        &program(
            functions,
            "    let Store<list<string>> s ← resolve([\"t\"])\n    print s.items.length()",
        ),
        "base_items",
    );
}

#[test]
fn generic_list_field_write_conflicts_with_sibling_read() {
    let functions = r#"
class Store<T> {
    mut T items
}

fn apply(mut Store<list<string>> s, list<string> tags) → void {
    s.items.extend(tags)
}

fn resolve(list<string> base_items) → Store<list<string>> {
    mut Store<list<string>> s ← Store { items ← [] }
    s.items ← base_items
    apply(mut s, base_items)
    return s
}
"#;
    assert_borrowed_at(
        &program(
            functions,
            "    let Store<list<string>> s ← resolve([\"t\"])\n    print s.items.length()",
        ),
        "base_items",
    );
}

#[test]
fn unresolved_type_parameter_field_keeps_the_source() {
    // Inside the generic body `T` is not a proven copy, so the field row
    // keeps `base_items` and the sibling read is rejected.
    let functions = r#"
class Store<T> {
    mut T items
}

fn apply<T>(mut Store<T> s, T tags) → void {
    s.items ← tags
}

fn resolve<T>(T base_items) → Store<T> {
    mut Store<T> s ← Store { items ← base_items }
    apply(mut s, base_items)
    return s
}
"#;
    assert_borrowed_at(
        &program(
            functions,
            "    let Store<list<string>> s ← resolve([\"t\"])\n    print s.items.length()",
        ),
        "base_items",
    );
}

#[test]
fn generic_string_field_stores_a_fresh_copy() {
    let functions = r#"
class Store<T> {
    mut T item
}

fn apply(mut Store<string> s, string tag) → void {
    s.item ← tag
}

fn resolve(string base_items) → Store<string> {
    mut Store<string> s ← Store { item ← base_items }
    apply(mut s, base_items)
    return s
}
"#;
    assert_clean(&program(
        functions,
        "    let Store<string> s ← resolve(\"t\")\n    print s.item",
    ));
}

// =============================================================================
// Field writes into a `mut` parameter do not leak a block-long mutable borrow
// =============================================================================

#[test]
fn mut_param_string_field_store_keeps_rhs_readable() {
    let functions = r#"
class State {
    mut string speech_state = ""
}

fn update(mut State st, string raw) → signed {
    let string ss ← "§"(raw)
    st.speech_state ← ss
    return ss.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut State st ← State {}\n    let signed n ← update(mut st, \"ready\")\n    print n",
    ));
}

#[test]
fn mut_string_param_rebind_keeps_rhs_readable() {
    let functions = r#"
fn replace(mut string dst, string src) → signed {
    dst ← src
    return src.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut string out ← \"\"\n    let signed n ← replace(mut out, \"hello\")\n    print n",
    ));
}

#[test]
fn mut_param_list_and_class_field_stores_do_not_leak_block_borrows() {
    let functions = r#"
class Cfg {
    let string hk = "fn"
}

class State {
    mut Cfg ∪ none config = null
    mut list<string> recent = []
}

fn touch(mut State st) → void {
    st.recent.append("touched")
}

fn update(mut State st) → signed {
    mut list<string> next ← ["a"]
    st.recent ← next
    let signed len ← st.recent.length()
    let Cfg cfg ← Cfg {}
    st.config ← cfg
    touch(mut st)
    return len + cfg.hk.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut State st ← State {}\n    let signed n ← update(mut st)\n    print n",
    ));
}

#[test]
fn mut_param_aliasing_field_store_still_conflicts_when_passed_with_parent() {
    let functions = r#"
class State {
    mut list<string> recent = []
}

fn combine(mut State st, list<string> items) → void {
    st.recent.extend(items)
}

fn update(mut State st) → void {
    mut list<string> next ← ["a"]
    st.recent ← next
    combine(mut st, next)
}
"#;
    assert_borrowed_name(
        &program(functions, "    mut State st ← State {}\n    update(mut st)"),
        "next",
    );
}

// =============================================================================
// Chained local aliases do not self-conflict inside a single `mut` argument
// =============================================================================

#[test]
fn chained_local_aliases_do_not_self_conflict_on_mut_call() {
    let functions = r#"
class HotkeySpec {
    let string name = "fn"
}

class Cfg {
    let HotkeySpec hk = HotkeySpec {}
}

class State {
    mut Cfg ∪ none config = null
    mut signed ticks = 0
}

class Msg {
    mut State st = State {}
}

fn bump(mut State st) → void {
    st.ticks ← st.ticks + 1
}

fn handle(mut Msg msg) → signed {
    let Cfg ∪ none c ← msg.st.config
    if c ≡ null {
        return 0
    }
    let HotkeySpec spec ← c.hk
    bump(mut msg.st)
    return spec.name.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut Msg msg ← Msg { st ← State { config ← Cfg {} } }\n    let signed n ← handle(mut msg)\n    print n",
    ));
}

#[test]
fn chained_local_alias_still_conflicts_as_sibling_arg_beside_mut_parent() {
    let functions = r#"
class HotkeySpec {
    let string name = "fn"
}

class Cfg {
    let HotkeySpec hk = HotkeySpec {}
}

class State {
    mut Cfg ∪ none config = null
    mut signed ticks = 0
}

class Msg {
    mut State st = State {}
}

fn bump_with(mut State st, HotkeySpec spec) → void {
    st.ticks ← st.ticks + spec.name.length()
}

fn handle(mut Msg msg) → void {
    let Cfg ∪ none c ← msg.st.config
    if c ≡ null {
        return
    }
    let HotkeySpec spec ← c.hk
    bump_with(mut msg.st, spec)
}
"#;
    assert_borrowed_name(
        &program(
            functions,
            "    mut Msg msg ← Msg { st ← State { config ← Cfg {} } }\n    handle(mut msg)",
        ),
        "spec",
    );
}

// =============================================================================
// Field-disjoint borrows on class fields (#70)
// =============================================================================

#[test]
fn sibling_scalar_fields_allow_mut_and_unmarked_read_in_one_call() {
    let functions = r#"
class TwoInts {
    mut signed a = 0
    mut signed b = 1
}

fn bump(mut signed a, signed b) → void {
    a ← a + b
}

fn run(mut TwoInts t) → void {
    bump(mut t.a, t.b)
}
"#;
    assert_clean(&program(
        functions,
        "    mut TwoInts t ← TwoInts {}\n    run(mut t)\n    print t.a",
    ));
}

#[test]
fn sibling_aliasing_class_fields_are_disjoint_on_mut_param_and_literal_local() {
    let functions = r#"
class Alerter {
    mut signed count = 0
}

class State {
    mut Alerter alerter = Alerter {}
    mut list<string> history = []
    mut list<string> left = []
    mut list<string> right = []
}

fn check_alert(mut Alerter a, list<string> h) → void {
    a.count ← h.length()
}

fn check_alert_ref(ref list<string> h, mut Alerter a) → void {
    a.count ← h.length()
}

fn bump_with_len(mut Alerter a, signed n) → void {
    a.count ← a.count + n
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn swap_lists(mut list<string> a, mut list<string> b) → void {
    a.append("x")
    b.append("y")
}

fn run(mut State st) → void {
    check_alert(mut st.alerter, st.history)
    check_alert_ref(st.history, mut st.alerter)
    bump_with_len(mut st.alerter, st.history.length())
    merge(mut st.left, st.right)
    swap_lists(mut st.left, mut st.right)
}

fn run_local() → signed {
    mut State st ← State { alerter ← Alerter {}, history ← ["a"], left ← [], right ← ["b"] }
    check_alert(mut st.alerter, st.history)
    merge(mut st.left, st.right)
    mut State def ← State {}
    check_alert(mut def.alerter, def.history)
    return st.alerter.count + st.left.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut State st ← State {}\n    run(mut st)\n    print run_local()",
    ));
}

#[test]
fn chained_local_alias_of_sibling_field_stays_disjoint_from_mut_sibling() {
    let functions = r#"
class HotkeySpec {
    let string name = "fn"
}

class Cfg {
    let HotkeySpec hk = HotkeySpec {}
}

class Tracker {
    mut signed count = 0
}

class State {
    mut Cfg ∪ none config = null
    mut Tracker tracker = Tracker {}
}

class Msg {
    mut State st = State {}
}

fn tracker_handle(mut Tracker t, HotkeySpec spec) → void {
    t.count ← spec.name.length()
}

fn handle(mut Msg msg) → signed {
    let Cfg ∪ none c ← msg.st.config
    if c ≡ null {
        return 0
    }
    let HotkeySpec spec ← c.hk
    tracker_handle(mut msg.st.tracker, spec)
    return msg.st.tracker.count
}
"#;
    assert_clean(&program(
        functions,
        "    mut Msg msg ← Msg { st ← State { config ← Cfg {} } }\n    print handle(mut msg)",
    ));
}

#[test]
fn writing_sibling_field_while_mut_local_borrows_disjoint_field_is_accepted() {
    let functions = r#"
class Pair {
    mut list<signed> a = []
    mut list<signed> b = []
}

fn run(mut Pair p) → signed {
    mut mut list<signed> ax ← p.a
    p.b.append(1)
    ax.append(2)
    return p.a.length() + p.b.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut Pair p ← Pair {}\n    print run(mut p)",
    ));
}

#[test]
fn same_field_mut_and_read_still_conflicts() {
    let functions = r#"
class State {
    mut list<string> history = []
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn bad(mut State st) → void {
    merge(mut st.history, st.history)
}
"#;
    assert_borrowed_name(
        &program(functions, "    mut State st ← State {}\n    bad(mut st)"),
        "st",
    );
}

#[test]
fn aliased_sibling_list_fields_in_literal_or_field_write_still_conflict() {
    let literal_fn = r#"
class Pair {
    mut list<string> a = []
    mut list<string> b = []
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn bad_literal() → void {
    mut list<string> xs ← ["a"]
    mut Pair p ← Pair { a ← xs, b ← xs }
    merge(mut p.a, p.b)
}
"#;
    assert_borrowed_name(&program(literal_fn, "    bad_literal()"), "p");

    let write_fn = r#"
class Pair {
    mut list<string> a = []
    mut list<string> b = []
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn bad_write(mut Pair p) → void {
    p.a ← p.b
    merge(mut p.a, p.b)
}
"#;
    assert_borrowed_name(
        &program(write_fn, "    mut Pair p ← Pair {}\n    bad_write(mut p)"),
        "p",
    );
}

#[test]
fn opaque_call_result_record_sibling_fields_stay_conservative() {
    let functions = r#"
class Pair {
    mut list<string> a = []
    mut list<string> b = []
}

fn mk(list<string> a, list<string> b) → Pair {
    return Pair { a ← a, b ← b }
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn bad() → void {
    mut list<string> xs ← ["a"]
    mut Pair p ← mk(xs, xs)
    merge(mut p.a, p.b)
}
"#;
    assert_borrowed_name(&program(functions, "    bad()"), "p");
}

#[test]
fn external_mut_arg_and_disjoint_vs_aliased_field_read() {
    let functions = r#"
class State {
    mut list<string> a = []
    mut list<string> b = []
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn ok() → void {
    mut list<string> xs ← ["x"]
    mut list<string> ys ← ["y"]
    mut State st ← State { a ← xs, b ← ys }
    merge(mut xs, st.b)
}
"#;
    assert_clean(&program(functions, "    ok()"));

    let bad_fn = r#"
class State {
    mut list<string> a = []
    mut list<string> b = []
}

fn merge(mut list<string> dst, list<string> src) → void {
    dst.extend(src)
}

fn bad() → void {
    mut list<string> xs ← ["x"]
    mut list<string> ys ← ["y"]
    mut State st ← State { a ← xs, b ← ys }
    merge(mut xs, st.a)
}
"#;
    assert_borrowed_name(&program(bad_fn, "    bad()"), "xs");
}
