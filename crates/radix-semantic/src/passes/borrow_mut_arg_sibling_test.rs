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
class Store { mut Box<int> item }
fn apply(mut Store s, Box<int> other) → void {
    s.item.value ← other.value
}
"#;

#[test]
fn applied_class_field_construction_rejects_child() {
    let functions = format!(
        "{APPLIED_BOX}\nfn resolve(Box<int> child) → Store {{\n    mut Store s ← Store {{ item = child }}\n    apply(mut s, child)\n    return s\n}}\n"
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
        "{APPLIED_BOX}\nfn resolve(Box<int> child) → Store {{\n    mut Store s ← Store {{ item = Box {{ value = 0 }} }}\n    s.item ← child\n    apply(mut s, child)\n    return s\n}}\n"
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
        "{APPLIED_BOX}\nfn resolve(Box<int> child) → Store {{\n    mut Store s ← Store {{ item = child }}\n    apply(mut s, Box {{ value = 2 }})\n    return s\n}}\n"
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

fn update(mut State st, string raw) → int {
    let string ss ← "§"(raw)
    st.speech_state ← ss
    return ss.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut State st ← State {}\n    let int n ← update(mut st, \"ready\")\n    print n",
    ));
}

#[test]
fn mut_string_param_rebind_keeps_rhs_readable() {
    let functions = r#"
fn replace(mut string dst, string src) → int {
    dst ← src
    return src.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut string out ← \"\"\n    let int n ← replace(mut out, \"hello\")\n    print n",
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

fn update(mut State st) → int {
    mut list<string> next ← ["a"]
    st.recent ← next
    let int len ← st.recent.length()
    let Cfg cfg ← Cfg {}
    st.config ← cfg
    touch(mut st)
    return len + cfg.hk.length()
}
"#;
    assert_clean(&program(
        functions,
        "    mut State st ← State {}\n    let int n ← update(mut st)\n    print n",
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
    mut int ticks = 0
}

class Msg {
    mut State st = State {}
}

fn bump(mut State st) → void {
    st.ticks ← st.ticks + 1
}

fn handle(mut Msg msg) → int {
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
        "    mut Msg msg ← Msg { st ← State { config ← Cfg {} } }\n    let int n ← handle(mut msg)\n    print n",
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
    mut int ticks = 0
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
