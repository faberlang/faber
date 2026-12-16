//! Source names are decoration: renaming every parameter and local binding of
//! a package leaves the printed Metal and NVPTX device source, and the program's
//! buffer partition, unchanged.
//!
//! Each package is lowered once as shipped and once from a scratch copy whose
//! every parameter and local declaration — a `size` generic, a kernel or
//! function parameter, a `let`/`mut` local, a loop coordinate and binder, a
//! tuple-extraction element, the `main` argument binding — carries its own
//! distinctive `nomen_alpha_<n>` spelling, with every bound use rewritten to
//! the declaration it resolves to. The rewrite is binding-resolved, not
//! spelling-resolved: declarations that share a spelling (`src` and `dst`
//! across three kernels, `i` across ten loops) part ways, so device text that
//! echoed a source name, or a buffer partition that joined by name, would
//! differ from the shipped package's and fail the test. The comment-stripped
//! printed text of the two copies must be byte-equal, neither may carry a
//! fresh spelling, and both must carry the same entry-and-slot buffer
//! partition. `corpus/device/training-adjoint` and the inline V-01 package
//! cover a generated backward companion and a recognized training step; no
//! source package yields training facts, so the V-01 package is written here
//! and its facts are asserted present before and after the rewrite.

use super::kir_print_test_support::{
    device_program_build_options, printed_device_text, strip_comments,
};
use crate::test_support::with_lowered_package_mir;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The distinctive fresh spellings the rewriter hands to declarations.
const FRESH_PREFIX: &str = "nomen_alpha";

/// The corpus package directory `relative` under `corpus/`.
fn corpus_package(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus")
        .join(relative)
}

/// The `src/main.fab` source of a corpus package.
fn read_source(package: &Path) -> String {
    std::fs::read_to_string(package.join("src/main.fab")).expect("the package source")
}

/// A scratch copy of a package whose source text is rewritten.
struct ScratchPackage {
    root: PathBuf,
}

impl ScratchPackage {
    /// A package directory holding `manifest` and `source` under `src/main.fab`.
    fn new(tag: &str, manifest: &str, source: String) -> Self {
        let root =
            std::env::temp_dir().join(format!("rename-invariance-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).expect("scratch dirs");
        std::fs::write(root.join("faber.toml"), manifest).expect("manifest");
        std::fs::write(root.join("src/main.fab"), source).expect("scratch source");
        Self { root }
    }

    /// A scratch copy of `relative` whose source text is `source`.
    fn rewritten(tag: &str, relative: &str, source: String) -> Self {
        let manifest =
            std::fs::read_to_string(corpus_package(relative).join("faber.toml")).expect("manifest");
        let tag = format!("{}-{tag}", relative.replace('/', "-"));
        Self::new(&tag, &manifest, source)
    }
}

impl Drop for ScratchPackage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn is_identifier_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

fn is_identifier_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

/// One scope of bindings: source spelling → fresh spelling.
type Scope = BTreeMap<String, String>;

/// The region of Faber syntax the scan is inside.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Statement bodies and expressions: identifiers resolve in `scopes`.
    Stmt,
    /// A `kernel`/`fn` head: the entry name, generics, parameters and
    /// signature up to its `{`; generics and parameters declare into `pending`.
    Fn,
    /// A `main` head: the optional `args` binding and signature up to `{`.
    Main,
    /// A `for` head: the iterated source and clauses resolve in `scopes`, the
    /// `at […]` coordinates and the trailing binder declare into `pending`.
    For,
    /// A `let`/`mut` head up to its initializer arrow: the trailing
    /// depth-zero identifier is the declared name; a leading `[` opens a
    /// tuple-extraction pattern whose identifiers all declare.
    Let,
}

/// Rewrites a Faber source so every parameter and local declaration carries a
/// distinctive `nomen_alpha_<n>` spelling and every bound use is rewritten to
/// the declaration it resolves to.
///
/// The scan tracks a stack of scopes — one per kernel, function, `main` or
/// loop body — and classifies each identifier by its syntactic position:
/// declaration slots (a `size` generic, the trailing identifier of a parameter
/// or `let`/`mut` head, the coordinates and binder of a `for` head, the
/// elements of a tuple-extraction pattern, the binding after `main args`)
/// declare a fresh spelling, an identifier after `.` is a member or method
/// name, and every other identifier resolves innermost-scope-first and is
/// rewritten when it is bound. Entry names, type names and keywords resolve to
/// nothing and pass through, which is also what keeps a parameter spelled like
/// a keyword (`kernel`, `device`) renamed at its uses while the keyword that
/// opens a declaration is left alone. A `let`/`mut` name is held back until
/// its statement ends, so an initializer still resolves the bindings that were
/// in scope before the declaration shadowed them.
struct BindingRewriter {
    /// The source as characters, with the scan position.
    source: Vec<char>,
    index: usize,
    /// The rewritten source.
    out: String,
    /// Active scopes, innermost last.
    scopes: Vec<Scope>,
    /// Declarations of the scope the current head's `{` will push.
    pending: Scope,
    /// `let`/`mut` declarations held back until their statement ends.
    deferred: Vec<(String, String)>,
    /// `(source spelling, fresh spelling)` per declaration, in order.
    declared: Vec<(String, String)>,
    /// Nesting depths of `(…)`, `[…]` and `<…>`.
    paren: usize,
    bracket: usize,
    angle: usize,
    mode: Mode,
    /// The `kernel`/`fn` entry name has not been read yet.
    fn_name: bool,
    /// Inside the generic list that follows the entry name.
    fn_generics: bool,
    /// Inside the parameter list.
    fn_params: bool,
    /// The parameter list has been seen; generics only precede it.
    fn_saw_params: bool,
    /// A `size` marker in the generic list: the next identifier declares.
    expect_size_name: bool,
    /// The `main` head has read no identifier yet.
    main_first: bool,
    /// The `args` keyword was seen: the next identifier declares.
    expect_main_name: bool,
    /// Inside the `at […]` coordinate list of a `for` head.
    for_coordinates: bool,
    /// A `let`/`mut` binder was seen in a `for` head: the next token declares.
    for_binder: bool,
    /// The `let`/`mut` head has read no token yet.
    let_first: bool,
    /// The `let`/`mut` head opened with `[`: its identifiers declare.
    let_pattern: bool,
    /// The depth-zero identifier a `let`/`mut` head declares: where in `out`
    /// it was written, what was written, and its source spelling.
    candidate: Option<(usize, String, String)>,
    /// The next significant token starts a statement.
    statement_start: bool,
    /// The previous significant token was `.`: an identifier now is a member
    /// or method name, never a binding use.
    after_dot: bool,
}

impl BindingRewriter {
    fn new(source: &str) -> Self {
        Self {
            source: source.chars().collect(),
            index: 0,
            out: String::with_capacity(source.len()),
            scopes: Vec::new(),
            pending: Scope::default(),
            deferred: Vec::new(),
            declared: Vec::new(),
            paren: 0,
            bracket: 0,
            angle: 0,
            mode: Mode::Stmt,
            fn_name: false,
            fn_generics: false,
            fn_params: false,
            fn_saw_params: false,
            expect_size_name: false,
            main_first: false,
            expect_main_name: false,
            for_coordinates: false,
            for_binder: false,
            let_first: false,
            let_pattern: false,
            candidate: None,
            statement_start: true,
            after_dot: false,
        }
    }

    /// The next significant character, past whitespace and comments.
    fn peek_significant(&self) -> Option<char> {
        let mut index = self.index;
        while let Some(&ch) = self.source.get(index) {
            if ch.is_whitespace() {
                index += 1;
            } else if ch == '#' {
                while self.source.get(index).is_some_and(|&ch| ch != '\n') {
                    index += 1;
                }
            } else {
                return Some(ch);
            }
        }
        None
    }

    /// Whether the scan sits at no bracket, parenthesis or angle nesting.
    fn depths_zero(&self) -> bool {
        self.paren == 0 && self.bracket == 0 && self.angle == 0
    }

    /// The fresh spelling for one more declaration of `spelling`.
    fn fresh(&mut self, spelling: &str) -> String {
        let fresh = format!("{FRESH_PREFIX}_{}", self.declared.len() + 1);
        self.declared.push((spelling.to_owned(), fresh.clone()));
        fresh
    }

    /// Declare `spelling` in the scope the current head's `{` will push.
    fn declare_pending(&mut self, spelling: &str) -> String {
        let fresh = self.fresh(spelling);
        self.pending.insert(spelling.to_owned(), fresh.clone());
        fresh
    }

    /// Declare `spelling` in the innermost active scope when its statement ends.
    fn declare_deferred(&mut self, spelling: &str) -> String {
        let fresh = self.fresh(spelling);
        self.deferred.push((spelling.to_owned(), fresh.clone()));
        fresh
    }

    /// The fresh spelling `spelling` is bound to, innermost scope first;
    /// `pending` is the innermost scope inside a `kernel`/`fn`/`main` head.
    fn resolve(&self, spelling: &str, include_pending: bool) -> Option<String> {
        if include_pending {
            if let Some(fresh) = self.pending.get(spelling) {
                return Some(fresh.clone());
            }
        }
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(spelling).cloned())
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.source.get(self.index).copied();
        if ch.is_some() {
            self.index += 1;
        }
        ch
    }

    /// A quoted string, copied through unchanged.
    fn copy_string(&mut self) {
        self.out.push('"');
        self.after_dot = false;
        let mut escaped = false;
        while let Some(ch) = self.next_char() {
            self.out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                break;
            }
        }
    }

    /// A `#` comment, copied through unchanged and left without its newline,
    /// so the newline still ends the statement it trails.
    fn copy_comment(&mut self) {
        self.out.push('#');
        while let Some(&ch) = self.source.get(self.index) {
            if ch == '\n' {
                break;
            }
            self.out.push(ch);
            self.index += 1;
        }
    }

    /// A declaration keyword at a statement start opens the matching head.
    fn enter_head(&mut self, keyword: &str) {
        self.out.push_str(keyword);
        debug_assert!(self.pending.is_empty(), "the previous head was closed");
        match keyword {
            "kernel" | "fn" => {
                self.mode = Mode::Fn;
                self.fn_name = true;
            }
            "main" => {
                self.mode = Mode::Main;
                self.main_first = true;
            }
            "let" | "mut" => {
                self.mode = Mode::Let;
                self.let_first = true;
            }
            "for" => {
                self.mode = Mode::For;
            }
            _ => unreachable!("the declaration keyword set"),
        }
    }

    /// End a `let`/`mut` head: its trailing identifier becomes the declaration.
    fn finish_let_head(&mut self) {
        self.let_pattern = false;
        self.let_first = false;
        self.mode = Mode::Stmt;
        if let Some((position, written, spelling)) = self.candidate.take() {
            let fresh = self.declare_deferred(&spelling);
            self.out
                .replace_range(position..position + written.len(), &fresh);
        }
    }

    /// Move the held-back `let`/`mut` declarations into the innermost scope.
    fn flush_deferred(&mut self) {
        let deferred = std::mem::take(&mut self.deferred);
        if let Some(scope) = self.scopes.last_mut() {
            for (spelling, fresh) in deferred {
                scope.insert(spelling, fresh);
            }
        }
    }

    /// One identifier, classified by the mode and its position.
    fn identifier(&mut self, first: char, starts_statement: bool) {
        let mut spelling = String::from(first);
        while self
            .source
            .get(self.index)
            .copied()
            .is_some_and(is_identifier_continue)
        {
            spelling.push(self.source[self.index]);
            self.index += 1;
        }
        let position = self.out.len();
        let include_pending = matches!(self.mode, Mode::Fn | Mode::Main);
        let resolved = if self.after_dot {
            None
        } else {
            self.resolve(&spelling, include_pending)
        };
        self.after_dot = false;
        match self.mode {
            Mode::Stmt => {
                if starts_statement
                    && resolved.is_none()
                    && matches!(
                        spelling.as_str(),
                        "kernel" | "fn" | "main" | "let" | "mut" | "for"
                    )
                {
                    self.enter_head(&spelling);
                    return;
                }
                self.out.push_str(resolved.as_deref().unwrap_or(&spelling));
            }
            Mode::Fn => {
                if self.fn_name {
                    self.fn_name = false;
                    self.out.push_str(&spelling);
                } else if self.fn_generics && self.expect_size_name {
                    self.expect_size_name = false;
                    let fresh = self.declare_pending(&spelling);
                    self.out.push_str(&fresh);
                } else if self.fn_params
                    && self.paren == 1
                    && self.bracket == 0
                    && self.angle == 0
                    && matches!(self.peek_significant(), Some(',') | Some(')'))
                {
                    let fresh = self.declare_pending(&spelling);
                    self.out.push_str(&fresh);
                } else {
                    if self.fn_generics
                        && spelling == "size"
                        && self.peek_significant().is_some_and(is_identifier_start)
                    {
                        self.expect_size_name = true;
                    }
                    self.out.push_str(resolved.as_deref().unwrap_or(&spelling));
                }
            }
            Mode::Main => {
                if self.main_first {
                    self.main_first = false;
                    if spelling == "args"
                        && self.peek_significant().is_some_and(is_identifier_start)
                    {
                        self.out.push_str(&spelling);
                        self.expect_main_name = true;
                        return;
                    }
                }
                if self.expect_main_name {
                    self.expect_main_name = false;
                    let fresh = self.declare_pending(&spelling);
                    self.out.push_str(&fresh);
                } else {
                    self.out.push_str(resolved.as_deref().unwrap_or(&spelling));
                }
            }
            Mode::For => {
                if self.for_coordinates || self.for_binder {
                    self.for_binder = false;
                    let fresh = self.declare_pending(&spelling);
                    self.out.push_str(&fresh);
                } else if self.depths_zero()
                    && spelling == "at"
                    && self.peek_significant() == Some('[')
                {
                    self.out.push_str(&spelling);
                    self.for_coordinates = true;
                } else if self.depths_zero()
                    && resolved.is_none()
                    && matches!(spelling.as_str(), "let" | "mut")
                {
                    self.out.push_str(&spelling);
                    self.for_binder = true;
                } else {
                    self.out.push_str(resolved.as_deref().unwrap_or(&spelling));
                }
            }
            Mode::Let => {
                self.let_first = false;
                if self.let_pattern {
                    let fresh = self.declare_deferred(&spelling);
                    self.out.push_str(&fresh);
                } else if self.depths_zero() {
                    let written = resolved.unwrap_or_else(|| spelling.clone());
                    self.out.push_str(&written);
                    self.candidate = Some((position, written, spelling));
                } else {
                    self.out.push_str(resolved.as_deref().unwrap_or(&spelling));
                }
            }
        }
    }

    fn rewrite(mut self) -> (String, Vec<(String, String)>) {
        while let Some(ch) = self.next_char() {
            let starts_statement = self.statement_start;
            if !ch.is_whitespace() {
                self.statement_start = false;
            }
            match ch {
                ch if is_identifier_start(ch) => self.identifier(ch, starts_statement),
                '"' => self.copy_string(),
                '#' => self.copy_comment(),
                '\n' => {
                    self.out.push('\n');
                    if self.depths_zero() {
                        if self.mode == Mode::Let {
                            self.finish_let_head();
                        }
                        self.flush_deferred();
                        self.statement_start = true;
                    }
                }
                '(' => {
                    self.out.push('(');
                    self.paren += 1;
                    self.after_dot = false;
                    if self.mode == Mode::Fn && self.paren == 1 && !self.fn_saw_params {
                        self.fn_params = true;
                        self.fn_saw_params = true;
                    }
                }
                ')' => {
                    self.out.push(')');
                    self.paren = self.paren.saturating_sub(1);
                    self.after_dot = false;
                    if self.paren == 0 && self.mode == Mode::Fn {
                        self.fn_params = false;
                    }
                }
                '[' => {
                    self.out.push('[');
                    self.bracket += 1;
                    self.after_dot = false;
                    if self.mode == Mode::Let
                        && self.bracket == 1
                        && self.let_first
                        && self.paren == 0
                        && self.angle == 0
                    {
                        self.let_pattern = true;
                    }
                    if self.mode == Mode::For && self.for_binder {
                        self.for_coordinates = true;
                        self.for_binder = false;
                    }
                }
                ']' => {
                    self.out.push(']');
                    self.bracket = self.bracket.saturating_sub(1);
                    self.after_dot = false;
                    if self.bracket == 0 {
                        self.let_pattern = false;
                        self.for_coordinates = false;
                    }
                }
                '<' => {
                    self.out.push('<');
                    self.angle += 1;
                    self.after_dot = false;
                    if self.mode == Mode::Fn
                        && !self.fn_saw_params
                        && !self.fn_generics
                        && self.angle == 1
                        && self.paren == 0
                        && self.bracket == 0
                    {
                        self.fn_generics = true;
                    }
                }
                '>' => {
                    self.out.push('>');
                    self.angle = self.angle.saturating_sub(1);
                    self.after_dot = false;
                    if self.angle == 0 {
                        self.fn_generics = false;
                        self.expect_size_name = false;
                    }
                }
                '{' => {
                    self.out.push('{');
                    self.after_dot = false;
                    match self.mode {
                        Mode::Fn | Mode::Main | Mode::For if self.depths_zero() => {
                            let pending = std::mem::take(&mut self.pending);
                            self.scopes.push(pending);
                            self.mode = Mode::Stmt;
                            self.fn_name = false;
                            self.fn_generics = false;
                            self.fn_params = false;
                            self.fn_saw_params = false;
                            self.expect_size_name = false;
                            self.main_first = false;
                            self.expect_main_name = false;
                            self.for_coordinates = false;
                            self.for_binder = false;
                        }
                        _ => self.scopes.push(Scope::default()),
                    }
                    self.statement_start = true;
                }
                '}' => {
                    self.out.push('}');
                    self.after_dot = false;
                    self.scopes.pop();
                    self.statement_start = true;
                }
                '←' | '=' | '↤' | '↞' | '↢' => {
                    self.out.push(ch);
                    self.after_dot = false;
                    if self.mode == Mode::Let && self.depths_zero() {
                        self.finish_let_head();
                    }
                }
                _ => {
                    self.out.push(ch);
                    if !ch.is_whitespace() {
                        self.after_dot = ch == '.';
                    }
                }
            }
        }
        (self.out, self.declared)
    }
}

/// `source` with every parameter and local declaration rewritten to its own
/// `nomen_alpha_<n>` spelling and every bound use rewritten to match. Returns
/// the rewritten source and `(source spelling, fresh spelling)` per
/// declaration, in declaration order.
fn rename_bindings(source: &str) -> (String, Vec<(String, String)>) {
    assert!(
        !source.contains(FRESH_PREFIX),
        "the source has no fresh spelling"
    );
    BindingRewriter::new(source).rewrite()
}

#[test]
fn binding_rewrite_resolves_shadowing_and_sibling_scopes() {
    let source = "\
fn first(i32 value) → i32 {\n\
    let i32 value ← value\n\
    for exclusive 2 let i {\n\
        print value\n\
        print i\n\
        for exclusive 2 let i {\n\
            print i\n\
        }\n\
        print i\n\
    }\n\
    for exclusive 2 let i {\n\
        print i\n\
    }\n\
    return value\n\
}\n\
fn second(i32 value) → i32 {\n\
    return value\n\
}\n";
    let expected = "\
fn first(i32 nomen_alpha_1) → i32 {\n\
    let i32 nomen_alpha_2 ← nomen_alpha_1\n\
    for exclusive 2 let nomen_alpha_3 {\n\
        print nomen_alpha_2\n\
        print nomen_alpha_3\n\
        for exclusive 2 let nomen_alpha_4 {\n\
            print nomen_alpha_4\n\
        }\n\
        print nomen_alpha_3\n\
    }\n\
    for exclusive 2 let nomen_alpha_5 {\n\
        print nomen_alpha_5\n\
    }\n\
    return nomen_alpha_2\n\
}\n\
fn second(i32 nomen_alpha_6) → i32 {\n\
    return nomen_alpha_6\n\
}\n";
    let (rewritten, declared) = rename_bindings(source);
    assert_eq!(rewritten, expected);
    assert_inventory(&declared, 6, "shadowing and sibling scopes");
    assert_spellings(&declared, &[("value", 3), ("i", 3)]);
}

/// The buffer partition of a package's device program: each buffer as the set of
/// `(entry, slot)` positions bound to it, with every id and spelling erased.
fn buffer_partition(package: &Path) -> BTreeSet<BTreeSet<(String, usize)>> {
    let config = Config::default().with_target(CodegenTarget::MirClif);
    with_lowered_package_mir(&config, package, |lowered| {
        let (device, _, _, _) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &device_program_build_options(),
            None,
        )
        .unwrap_or_else(|diagnostics| panic!("{package:?} builds: {diagnostics:?}"))
        .unwrap_or_else(|| panic!("{package:?} has device kernels"));
        let mut groups: BTreeMap<u32, BTreeSet<(String, usize)>> = BTreeMap::new();
        for unit in &device.kernels {
            for (slot, resource) in unit.resources.iter().enumerate() {
                groups
                    .entry(resource.buffer.id.0)
                    .or_default()
                    .insert((unit.entry.clone(), slot));
            }
        }
        groups.into_values().collect()
    })
    .unwrap_or_else(|diagnostics| panic!("{package:?} lowers: {diagnostics:?}"))
}

/// The declared inventory: `expected` declarations, each with its own fresh
/// spelling, so no two bindings share a replacement.
fn assert_inventory(declared: &[(String, String)], expected: usize, context: &str) {
    assert_eq!(declared.len(), expected, "{context}: declarations renamed");
    let fresh: BTreeSet<&str> = declared.iter().map(|(_, fresh)| fresh.as_str()).collect();
    assert_eq!(
        fresh.len(),
        declared.len(),
        "{context}: one fresh spelling per declaration"
    );
}

/// The number of distinct declarations carrying each `spelling`: bindings that
/// share a spelling are counted as the distinct declarations they are.
fn assert_spellings(declared: &[(String, String)], expected: &[(&str, usize)]) {
    for (spelling, count) in expected {
        assert_eq!(
            declared
                .iter()
                .filter(|(source, _)| source == spelling)
                .count(),
            *count,
            "declarations named {spelling}"
        );
    }
}

/// Assert the rename invariance of one rewritten copy against its shipped
/// package: equal raw Metal and NVPTX text, no fresh spelling outside comments,
/// and an equal buffer partition.
fn assert_rename_invariant(shipped: &Path, renamed: &Path, context: &str) {
    for target in [radix_kir::Target::metal(), radix_kir::Target::nvptx_sm80()] {
        let raw = printed_device_text(shipped, &target).unwrap_or_else(|error| {
            panic!("{context} {target:?}: the printers write text: {error}")
        });
        assert!(
            raw.contains("// Generated from KIR"),
            "{context} {target:?}: the printer banner"
        );
        let base = strip_comments(&raw);
        assert!(
            base.len() > 256 && !base.contains("Generated from KIR"),
            "{context} {target:?}: stripped source is {} bytes",
            base.len()
        );
        let renamed_raw = printed_device_text(renamed, &target).unwrap_or_else(|error| {
            panic!("{context} {target:?}: the renamed package prints: {error}")
        });
        assert_eq!(
            raw, renamed_raw,
            "{context} {target:?}: raw renamed source text"
        );
        let after = strip_comments(&renamed_raw);
        assert_eq!(base, after, "{context} {target:?}: renamed source text");
        for text in [&base, &after] {
            assert!(
                !text.contains(FRESH_PREFIX),
                "{context} {target:?}: the device text names a fresh spelling"
            );
        }
    }
    assert_eq!(
        buffer_partition(shipped),
        buffer_partition(renamed),
        "{context}: buffer partition"
    );
}

/// `corpus/device/c4-naming`: generic kernels, same-named slots of different
/// shapes, parameters spelled like MSL keywords, and parameters that share the
/// names `src` and `dst` across three kernels.
#[test]
fn naming_package_printing_is_rename_invariant() {
    let shipped = corpus_package("device/c4-naming");
    let (renamed_source, declared) = rename_bindings(&read_source(&shipped));
    assert_inventory(&declared, 51, "device/c4-naming");
    assert_spellings(
        &declared,
        &[
            ("src", 3),
            ("dst", 3),
            ("i", 10),
            ("j", 8),
            ("v", 5),
            ("kernel", 1),
        ],
    );
    let renamed = ScratchPackage::rewritten("renamed", "device/c4-naming", renamed_source);
    assert_rename_invariant(&shipped, &renamed.root, "device/c4-naming");
}

/// `corpus/device/training-adjoint`: a forward kernel and its generated
/// reverse-mode companion.
#[test]
fn training_adjoint_package_printing_is_rename_invariant() {
    let shipped = corpus_package("device/training-adjoint");
    let (renamed_source, declared) = rename_bindings(&read_source(&shipped));
    assert_inventory(&declared, 16, "device/training-adjoint");
    assert_spellings(&declared, &[("x", 2), ("w", 2), ("b", 2)]);
    let renamed = ScratchPackage::rewritten("renamed", "device/training-adjoint", renamed_source);
    assert_rename_invariant(&shipped, &renamed.root, "device/training-adjoint");
}

/// The V-01 training step: a forward kernel, its generated backward companion,
/// and a package-local step function returning `(updated parameter, gradient)`
/// whose tuple result is rebound to the entry local passed to both calls.
const TRAINING_STEP_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
# V-01 device training step: the forward loss, its generated reverse-mode
# companion, and a package-local step returning the updated parameter and the
# gradient it consumed. The step result is rebound to `w`, the entry local that
# is also the companion's selected primal and the step's parameter argument.
@ radix { lane = "air" }
@ radix backward "loss_backward"
@ public
kernel loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> b) → f32 {
    let _ product ← x ⋅ w
    let _ shifted ← product + b
    return shifted.mean()
}


fn step<size K, size N>(tensor<f32, [K, N]> p, tensor<f32, [K, N]> g) → tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> {
    let tensor<f32, [K, N]> updated ← p - g * 0.25
    return tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> [updated, g]
}

main {
    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x ← values ↦ tensor<f32, [4, 4]>
    mut tensor<f32, [4, 4]> w ← values ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> b ← values ↦ tensor<f32, [4, 4]>

    for exclusive 100 let s {
        let _ gradients ← loss_backward(x, w, b, null, 1.0)
        let [dx, dw, db] ← gradients
        let _ updated ← step(w, dw)
        let [w_next, dw_next] ← updated
        w ← w_next
        print dx[[0, 0]] coalesce 0.0
        print db[[3, 3]] coalesce 0.0
        print dw_next[[1, 2]] coalesce 0.0
    }

    print loss(x, w, b)
    print w[[0, 0]] coalesce 0.0
}
"#;

fn training_step_package(tag: &str, source: String) -> ScratchPackage {
    ScratchPackage::new(
        tag,
        "[package]\nname = \"training-step-rename\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [build]\ntarget = \"fmir\"\n\n[locale]\nlocale = \"en\"\n",
        source,
    )
}

/// Whether the package lowers and yields training facts.
fn yields_training_facts(package: &Path) -> bool {
    with_lowered_package_mir(
        &Config::default().with_target(CodegenTarget::MirClif),
        package,
        |lowered| {
            super::training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .unwrap_or_else(|diagnostics| panic!("{package:?} training facts: {diagnostics:?}"))
        },
    )
    .unwrap_or_else(|diagnostics| panic!("{package:?} lowers: {diagnostics:?}"))
    .is_some()
}

/// The V-01 package yields training facts before and after the rewrite, and
/// renaming every parameter and local binding leaves its printed device source
/// and buffer partition unchanged.
#[test]
fn training_step_package_printing_is_rename_invariant() {
    let shipped = training_step_package("v01-shipped", TRAINING_STEP_SOURCE.to_owned());
    let facts = with_lowered_package_mir(
        &Config::default().with_target(CodegenTarget::MirClif),
        &shipped.root,
        |lowered| {
            super::training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .unwrap_or_else(|diagnostics| panic!("training facts: {diagnostics:?}"))
        },
    )
    .unwrap_or_else(|diagnostics| panic!("the package lowers: {diagnostics:?}"));
    let facts = facts.expect("the V-01 package yields training facts");
    assert!(!facts.trainable.is_empty(), "a trainable parameter");

    let (renamed_source, declared) = rename_bindings(TRAINING_STEP_SOURCE);
    assert_inventory(&declared, 25, "the V-01 training step");
    assert_spellings(
        &declared,
        &[
            ("K", 2),
            ("N", 2),
            ("x", 2),
            ("w", 2),
            ("b", 2),
            ("updated", 2),
        ],
    );
    let renamed = training_step_package("v01-renamed", renamed_source);
    assert!(
        yields_training_facts(&renamed.root),
        "renaming preserves the recognized training step"
    );
    assert_rename_invariant(&shipped.root, &renamed.root, "the V-01 training step");
}
