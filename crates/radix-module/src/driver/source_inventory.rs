//! Parsed-source structure guard for Faber re-emission in `faber_format::compile`.
//!
//! HIR fingerprints cannot detect surface constructs that never enter HIR, such as suite hooks.
//! This inventory counts each top-level statement kind and recursively counts test-suite members.
//! It deliberately does not descend into executable bodies; analyzed meaning checks own those.
//! Re-emission compares source and output inventories and refuses losses instead of silently
//! dropping constructs. This is a count-based guard, not proof of semantic equivalence or order.
//!
//! `parse_inventory` accepts raw text and a reader session, using the driver's peeling/locale
//! rules. Parse or lex errors return diagnostics with no partial inventory; locale lookup may
//! read pack files or invoke a configured loader. Counting an existing AST performs no I/O and
//! requires its matching interner. Ordered map keys give deterministic loss-report ordering.
//! Each inventory's spans index its own peeled body; loss reports use the source inventory's
//! first spans rather than positions in the emitted output. The caller supplies the source reader
//! session and a separate output-reader session when emission changes locale. The formatter's
//! `check_structure` converts losses into `CODEGEN006` diagnostics and adjusts physical lines;
//! this module only returns counts or loss records.

use super::{ParsedSourceBody, Session, parse_frontend_source};
use crate::diagnostics::{Diagnostic, Span};
use crate::lexer::Interner;
use crate::syntax::{DescribeDecl, Program, StmtKind, TestHookKind};
use std::collections::BTreeMap;

/// One counted construct: how many times it appears and where it first does.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InventoryEntry {
    /// Number of occurrences sharing the same suite/construct key; always positive.
    pub count: usize,
    /// Span of the first occurrence, relative to the peeled body.
    pub first_span: Span,
}

/// Counted constructs keyed by `(suite path, construct)`.
///
/// The suite path is empty for a top-level construct and `/outer/inner` for a
/// member of a nested suite. Construct labels distinguish top-level kinds, hook kind/`all`
/// posture, test names, and nested-suite names. Empty maps mean no counted constructs; they
/// say nothing about semantic analysis. Identical suite paths aggregate into the same keys.
/// Paths concatenate authored suite names with `/` without escaping, so they are descriptive
/// grouping keys, not unique declaration identities. Only top-level suites start recursion;
/// suites nested inside executable blocks are outside this inventory's coverage.
pub(crate) type Inventory = BTreeMap<(String, String), InventoryEntry>;

/// A construct whose count dropped between source and output.
#[derive(Debug, Clone)]
pub(crate) struct LostConstruct {
    /// Source suite path, or empty for a top-level statement kind.
    pub suite: String,
    /// Stable inventory label for the missing kind, hook, or named member.
    pub construct: String,
    /// Original occurrence count, strictly greater than `output_count`.
    pub source_count: usize,
    /// Emitted occurrence count; zero also represents a key absent from the output map.
    pub output_count: usize,
    /// First source occurrence in peeled-body byte coordinates, for the refusal diagnostic.
    pub first_span: Span,
}

/// Parse `source` with the session's peeling and locale rules and count it.
///
/// `source` is the complete in-memory document, including any frontmatter. `name` labels peeling
/// and front-end diagnostics; it is not a request to open that source file. Locale resolution can
/// still load a reader pack. Non-error front-end diagnostics are not retained on success, and no
/// semantic analysis is run.
///
/// # Errors
///
/// Returns the accumulated front-end diagnostics for source peeling, reader-pack, lexing, or
/// parsing failures. Any error diagnostic rejects the inventory, even if parser recovery returned
/// a usable partial tree; comparing only recovered items could hide a dropped construct.
pub(crate) fn parse_inventory(session: &Session, name: &str, source: &str) -> Result<Inventory, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let parsed = parse_frontend_source(session, name, source, &mut diagnostics);
    // The general front end may retain clean items after a parse error. A preservation guard
    // must refuse that partial view rather than treat the missing items as an empty inventory.
    if diagnostics.iter().any(Diagnostic::is_error) {
        return Err(diagnostics);
    }
    match parsed {
        Ok(ParsedSourceBody { program, interner, .. }) => Ok(inventory(&program, &interner)),
        Err(()) => Err(diagnostics),
    }
}

/// Count the top-level statements and test-suite members of `program`.
///
/// `interner` must own the AST's symbols. Traversal preserves first-occurrence source spans
/// but the resulting counts intentionally forget statement order and executable body content.
/// Top-level declarations are grouped by kind, not name; named suite members are grouped by
/// their resolved text, so inventories parsed with different interners can still be compared.
///
/// # Panics
///
/// Panics if a visited suite or test name is outside `interner`. A foreign in-range symbol is
/// not detected and may silently select the wrong grouping key.
pub(crate) fn inventory(program: &Program, interner: &Interner) -> Inventory {
    let mut inv = Inventory::new();
    for stmt in &program.statements {
        bump(&mut inv, "", format!("top:{}", kind_name(&stmt.kind)), stmt.span);
        if let StmtKind::Describe(decl) = &stmt.kind {
            count_suite(&mut inv, "", decl, interner);
        }
    }
    inv
}

/// Report every construct the output carries fewer times than the source.
///
/// One-sided on purpose: a construct the emitter adds is a meaning question
/// the HIR fingerprint already owns. Returns one record per decreased key, ordered lexically by
/// suite path and then construct label, not by source location. Each record uses the source's
/// first span. An empty result means no count decreased, not equivalence; the caller must ensure
/// that both maps used this module's same key conventions.
pub(crate) fn lost(source: &Inventory, output: &Inventory) -> Vec<LostConstruct> {
    source
        .iter()
        .filter_map(|((suite, construct), entry)| {
            let output_count = output
                .get(&(suite.clone(), construct.clone()))
                .map_or(0, |found| found.count);
            (output_count < entry.count).then(|| LostConstruct {
                suite: suite.clone(),
                construct: construct.clone(),
                source_count: entry.count,
                output_count,
                first_span: entry.first_span,
            })
        })
        .collect()
}

/// Extend the suite path before counting hooks, named tests, and child-suite declarations.
/// Bodies stay opaque so this guard remains independent of HIR meaning fingerprinting.
fn count_suite(inv: &mut Inventory, parent: &str, decl: &DescribeDecl, interner: &Interner) {
    let here = format!("{parent}/{}", interner.resolve(decl.name));
    for hook in &decl.body.setup {
        bump(
            inv,
            &here,
            format!("hook:{:?}:all={}", hook_keyword(&hook.kind), hook.all),
            hook.span,
        );
    }
    for case in &decl.body.tests {
        bump(inv, &here, format!("test:{}", interner.resolve(case.name)), case.span);
    }
    for nested in &decl.body.nested {
        bump(
            inv,
            &here,
            format!("nested-suite:{}", interner.resolve(nested.name)),
            nested.span,
        );
        count_suite(inv, &here, nested, interner);
    }
}

/// Canonical keyword identity for a hook kind, independent of the authored locale spelling.
///
/// The inventory compares a source read to its re-emitted output; both may use different locale
/// packs, so the grouping key must be the stable Latin keyword identity rather than the English
/// AST variant name.
fn hook_keyword(kind: &TestHookKind) -> radix_lexer::KeywordId {
    match kind {
        TestHookKind::Setup => radix_lexer::KeywordId::Praepara,
        TestHookKind::SetupAsync => radix_lexer::KeywordId::Praeparabit,
        TestHookKind::Teardown => radix_lexer::KeywordId::Postpara,
        TestHookKind::TeardownAsync => radix_lexer::KeywordId::Postparabit,
    }
}

/// Preserve the first span when repeated constructs increment an existing key.
fn bump(inv: &mut Inventory, suite: &str, construct: String, span: Span) {
    inv.entry((suite.to_owned(), construct))
        .and_modify(|entry| entry.count += 1)
        .or_insert(InventoryEntry { count: 1, first_span: span });
}

/// Exhaustive on purpose: a new statement kind forces a decision here.
fn kind_name(kind: &StmtKind) -> &'static str {
    match kind {
        StmtKind::Var(_) => "var",
        StmtKind::SizeDecl(_) => "size-decl",
        StmtKind::Func(_) => "func",
        StmtKind::Class(_) => "class",
        StmtKind::Interface(_) => "interface",
        StmtKind::TypeAlias(_) => "type-alias",
        StmtKind::Schema(_) => "schema",
        StmtKind::Space(_) => "space",
        StmtKind::Enum(_) => "enum",
        StmtKind::Union(_) => "union",
        StmtKind::Import(_) => "import",
        StmtKind::Describe(_) => "probandum",
        StmtKind::Test(_) => "proba",
        StmtKind::Extract(_) => "ex",
        StmtKind::Block(_) => "block",
        StmtKind::Expr(_) => "expr",
        StmtKind::IncDec(_) => "incdec",
        StmtKind::If(_) => "si",
        StmtKind::For(_) => "itera",
        StmtKind::Stop => "siste",
        StmtKind::Switch(_) => "elige",
        StmtKind::Match(_) => "discerne",
        StmtKind::Guard(_) => "custodi",
        StmtKind::Do(_) => "fac",
        StmtKind::Return(_) => "redde",
        StmtKind::ReturnThread(_) => "redde_filum",
        StmtKind::Break(_) => "rumpe",
        StmtKind::Continue(_) => "perge",
        StmtKind::Throw(_) => "iace",
        StmtKind::Panic(_) => "mori",
        StmtKind::Pass(_) => "tacet",
        StmtKind::Assert(_) => "adfirma",
        StmtKind::Require(_) => "require",
        StmtKind::Reject(_) => "reject",
        StmtKind::Output(_) => "scribe",
        StmtKind::Entry(_) => "incipit",
        StmtKind::ReturnAwait(_) => "reddet",
        StmtKind::AwaitDiscard(_) => "exspecta",
        // An await-yield re-emits as one hidden await local plus an ordinary
        // yield expression statement, so it counts with the expression label:
        // the yield survives as an expression statement and the added local is
        // one-sided surplus the construct guard tolerates.
        StmtKind::YieldAwait(_) => "expr",
    }
}

#[cfg(test)]
#[path = "source_inventory_test.rs"]
mod tests;
