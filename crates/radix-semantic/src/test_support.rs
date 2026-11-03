//! In-crate semantic test fixtures: source parsing, analysis, and structured assertions.
//!
//! Helpers retain each `SemanticResult` beside the interner used to produce it, so tests can
//! resolve symbols without mixing analysis contexts. The default configuration selects
//! `Target::HirRust` and requests the borrow-analysis path; target/config variants expose that
//! policy. This flag is not proof of host Rust borrow checking. Success requires HIR, access
//! facts, and no hard diagnostics, not an empty diagnostic list or target qualification.
//!
//! Parser-reported errors, including converted lexer errors, become lowering-error diagnostics
//! with their arguments/spans preserved and stop analysis. Source is passed directly to the
//! reader: product frontmatter and import discovery are deliberately absent. Other failures
//! return the semantic pipeline's partial result. Assertions panic on unmet expectations;
//! parsing helpers also panic if a diagnostic-free result unexpectedly lacks a program.
//! No helper invokes the driver, backend, or target tools, including helpers whose historical
//! names contain `compile`. End-to-end emission proofs belong at the module/codegen boundary
//! rather than here. Diagnostic assertions compare named facts, not localized rendered prose;
//! issue-only rejection checks deliberately allow unrelated diagnostics to coexist. Use exact
//! argument assertions when argument order and the complete payload are part of the proof.
//!
//! `_la` variants load the built-in Latin reader pack from the workspace on each call and
//! panic if it cannot be loaded; other variants use a caller-configured pack or the lexer's
//! default reader. Pack loading is the explicit filesystem effect of the Latin wrappers.

#![allow(dead_code)]
#![cfg(test)]

use std::collections::BTreeMap;

use radix_diagnostics::DiagnosticArg;
use radix_hir::HirStatementKind;
use radix_lexer::{Span, lex};
use radix_parser::parse;
use radix_target::Target;

use crate::file_interface::FileInterface;
use crate::locale::LocalePack;
use crate::passes::visibility_annotation::VisibilityTier;
use crate::{PassConfig, SemanticError, SemanticResult, TypeId};
use radix_lexer::Interner;

const TEST_NAME: &str = "test.fab";

/// Owned analysis result and the interner that gives its symbols meaning.
///
/// Dereferencing exposes the result, including mutable access for test setup; it does not
/// unwrap a successful analysis or check its status. Public fields permit mutation but do not
/// enforce coherence after construction; callers must not resolve result symbols with an
/// unrelated interner. The fixture retains no source buffer, so spans need the caller's text.
/// Diagnostics alone can be cloned for assertions, but HIR/type inspection should keep the
/// whole fixture alive so that definition, type, and symbol identities stay together.
pub struct AnalyzedFixture {
    /// Semantic output, possibly partial after failure; inspect `success` before using HIR.
    pub result: SemanticResult,
    /// Symbol arena used by parsing and semantic analysis of this fixture.
    pub interner: Interner,
}

impl AnalyzedFixture {
    /// Whether HIR and access facts exist and no diagnostic is an error. Warnings are allowed.
    /// This delegates to `SemanticResult::success` and does not validate table coherence,
    /// require region facts, or perform target qualification.
    pub fn success(&self) -> bool {
        self.result.success()
    }

    /// Result-shaped alias of `success`, not a check that diagnostics are empty.
    pub fn is_ok(&self) -> bool {
        self.result.success()
    }

    /// Negation of `success`, including missing required output as well as error diagnostics.
    pub fn is_err(&self) -> bool {
        !self.result.success()
    }

    /// Borrow all diagnostics when unsuccessful, or return `None` on success.
    ///
    /// The slice can include warnings or be empty if failure reflects absent HIR/access facts;
    /// this is not an error-only filter. Successful warnings are intentionally hidden here.
    pub fn err(&self) -> Option<&[SemanticError]> {
        if self.is_err() {
            Some(self.result.diagnostics.as_slice())
        } else {
            None
        }
    }
}

impl std::ops::Deref for AnalyzedFixture {
    /// Expose the semantic carrier, including partial state, without discarding the interner.
    type Target = SemanticResult;
    /// Borrow the carrier regardless of success; dereferencing is not a success assertion.
    fn deref(&self) -> &Self::Target {
        &self.result
    }
}

impl std::ops::DerefMut for AnalyzedFixture {
    /// Allow test mutations; preserving coherence with the interner remains the test's duty.
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.result
    }
}

/// Analyze raw source with `PassConfig::for_target(target)`, retaining its interner.
///
/// Target choice configures analysis, not backend availability or execution. Parse failures
/// return diagnostics as described by `analyze_source_with_config`, including its parser
/// invariant panic. No file/import discovery is performed by this wrapper.
#[must_use]
pub fn analyze_source_for_target(source: &str, target: Target) -> AnalyzedFixture {
    analyze_source_with_config(source, PassConfig::for_target(target))
}

/// Analyze raw source with the Rust-shaped configuration, requesting its borrow path.
///
/// Uses the default reader and no driver/backend. Parse failure and parser invariant handling
/// are the same as `analyze_source_with_config`; warnings alone do not imply failure.
#[must_use]
pub fn analyze_source(source: &str) -> AnalyzedFixture {
    analyze_source_for_target(source, Target::HirRust)
}

/// Parse raw source and run semantic analysis with the supplied `PassConfig`.
///
/// A configured locale pack controls lexing; without one, uses `lex`'s default reader. Parse
/// errors return an early semantic result with fresh type/resolver state, no region facts,
/// and lowering-error diagnostics retaining each parse error's arguments and byte span.
/// Otherwise analysis mutates the parser's interner, which is returned beside the result.
/// The wrapper does not peel frontmatter or resolve imports from files. Supplied import and
/// inclusion contracts are consumed from `config`, not discovered through the module driver.
/// Non-fatal lexer advisories are not copied through the parser into these diagnostics.
/// Parsing errors are a stricter boundary here than in a recovery-oriented driver: even when
/// parsing supplies a recovered program, any error prevents `crate::analyze` from running.
/// No partially analyzed program is synthesized to make a rejection assertion pass.
///
/// # Panics
/// Panics if parsing reports no errors but supplies no program, an expected parser invariant.
#[must_use]
pub fn analyze_source_with_config(source: &str, config: PassConfig) -> AnalyzedFixture {
    let mut parsed = if let Some(pack) = config.locale_pack.as_ref() {
        parse(radix_lexer::lex_with_locale_pack(
            source,
            pack as &dyn radix_lexer::KeywordPack,
        ))
    } else {
        parse(lex(source))
    };
    // Preserve parser argument identity for structured assertions. A recovered tree is not
    // a valid semantic fixture, so failure starts with fresh arenas and no region facts.
    if !parsed.errors.is_empty() {
        let diagnostics = parsed
            .errors
            .iter()
            .map(|err| crate::SemanticError {
                kind: crate::SemanticErrorKind::LoweringError,
                args: err.args.clone(),
                span: err.span,
            })
            .collect();
        return AnalyzedFixture {
            result: crate::early_semantic_result(
                crate::TypeTable::new(),
                crate::Resolver::new(),
                crate::RadixLaneMetadata::default(),
                crate::AnnotationContractMetadata::default(),
                // Parse failure: region inference never ran.
                None,
                diagnostics,
            ),
            interner: parsed.interner,
        };
    }
    let program = parsed.program.as_ref().expect("program");
    let result = crate::analyze(program, &config, &mut parsed.interner);
    AnalyzedFixture {
        result,
        interner: parsed.interner,
    }
}

/// Analyze with explicit imported namespace visibility and typed file-interface contracts.
///
/// Installs both maps on the Rust-shaped configuration and delegates to
/// `analyze_source_with_config`, including its parse-failure/panic behavior. Keys are import
/// binding names; no driver discovers or loads imports on the caller's behalf.
#[must_use]
pub fn analyze_source_with_import_contract(
    source: &str,
    namespace_exports: BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    file_interfaces: BTreeMap<String, FileInterface>,
) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.namespace_exports = namespace_exports;
    config.file_interfaces = file_interfaces;
    analyze_source_with_config(source, config)
}

/// Return a successful default-config fixture, permitting warning diagnostics.
///
/// # Panics
/// Panics if analysis lacks required output, reports an error, or violates the parser invariant.
#[must_use]
pub fn analyze_ok(source: &str) -> AnalyzedFixture {
    let result = analyze_source(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    result
}

/// Collect types of direct entry-block local statements in source order.
///
/// Skips nonlocals and locals without `Some(ty)`; does not descend into nested blocks. IDs
/// belong to the fixture's type table, so an empty vector need not mean there are no locals.
/// This reads the local statement's type slot, not its initializer expression's type, and
/// does not require `result.success()`. Tests inspecting recovered HIR must check diagnostics
/// separately before treating those IDs as successful inferred types.
///
/// # Panics
/// Panics if the fixture has no HIR or no executable entry block.
pub fn entry_local_tys(result: &AnalyzedFixture) -> Vec<TypeId> {
    let hir = result.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("incipit");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.ty,
            _ => None,
        })
        .collect()
}

/// Borrow the first named `issue` argument, or return `None` when absent.
/// No diagnostic-kind or severity check is performed. If an issue argument repeats, only
/// its first value is observed; later duplicates cannot satisfy an issue assertion.
#[must_use]
pub fn issue(err: &SemanticError) -> Option<&str> {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

/// Whether `args` contain no argument named `legacy_message`; empty arguments pass.
/// This is a narrow transport check, not validation of every argument name/value.
#[must_use]
pub fn args_have_no_legacy_message(args: &[DiagnosticArg]) -> bool {
    !args.iter().any(|arg| arg.name == "legacy_message")
}

/// Check that the first `issue` equals `expected` and no `legacy_message` argument exists.
/// Does not require error severity, a particular diagnostic code, or an exact argument list.
/// The rejection assertions below check severity themselves and do not invoke this stricter
/// legacy-message guard.
#[must_use]
pub fn semantic_error_has_issue(err: &SemanticError, expected: &str) -> bool {
    args_have_no_legacy_message(&err.args) && issue(err) == Some(expected)
}

/// Return the default zero-width byte span for a fixture without a meaningful source site.
#[must_use]
pub fn test_span() -> Span {
    Span::default()
}

/// Construct a half-open byte span `start..end` for a hand-built fixture.
/// Callers supply offsets into their source; this helper does not inspect source text,
/// enforce UTF-8 boundaries, or attach file identity. Equal offsets are valid insertion spans.
///
/// # Panics
/// Panics in debug builds if `start > end`, through `Span::new`'s assertion.
#[must_use]
pub fn test_span_between(start: u32, end: u32) -> Span {
    Span::new(start, end)
}

/// Assert default-config analysis provides HIR and access facts without error diagnostics.
///
/// # Panics
/// Panics unless analysis succeeds; warning diagnostics are permitted.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_accepts(source: &str) {
    let result = analyze_source(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

/// Assert analysis succeeds for a specific target.
///
/// # Panics
/// Panics unless target-configured analysis succeeds; no backend acceptance is tested.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_accepts_for_target(source: &str, target: Target) {
    let result = analyze_source_for_target(source, target);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

/// Assert analysis fails for `target` with an error diagnostic carrying `issue`.
///
/// One matching diagnostic suffices; this does not constrain other diagnostics, their order,
/// or their code/kind beyond error severity. It does not apply `semantic_error_has_issue`'s
/// separate legacy-message check.
///
/// # Panics
/// Panics unless analysis fails and an error diagnostic has the requested first `issue`.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_rejects_with_issue_for_target(source: &str, target: Target, expected: &str) {
    let result = analyze_source_for_target(source, target);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && issue(err) == Some(expected)),
        "expected diagnostic issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert analysis fails with an error diagnostic carrying `issue`.
///
/// # Panics
/// Panics unless analysis fails and an error diagnostic has the requested first `issue`.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_rejects_with_issue(source: &str, expected: &str) {
    let result = analyze_source(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && issue(err) == Some(expected)),
        "expected diagnostic issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert analysis fails with an error diagnostic whose args equal `args`.
///
/// The diagnostic kind/code is not compared: use a separate assertion if that identity matters.
///
/// # Panics
/// Panics unless analysis fails and an error has exactly `args`, including order and values.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_rejects_with_args(source: &str, args: &[DiagnosticArg]) {
    let result = analyze_source(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.args == args),
        "expected diagnostic with args {args:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert analysis emits a warning carrying `issue`.
///
/// # Panics
/// Panics unless a warning has the requested first `issue`; errors may coexist.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_warns_with_issue(source: &str, expected: &str) {
    let result = analyze_source(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| !err.is_error() && issue(err) == Some(expected)),
        "expected warning with issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// Analysis-path alias of [`assert_accepts`].
///
/// # Panics
/// Panics under the same conditions as `assert_accepts`.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_analysis_accepts(source: &str) {
    assert_accepts(source);
}

/// Analysis-path alias of [`assert_rejects_with_issue`].
///
/// # Panics
/// Panics under the same conditions as `assert_rejects_with_issue`.
/// Parser invariant failures also propagate from the shared analysis helper.
pub fn assert_analysis_rejects_with_issue(source: &str, expected: &str) {
    assert_rejects_with_issue(source, expected);
}

/// Return all default-config analysis diagnostics in pipeline order, including warnings.
/// Empty means no diagnostics, not independently that required semantic output exists.
#[must_use]
pub fn analyze_and_get_diagnostics(source: &str) -> Vec<SemanticError> {
    analyze_source(source).diagnostics.clone()
}

/// Alias of `analyze_source`: returns analysis and its interner, with no emission or execution.
/// Inherits that helper's reader policy, partial-result behavior, and parser invariant panic.
#[must_use]
pub fn compile_and_get_result(source: &str) -> AnalyzedFixture {
    analyze_source(source)
}

/// Alias of `analyze_and_get_diagnostics`, not a driver compilation or backend proof.
#[must_use]
pub fn compile_and_get_diagnostics(source: &str) -> Vec<SemanticError> {
    analyze_and_get_diagnostics(source)
}

/// Alias of `analyze_source_for_target`, selecting analysis policy only, not backend support.
#[must_use]
pub fn compile_for_target_and_get_result(source: &str, target: Target) -> AnalyzedFixture {
    analyze_source_for_target(source, target)
}

// ---------------------------------------------------------------------------
// Latin (`la`) reader-pack variants
// ---------------------------------------------------------------------------
//
// Latin syntax must be read with the matching keyword/type pack rather than relying on the
// default reader. These wrappers replace any configured pack before using the shared pipeline.

/// Read the built-in Latin pack on each invocation so fixtures use the real workspace pack.
/// Panics when its path cannot be loaded or its contents cannot be parsed.
fn latin_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

/// Analyze Latin source with `PassConfig::for_target(target)` and the workspace reader pack.
///
/// Inherits `analyze_source_with_config_la`'s pack-loading effects and panic conditions;
/// target selection changes analysis policy, not backend execution.
#[must_use]
pub fn analyze_source_for_target_la(source: &str, target: Target) -> AnalyzedFixture {
    analyze_source_with_config_la(source, PassConfig::for_target(target))
}

/// Analyze Latin source with Rust-shaped policy, requesting its borrow path, not a backend.
/// Inherits `analyze_source_with_config_la`'s pack-loading effects and panic conditions.
#[must_use]
pub fn analyze_source_la(source: &str) -> AnalyzedFixture {
    analyze_source_for_target_la(source, Target::HirRust)
}

/// Replace `config.locale_pack` with the workspace Latin pack, then parse and analyze.
///
/// All other config fields are preserved; result and parse-failure semantics match
/// `analyze_source_with_config`. Loads the pack from disk on every call, without caching.
///
/// # Panics
/// Panics if the Latin pack cannot be loaded or parsed, or the parser invariant is violated.
#[must_use]
pub fn analyze_source_with_config_la(source: &str, mut config: PassConfig) -> AnalyzedFixture {
    config.locale_pack = Some(latin_pack());
    analyze_source_with_config(source, config)
}

/// Analyze Latin source with caller-provided visibility/export and typed import contracts.
///
/// Uses Rust-shaped policy and binding-name map keys, without driver import discovery.
/// Inherits `analyze_source_with_config_la`'s pack-loading effects and panic conditions.
#[must_use]
pub fn analyze_source_with_import_contract_la(
    source: &str,
    namespace_exports: BTreeMap<String, BTreeMap<String, VisibilityTier>>,
    file_interfaces: BTreeMap<String, FileInterface>,
) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.namespace_exports = namespace_exports;
    config.file_interfaces = file_interfaces;
    analyze_source_with_config_la(source, config)
}

/// Return a successful Latin fixture under Rust-shaped analysis policy, allowing warnings.
///
/// # Panics
/// Panics if analysis fails, pack loading fails, or the parser invariant is violated.
#[must_use]
pub fn analyze_ok_la(source: &str) -> AnalyzedFixture {
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    result
}

/// Assert `la` analysis provides HIR and access facts without error diagnostics.
///
/// # Panics
/// Panics unless Latin analysis succeeds; warning diagnostics are permitted.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_accepts_la(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

/// Assert `la` analysis succeeds for a specific target.
///
/// # Panics
/// Panics unless target-configured Latin analysis succeeds; no backend is invoked.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_accepts_for_target_la(source: &str, target: Target) {
    let result = analyze_source_for_target_la(source, target);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

/// Assert `la` analysis fails for `target` with an error diagnostic carrying `issue`.
///
/// # Panics
/// Panics unless Latin analysis fails and an error has the requested first `issue`.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_rejects_with_issue_for_target_la(source: &str, target: Target, expected: &str) {
    let result = analyze_source_for_target_la(source, target);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && issue(err) == Some(expected)),
        "expected diagnostic issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert `la` analysis fails with an error diagnostic carrying `issue`.
///
/// # Panics
/// Panics unless Latin analysis fails and an error has the requested first `issue`.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_rejects_with_issue_la(source: &str, expected: &str) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && issue(err) == Some(expected)),
        "expected diagnostic issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert `la` analysis fails with an error diagnostic whose args equal `args`.
///
/// As in `assert_rejects_with_args`, this does not compare diagnostic kind or code.
///
/// # Panics
/// Panics unless Latin analysis fails and an error has exactly `args`, including order and values.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_rejects_with_args_la(source: &str, args: &[DiagnosticArg]) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| err.is_error() && err.args == args),
        "expected diagnostic with args {args:?}, got: {:?}",
        result.diagnostics
    );
}

/// Assert `la` analysis emits a warning carrying `issue`.
///
/// # Panics
/// Panics unless a Latin-analysis warning has the requested first `issue`; errors may coexist.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_warns_with_issue_la(source: &str, expected: &str) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| !err.is_error() && issue(err) == Some(expected)),
        "expected warning with issue {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// `la` analysis-path alias of [`assert_accepts_la`].
///
/// # Panics
/// Panics under the same conditions as `assert_accepts_la`.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_analysis_accepts_la(source: &str) {
    assert_accepts_la(source);
}

/// `la` analysis-path alias of [`assert_rejects_with_issue_la`].
///
/// # Panics
/// Panics under the same conditions as `assert_rejects_with_issue_la`.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_analysis_rejects_with_issue_la(source: &str, expected: &str) {
    assert_rejects_with_issue_la(source, expected);
}

/// Return Latin-analysis diagnostics in pipeline order, including warnings.
/// Loads the workspace pack and inherits `analyze_source_la`'s panic behavior; empty diagnostics
/// alone do not establish the presence of required semantic output.
#[must_use]
pub fn analyze_and_get_diagnostics_la(source: &str) -> Vec<SemanticError> {
    analyze_source_la(source).diagnostics.clone()
}

/// Alias of `analyze_source_la`, with the same pack-loading effects and panic behavior.
/// Despite its name, this performs no driver compilation, emission, or execution.
#[must_use]
pub fn compile_and_get_result_la(source: &str) -> AnalyzedFixture {
    analyze_source_la(source)
}

/// Alias of `analyze_and_get_diagnostics_la`, including pack loading and panic behavior;
/// this collects semantic diagnostics without invoking a driver or backend.
#[must_use]
pub fn compile_and_get_diagnostics_la(source: &str) -> Vec<SemanticError> {
    analyze_and_get_diagnostics_la(source)
}

/// Alias of `analyze_source_for_target_la`, including pack loading and panic behavior.
/// The target selects analysis policy only; no backend availability or output is tested.
#[must_use]
pub fn compile_for_target_and_get_result_la(source: &str, target: Target) -> AnalyzedFixture {
    analyze_source_for_target_la(source, target)
}

#[cfg(test)]
mod tests {
    use super::analyze_ok_la;

    // Destructuring and output keywords exercise pack-aware parsing, not merely loading the pack.
    #[test]
    fn la_helpers_read_latin() {
        let unit = analyze_ok_la(
            "incipit {\n    sit [caput, ceteri cauda] \u{2190} [1, 2, 3, 4, 5]\n    nota caput\n    nota cauda\n}\n",
        );
        assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    }
}
