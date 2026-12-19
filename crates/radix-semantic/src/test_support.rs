//! Semantic test fixtures for this crate's tests and its dependents' tests: source parsing,
//! analysis, and structured assertions.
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
//! Every compiling helper names its locale explicitly: `_la` variants load the built-in Latin
//! reader pack from the workspace on each call (the explicit filesystem effect of those
//! wrappers), and `analyze_source_with_config` requires the caller's configured pack. No
//! helper lexes pack-less, so no fixture rides on an implicit locale.

#![allow(dead_code)]

use std::cell::Cell;
use std::collections::BTreeMap;

use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::HirStatementKind;
use radix_lexer::Span;
use radix_parser::parse;
use radix_target::Target;

use crate::file_interface::FileInterface;
use crate::locale::LocalePack;
use crate::passes::visibility_annotation::VisibilityTier;
use crate::{PassConfig, SemanticError, SemanticResult, TypeId};
use radix_lexer::Interner;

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

/// Parse raw source and run semantic analysis with the supplied `PassConfig`.
///
/// `config.locale_pack` is required and controls lexing; there is no pack-less reader, so a
/// Latin fixture reaches this through an `_la` wrapper. Parse
/// errors return an early semantic result with fresh type/resolver state, no region facts,
/// and lowering-error diagnostics retaining each parse error's arguments and byte span.
/// Otherwise analysis mutates the parser's interner, which is returned beside the result.
/// The wrapper does not peel frontmatter or resolve imports from files. Supplied import and
/// inclusion contracts are consumed from `config`, not discovered through the module driver.
/// When the source uses a deprecated I/O form, `config` carries no contract for the hidden
/// deprecated-I/O namespace, and the source does not explicitly import `norma:console`, the
/// typed console stand-in is installed for it; `analyze_source_la_without_console_contract`
/// installs none.
/// Non-fatal lexer advisories are not copied through the parser into these diagnostics.
/// Parsing errors are a stricter boundary here than in a recovery-oriented driver: even when
/// parsing supplies a recovered program, any error prevents `crate::analyze` from running.
/// No partially analyzed program is synthesized to make a rejection assertion pass.
///
/// # Panics
/// Panics if parsing reports no errors but supplies no program, an expected parser invariant.
#[must_use]
pub fn analyze_source_with_config(source: &str, mut config: PassConfig) -> AnalyzedFixture {
    let Some(pack) = config.locale_pack.as_ref() else {
        panic!(
            "analyze_source_with_config requires config.locale_pack; use an _la wrapper or configure the pack explicitly"
        );
    };
    let mut parsed = parse(radix_lexer::lex_with_locale_pack(
        source,
        pack as &dyn radix_lexer::KeywordPack,
    ));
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
                diagnostic_id: err.diagnostic_id,
                fixes: Vec::new(),
                hard_error: false,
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
                Vec::new(),
                diagnostics,
            ),
            interner: parsed.interner,
        };
    }
    let program = parsed.program.as_ref().expect("program");
    // Bare fixtures have no driver, so the hidden deprecated-I/O provider the drivers install
    // for a program using a deprecated I/O form is the typed stand-in — but only then, and
    // only when the fixture neither supplies its own contract for that key nor explicitly
    // imports `norma:console` (whose authored surface the stand-in would shadow/break).
    let explicitly_imports_console = program.statements.iter().any(|stmt| {
        matches!(&stmt.kind, radix_syntax::StmtKind::Import(decl)
            if parsed.interner.resolve(decl.path) == crate::deprecated_io::CONSOLE)
    });
    if !WITHOUT_CONSOLE_CONTRACT.with(Cell::get)
        && !explicitly_imports_console
        && !config
            .file_interfaces
            .contains_key(crate::deprecated_io::CONSOLE)
        && crate::deprecated_io::required(program, &parsed.interner).is_some()
    {
        config
            .file_interfaces
            .insert(crate::deprecated_io::CONSOLE.to_owned(), console_stand_in());
    }
    if config.source_text.is_none() {
        config.source_text = Some(std::sync::Arc::from(source));
    }
    let result = crate::analyze(program, &config, &mut parsed.interner);
    AnalyzedFixture {
        result,
        interner: parsed.interner,
    }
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

/// Whether `err` carries the central-registry [`DiagnosticId`].
#[must_use]
pub fn has_id(err: &SemanticError, id: DiagnosticId) -> bool {
    err.diagnostic_id == Some(id)
}

/// Whether `err` has an argument with the exact name and value.
#[must_use]
pub fn has_arg(err: &SemanticError, name: &str, value: &str) -> bool {
    err.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

/// Check that `err` carries `expected` and has no `legacy_message` argument.
#[must_use]
pub fn semantic_error_has_id(err: &SemanticError, expected: DiagnosticId) -> bool {
    args_have_no_legacy_message(&err.args) && err.diagnostic_id == Some(expected)
}

/// Whether `args` contain no argument named `legacy_message`; empty arguments pass.
/// This is a narrow transport check, not validation of every argument name/value.
#[must_use]
pub fn args_have_no_legacy_message(args: &[DiagnosticArg]) -> bool {
    !args.iter().any(|arg| arg.name == "legacy_message")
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

// ---------------------------------------------------------------------------
// Latin (`la`) reader-pack variants
// ---------------------------------------------------------------------------
//
// Latin syntax must be read with the matching keyword/type pack rather than relying on the
// default reader. These wrappers replace any configured pack before using the shared pipeline.

/// Read the built-in Latin pack on each invocation so fixtures use the real workspace pack.
/// Panics when its path cannot be loaded or its contents cannot be parsed. Test-local helpers
/// outside this module reuse this instead of reimplementing the workspace-path lookup.
pub(crate) fn latin_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("load Latin locale pack")
}

/// Lex a source body with the workspace Latin pack, for test-local parse pipelines.
/// Panics when the pack cannot be loaded; this is the lexer-stage counterpart of the `_la`
/// analysis wrappers, so a hand-rolled `parse`/`analyze` fixture cannot ride on the pack-less
/// reader.
#[must_use]
pub(crate) fn lex_latin(source: &str) -> radix_lexer::LexResult {
    radix_lexer::lex_with_locale_pack(source, &latin_pack())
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

/// Analyze Latin source with Rust-shaped analysis policy and no hidden `norma:console`
/// contract, for fixtures that prove the contract-free lowering of a deprecated I/O form.
///
/// Inherits `analyze_source_with_config`'s panic conditions.
#[must_use]
pub fn analyze_source_la_without_console_contract(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(latin_pack());
    WITHOUT_CONSOLE_CONTRACT.with(|flag| flag.set(true));
    let fixture = analyze_source_with_config(source, config);
    WITHOUT_CONSOLE_CONTRACT.with(|flag| flag.set(false));
    fixture
}

// Set while a fixture asks for no hidden `norma:console` contract.
thread_local! {
    static WITHOUT_CONSOLE_CONTRACT: Cell<bool> = const { Cell::new(false) };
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

/// Typed stand-in for the hidden `norma:console` dependency of the deprecated I/O forms.
///
/// Mirrors the provider surface the rewrite needs: `Sink<T>` carries the `sinking` compiler
/// role, `ConsoleOut` and `ConsoleErr` implement `Sink<string>`, and `out` / `err` are constants
/// of those types, and `read_line` is a function returning `text`. Installing it under the
/// `norma:console` key puts it in the hidden
/// deprecated-I/O namespace, never in the fixture's lexical scope.
#[must_use]
pub fn console_stand_in() -> FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, InterfaceAppliedArg, InterfaceCallable, InterfaceGenericParam,
        InterfaceLibraryIdentity, InterfaceMethodExport, InterfaceNominalExport,
        InterfaceNominalKind, InterfaceNominalType, InterfaceParam, InterfaceStructExport,
        InterfaceTypeSnapshot,
    };
    use radix_syntax::{GenericParamKind, MemberVisibility};
    use radix_types::{Primitive, SemanticParamMode};

    // A fixture that explicitly imports `norma:console` installs this interface twice
    // (authored plus hidden deprecated-I/O namespace); identity-less nominals then read
    // as ambiguous. Carry the library identity on the interface and every nominal so
    // resolution binds by identity, as the real provider snapshot does.
    let library_identity = || InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["console".to_owned()],
    };
    let string = || InterfaceTypeSnapshot::Primitive(Primitive::String);
    let sink_of = |item: InterfaceTypeSnapshot| {
        InterfaceTypeSnapshot::Applied(
            Box::new(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                kind: InterfaceNominalKind::Interface,
                name: "Sink".to_owned(),
                identity: Some(library_identity()),
                kind_guessed: false,
            })),
            vec![InterfaceAppliedArg::Type(item)],
        )
    };
    let method =
        |name: &str, item: Option<InterfaceTypeSnapshot>, ret: Primitive| InterfaceMethodExport {
            name: name.to_owned(),
            callable: InterfaceCallable {
                mutates_receiver: Some(false),
                type_params: vec![],
                tensor_edge_policy_requirements: vec![],
                params: item
                    .map(|ty| {
                        vec![InterfaceParam {
                            ty,
                            mode: SemanticParamMode::Owned,
                            optional: false,
                            sponte: false,
                            axis: false,
                            has_default: false,
                        }]
                    })
                    .unwrap_or_default(),
                ret: Box::new(InterfaceTypeSnapshot::Primitive(ret)),
                err: None,
                is_async: false,
                is_generator: false,
                eligibility: None,
                device: None,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            },
            visibility: MemberVisibility::Public,
            unavailable: vec![],
        };
    let callable = |ret: Primitive| InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: vec![],
        tensor_edge_policy_requirements: vec![],
        params: vec![],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(ret)),
        err: None,
        is_async: false,
        is_generator: false,
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let mut interface = FileInterface::new();
    interface.identity = Some(library_identity());
    interface.insert(FileExport {
        name: "Sink".to_owned(),
        kind: FileExportKind::Interface(InterfaceNominalExport {
            name: "Sink".to_owned(),
            params: vec![InterfaceGenericParam::new("T", GenericParamKind::Type)],
            methods: vec![
                method(
                    "sink",
                    Some(InterfaceTypeSnapshot::Param("T".to_owned())),
                    Primitive::Void,
                ),
                method("flush", None, Primitive::Void),
            ],
            variants: vec![],
            shared_fields: vec![],
            radix_contract: Some("sinking".to_owned()),
        }),
    });
    interface.insert(FileExport {
        name: "read_line".to_owned(),
        kind: FileExportKind::Function(callable(Primitive::String)),
    });
    for (writer, channel) in [("ConsoleOut", "out"), ("ConsoleErr", "err")] {
        interface.insert(FileExport {
            name: writer.to_owned(),
            kind: FileExportKind::Struct(InterfaceStructExport {
                name: writer.to_owned(),
                is_json: false,
                implements: vec![sink_of(string())],
                params: vec![],
                fields: vec![],
                methods: vec![],
                annotation_contract: None,
            }),
        });
        interface.insert(FileExport {
            name: channel.to_owned(),
            kind: FileExportKind::Const(
                InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                    kind: InterfaceNominalKind::Struct,
                    name: writer.to_owned(),
                    identity: Some(library_identity()),
                    kind_guessed: false,
                }),
                None,
            ),
        });
    }
    interface
}

/// Analyze Latin source with the hidden `norma:console` stand-in installed, as the drivers
/// install the real provider for a program that uses a deprecated I/O form.
///
/// Inherits `analyze_source_with_config_la`'s pack-loading effects and panic conditions.
#[must_use]
pub fn analyze_source_with_console_la(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config
        .file_interfaces
        .insert(crate::deprecated_io::CONSOLE.to_owned(), console_stand_in());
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

/// Assert `la` analysis fails for `target` with an error diagnostic carrying `expected`.
///
/// # Panics
/// Panics unless Latin analysis fails and an error carries `expected`.
pub fn assert_rejects_with_id_for_target_la(source: &str, target: Target, expected: DiagnosticId) {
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
            .any(|err| err.is_error() && err.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?} ({}), got: {:?}",
        expected.code(),
        result.diagnostics
    );
}

/// Assert `la` analysis fails with an error diagnostic carrying `expected`.
///
/// # Panics
/// Panics unless Latin analysis fails and an error carries `expected`.
pub fn assert_rejects_with_id_la(source: &str, expected: DiagnosticId) {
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
            .any(|err| err.is_error() && err.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?} ({}), got: {:?}",
        expected.code(),
        result.diagnostics
    );
}

/// Assert `la` analysis fails with an error diagnostic carrying `expected` and matching non-`issue` `args`.
///
/// # Panics
/// Panics unless Latin analysis fails and an error carries `expected` and non-`issue` args equal to `args`.
pub fn assert_rejects_with_id_and_args_la(
    source: &str,
    expected: DiagnosticId,
    args: &[DiagnosticArg],
) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|err| {
            err.is_error()
                && err.diagnostic_id == Some(expected)
                && err
                    .args
                    .iter()
                    .filter(|arg| arg.name != "issue")
                    .eq(args.iter())
        }),
        "expected diagnostic {expected:?} ({}) with args {args:?}, got: {:?}",
        expected.code(),
        result.diagnostics
    );
}

/// Assert `la` analysis emits a warning carrying `expected`.
///
/// # Panics
/// Panics unless a Latin-analysis warning carries `expected`; errors may coexist.
pub fn assert_warns_with_id_la(source: &str, expected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|err| !err.is_error() && err.diagnostic_id == Some(expected)),
        "expected warning {expected:?} ({}), got: {:?}",
        expected.code(),
        result.diagnostics
    );
}

/// `la` analysis-path alias of [`assert_rejects_with_id_la`].
pub fn assert_analysis_rejects_with_id_la(source: &str, expected: DiagnosticId) {
    assert_rejects_with_id_la(source, expected);
}

/// `la` analysis-path alias of [`assert_accepts_la`].
///
/// # Panics
/// Panics under the same conditions as `assert_accepts_la`.
/// Latin wrappers can also panic on pack loading; parser invariant failures propagate.
pub fn assert_analysis_accepts_la(source: &str) {
    assert_accepts_la(source);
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
