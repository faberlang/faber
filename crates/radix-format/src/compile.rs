//! Analyze, re-emit, and check Faber source for the format/convert workflow.
//!
//! Input arrives as source text, a display/path name, a source session, and a separately chosen
//! output locale pack. Names that identify existing files may prepare package/import contracts
//! and read companion files; other names retain the single-module contract. The prepared session
//! preserves authored constants and selects the Faber target so analysis does not replace authored
//! compile-time bodies with evaluated values. Semantic analysis, not this file, constructs HIR.
//!
//! Re-emission consumes coherent analyzed HIR, its type/interner arenas, and normalized
//! presentation witnesses. Resolver spellings keep imported nominal/contract names and generated
//! companions printable. The emitter owns text layout and keyword spelling; this file owns
//! preparation, side-table handoff, and acceptance of its output. Discovery may analyze
//! providers, but this workflow emits this module only; it does not link a package.
//! The returned text is a body without frontmatter. Product callers own metadata reconstruction,
//! optional width wrapping, and writing the resulting document.
//!
//! Before returning text, the full workflow analyzes it under the output pack and compares
//! variant spellings, selected authored-type facts, and the canonical HIR fingerprint from
//! sibling `meaning`. A subsequent parse-only inventory check detects counted constructs lost
//! in HIR lowering. These are preservation gates, not a general proof of runtime equivalence;
//! expression-owned type sites are count-only and field sites are omitted from the type gate.
//!
//! Preparation, analysis, or emission failure returns diagnostics without output; preservation
//! refusals use `CODEGEN006`. This file does not write formatted files, print diagnostics, or
//! launch tools. Preparation can populate the caller's shared session memos, although the
//! caller's configuration is not changed. Separate analysis passes can reread embeds and other
//! inputs; this is not a filesystem snapshot. The loose `emit_from_analyzed` entry deliberately
//! bypasses preparation, presentation, and revalidation.

use crate::codegen::{CodegenError, Target};
use crate::driver::source_inventory::{LostConstruct, lost as lost_constructs, parse_inventory};
use crate::driver::{
    AnalyzeRequest, AnalyzedModule, ModuleImportContract, PackageKernelTemplateAdmissions, Session,
    adjust_diagnostic_lines_for_body, analyze_source_with_kernel_template_admissions,
    peel_raw_source,
};
use crate::locale::{KeywordSurface, LocalePack, latin_locale_pack};
use crate::program::compile::prepare_program_module_for_name;
use crate::{Diagnostic, FaberOutput};
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_function, walk_item};
use radix_hir::{
    HirExpression, HirExpressionKind, HirItem, HirItemKind, HirOwnerRef, HirSpaceExpr,
    HirSpaceExprKind, HirTypeForm, HirTypeFormArg, HirTypeFormHead, HirTypeSlot,
};
use radix_lexer::{Interner, TokenKind, lex, lex_with_locale_pack};
use radix_parser::parse;
use radix_syntax::TypeFormLevel;
use radix_syntax::{
    BlockStmt, CommentLine, ElseClause, IfBody, IfStmt, Stmt, StmtKind, Visitor, walk_stmt,
};
use radix_types::{
    AppliedArg, BitsWidth, GenericPolicyArg, Primitive, SpaceAxisValue, SpacePredicateExpr,
    SpacePredicateProjectionStep, SpaceRef, Type, TypeId,
};
use std::collections::{BTreeMap, BTreeSet};

/// Owned output and diagnostics from one checked Faber re-emission invocation.
///
/// Use `success` rather than diagnostic emptiness: warnings do not prevent success, while a
/// result without output is failure even if its diagnostic vector is empty. Public field
/// construction does not enforce the workflow's preservation checks.
#[derive(Debug)]
pub struct FaberReemitResult {
    /// Checked Faber body from the full workflow, without input frontmatter. `None` means
    /// preparation, analysis, emission, or a preservation gate failed; no partial source escapes.
    pub output: Option<FaberOutput>,
    /// Preparation failure, or input-analysis diagnostics followed by any emission/preservation
    /// refusal. Input-analysis lines include the frontmatter prefix while their spans remain
    /// body-relative. Successful output reanalysis does not append its diagnostics; an empty
    /// vector alone is not proof of successful output.
    pub diagnostics: Vec<Diagnostic>,
}

impl FaberReemitResult {
    /// Return true only when output is present and no diagnostic has error severity.
    ///
    /// Empty diagnostics permit success only with output; warnings and info do not block it.
    /// This inspects the result fields without rerunning analysis or preservation checks.
    pub fn success(&self) -> bool {
        self.output.is_some()
            && !self
                .diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error)
    }
}

/// Analyze source under `source_session` and re-emit it through `emit_pack`.
///
/// Driver analysis uses the prepared source session for peeling, lexing, parsing, imports,
/// and HIR construction. `emit_pack` selects the keyword surface and the reader for emitted-text
/// reanalysis and inventory parsing; it need not match the source locale. Input reader selection
/// still follows explicit-session, frontmatter, session-default, then default-reader precedence.
///
/// `source` is the complete input document, including any frontmatter. `name` supplies
/// diagnostic context and, when it names an existing file, package/import resolution context.
/// The workflow preserves authored constants and selects the Faber target in its prepared
/// session, normalizes presentation witnesses, and carries imported/generated spellings into
/// the emitter. Success returns the emitted body without frontmatter, not a rewritten raw
/// document or a guarantee that a second format pass is byte-identical.
///
/// The caller's configuration is unchanged, but preparation may populate shared session memos
/// and read imports, manifests, locale packs, and embeds. This route does not apply the warning
/// promotion performed by `compile_analyzed`: input-analysis warnings remain non-fatal here.
/// No output is written, no diagnostics are printed, and no external tools are launched.
///
/// # Errors
///
/// Failure is represented by `output: None` and diagnostics, not a `Result`. Preparation and
/// analysis failures return directly; emitter failures append a codegen diagnostic. Reanalysis,
/// spelling/type/HIR differences, and inventory loss append a `CODEGEN006` refusal. Emitted-text
/// reanalysis merges target-locale library packs and enforces full target-pack library projection,
/// matching `faber check`. Success retains input-analysis diagnostics but not warnings from
/// successful output reanalysis.
#[must_use]
pub fn reemit_faber(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
) -> FaberReemitResult {
    reemit_faber_with_extra_contract(source_session, emit_pack, name, source, None)
}

/// Stage reached by a checked Faber re-emission invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaberReemitStage {
    /// Source preparation, package/import contract discovery, or locale-pack setup.
    Prepare,
    /// Lexing, parsing, and semantic analysis of the input source.
    SourceAnalysis,
    /// HIR-to-Faber source generation (including library locale-pack merging).
    Emit,
    /// Inline comment preservation across source and emitted syntax boundaries.
    CommentPreserve,
    /// Emitted-source reanalysis, spelling/type/HIR fingerprinting, or structure checks.
    Revalidate,
    /// All stages completed with verified output and no error diagnostics.
    Complete,
}

impl FaberReemitStage {
    /// Return the stable lowercase identifier for this stage.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::SourceAnalysis => "source_analysis",
            Self::Emit => "emit",
            Self::CommentPreserve => "comment_preserve",
            Self::Revalidate => "revalidate",
            Self::Complete => "complete",
        }
    }
}

/// Internal generator mode for verifying fail-closed staged re-emission behavior.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReemitGeneratorMode {
    /// Invoke `FaberCodegen::generate` normally.
    Normal,
    /// Skip invoking the generator and fail closed at [`FaberReemitStage::Emit`].
    Disabled,
    /// Substitute a sentinel body for generator output so downstream checks must reject it.
    InjectSentinel(String),
}

/// Staged outcome and separated diagnostics from one checked Faber re-emission invocation.
#[derive(Debug)]
pub struct StagedFaberReemitResult {
    /// Final stage reached (`Complete` on success, or the exact stage that failed).
    pub stage: FaberReemitStage,
    /// Whether semantic analysis of the input source was invoked.
    pub analysis_ran: bool,
    /// Whether the HIR-to-Faber generator step executed.
    pub generator_invoked: bool,
    /// Whether generator output was substituted by a probe rather than emitted by
    /// `FaberCodegen::generate`.
    pub generator_substituted: bool,
    /// Whether emitted-source reanalysis executed.
    pub reanalysis_ran: bool,
    /// Whether emitted-source reanalysis and all preservation gates passed.
    pub reanalysis_passed: bool,
    /// Checked Faber body (`Some` only when `stage == Complete` and no error diagnostics exist).
    pub output: Option<FaberOutput>,
    /// Failing generated body captured when `CommentPreserve`, `Revalidate`, or generator
    /// substitution fails. Never placed in `output`.
    pub failed_generated_body: Option<String>,
    /// Diagnostics produced during `Prepare` or `SourceAnalysis`.
    pub source_diagnostics: Vec<Diagnostic>,
    /// Diagnostics produced during `Emit`, `CommentPreserve`, or `Revalidate`.
    pub post_source_diagnostics: Vec<Diagnostic>,
    /// Underlying structured diagnostics captured when emitted-source preparation or reanalysis
    /// fails (for example beneath an `E0049` summary refusal).
    pub reanalysis_diagnostics: Vec<Diagnostic>,
}

impl StagedFaberReemitResult {
    /// Return true only when all stages completed with output and no error diagnostics.
    #[must_use]
    pub fn success(&self) -> bool {
        self.stage == FaberReemitStage::Complete
            && self.generator_invoked
            && !self.generator_substituted
            && self.output.is_some()
            && !self
                .source_diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error)
            && !self
                .post_source_diagnostics
                .iter()
                .any(radix_diagnostics::Diagnostic::is_error)
    }

    /// Collapse into the legacy flat [`FaberReemitResult`], preserving diagnostic ordering.
    #[must_use]
    pub fn into_reemit_result(self) -> FaberReemitResult {
        let mut diagnostics = self.source_diagnostics;
        diagnostics.extend(self.post_source_diagnostics);
        FaberReemitResult {
            output: self.output,
            diagnostics,
        }
    }
}

/// Analyze source under `source_session` and re-emit it through `emit_pack`, returning exact
/// stage completion flags and separated source vs. post-source diagnostics.
#[must_use]
pub fn reemit_faber_staged(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
) -> StagedFaberReemitResult {
    reemit_faber_staged_inner(
        source_session,
        emit_pack,
        name,
        source,
        None,
        true,
        &ReemitGeneratorMode::Normal,
    )
}

/// Run staged Faber re-emission under an explicit [`ReemitGeneratorMode`] probe.
#[must_use]
#[doc(hidden)]
pub fn reemit_faber_staged_with_mode(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
    mode: &ReemitGeneratorMode,
) -> StagedFaberReemitResult {
    reemit_faber_staged_inner(source_session, emit_pack, name, source, None, true, mode)
}

/// Re-emit one Faber source unit while merging an optional extra [`ModuleImportContract`]
/// (used by `faber migrate` to normalize `+++ faber test` sections against their sibling program).
#[must_use]
#[doc(hidden)]
pub fn reemit_faber_with_extra_contract(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
    extra_contract: Option<&ModuleImportContract>,
) -> FaberReemitResult {
    reemit_faber_staged_inner(
        source_session,
        emit_pack,
        name,
        source,
        extra_contract,
        true,
        &ReemitGeneratorMode::Normal,
    )
    .into_reemit_result()
}

pub(super) fn reemit_faber_staged_inner(
    source_session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
    extra_contract: Option<&ModuleImportContract>,
    allow_collision_probe: bool,
    generator_mode: &ReemitGeneratorMode,
) -> StagedFaberReemitResult {
    // Discovery runs only for names that identify existing files: those may carry package
    // export context. Other names keep empty contracts; analysis still covers this module only.
    let mut prepared = match prepare_program_module_for_name(name, source, source_session) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return StagedFaberReemitResult {
                stage: FaberReemitStage::Prepare,
                analysis_ran: false,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                output: None,
                failed_generated_body: None,
                source_diagnostics: vec![*diagnostic],
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            };
        }
    };
    if let Some(extra) = extra_contract {
        merge_extra_contract(&mut prepared.contract, extra);
    }
    let mut session = prepared.session;
    // Preserve expressions rather than their folded values: the output check clones this
    // session and must compare the same authored forms on both sides.
    session.config.keep_authored_constants = true;
    // Re-emission is the HirFaber path whichever session the caller passed:
    // the driver evaluates `comptime` bodies only for other targets, and a
    // block-level body keeps no authored copy, so evaluating here would print
    // its literal value in place of the author's body.
    session.config.target = Target::HirFaber;
    if let Ok(peeled) = peel_raw_source(name, source)
        && let Some(Ok(file_routes)) = peeled
            .frontmatter
            .as_ref()
            .and_then(crate::driver::FileFrontmatter::routes_result)
    {
        session.config.route_aliases.extend(file_routes);
    }
    let admissions = own_kernel_template_admissions(&session, name, source);
    let mut analysis = match analyze_source_with_kernel_template_admissions(
        &session,
        name,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
        &admissions,
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => {
            return StagedFaberReemitResult {
                stage: FaberReemitStage::SourceAnalysis,
                analysis_ran: true,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                output: None,
                failed_generated_body: None,
                source_diagnostics: diagnostics,
                post_source_diagnostics: Vec::new(),
                reanalysis_diagnostics: Vec::new(),
            };
        }
    };

    // Inline comments are parser-owned source trivia. Reattach them to the corresponding
    // canonical syntax boundaries after HIR emission, whose semantic nodes intentionally do
    // not carry same-line comments.

    // Reconcile finalized HIR witnesses before the emitter indexes authored
    // forms. This keeps direct re-emission on the same artifact contract as
    // the FHIR writer without changing the semantic analysis pass.
    crate::hir::presentation_witness::normalize_presentation_witnesses(
        &analysis.hir,
        &mut analysis.presentation,
        &analysis.types,
    );

    let mut effective_emit_pack = emit_pack.clone();
    if !prepared.library_package_roots.is_empty()
        && let Err(err) = crate::locale::merge_library_locale_packs(
            &mut effective_emit_pack,
            &prepared.library_package_roots,
        )
    {
        // Keep `reemit_faber` diagnostics identical on library-pack load failure.
        return StagedFaberReemitResult {
            stage: FaberReemitStage::Emit,
            analysis_ran: true,
            generator_invoked: false,
            generator_substituted: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            output: None,
            failed_generated_body: None,
            source_diagnostics: Vec::new(),
            post_source_diagnostics: vec![
                Diagnostic::from_id_bridged_with_message(
                    crate::diagnostics::DiagnosticId::LibraryLocalePackLoadFailed,
                    format!(
                        "failed to load library locale pack: {}",
                        crate::locale::format_locale_pack_load_error(&err)
                    ),
                )
                .with_phase(crate::diagnostics::DiagnosticPhase::Lex)
                .with_file(name.to_owned()),
            ],
            reanalysis_diagnostics: Vec::new(),
        };
    }

    // An explicit reader pack drives a reader-locale emit: keywords and
    // library members localize while glyph-shape sugar (e.g. template
    // application `"…"(args)`) is kept.
    let surface = KeywordSurface::locale(&effective_emit_pack);
    // Imported nominal types have no local definition name; carry their
    // qualified source spelling (`base.Vector3`) projected into the target
    // locale so the re-emit prints the localized namespace spelling instead of
    // the `def_N` fallback. Compiler-generated backward companions ride the
    // same DefId→spelling map: they have no HIR definition for the name
    // collector to find.
    let imported_spellings = analysis
        .resolver
        .imported_spellings_for_locale(&analysis.interner, Some(&effective_emit_pack));
    let imported_library = analysis
        .resolver
        .imported_library_members(&analysis.interner);
    let mut by_def = imported_spellings.by_def;
    by_def.extend(
        analysis
            .resolver
            .generated_companion_spellings(&analysis.interner),
    );
    by_def.extend(
        analysis
            .radix_lanes
            .generated_companion_spellings(&analysis.interner),
    );
    for (def_id, spelling) in
        imported_contract_spellings(&analysis.hir, &analysis.resolver, &analysis.interner)
    {
        by_def.entry(def_id).or_insert(spelling);
    }
    let source_diagnostics = std::mem::take(&mut analysis.diagnostics);
    let (generated, generator_invoked, generator_substituted) = match generator_mode {
        ReemitGeneratorMode::Normal => (
            crate::codegen::faber::FaberCodegen::new(&analysis.types, &analysis.interner)
                .with_imported_spellings(
                    &imported_spellings.by_type,
                    &by_def,
                    &imported_spellings.by_def_pattern,
                )
                .with_imported_library_members(&imported_library)
                .with_deprecations(&analysis.deprecations)
                .with_normalizers(session.config.normalize.clone())
                .with_format_style(session.config.format_style)
                .with_format_width(session.config.format_width)
                .generate(
                    &analysis.hir,
                    &analysis.presentation,
                    &crate::codegen::faber::LocaleKeywordBridge(surface),
                )
                .map(|output| output.code),
            true,
            false,
        ),
        ReemitGeneratorMode::Disabled => {
            return StagedFaberReemitResult {
                stage: FaberReemitStage::Emit,
                analysis_ran: true,
                generator_invoked: false,
                generator_substituted: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                output: None,
                failed_generated_body: None,
                source_diagnostics,
                post_source_diagnostics: vec![Diagnostic::codegen_error(
                    "Faber generator disabled by probe",
                )],
                reanalysis_diagnostics: Vec::new(),
            };
        }
        ReemitGeneratorMode::InjectSentinel(sentinel) => (Ok(sentinel.clone()), false, true),
    };
    match generated {
        Ok(generated_code) => {
            let code = match preserve_inline_comments(
                &session,
                &effective_emit_pack,
                name,
                source,
                &generated_code,
            ) {
                Ok(code) => code,
                Err(message) => {
                    return StagedFaberReemitResult {
                        stage: FaberReemitStage::CommentPreserve,
                        analysis_ran: true,
                        generator_invoked,
                        generator_substituted,
                        reanalysis_ran: false,
                        reanalysis_passed: false,
                        output: None,
                        failed_generated_body: Some(generated_code),
                        source_diagnostics,
                        post_source_diagnostics: vec![Diagnostic::codegen_error(&message)],
                        reanalysis_diagnostics: Vec::new(),
                    };
                }
            };
            let output = FaberOutput { code };
            // Structure comes after revalidation so the emitted text is known to
            // parse; it stays out of `revalidate_emitted_output`, which compares
            // analyzed facts and not statement structure.
            let mut reanalysis_ran = false;
            let mut reanalysis_diagnostics = Vec::new();
            let checked = revalidate_emitted_output_with_extra_contract_tracked(
                &session,
                name,
                &output.code,
                &analysis,
                &effective_emit_pack,
                extra_contract,
                &mut reanalysis_ran,
                &mut reanalysis_diagnostics,
            )
            .and_then(|()| {
                // Non-preserve styles (`Canonical`, `Compact`) intentionally reshape
                // surface syntax (braced vs `∴`/`ergo` bodies, braced vs bare annotations,
                // template sugar, kernel heads), so parse-only surface counts are expected
                // to differ while reanalysis and canonical HIR meaning still guard semantics.
                if session.config.format_style.is_preserve() {
                    check_structure(&session, &effective_emit_pack, name, source, &output.code)
                } else {
                    Ok(())
                }
            });
            match checked {
                Ok(()) => {
                    if source_diagnostics.iter().any(Diagnostic::is_error) {
                        StagedFaberReemitResult {
                            stage: FaberReemitStage::SourceAnalysis,
                            analysis_ran: true,
                            generator_invoked,
                            generator_substituted,
                            reanalysis_ran,
                            reanalysis_passed: true,
                            output: None,
                            failed_generated_body: None,
                            source_diagnostics,
                            post_source_diagnostics: Vec::new(),
                            reanalysis_diagnostics,
                        }
                    } else if !generator_invoked || generator_substituted {
                        StagedFaberReemitResult {
                            stage: FaberReemitStage::Emit,
                            analysis_ran: true,
                            generator_invoked,
                            generator_substituted,
                            reanalysis_ran,
                            reanalysis_passed: true,
                            output: None,
                            failed_generated_body: Some(output.code),
                            source_diagnostics,
                            post_source_diagnostics: vec![Diagnostic::codegen_error(
                                "Faber generator output substituted by probe",
                            )],
                            reanalysis_diagnostics,
                        }
                    } else {
                        StagedFaberReemitResult {
                            stage: FaberReemitStage::Complete,
                            analysis_ran: true,
                            generator_invoked,
                            generator_substituted,
                            reanalysis_ran,
                            reanalysis_passed: true,
                            output: Some(output),
                            failed_generated_body: None,
                            source_diagnostics,
                            post_source_diagnostics: Vec::new(),
                            reanalysis_diagnostics,
                        }
                    }
                }
                Err(diagnostic) => {
                    let diagnostic = attribute_collision(
                        source_session,
                        &session,
                        &effective_emit_pack,
                        name,
                        source,
                        extra_contract,
                        allow_collision_probe,
                        *diagnostic,
                    );
                    StagedFaberReemitResult {
                        stage: FaberReemitStage::Revalidate,
                        analysis_ran: true,
                        generator_invoked,
                        generator_substituted,
                        reanalysis_ran,
                        reanalysis_passed: false,
                        output: None,
                        failed_generated_body: Some(output.code),
                        source_diagnostics,
                        post_source_diagnostics: vec![diagnostic],
                        reanalysis_diagnostics,
                    }
                }
            }
        }
        Err(err) => StagedFaberReemitResult {
            stage: FaberReemitStage::Emit,
            analysis_ran: true,
            generator_invoked,
            generator_substituted,
            reanalysis_ran: false,
            reanalysis_passed: false,
            output: None,
            failed_generated_body: None,
            source_diagnostics,
            post_source_diagnostics: vec![
                Diagnostic::codegen_error(&err.message).with_args(err.args),
            ],
            reanalysis_diagnostics: Vec::new(),
        },
    }
}

/// One syntactic boundary that can carry an accepted end-of-line comment.
#[derive(Clone, Copy)]
enum InlineCommentSlot {
    Statement(usize),
    BlockOpener(usize),
    ClassOpener(usize),
    ClassMember(usize),
}

/// A source comment and the syntax boundary that owns it.
struct InlineCommentAttachment {
    slot: InlineCommentSlot,
    text: String,
}

/// Ordered syntax positions used to carry parser-owned comments through HIR re-emission.
#[derive(Default)]
struct InlineCommentInventory {
    statement_starts: Vec<u32>,
    statement_ends: Vec<u32>,
    block_opener_starts: Vec<u32>,
    block_openers: Vec<Option<u32>>,
    class_opener_starts: Vec<u32>,
    class_openers: Vec<Option<u32>>,
    class_member_starts: Vec<u32>,
    class_members: Vec<u32>,
    comments: Vec<InlineCommentAttachment>,
    depth_exceeded: bool,
}

/// Reattach comments at the corresponding emitted syntax boundary.
///
/// Faber HIR intentionally omits inline-comment syntax. The source and emitted
/// parses retain stable source-order slots for statements, block openers, class
/// openers, and class members; matching those slots lets canonical emission
/// change whitespace without moving a comment to another line or owner.
fn preserve_inline_comments(
    session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
    emitted: &str,
) -> Result<String, String> {
    let peeled = peel_raw_source(name, source)
        .map_err(|_| "could not peel source for comment preservation".to_owned())?;
    // The source locale comes from the peeled header (or an explicit CLI
    // pack), so a source-declared locale lexes its own comments correctly.
    let mut locale_diagnostics = Vec::new();
    let source_pack = crate::driver::resolve_peeled_lex_pack(
        session,
        &peeled,
        &mut locale_diagnostics,
    )
    .map_err(|()| {
        format!("could not resolve source locale while preserving comments: {locale_diagnostics:?}")
    })?;
    let source_pack = source_pack.as_ref();
    let lexed = match source_pack {
        Some(pack) => lex_with_locale_pack(peeled.body, pack),
        None => lex(peeled.body),
    };
    if !lexed
        .tokens
        .iter()
        .any(|token| matches!(token.kind, TokenKind::InlineLineComment(_)))
    {
        return Ok(emitted.to_owned());
    }
    let source_inventory = parse_inline_comment_inventory(peeled.body, source_pack)?;
    let emitted_inventory = parse_inline_comment_inventory(emitted, Some(emit_pack))?;
    if session.config.format_style.is_canonical() {
        return promote_inline_comments(emitted, &source_inventory, &emitted_inventory);
    }
    let strict_all_slots = session.config.format_style.is_preserve();
    let needs_statements = strict_all_slots
        || source_inventory
            .comments
            .iter()
            .any(|comment| matches!(comment.slot, InlineCommentSlot::Statement(_)));
    let needs_blocks = strict_all_slots
        || source_inventory
            .comments
            .iter()
            .any(|comment| matches!(comment.slot, InlineCommentSlot::BlockOpener(_)));
    let needs_class_openers = strict_all_slots
        || source_inventory
            .comments
            .iter()
            .any(|comment| matches!(comment.slot, InlineCommentSlot::ClassOpener(_)));
    let needs_class_members = strict_all_slots
        || source_inventory
            .comments
            .iter()
            .any(|comment| matches!(comment.slot, InlineCommentSlot::ClassMember(_)));
    if (needs_statements
        && source_inventory.statement_ends.len() != emitted_inventory.statement_ends.len())
        || (needs_blocks
            && source_inventory.block_openers.len() != emitted_inventory.block_openers.len())
        || (needs_class_openers
            && source_inventory.class_openers.len() != emitted_inventory.class_openers.len())
        || (needs_class_members
            && source_inventory.class_members.len() != emitted_inventory.class_members.len())
    {
        return Err(format!(
            "formatted syntax boundaries do not match source comment owners (statements {} vs {}, blocks {} vs {}, class openers {} vs {}, class members {} vs {})",
            source_inventory.statement_ends.len(),
            emitted_inventory.statement_ends.len(),
            source_inventory.block_openers.len(),
            emitted_inventory.block_openers.len(),
            source_inventory.class_openers.len(),
            emitted_inventory.class_openers.len(),
            source_inventory.class_members.len(),
            emitted_inventory.class_members.len()
        ));
    }

    let mut insertions = Vec::with_capacity(source_inventory.comments.len());
    for comment in source_inventory.comments {
        let is_block_opener = matches!(comment.slot, InlineCommentSlot::BlockOpener(_));
        let offset = match comment.slot {
            InlineCommentSlot::Statement(index) => source_inventory
                .statement_ends
                .get(index)
                .and_then(|_| emitted_inventory.statement_ends.get(index))
                .copied(),
            InlineCommentSlot::BlockOpener(index) => source_inventory
                .block_openers
                .get(index)
                .and_then(|_| emitted_inventory.block_openers.get(index))
                .copied()
                .flatten(),
            InlineCommentSlot::ClassOpener(index) => source_inventory
                .class_openers
                .get(index)
                .and_then(|_| emitted_inventory.class_openers.get(index))
                .copied()
                .flatten(),
            InlineCommentSlot::ClassMember(index) => source_inventory
                .class_members
                .get(index)
                .and_then(|_| emitted_inventory.class_members.get(index))
                .copied(),
        }
        .ok_or_else(|| {
            "could not match an inline comment to its formatted syntax boundary".to_owned()
        })?;
        insertions.push((offset as usize, is_block_opener, comment.text));
    }
    insertions.sort_by_key(|insertion| std::cmp::Reverse(insertion.0));
    let mut preserved = emitted.to_owned();
    for (offset, is_block_opener, text) in insertions {
        if offset > preserved.len() || !preserved.is_char_boundary(offset) {
            return Err("formatted comment boundary was not a UTF-8 source position".to_owned());
        }
        if is_block_opener && preserved[offset..].starts_with('}') {
            let line_start = preserved[..offset]
                .rfind('\n')
                .map_or(0, |newline| newline + 1);
            let indent: String = preserved[line_start..offset]
                .chars()
                .take_while(|ch| *ch == ' ' || *ch == '\t')
                .collect();
            preserved.insert_str(offset, &format!(" #{text}\n{indent}"));
        } else {
            preserved.insert_str(offset, &format!(" #{text}"));
        }
    }
    Ok(preserved)
}

/// Promote end-of-line comments to standalone `# …` lines above their owning construct for
/// whitespace-irrelevant `Canonical` output.
///
/// Only slot families that actually carry comments are required to match in count, so expanding
/// compact `∴` bodies elsewhere in the file does not block promoting an unrelated comment.
/// Insertion walks upward past contiguous `@ …` annotation lines so promoted comments never
/// split an annotation stack from its declaration, and inserts a blank line above the comment
/// whenever the immediately preceding line is code.
fn promote_inline_comments(
    emitted: &str,
    source_inventory: &InlineCommentInventory,
    emitted_inventory: &InlineCommentInventory,
) -> Result<String, String> {
    let mut needs_stmts = false;
    let mut needs_blocks = false;
    let mut needs_classes = false;
    let mut needs_members = false;
    for comment in &source_inventory.comments {
        match comment.slot {
            InlineCommentSlot::Statement(_) => needs_stmts = true,
            InlineCommentSlot::BlockOpener(_) => needs_blocks = true,
            InlineCommentSlot::ClassOpener(_) => needs_classes = true,
            InlineCommentSlot::ClassMember(_) => needs_members = true,
        }
    }
    if (needs_stmts
        && source_inventory.statement_starts.len() != emitted_inventory.statement_starts.len())
        || (needs_blocks
            && source_inventory.block_opener_starts.len()
                != emitted_inventory.block_opener_starts.len())
        || (needs_classes
            && source_inventory.class_opener_starts.len()
                != emitted_inventory.class_opener_starts.len())
        || (needs_members
            && source_inventory.class_member_starts.len()
                != emitted_inventory.class_member_starts.len())
    {
        return Err(format!(
            "formatted syntax boundaries do not match source comment owners (statements {} vs {}, blocks {} vs {}, class openers {} vs {}, class members {} vs {})",
            source_inventory.statement_starts.len(),
            emitted_inventory.statement_starts.len(),
            source_inventory.block_opener_starts.len(),
            emitted_inventory.block_opener_starts.len(),
            source_inventory.class_opener_starts.len(),
            emitted_inventory.class_opener_starts.len(),
            source_inventory.class_member_starts.len(),
            emitted_inventory.class_member_starts.len()
        ));
    }

    let mut grouped: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for comment in &source_inventory.comments {
        let anchor = match comment.slot {
            InlineCommentSlot::Statement(index) => {
                emitted_inventory.statement_starts.get(index).copied()
            }
            InlineCommentSlot::BlockOpener(index) => {
                emitted_inventory.block_opener_starts.get(index).copied()
            }
            InlineCommentSlot::ClassOpener(index) => {
                emitted_inventory.class_opener_starts.get(index).copied()
            }
            InlineCommentSlot::ClassMember(index) => {
                emitted_inventory.class_member_starts.get(index).copied()
            }
        }
        .ok_or_else(|| {
            "could not match an inline comment to its formatted syntax boundary".to_owned()
        })? as usize;
        if anchor > emitted.len() || !emitted.is_char_boundary(anchor) {
            return Err("formatted comment boundary was not a UTF-8 source position".to_owned());
        }
        let insert_pos = promoted_comment_insert_pos(emitted, anchor);
        grouped
            .entry(insert_pos)
            .or_default()
            .push(comment.text.clone());
    }

    let mut promoted = emitted.to_owned();
    for (insert_pos, texts) in grouped.into_iter().rev() {
        let line_end = promoted[insert_pos..]
            .find('\n')
            .map_or(promoted.len(), |offset| insert_pos + offset);
        let indent: String = promoted[insert_pos..line_end]
            .chars()
            .take_while(|ch| *ch == ' ' || *ch == '\t')
            .collect();
        let needs_blank = promoted_comment_needs_blank_before(&promoted, insert_pos);
        let mut block = String::new();
        if needs_blank {
            block.push('\n');
        }
        for text in texts {
            block.push_str(&indent);
            block.push('#');
            block.push_str(&text);
            block.push('\n');
        }
        promoted.insert_str(insert_pos, &block);
    }
    Ok(promoted)
}

/// Find the line-start byte offset above `anchor`, stepping upward past any contiguous `@ …`
/// annotation lines attached to the same item so a promoted comment precedes its annotations.
fn promoted_comment_insert_pos(text: &str, anchor: usize) -> usize {
    let mut line_start = text[..anchor].rfind('\n').map_or(0, |newline| newline + 1);
    while line_start > 0 {
        let prev_end = line_start - 1;
        let prev_start = text[..prev_end]
            .rfind('\n')
            .map_or(0, |newline| newline + 1);
        let prev_trimmed = text[prev_start..prev_end].trim();
        if prev_trimmed.starts_with('@') {
            line_start = prev_start;
        } else {
            break;
        }
    }
    line_start
}

/// Whether a promoted comment inserted at `insert_pos` needs a separating blank line above it.
fn promoted_comment_needs_blank_before(text: &str, insert_pos: usize) -> bool {
    if insert_pos == 0 {
        return false;
    }
    let prev_end = insert_pos - 1;
    let prev_start = text[..prev_end]
        .rfind('\n')
        .map_or(0, |newline| newline + 1);
    let prev_trimmed = text[prev_start..prev_end].trim();
    !prev_trimmed.is_empty() && !prev_trimmed.ends_with('{') && !prev_trimmed.starts_with('#')
}

/// Parse one source body and inventory every comment-bearing syntax position.
fn parse_inline_comment_inventory(
    source: &str,
    pack: Option<&LocalePack>,
) -> Result<InlineCommentInventory, String> {
    let lexed = match pack {
        Some(pack) => lex_with_locale_pack(source, pack),
        None => lex(source),
    };
    let braces: Vec<u32> = lexed
        .tokens
        .iter()
        .filter_map(|token| (token.kind == TokenKind::LBrace).then_some(token.span.start))
        .collect();
    let parsed = parse(lexed);
    if !parsed.success() {
        return Err(format!(
            "could not parse source while preserving inline comments: {:?}",
            parsed.errors
        ));
    }
    let Some(program) = parsed.program.as_ref() else {
        return Err("successful parse has no program".to_owned());
    };
    let mut inventory = InlineCommentInventory::default();
    {
        let mut visitor = InlineCommentCollector {
            inventory: &mut inventory,
            braces: &braces,
            interner: &parsed.interner,
        };
        for stmt in &program.statements {
            visitor.visit_stmt(stmt);
        }
    }
    if inventory.depth_exceeded {
        return Err("inline-comment syntax traversal exceeded its depth limit".to_owned());
    }
    Ok(inventory)
}

/// Visitor that inventories statement, opener, and member comment slots.
struct InlineCommentCollector<'a> {
    inventory: &'a mut InlineCommentInventory,
    braces: &'a [u32],
    interner: &'a Interner,
}

impl InlineCommentCollector<'_> {
    fn comment(&self, slot: InlineCommentSlot, comment: &CommentLine) -> InlineCommentAttachment {
        InlineCommentAttachment {
            slot,
            text: self.interner.resolve(comment.text).to_owned(),
        }
    }

    fn opener_after(&self, start: u32, end: u32) -> Option<u32> {
        self.braces
            .iter()
            .copied()
            .find(|position| *position >= start && *position < end)
            .map(|position| position + 1)
    }

    /// Synthesize a placeholder block-opener slot for an unbraced `ergo`/`∴` branch body
    /// so `Canonical`/`Compact` reshaping between braced and unbraced forms keeps block-opener
    /// indices aligned when promoting or reattaching inline comments.
    fn push_placeholder_block(&mut self, start: u32) {
        self.inventory.block_opener_starts.push(start);
        self.inventory.block_openers.push(None);
    }

    fn visit_if_body(&mut self, body: &IfBody) {
        match body {
            IfBody::Block(block) => self.visit_block(block),
            IfBody::Then(stmt) => {
                self.push_placeholder_block(stmt.span.start);
                self.visit_stmt(stmt);
            }
        }
    }

    fn visit_if_stmt(&mut self, if_stmt: &IfStmt) {
        self.visit_expr(&if_stmt.cond);
        self.visit_if_body(&if_stmt.then);
        if let Some(catch) = &if_stmt.catch {
            self.visit_block(&catch.body);
        }
        if let Some(else_) = &if_stmt.else_ {
            self.visit_else_clause(else_);
        }
    }

    fn visit_else_clause(&mut self, clause: &ElseClause) {
        match clause {
            ElseClause::ElseIf { stmt, .. } => self.visit_if_stmt(stmt),
            ElseClause::Block { body, catch, .. } => {
                self.visit_block(body);
                if let Some(catch) = catch {
                    self.visit_block(&catch.body);
                }
            }
            ElseClause::Stmt { stmt, catch, .. } => {
                self.push_placeholder_block(stmt.span.start);
                self.visit_stmt(stmt);
                if let Some(catch) = catch {
                    self.visit_block(&catch.body);
                }
            }
        }
    }
}

impl Visitor for InlineCommentCollector<'_> {
    fn on_depth_exceeded(&mut self, _exceeded: radix_syntax::DepthExceeded) {
        self.inventory.depth_exceeded = true;
    }

    fn visit_stmt(&mut self, stmt: &Stmt) {
        let index = self.inventory.statement_ends.len();
        self.inventory.statement_starts.push(stmt.span.start);
        self.inventory.statement_ends.push(stmt.span.end);
        if let Some(comment) = &stmt.trailing_comment {
            self.inventory
                .comments
                .push(self.comment(InlineCommentSlot::Statement(index), comment));
        }
        match &stmt.kind {
            StmtKind::Class(class) => {
                let index = self.inventory.class_openers.len();
                self.inventory.class_opener_starts.push(stmt.span.start);
                self.inventory
                    .class_openers
                    .push(self.opener_after(stmt.span.start, stmt.span.end));
                if let Some(comment) = &class.opener_comment {
                    self.inventory
                        .comments
                        .push(self.comment(InlineCommentSlot::ClassOpener(index), comment));
                }
                for member in &class.members {
                    let index = self.inventory.class_members.len();
                    self.inventory.class_member_starts.push(member.span.start);
                    self.inventory.class_members.push(member.span.end);
                    if let Some(comment) = &member.trailing_comment {
                        self.inventory
                            .comments
                            .push(self.comment(InlineCommentSlot::ClassMember(index), comment));
                    }
                }
                walk_stmt(self, stmt);
            }
            StmtKind::If(if_stmt) => self.visit_if_stmt(if_stmt),
            StmtKind::Switch(sw) => {
                self.visit_expr(&sw.expr);
                for case in &sw.cases {
                    for value in &case.values {
                        self.visit_expr(value);
                    }
                    self.visit_if_body(&case.body);
                }
                if let Some(default) = &sw.default {
                    self.visit_if_body(&default.body);
                }
                if let Some(catch) = &sw.catch {
                    self.visit_block(&catch.body);
                }
            }
            StmtKind::Match(m) => {
                for subject in &m.subjects {
                    self.visit_expr(subject);
                }
                for arm in &m.arms {
                    self.visit_if_body(&arm.body);
                }
                if let Some(default) = &m.default {
                    self.visit_if_body(&default.body);
                }
            }
            StmtKind::Guard(guard) => {
                for clause in &guard.clauses {
                    self.visit_expr(&clause.cond);
                    self.visit_if_body(&clause.body);
                }
            }
            StmtKind::Entry(entry) => {
                if let Some(exitus) = &entry.exitus {
                    self.visit_expr(exitus);
                }
                self.visit_if_body(&entry.body);
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_block(&mut self, block: &BlockStmt) {
        let index = self.inventory.block_openers.len();
        self.inventory.block_opener_starts.push(block.span.start);
        self.inventory
            .block_openers
            .push(self.opener_after(block.span.start, block.span.end));
        if let Some(comment) = &block.opener_comment {
            self.inventory
                .comments
                .push(self.comment(InlineCommentSlot::BlockOpener(index), comment));
        }
        if block.statements.is_empty() {
            // Synthesize a placeholder statement slot matching a sole `tacet`/`pass` body
            // so Canonical (`{}` -> `{ tacet }`) and Compact (`{ tacet }` -> `{}`) keep
            // statement slot indices aligned for inline comment promotion/reattachment.
            self.inventory.statement_starts.push(block.span.start);
            self.inventory.statement_ends.push(block.span.end);
            return;
        }
        for stmt in &block.statements {
            self.visit_stmt(stmt);
        }
    }

    fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
        if let radix_syntax::ExprKind::Closure(closure) = &expr.kind
            && let radix_syntax::ClosureBody::Expr(body_expr) = &closure.body
        {
            // Synthesize placeholder block-opener and statement slots matching the braced
            // `{ redde expr }` shape so Canonical/Compact closure reshaping keeps statement
            // and block slot indices aligned when promoting or reattaching inline comments.
            self.inventory
                .block_opener_starts
                .push(body_expr.span.start);
            self.inventory.block_openers.push(None);
            self.inventory.statement_starts.push(body_expr.span.start);
            self.inventory.statement_ends.push(body_expr.span.end);
        }
        radix_syntax::walk_expr(self, expr);
    }
}

/// Carry this module's own exported declarations into format analysis.
///
/// Package analysis supplies this same export surface before its per-module
/// orphan check, and the single-file check route computes it unconditionally;
/// formatting aligns with that route instead of gating on a manifest-backed
/// package, so a standalone `@ public` size-generic kernel template is
/// admitted exactly as `faber check` admits it. Only public-tier exports
/// admit (see [`PackageKernelTemplateAdmissions`]), so private, internal, and
/// unmarked generic kernels stay fail-closed. Source that cannot yield a
/// peeled and parsed program keeps the empty fail-closed admission. A
/// recovered program can contribute its surviving exports; this discovery
/// pass discards its diagnostics because the authoritative analysis follows.
fn own_kernel_template_admissions(
    session: &Session,
    name: &str,
    source: &str,
) -> PackageKernelTemplateAdmissions {
    let Ok(peeled) = peel_raw_source(name, source) else {
        return PackageKernelTemplateAdmissions::default();
    };
    let mut diagnostics = Vec::new();
    let mut locale_candidates = Vec::new();
    let Ok(parsed) = crate::driver::parse_frontend_source_deferring_locale(
        session,
        name,
        &peeled,
        &mut diagnostics,
        &mut locale_candidates,
    ) else {
        return PackageKernelTemplateAdmissions::default();
    };
    let exports = crate::program::program_export_surface(&parsed.program, &parsed.interner);
    PackageKernelTemplateAdmissions::from_export_surface(&exports)
}

/// Collect the reader-visible spellings of imported contracts appearing in
/// declaration bounds. Contract refs carry only definition identities, while
/// the ordinary HIR name table contains definitions owned by this module; an
/// imported contract would otherwise fall through to the synthetic `def_N`
/// spelling.
///
/// Returning an empty map means no visited contract reference had a resolver
/// spelling. This does not discover imports or establish that a contract is imported.
fn imported_contract_spellings(
    hir: &radix_hir::HirModule,
    resolver: &crate::semantic::Resolver,
    interner: &crate::lexer::Interner,
) -> FxHashMap<radix_hir::DefId, String> {
    // Resolver/interner identities must stay paired while collecting otherwise unnameable
    // contract references from the declaration-bound positions visited below.
    struct Collector<'a> {
        resolver: &'a crate::semantic::Resolver,
        interner: &'a crate::lexer::Interner,
        spellings: FxHashMap<radix_hir::DefId, String>,
    }

    impl Collector<'_> {
        /// Missing resolver entries contribute no spelling; the emitter retains its normal
        /// fallback rather than inventing a name for an unknown definition.
        fn add_contracts(&mut self, contracts: &[radix_types::ContractRef]) {
            for contract in contracts {
                if let Some(symbol) = self.resolver.get_symbol(contract.contract) {
                    self.spellings.insert(
                        contract.contract,
                        self.interner.resolve(symbol.name).to_owned(),
                    );
                }
            }
        }
    }

    impl HirVisitor for Collector<'_> {
        // Implementation clauses are carried on structs, separate from generic bounds.
        fn visit_item(&mut self, item: &HirItem) {
            if let HirItemKind::Struct(strukt) = &item.kind {
                self.add_contracts(&strukt.implements);
            }
            walk_item(self, item);
        }

        // The default type-parameter walker does not expose these contract refs as names.
        fn visit_type_param(&mut self, type_param: &radix_hir::HirTypeParam) {
            if let radix_hir::HirTypeParamConstraint::Implements(contracts) = &type_param.constraint
            {
                self.add_contracts(contracts);
            }
            self.visit_def(type_param.def_id, type_param.name);
        }
    }

    let mut collector = Collector {
        resolver,
        interner,
        spellings: FxHashMap::default(),
    };
    collector.visit_program(hir);
    collector.spellings
}

/// Refuse output that drops a source construct HIR cannot represent.
///
/// Counts top-level statements and test-suite members in the source and in the
/// emitted text and fails when any count shrinks. Extra occurrences are allowed by this check;
/// it is not an AST-equivalence comparison. Both sides are parsed, never analyzed, so the check
/// sees surface structure that HIR lowering discards.
/// The source side uses the prepared session (source locale); the output side
/// uses the emit pack, as revalidation does.
///
/// # Errors
///
/// Returns `CODEGEN006` / `ast_construct_dropped` naming the first lost
/// construct in inventory-key order and the line of its first source occurrence,
/// or `CODEGEN006` / `structure_check_failed` when either side cannot be parsed.
/// The first loss need not be the earliest one in source order; no parse failure is ignored.
fn check_structure(
    session: &Session,
    emit_pack: &LocalePack,
    name: &str,
    source: &str,
    emitted: &str,
) -> Result<(), Box<Diagnostic>> {
    let unparsed = |side: &str, diagnostics: &[Diagnostic]| {
        Box::new(
            Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::StructureCheckFailed,
                format!(
                    "canonical Faber output failed structure check: {side} could not be parsed: {}",
                    diagnostics_summary(diagnostics)
                ),
            )
            .with_phase(crate::diagnostics::DiagnosticPhase::Codegen)
            .with_file(name.to_owned()),
        )
    };
    let expected = parse_inventory(session, name, source)
        .map_err(|diagnostics| unparsed("source", &diagnostics))?;
    let output_session = Session::new(
        session
            .config
            .clone()
            .with_resolved_locale_pack(emit_pack.clone()),
    );
    let actual = parse_inventory(&output_session, name, emitted)
        .map_err(|diagnostics| unparsed("output", &diagnostics))?;
    let lost = lost_constructs(&expected, &actual);
    let Some(first) = lost.first() else {
        return Ok(());
    };
    Err(Box::new(structure_loss(name, source, first, &lost)))
}

/// `CODEGEN006` / `ast_construct_dropped`: the emitted text carries fewer of a
/// construct than the source, so the caller withholds output.
///
/// Attaches all losses as named facts and locates the first with peeled-body byte coordinates
/// plus a physical-document line adjustment. If peeling fails, only the filename is attached;
/// the helper itself never writes files.
fn structure_loss(
    name: &str,
    source: &str,
    first: &LostConstruct,
    all: &[LostConstruct],
) -> Diagnostic {
    let location = if first.suite.is_empty() {
        String::new()
    } else {
        format!(" in suite `{}`", first.suite)
    };
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::AstConstructDropped,
        String::new(),
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Codegen)
    .with_arg("construct", first.construct.clone())
    .with_arg("suite", first.suite.clone())
    .with_arg("source_count", first.source_count.to_string())
    .with_arg("output_count", first.output_count.to_string())
    .with_arg(
        "lost",
        all.iter()
            .map(|lost| {
                format!("{} {}", lost.suite, lost.construct)
                    .trim()
                    .to_owned()
            })
            .collect::<Vec<_>>()
            .join(", "),
    );
    // Spans are relative to the peeled body; the line is shifted back onto the
    // physical document.
    if let Ok(peeled) = peel_raw_source(name, source) {
        diagnostic = diagnostic.with_source_context(name, peeled.body, first.first_span);
        adjust_diagnostic_lines_for_body(
            std::slice::from_mut(&mut diagnostic),
            source,
            peeled.body_byte_offset,
        );
    } else {
        diagnostic = diagnostic.with_file(name.to_owned());
    }
    let line = diagnostic
        .line
        .map_or_else(String::new, |line| format!(" (first at line {line})"));
    diagnostic.message = format!(
        "canonical Faber output would drop source construct `{}`{location}{line}: the source has {}, the output {}; nothing was written",
        first.construct, first.source_count, first.output_count
    );
    diagnostic
}

/// Re-analyze emitted Faber and compare the source facts that the emitter must
/// preserve. The emitted body is prepared again so names identifying existing files rebuild
/// their import contract instead of reusing the input analysis.
///
/// The incoming reader pack is made explicit for this pass. The first analysis
/// may have selected a source frontmatter pack, while the output is written in
/// the caller-selected pack captured by `emit_pack`. `input` must be the coherent input analysis
/// whose presentation witnesses were already normalized. The caller supplies the authored-
/// constant/Faber-target configuration; this helper clones it and changes only the reader pack.
/// Both analyses resolve symbols/types through their own arenas, never by comparing raw IDs.
///
/// Variant paths compare as spelling multisets. Named/local authored type sites compare by
/// structural owner and slot; extra output keys are allowed for materialized inferred signatures.
/// Expression or unresolved owners compare counts, and field slots are skipped. The final
/// canonical HIR fingerprint checks a broader representation, not runtime behavior. Preparation
/// may read imports/package context; no output is written or printed. Output-analysis warnings
/// are discarded on success. Fresh sessions isolate the output passes' memos from the input
/// run; neither that isolation nor preparation ensures unchanged filesystem contents.
///
/// # Errors
///
/// Returns one boxed `CODEGEN006` diagnostic for preparation/reanalysis failure, variant-path
/// divergence, selected authored-type differences, or the first canonical HIR difference.
/// This does not run the parse-inventory check; the full workflow runs it afterward.
fn merge_extra_contract(target: &mut ModuleImportContract, extra: &ModuleImportContract) {
    for (key, value) in &extra.namespace_exports {
        target.namespace_exports.insert(key.clone(), value.clone());
    }
    for (key, value) in &extra.file_interfaces {
        target.file_interfaces.insert(key.clone(), value.clone());
    }
    for (key, value) in &extra.namespace_seams {
        target.namespace_seams.insert(key.clone(), *value);
    }
    for (key, value) in &extra.namespace_declarations {
        target
            .namespace_declarations
            .insert(key.clone(), value.clone());
    }
    for (key, value) in &extra.default_import_names {
        target
            .default_import_names
            .insert(key.clone(), value.clone());
    }
    if extra.self_test_import.is_some() {
        target.self_test_import = extra.self_test_import.clone();
    }
    target.is_test_section |= extra.is_test_section || extra.self_test_import.is_some();
}

#[doc(hidden)]
pub fn revalidate_emitted_output(
    session: &Session,
    name: &str,
    emitted: &str,
    input: &AnalyzedModule,
    emit_pack: &LocalePack,
) -> Result<(), Box<Diagnostic>> {
    revalidate_emitted_output_with_extra_contract(session, name, emitted, input, emit_pack, None)
}

fn revalidate_emitted_output_with_extra_contract(
    session: &Session,
    name: &str,
    emitted: &str,
    input: &AnalyzedModule,
    emit_pack: &LocalePack,
    extra_contract: Option<&ModuleImportContract>,
) -> Result<(), Box<Diagnostic>> {
    let mut reanalysis_ran = false;
    let mut reanalysis_diagnostics = Vec::new();
    revalidate_emitted_output_with_extra_contract_tracked(
        session,
        name,
        emitted,
        input,
        emit_pack,
        extra_contract,
        &mut reanalysis_ran,
        &mut reanalysis_diagnostics,
    )
}

#[allow(clippy::too_many_arguments)]
fn revalidate_emitted_output_with_extra_contract_tracked(
    session: &Session,
    name: &str,
    emitted: &str,
    input: &AnalyzedModule,
    emit_pack: &LocalePack,
    extra_contract: Option<&ModuleImportContract>,
    reanalysis_ran: &mut bool,
    reanalysis_diagnostics: &mut Vec<Diagnostic>,
) -> Result<(), Box<Diagnostic>> {
    let config = session
        .config
        .clone()
        .with_resolved_locale_pack(emit_pack.clone());
    let revalidation_session = Session::new(config);
    let expected_variants = variant_path_spelling_multiset(&input.presentation, &input.interner);
    let expected_types = authored_type_form_fingerprint(input);
    let mut prepared = prepare_program_module_for_name(name, emitted, &revalidation_session)
        .map_err(|diagnostic| {
            let detail = format!("preparing emitted output failed: {}", diagnostic.message);
            reanalysis_diagnostics.push(*diagnostic);
            Box::new(revalidation_failure(
                name,
                crate::diagnostics::DiagnosticId::VariantPathSpellingReanalysisFailed,
                detail,
                expected_variants.len(),
                None,
            ))
        })?;
    if let Some(extra) = extra_contract {
        merge_extra_contract(&mut prepared.contract, extra);
    }
    let admissions = own_kernel_template_admissions(&prepared.session, name, emitted);
    *reanalysis_ran = true;
    let reanalysis = analyze_source_with_kernel_template_admissions(
        &prepared.session,
        name,
        emitted,
        AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
        &admissions,
    );
    let mut reanalysis = match reanalysis {
        Ok(reanalysis) if reanalysis.diagnostics.iter().any(Diagnostic::is_error) => {
            reanalysis_diagnostics.extend(reanalysis.diagnostics.iter().cloned());
            return Err(Box::new(revalidation_failure(
                name,
                crate::diagnostics::DiagnosticId::VariantPathSpellingReanalysisFailed,
                diagnostics_summary(&reanalysis.diagnostics),
                expected_variants.len(),
                None,
            )));
        }
        Ok(reanalysis) => reanalysis,
        Err(diagnostics) => {
            reanalysis_diagnostics.extend(diagnostics.iter().cloned());
            return Err(Box::new(revalidation_failure(
                name,
                crate::diagnostics::DiagnosticId::VariantPathSpellingReanalysisFailed,
                diagnostics_summary(&diagnostics),
                expected_variants.len(),
                None,
            )));
        }
    };
    // Apply the same artifact-boundary witness reconciliation to the emitted
    // reanalysis before comparing authored forms. Without this, record fields
    // can have equivalent source forms with different canonical map order.
    crate::hir::presentation_witness::normalize_presentation_witnesses(
        &reanalysis.hir,
        &mut reanalysis.presentation,
        &reanalysis.types,
    );
    let actual_variants =
        variant_path_spelling_multiset(&reanalysis.presentation, &reanalysis.interner);
    if actual_variants != expected_variants {
        return Err(Box::new(revalidation_failure(
            name,
            crate::diagnostics::DiagnosticId::VariantPathSpellingMultisetDiverged,
            "emitted variant-path spellings differ from the input",
            expected_variants.len(),
            Some(actual_variants.len()),
        )));
    }

    if session.config.format_style.is_preserve() {
        let actual_types = authored_type_form_fingerprint(&reanalysis);
        // Re-emission may materialize an inferred signature that had no authored
        // source site. Compare every input key and ignore only such extra keys;
        // dropping or changing an expected occurrence still fails closed. A record
        // remainder synthesized from a destructuring rest has no authored form in
        // the input, so its materialized construction is allowed only at the same
        // structural binding with the same record shape; every other extra still fails.
        let rest_diverged = expected_types
            .rest_forms
            .iter()
            .any(|(key, expected)| actual_types.rest_forms.get(key) != Some(expected))
            || actual_types.rest_forms.iter().any(|(key, shape)| {
                match expected_types.rest_forms.get(key) {
                    Some(expected) => expected != shape,
                    None => expected_types.rest_sites.get(key) != Some(shape),
                }
            });
        let keyed_diverged = rest_diverged
            || expected_types
                .keyed
                .iter()
                .any(|(key, expected)| actual_types.keyed.get(key) != Some(expected));
        if keyed_diverged || actual_types.unkeyed != expected_types.unkeyed {
            let id = if keyed_diverged {
                crate::diagnostics::DiagnosticId::AuthoredTypeFormMapDiverged
            } else {
                crate::diagnostics::DiagnosticId::AuthoredTypeFormCountDiverged
            };
            return Err(Box::new(revalidation_failure(
                name,
                id,
                "emitted authored type forms differ from the input",
                expected_types.total(),
                Some(actual_types.total()),
            )));
        }
    }

    // Keep spelling/type refusals above this broader HIR comparison so known presentation
    // differences get precise issues. Canonicalization removes analysis-local identities and
    // recognized representation aliases; only the remaining canonical HIR is compared here.
    let expected_meaning = super::meaning::meaning_fingerprint(input);
    let actual_meaning = super::meaning::meaning_fingerprint(&reanalysis);
    if let Some(difference) =
        super::meaning::first_meaning_difference(&expected_meaning, &actual_meaning)
    {
        return Err(Box::new(meaning_divergence(name, &difference)));
    }
    Ok(())
}

/// `CODEGEN006` / `hir_meaning_diverged`: the emitted program analyzes to a
/// different canonical HIR fingerprint than the input, so the caller withholds output.
/// The first difference carries a segment and excerpts, not a reconstructed source span.
fn meaning_divergence(name: &str, difference: &super::meaning::MeaningDifference) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(
        crate::diagnostics::DiagnosticId::HirMeaningDiverged,
        format!(
            "canonical Faber output failed re-validation: the emitted program means something else; first difference in {}: expected `{}`, emitted `{}`",
            difference.segment, difference.expected, difference.actual
        ),
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Codegen)
    .with_file(name.to_owned())
    .with_arg("segment", difference.segment.clone())
    .with_arg("expected", difference.expected.clone())
    .with_arg("actual", difference.actual.clone())
}

/// Occurrence-aware authored type facts used by output revalidation.
///
/// Named and local `Def` owners use structural keys. `Hir` owners identify
/// expression occurrences only by slot, so those sites are checked by count
/// per slot rather than by a false cross-analysis HIR id.
#[derive(Debug, Default, PartialEq, Eq)]
struct AuthoredTypeFormFingerprint {
    /// Structural owner/slot to form signature; one value per key, with later inserts replacing
    /// earlier ones. Ordered keys make comparisons independent of hash iteration order.
    keyed: BTreeMap<String, String>,
    /// Counts by slot (or unresolved-definition slot); no form signature is retained here.
    unkeyed: BTreeMap<String, usize>,
    /// Synthesized record remainders in the input, keyed by structural binding, with the
    /// canonical shape of the record they construct. These sites had no authored form.
    rest_sites: BTreeMap<String, String>,
    /// Authored record constructions at a local initializer, keyed by structural binding, with
    /// the canonical shape they name. Excluded from `unkeyed` so an allowed remainder is tied to
    /// its own binding rather than counted against unrelated expression-owned sites.
    rest_forms: BTreeMap<String, String>,
}

impl AuthoredTypeFormFingerprint {
    /// Count keyed sites plus all unkeyed occurrences for diagnostic context, not equivalence.
    fn total(&self) -> usize {
        self.keyed.len() + self.rest_forms.len() + self.unkeyed.values().sum::<usize>()
    }
}

/// Extract the subset of authored type facts that can be matched across two fresh analyses.
///
/// Field forms are omitted. Resolvable definition owners retain form signatures; expression
/// owners and definitions without a structural path retain counts only. This intentionally
/// avoids treating analysis-local IDs as cross-analysis identities.
fn authored_type_form_fingerprint(analysis: &AnalyzedModule) -> AuthoredTypeFormFingerprint {
    let owners = StructuralOwnerIndex::build(&analysis.hir, &analysis.interner);
    let mut fingerprint = AuthoredTypeFormFingerprint::default();
    for authored in &analysis.presentation.authored_types {
        // A record ascription that names a local initializer is keyed to that binding, so it can
        // be matched against a synthesized remainder instead of counted loosely. The shape is
        // retained on both sides to reject a wrong record head at the same binding.
        if let (HirOwnerRef::Hir(owner), HirTypeSlot::AscriptionTarget) =
            (&authored.site.owner, &authored.site.slot)
        {
            if let Some(def_id) = owners.init_bindings.get(owner) {
                if let Some(target) = owners.record_inits.get(owner) {
                    if matches!(analysis.types.get(*target), Type::Record(_)) {
                        if let Some(owner_key) = owners.owners.get(def_id) {
                            fingerprint.rest_forms.insert(
                                owner_key.to_string(),
                                canonical_type_shape(analysis, *target, &mut BTreeSet::new()),
                            );
                            continue;
                        }
                    }
                }
            }
        }
        // Field witnesses are excluded from this occurrence-level comparison;
        // the later HIR fingerprint still compares their semantic field structure.
        if matches!(&authored.site.slot, HirTypeSlot::Field(_)) {
            continue;
        }
        let slot = type_slot_key(&authored.site.slot);
        let signature = type_form_signature(analysis, &authored.form);
        match &authored.site.owner {
            HirOwnerRef::Def(def_id) => {
                if let Some(owner) = owners.owners.get(def_id) {
                    fingerprint
                        .keyed
                        .insert(format!("{owner}/{slot}"), signature);
                } else {
                    // An unknown Def owner is not structurally nameable. Keep
                    // it conservative and compare its slot count instead of
                    // comparing an analysis-local DefId.
                    *fingerprint
                        .unkeyed
                        .entry(format!("unresolved-def/{slot}"))
                        .or_default() += 1;
                }
            }
            HirOwnerRef::Hir(_) => {
                // HIR ids are analysis-local. Expression-owned sites are
                // therefore count-only per slot, rather than matched by unstable node IDs.
                *fingerprint.unkeyed.entry(slot).or_default() += 1;
            }
        }
    }
    // Rest sites are the synthesized remainders that had no authored form. An authored record
    // construction matches the same HIR shape, so its own presentation occurrence keeps it out of
    // this allowance; only bindings that never named a record may accept a materialized head.
    let authored_rest_forms: BTreeSet<u32> = analysis
        .presentation
        .authored_types
        .iter()
        .filter_map(
            |authored| match (&authored.site.owner, &authored.site.slot) {
                (HirOwnerRef::Hir(id), HirTypeSlot::AscriptionTarget) => Some(id.0),
                _ => None,
            },
        )
        .collect();
    for (def_id, target) in &owners.rest_sites {
        if !matches!(analysis.types.get(*target), Type::Record(_)) {
            continue;
        }
        let Some(init_id) = owners.rest_inits.get(def_id) else {
            continue;
        };
        if authored_rest_forms.contains(&init_id.0) {
            continue;
        }
        if let Some(owner_key) = owners.owners.get(def_id) {
            fingerprint.rest_sites.insert(
                owner_key.to_string(),
                canonical_type_shape(analysis, *target, &mut BTreeSet::new()),
            );
        }
    }
    fingerprint
}

/// Cross-analysis location for a definition, derived from traversal and source spellings.
#[derive(Debug, Clone)]
enum StructuralOwner {
    /// Named declaration path, including the class/interface prefix for methods.
    Named(String),
    /// Value binding distinguished from same-name bindings by its per-function occurrence.
    Local {
        /// Enclosing function, entry, or closure path.
        function: String,
        /// Resolved source spelling, not a raw `Symbol` handle.
        name: String,
        /// Zero-based occurrence among bindings of this name within the function frame.
        ordinal: usize,
    },
}

impl std::fmt::Display for StructuralOwner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(path) => write!(formatter, "named:{path}"),
            Self::Local {
                function,
                name,
                ordinal,
            } => write!(formatter, "local:{function}:{name}:{ordinal}"),
        }
    }
}

/// Traversal-local counters: nested functions/closures must not consume their parent's ordinals.
#[derive(Debug)]
struct FunctionOwnerFrame {
    /// Structural path used as the prefix of local owner keys.
    path: String,
    /// Next occurrence ordinal per value-binding spelling.
    occurrences: BTreeMap<String, usize>,
    /// Next zero-based closure ordinal in this frame.
    closures: usize,
}

/// Map definition IDs in one HIR snapshot to reproducible spelling/occurrence paths.
///
/// The visitor handles declaration contexts explicitly so methods and entry bindings cannot
/// be mistaken for top-level locals. It is an identity aid, not a resolver or scope checker.
/// Paths use declaration spellings and traversal ordinals, not persistent source identities.
/// In particular, closures outside any function frame use ordinal zero; this index does not
/// guarantee distinct owner paths for every possible HIR definition.
struct StructuralOwnerIndex<'a> {
    /// Interner paired with the traversed HIR.
    interner: &'a crate::lexer::Interner,
    /// Definition-local lookup whose values may be compared across separate analyses.
    owners: FxHashMap<crate::hir::DefId, StructuralOwner>,
    /// Local initializer id to its binding, so expression-owned authored forms can be keyed.
    init_bindings: FxHashMap<crate::hir::HirId, crate::hir::DefId>,
    /// Local initializer id to the target of a construction with explicit entries.
    record_inits: FxHashMap<crate::hir::HirId, TypeId>,
    /// Record remainder bindings synthesized by destructuring, with their target record type.
    rest_sites: FxHashMap<crate::hir::DefId, TypeId>,
    /// Remainder initializer ids for the bindings in `rest_sites`.
    rest_inits: FxHashMap<crate::hir::DefId, crate::hir::HirId>,
    /// Active lexical function/closure frames; empty outside executable bodies/signatures.
    functions: Vec<FunctionOwnerFrame>,
}

/// Recognize the record-remainder construction synthesized for a destructuring rest binding.
fn is_synthesized_record_rest(expr: &HirExpression) -> bool {
    let HirExpressionKind::Ascribe {
        source,
        entries: Some(_),
        ..
    } = &expr.kind
    else {
        return false;
    };
    matches!(&source.kind, HirExpressionKind::Tuple(elements, _) if elements.is_empty())
}

impl<'a> StructuralOwnerIndex<'a> {
    /// Walk one coherent HIR/interner pair; traversal order defines shadowing/closure ordinals.
    fn build(hir: &crate::hir::HirModule, interner: &'a crate::lexer::Interner) -> Self {
        let mut index = Self {
            interner,
            owners: FxHashMap::default(),
            init_bindings: FxHashMap::default(),
            record_inits: FxHashMap::default(),
            rest_sites: FxHashMap::default(),
            rest_inits: FxHashMap::default(),
            functions: Vec::new(),
        };
        index.visit_program(hir);
        index
    }

    /// Bracket signature/body traversal with independent binding and closure counters.
    fn visit_function_in_context(&mut self, path: String, function: &crate::hir::HirFunction) {
        self.functions.push(FunctionOwnerFrame {
            path,
            occurrences: BTreeMap::new(),
            closures: 0,
        });
        walk_function(self, function);
        self.functions.pop();
    }

    /// Use `<module>` only when no function frame is active, such as a top-level initializer.
    fn current_function_path(&self) -> String {
        self.functions
            .last()
            .map_or_else(|| "<module>".to_owned(), |frame| frame.path.clone())
    }

    /// Prefix method paths with the owning class and visit annotations before its function body.
    fn visit_struct_method(&mut self, parent: &str, method: &crate::hir::HirMethod) {
        let path = format!("{parent}.{}", self.interner.resolve(method.func.name));
        self.owners
            .insert(method.def_id, StructuralOwner::Named(path.clone()));
        for annotation in &method.annotations {
            self.visit_annotation(annotation);
        }
        self.visit_function_in_context(path, &method.func);
    }
}

impl HirVisitor for StructuralOwnerIndex<'_> {
    /// Give entry bindings their own frame so their ordinals cannot collide with declarations.
    fn visit_program(&mut self, program: &crate::hir::HirModule) {
        for item in &program.items {
            self.visit_item(item);
        }
        for annotation in &program.entry_annotations {
            self.visit_annotation(annotation);
        }
        if let Some(entry) = &program.entry {
            self.functions.push(FunctionOwnerFrame {
                path: "<entry>".to_owned(),
                occurrences: BTreeMap::new(),
                closures: 0,
            });
            walk_block(self, entry);
            self.functions.pop();
        }
    }

    /// Establish declaration paths explicitly rather than letting generic `visit_def` classify
    /// named functions, methods, or imports as local value bindings.
    fn visit_item(&mut self, item: &HirItem) {
        for annotation in &item.annotations {
            self.visit_annotation(annotation);
        }
        match &item.kind {
            HirItemKind::Function(function) => {
                let path = self.interner.resolve(function.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path.clone()));
                self.visit_function_in_context(path, function);
            }
            HirItemKind::Struct(strukt) => {
                let parent = self.interner.resolve(strukt.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(parent.clone()));
                for field in &strukt.fields {
                    self.visit_field(field);
                }
                for method in &strukt.methods {
                    self.visit_struct_method(&parent, method);
                }
            }
            HirItemKind::Enum(enumeration) => {
                let path = self.interner.resolve(enumeration.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path));
            }
            HirItemKind::Interface(interface) => {
                let parent = self.interner.resolve(interface.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(parent.clone()));
                for method in &interface.methods {
                    let path = format!("{parent}.{}", self.interner.resolve(method.name));
                    self.functions.push(FunctionOwnerFrame {
                        path,
                        occurrences: BTreeMap::new(),
                        closures: 0,
                    });
                    for param in &method.params {
                        self.visit_param(param);
                    }
                    self.functions.pop();
                }
            }
            HirItemKind::TypeAlias(alias) => {
                let path = self.interner.resolve(alias.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path));
            }
            HirItemKind::Schema(schema) => {
                let path = self.interner.resolve(schema.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path));
            }
            HirItemKind::Constant(constant) => {
                let path = self.interner.resolve(constant.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path));
                self.visit_expr(&constant.value);
            }
            HirItemKind::Import(import) => {
                for imported in &import.items {
                    self.owners.insert(
                        imported.def_id,
                        StructuralOwner::Named(
                            self.interner
                                .resolve(imported.alias.unwrap_or(imported.name))
                                .to_owned(),
                        ),
                    );
                }
            }
            HirItemKind::Space(space) => {
                let path = self.interner.resolve(space.name).to_owned();
                self.owners
                    .insert(item.def_id, StructuralOwner::Named(path.clone()));
                self.functions.push(FunctionOwnerFrame {
                    path,
                    occurrences: BTreeMap::new(),
                    closures: 0,
                });
                radix_hir::visit::walk_space(self, space);
                self.functions.pop();
            }
        }
    }

    /// Number closures within their enclosing frame and isolate the closure's own bindings.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Closure(..) = &expr.kind {
            let parent = self.current_function_path();
            let ordinal = self.functions.last_mut().map_or(0, |frame| {
                let ordinal = frame.closures;
                frame.closures += 1;
                ordinal
            });
            let path = format!("{parent}::<closure:{ordinal}>");
            self.functions.push(FunctionOwnerFrame {
                path,
                occurrences: BTreeMap::new(),
                closures: 0,
            });
            walk_expr(self, expr);
            self.functions.pop();
        } else {
            walk_expr(self, expr);
        }
    }

    /// Distinguish shadowed same-name bindings by occurrence, without cross-analysis raw IDs.
    /// Definitions outside an active function frame are left unindexed by this hook.
    fn visit_def(&mut self, def_id: crate::hir::DefId, name: crate::lexer::Symbol) {
        let name = self.interner.resolve(name).to_owned();
        let Some(frame) = self.functions.last_mut() else {
            return;
        };
        let occurrences = frame.occurrences.entry(name.clone()).or_default();
        let ordinal = *occurrences;
        *occurrences += 1;
        self.owners.insert(
            def_id,
            StructuralOwner::Local {
                function: frame.path.clone(),
                name,
                ordinal,
            },
        );
    }

    /// Record how a local's initializer is keyed, then walk the binding and its initializer.
    fn visit_local(&mut self, local: &crate::hir::HirLocal) {
        if let Some(init) = &local.init {
            self.init_bindings.insert(init.id, local.def_id);
            if let HirExpressionKind::Ascribe {
                target,
                entries: Some(_),
                ..
            } = &init.kind
            {
                self.record_inits.insert(init.id, *target);
            }
            if is_synthesized_record_rest(init) {
                if let HirExpressionKind::Ascribe { target, .. } = &init.kind {
                    self.rest_sites.insert(local.def_id, *target);
                    self.rest_inits.insert(local.def_id, init.id);
                }
            }
        }
        radix_hir::visit::walk_local(self, local);
    }

    // The default `visit_type_param` calls `visit_def`, which would index a type
    // parameter as a local binding; only value bindings get owner paths here.
    fn visit_type_param(&mut self, _type_param: &crate::hir::HirTypeParam) {}
}

/// Encode the authored-type slot and its ordinals without relying on debug text or arena IDs.
fn type_slot_key(slot: &HirTypeSlot) -> String {
    match slot {
        HirTypeSlot::Declared => "declared".to_owned(),
        HirTypeSlot::AliasBody => "alias-body".to_owned(),
        HirTypeSlot::Parameter(ordinal) => format!("parameter:{ordinal}"),
        HirTypeSlot::Return => "return".to_owned(),
        HirTypeSlot::Error => "error".to_owned(),
        HirTypeSlot::Field(ordinal) => format!("field:{ordinal}"),
        HirTypeSlot::AnnotationField { annotation, field } => {
            format!("annotation-field:{annotation}:{field}")
        }
        HirTypeSlot::ClosureParameter(ordinal) => format!("closure-parameter:{ordinal}"),
        HirTypeSlot::TupleTypeArgument(ordinal) => format!("tuple-type-argument:{ordinal}"),
        HirTypeSlot::AscriptionTarget => "ascription-target".to_owned(),
        HirTypeSlot::ConversionTarget => "conversion-target".to_owned(),
        HirTypeSlot::TypedZero => "typed-zero".to_owned(),
        HirTypeSlot::TypeCheckTarget => "type-check-target".to_owned(),
        HirTypeSlot::PatternType => "pattern-type".to_owned(),
        HirTypeSlot::DiscardBinding => "discard-binding".to_owned(),
    }
}

/// Compare sized integer and binary-float LONG forms at the emitted SHORT level.
///
/// The emitter uses the bare width marker for these semantic types, so the comparison
/// must not reject that spelling change. Every other form retains its authored level.
/// This is an output-comparison rule, not a source-language admission check.
fn emitted_level(
    analysis: &AnalyzedModule,
    form: &HirTypeForm,
    level: TypeFormLevel,
) -> TypeFormLevel {
    let sized_numeric = matches!(
        analysis.types.get(form.ty),
        Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    );
    if sized_numeric && level == TypeFormLevel::LONG {
        TypeFormLevel::SHORT
    } else {
        level
    }
}

/// Fingerprint an authored form with its spelling head, canonical semantic shape, and arguments.
///
/// Symbols and size expressions resolve through this analysis. Selected numeric/byte-buffer
/// aliases normalize to what the emitter writes; this is not a general type-equivalence test.
fn type_form_signature(analysis: &AnalyzedModule, form: &HirTypeForm) -> String {
    // Byte-buffer forms re-emit using the list-of-bytes surface. Compare their shared
    // representation rather than a historical head spelling or argument layout, so the
    // preservation gate accepts the normalization already performed by the emitter.
    match analysis.types.get(form.ty) {
        Type::BoundedBytes { capacity } => {
            return format!(
                "byte-buffer-bounded({})[]",
                crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
            );
        }
        Type::Array(element)
            if matches!(analysis.types.get(*element), Type::Bits(BitsWidth::B8)) =>
        {
            return "byte-buffer[]".to_owned();
        }
        _ => {}
    }
    let head = match &form.head {
        HirTypeFormHead::Semantic(level) => format!(
            "semantic(level={},shape={})",
            emitted_level(analysis, form, *level).0,
            canonical_type_shape(analysis, form.ty, &mut BTreeSet::new())
        ),
        HirTypeFormHead::Named { def_id, path } => {
            // Builtin nominal heads (conversation frame types, fault unions,
            // erratum) and imported library nominal heads re-spell through the
            // output locale during conversion, so compare their canonical
            // identity rather than the source-locale spelling retained in `path`.
            let rendered_path = if def_id.is_builtin() {
                declaration_name(analysis, *def_id)
            } else if let [first, rest @ .., last] = path.as_slice()
                && analysis.resolver.namespace_has_file_interface(*first)
            {
                let canonical_last = analysis
                    .resolver
                    .imported_export_canonical_name(*first, *last);
                let mut segments = Vec::with_capacity(path.len());
                segments.push(analysis.interner.resolve(*first));
                for segment in rest {
                    segments.push(analysis.interner.resolve(*segment));
                }
                segments.push(analysis.interner.resolve(canonical_last));
                segments.join(".")
            } else if path.len() == 1 && analysis.resolver.type_def_is_foreign(*def_id) {
                declaration_name(analysis, *def_id)
            } else {
                path.iter()
                    .map(|symbol| analysis.interner.resolve(*symbol))
                    .collect::<Vec<_>>()
                    .join(".")
            };
            format!(
                "named(path={rendered_path},shape={})",
                canonical_type_shape(analysis, form.ty, &mut BTreeSet::new())
            )
        }
        HirTypeFormHead::ImportedAlias { path } => {
            let rendered_path = if let [first, rest @ .., last] = path.as_slice()
                && analysis.resolver.namespace_has_file_interface(*first)
            {
                let canonical_last = analysis
                    .resolver
                    .imported_export_canonical_name(*first, *last);
                let mut segments = Vec::with_capacity(path.len());
                segments.push(analysis.interner.resolve(*first));
                for segment in rest {
                    segments.push(analysis.interner.resolve(*segment));
                }
                segments.push(analysis.interner.resolve(canonical_last));
                segments.join(".")
            } else {
                path.iter()
                    .map(|symbol| analysis.interner.resolve(*symbol))
                    .collect::<Vec<_>>()
                    .join(".")
            };
            format!(
                "imported-alias(path={rendered_path},shape={})",
                canonical_type_shape(analysis, form.ty, &mut BTreeSet::new())
            )
        }
        HirTypeFormHead::Infer => {
            format!(
                "infer(shape={})",
                canonical_type_shape(analysis, form.ty, &mut BTreeSet::new())
            )
        }
        HirTypeFormHead::UnionHole => format!(
            "union-hole(shape={})",
            canonical_type_shape(analysis, form.ty, &mut BTreeSet::new())
        ),
    };
    let args = form
        .args
        .iter()
        .map(|arg| match arg {
            HirTypeFormArg::Type(child) => {
                format!("type({})", type_form_signature(analysis, child))
            }
            HirTypeFormArg::Size(index) => format!(
                "size({})",
                crate::semantic::format_figura(*index, &analysis.types, &analysis.interner)
            ),
            HirTypeFormArg::Name(symbol) => {
                format!("name({})", analysis.interner.resolve(*symbol))
            }
            HirTypeFormArg::Range(range) => {
                let bound = |bound: &radix_hir::HirRangeBound| match bound {
                    radix_hir::HirRangeBound::Literal(value) => value.clone(),
                    radix_hir::HirRangeBound::Unbounded { negative: true } => "-∞".to_owned(),
                    radix_hir::HirRangeBound::Unbounded { negative: false } => "∞".to_owned(),
                    radix_hir::HirRangeBound::Name { name, lifted } => {
                        format!(
                            "{}{}",
                            if *lifted { "size " } else { "" },
                            analysis.interner.resolve(*name)
                        )
                    }
                    radix_hir::HirRangeBound::Affine {
                        name,
                        lifted,
                        offset,
                    } => format!(
                        "{}{}{}{}",
                        if *lifted { "size " } else { "" },
                        analysis.interner.resolve(*name),
                        if *offset < 0 { "-" } else { "+" },
                        offset.unsigned_abs()
                    ),
                };
                format!(
                    "range({}{}{})",
                    bound(&range.lo),
                    if range.inclusive { "…" } else { "‥" },
                    bound(&range.hi)
                )
            }
            HirTypeFormArg::Policy(policy) => match policy {
                radix_types::GenericPolicyArg::Policy(sym) => {
                    format!("via({})", analysis.interner.resolve(*sym))
                }
                radix_types::GenericPolicyArg::Param(sym) => {
                    format!("via-param({})", analysis.interner.resolve(*sym))
                }
                radix_types::GenericPolicyArg::Infer(_) => "via-hole".to_owned(),
            },
            HirTypeFormArg::Space(space) => {
                format!(
                    "space({})",
                    space_expr_shape(analysis, space, &mut BTreeSet::new())
                )
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("{head}[{args}]")
}

/// Render an authored space expression without leaking analysis-local IDs or spans.
///
/// The raw Debug form embeds symbol numbers, node IDs, and source spans that
/// legitimately shift when the emitter rewrites the source, so names resolve
/// through this analysis, definition identities use declaration spellings,
/// and constraint predicates go through [`canonical_expr_debug`].
fn space_expr_shape(
    analysis: &AnalyzedModule,
    space: &HirSpaceExpr,
    active: &mut BTreeSet<u32>,
) -> String {
    match &space.kind {
        HirSpaceExprKind::Named { def_id, path } => {
            let path = path
                .iter()
                .map(|symbol| analysis.interner.resolve(*symbol))
                .collect::<Vec<_>>()
                .join(".");
            def_id.map_or_else(
                || format!("named({path})"),
                |def_id| format!("named({path}={})", declaration_name(analysis, def_id)),
            )
        }
        HirSpaceExprKind::Paren(inner) => space_expr_shape(analysis, inner, active),
        HirSpaceExprKind::Apply { base, args } => {
            let owners = StructuralOwnerIndex::build(&analysis.hir, &analysis.interner);
            let args = args
                .iter()
                .map(|arg| canonical_expr_debug_with_owners(analysis, arg, active, Some(&owners)))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "apply<{};{}>",
                space_expr_shape(analysis, base, active),
                args
            )
        }
        HirSpaceExprKind::Binder {
            op,
            binder,
            domain,
            body,
            ..
        } => {
            let op = match op {
                radix_syntax::SpaceBinderOp::Sum => "sum",
                radix_syntax::SpaceBinderOp::Product => "prod",
            };
            format!(
                "binder<{};{};{};{}>",
                op,
                analysis.interner.resolve(*binder),
                space_expr_shape(analysis, domain, active),
                space_expr_shape(analysis, body, active),
            )
        }
        HirSpaceExprKind::Specialize { base, args } => {
            let args = args
                .iter()
                .map(|arg| applied_arg_shape(analysis, arg, active))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "specialize<{};{}>",
                space_expr_shape(analysis, base, active),
                args
            )
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            let constraints = constraints
                .iter()
                .map(|constraint| {
                    format!(
                        "{:?}:{}",
                        constraint.polarity,
                        canonical_expr_debug(analysis, &constraint.predicate, active)
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "refine<{};{}>",
                space_expr_shape(analysis, base, active),
                constraints
            )
        }
        HirSpaceExprKind::Binary { left, op, right } => format!(
            "binary<{};{:?};{}>",
            space_expr_shape(analysis, left, active),
            op,
            space_expr_shape(analysis, right, active)
        ),
        HirSpaceExprKind::Mapping { domain, codomain } => format!(
            "mapping<{};{}>",
            space_expr_shape(analysis, domain, active),
            space_expr_shape(analysis, codomain, active)
        ),
        HirSpaceExprKind::Relation { left, right } => format!(
            "relation<{};{}>",
            space_expr_shape(analysis, left, active),
            space_expr_shape(analysis, right, active)
        ),
    }
}

/// Render a semantic space reference without leaking analysis-local IDs or spans.
///
/// [`SpaceRef::Refine`] carries only a source byte range beyond its base;
/// those offsets shift under re-emission, so the span itself is erased and
/// replaced by the normalized predicate recorded in `analysis.types` (falling
/// back to `<missing>` when absent) so a changed or dropped refinement
/// diverges during revalidation.
pub(super) fn space_ref_shape(
    analysis: &AnalyzedModule,
    space: &SpaceRef,
    active: &mut BTreeSet<u32>,
) -> String {
    match space {
        SpaceRef::Named(def_id) => declaration_name(analysis, *def_id),
        SpaceRef::Apply { base, span } => {
            let witness = analysis.types.space_application(*span).map_or_else(
                || "<missing>".to_owned(),
                |w| {
                    let generic_args = w
                        .generic_args
                        .iter()
                        .map(|arg| applied_arg_shape(analysis, arg, active))
                        .collect::<Vec<_>>()
                        .join(",");
                    let value_args = w
                        .value_args
                        .iter()
                        .map(|arg| {
                            format!(
                                "{}:{}",
                                declaration_name(analysis, arg.def_id),
                                canonical_type_shape(analysis, arg.ty, active)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(",");
                    let dep_args = w
                        .dependent_value_args
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(",");
                    let constant = w.constant_domain.as_ref().map_or_else(
                        || "none".to_owned(),
                        |domain| space_predicate_shape(analysis, &domain.predicate),
                    );
                    format!(
                        "{};[{generic_args}];[{value_args}];[{dep_args}];{constant}",
                        declaration_name(analysis, w.root_def_id)
                    )
                },
            );
            format!(
                "apply<{};{witness}>",
                space_ref_shape(analysis, base, active)
            )
        }
        SpaceRef::Binder {
            op, domain, body, ..
        } => format!(
            "binder<{op:?};{};{}>",
            space_ref_shape(analysis, domain, active),
            space_ref_shape(analysis, body, active)
        ),
        SpaceRef::Specialize { base, args } => {
            let args = args
                .iter()
                .map(|arg| applied_arg_shape(analysis, arg, active))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "specialize<{};{}>",
                space_ref_shape(analysis, base, active),
                args
            )
        }
        SpaceRef::Refine { base, span } => {
            let predicate = analysis.types.space_refinement(*span).map_or_else(
                || "<missing>".to_owned(),
                |predicate| space_predicate_shape(analysis, predicate),
            );
            format!(
                "refine<{};{predicate}>",
                space_ref_shape(analysis, base, active)
            )
        }
        SpaceRef::Mapping { domain, codomain } => format!(
            "mapping<{};{}>",
            space_ref_shape(analysis, domain, active),
            space_ref_shape(analysis, codomain, active)
        ),
        SpaceRef::Relation { left, right } => format!(
            "relation<{};{}>",
            space_ref_shape(analysis, left, active),
            space_ref_shape(analysis, right, active)
        ),
        SpaceRef::Binary { left, op, right } => format!(
            "binary<{};{:?};{}>",
            space_ref_shape(analysis, left, active),
            op,
            space_ref_shape(analysis, right, active)
        ),
    }
}

/// Render a normalized space refinement predicate without leaking analysis-local IDs.
fn space_predicate_shape(analysis: &AnalyzedModule, predicate: &SpacePredicateExpr) -> String {
    match predicate {
        SpacePredicateExpr::Value(value) => space_axis_value_shape(analysis, value),
        SpacePredicateExpr::Axis(order) => format!("axis:{order}"),
        SpacePredicateExpr::Projection { axis, steps, ty } => {
            let steps = steps
                .iter()
                .map(|step| match step {
                    SpacePredicateProjectionStep::Axis { order, name } => {
                        format!("axis:{order}:{}", analysis.interner.resolve(*name))
                    }
                    SpacePredicateProjectionStep::Method { order, name } => {
                        format!("method:{order}:{}", analysis.interner.resolve(*name))
                    }
                })
                .collect::<Vec<_>>()
                .join(",");
            let ty_shape = canonical_type_shape(analysis, *ty, &mut BTreeSet::new());
            format!("projection<{axis};[{steps}];{ty_shape}>")
        }
        SpacePredicateExpr::Unary { op, operand } => {
            format!("unary<{op:?};{}>", space_predicate_shape(analysis, operand))
        }
        SpacePredicateExpr::Binary { op, lhs, rhs } => {
            format!(
                "binary<{op:?};{};{}>",
                space_predicate_shape(analysis, lhs),
                space_predicate_shape(analysis, rhs)
            )
        }
        SpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => format!(
            "in-range<{};{};{};{inclusive};{step};{negated}>",
            space_predicate_shape(analysis, value),
            space_predicate_shape(analysis, start),
            space_predicate_shape(analysis, end)
        ),
        SpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => {
            let elements = elements
                .iter()
                .map(|element| space_predicate_shape(analysis, element))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "in-list<{};[{elements}];{negated}>",
                space_predicate_shape(analysis, value)
            )
        }
    }
}

/// Render a static space axis value with symbols, indexes, and defs resolved.
fn space_axis_value_shape(analysis: &AnalyzedModule, value: &SpaceAxisValue) -> String {
    match value {
        SpaceAxisValue::Int(n) => format!("int:{n}"),
        SpaceAxisValue::SizeExpr(index) => {
            if (index.0 as usize) < analysis.types.index_count() {
                format!(
                    "size:{}",
                    crate::semantic::format_figura(*index, &analysis.types, &analysis.interner)
                )
            } else {
                "size:<unknown>".to_owned()
            }
        }
        SpaceAxisValue::FloatBits(bits) => format!("float-bits:{bits}"),
        SpaceAxisValue::Bool(b) => format!("bool:{b}"),
        SpaceAxisValue::Text(symbol) => {
            let text = analysis
                .interner
                .strings()
                .get(symbol.0 as usize)
                .map_or("<unresolved>".to_owned(), |text| format!("{text:?}"));
            format!("text:{text}")
        }
        SpaceAxisValue::EnumVariant(def_id) => {
            format!("variant:{}", declaration_name(analysis, *def_id))
        }
        SpaceAxisValue::Nil => "nil".to_owned(),
        SpaceAxisValue::Point(point) => {
            let coords = point
                .coordinates
                .iter()
                .map(|coord| space_axis_value_shape(analysis, coord))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "point({};[{coords}])",
                space_ref_shape(analysis, &point.space, &mut BTreeSet::new())
            )
        }
    }
}

/// Render one applied generic argument in the style of [`canonical_type_shape`].
fn applied_arg_shape(
    analysis: &AnalyzedModule,
    arg: &AppliedArg,
    active: &mut BTreeSet<u32>,
) -> String {
    match arg {
        AppliedArg::Type(ty) => canonical_type_shape(analysis, *ty, active),
        AppliedArg::Size(index) => {
            crate::semantic::format_figura(*index, &analysis.types, &analysis.interner)
        }
        AppliedArg::Policy(policy) => match policy {
            GenericPolicyArg::Policy(symbol) => {
                format!("via:{}", analysis.interner.resolve(*symbol))
            }
            GenericPolicyArg::Param(symbol) => {
                format!("via-param:{}", analysis.interner.resolve(*symbol))
            }
            GenericPolicyArg::Infer(_) => "via-hole".to_owned(),
        },
    }
}

/// Render an expression's Debug form with analysis-local facts resolved or erased.
///
/// Symbols resolve to their spellings, spans erase, type/index handles expand
/// through this analysis's arenas, and definition/node identities renumber by
/// first occurrence within this rendering. Text inside quoted strings is
/// copied verbatim, mirroring the meaning fingerprint's scanner.
fn canonical_expr_debug(
    analysis: &AnalyzedModule,
    expr: &HirExpression,
    active: &mut BTreeSet<u32>,
) -> String {
    canonical_expr_debug_with_owners(analysis, expr, active, None)
}

fn canonical_expr_debug_with_owners(
    analysis: &AnalyzedModule,
    expr: &HirExpression,
    active: &mut BTreeSet<u32>,
    owners: Option<&StructuralOwnerIndex<'_>>,
) -> String {
    let debug = format!("{expr:?}");
    let mut out = String::with_capacity(debug.len());
    let mut renumbered: FxHashMap<(&'static str, u64), usize> = FxHashMap::default();
    let mut counters: FxHashMap<&'static str, usize> = FxHashMap::default();
    let mut index = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while let Some(ch) = debug[index..].chars().next() {
        if !in_string
            && let Some(consumed) = canonical_expr_rewrite(
                analysis,
                &debug,
                index,
                active,
                &mut renumbered,
                &mut counters,
                &mut out,
                owners,
            )
        {
            index += consumed;
            continue;
        }
        out.push(ch);
        index += ch.len_utf8();
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        }
    }
    out
}

/// Rewrite one recognized handle at `index` in expression Debug text, if present.
///
/// Returns the byte count consumed after pushing the replacement onto `out`.
/// Word-boundary and uppercase-start guards keep plain identifiers intact.
#[allow(clippy::too_many_arguments)]
fn canonical_expr_rewrite(
    analysis: &AnalyzedModule,
    debug: &str,
    index: usize,
    active: &mut BTreeSet<u32>,
    renumbered: &mut FxHashMap<(&'static str, u64), usize>,
    counters: &mut FxHashMap<&'static str, usize>,
    out: &mut String,
    owners: Option<&StructuralOwnerIndex<'_>>,
) -> Option<usize> {
    let rest = &debug[index..];
    let starts_word = index == 0 || {
        let prev = debug.as_bytes()[index - 1];
        !(prev.is_ascii_alphanumeric() || prev == b'_')
    };
    if !starts_word || !rest.as_bytes()[0].is_ascii_uppercase() {
        return None;
    }
    if let Some(after) = rest.strip_prefix("Span { start: ") {
        let close = after.find('}')?;
        out.push('_');
        return Some("Span { start: ".len() + close + 1);
    }
    let open = rest.find('(')?;
    let head = &rest[..open];
    if !head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let digits_len = rest[open + 1..]
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    if digits_len == 0 || rest.as_bytes().get(open + 1 + digits_len) != Some(&b')') {
        return None;
    }
    let value: u64 = rest[open + 1..open + 1 + digits_len].parse().ok()?;
    let consumed = open + 2 + digits_len;
    match head {
        "Symbol" => {
            let resolved = usize::try_from(value)
                .ok()
                .and_then(|at| analysis.interner.strings().get(at))
                .map_or("<unresolved>".to_owned(), |text| format!("{text:?}"));
            out.push_str("Symbol(");
            out.push_str(&resolved);
            out.push(')');
        }
        "TypeId" => {
            let shape = u32::try_from(value)
                .ok()
                .filter(|id| (*id as usize) < analysis.types.type_count());
            match shape {
                Some(id) => {
                    out.push_str("Type(");
                    out.push_str(&canonical_type_shape(analysis, TypeId(id), active));
                    out.push(')');
                }
                None => out.push_str("Type(<unknown>)"),
            }
        }
        "IndexId" => {
            let shape = u32::try_from(value)
                .ok()
                .filter(|id| (*id as usize) < analysis.types.index_count());
            match shape {
                Some(id) => out.push_str(&crate::semantic::format_figura(
                    radix_types::IndexId(id),
                    &analysis.types,
                    &analysis.interner,
                )),
                None => out.push_str("<unknown>"),
            }
        }
        "DefId" | "HirId" | "InferVar" | "IndexVar" => {
            if head == "DefId"
                && let Some(owner) = owners.and_then(|owners| {
                    u32::try_from(value)
                        .ok()
                        .and_then(|id| owners.owners.get(&crate::hir::DefId(id)))
                })
            {
                out.push_str(&format!("Def({owner})"));
                return Some(consumed);
            }
            let family: &'static str = match head {
                "DefId" => "DefId",
                "HirId" => "HirId",
                "InferVar" => "InferVar",
                _ => "IndexVar",
            };
            let next = counters.entry(family).or_default();
            let number = *renumbered.entry((family, value)).or_insert_with(|| {
                let assigned = *next;
                *next += 1;
                assigned
            });
            out.push_str(family);
            out.push('#');
            out.push_str(&number.to_string());
        }
        _ => return None,
    }
    Some(consumed)
}

/// Render a comparison shape without leaking analysis-local type IDs.
///
/// Resolve nominal names through the analysis, sort record/union/intersection members whose
/// order is irrelevant to this fingerprint, and retain positional tuple/function argument order.
/// `active` tracks only the current recursion path: a cycle emits `<recursive>`, while a shared
/// acyclic type is expanded each time. `type_id` and referenced type/index/symbol handles must
/// belong to `analysis`; this helper does not validate them or all layout facts. This shape
/// omits inference-variable identities and the interval's second component. Function signatures
/// use an empty error shape for no alternate exit.
pub(super) fn canonical_type_shape(
    analysis: &AnalyzedModule,
    type_id: TypeId,
    active: &mut BTreeSet<u32>,
) -> String {
    if !active.insert(type_id.0) {
        return "<recursive>".to_owned();
    }
    let shape = match analysis.types.get(type_id) {
        Type::Primitive(primitive) => format!("primitive:{primitive:?}"),
        Type::TensorEdgePolicy(policy) => format!("tensor-edge-policy:{}", policy.latin()),
        Type::Array(element) => format!(
            "array<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::BoundedArray { element, capacity } => format!(
            "bounded-array<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::RangedArray { element, min, max } => format!(
            "ranged-array<{},{min},{}>",
            canonical_type_shape(analysis, *element, active),
            max.map_or_else(|| "inf".to_owned(), |max| max.to_string())
        ),
        Type::Queue(element) => format!(
            "queue<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::BoundedQueue { element, capacity } => format!(
            "bounded-queue<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::Stack(element) => format!(
            "stack<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::Heap {
            element,
            capacity,
            direction,
        } => format!(
            "heap<{},{},{}>",
            canonical_type_shape(analysis, *element, active),
            capacity.map_or_else(
                || "-".to_owned(),
                |capacity| crate::semantic::format_figura(
                    capacity,
                    &analysis.types,
                    &analysis.interner
                )
            ),
            direction.canonical_name()
        ),
        Type::BoundedStack { element, capacity } => format!(
            "bounded-stack<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::BoundedString { capacity } => format!(
            "bounded-textus<{}>",
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::BoundedAscii { capacity } => format!(
            "bounded-ascii<{}>",
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::BoundedBytes { capacity } => format!(
            "bounded-octeti<{}>",
            crate::semantic::format_figura(*capacity, &analysis.types, &analysis.interner)
        ),
        Type::SymbolicFloat { sign, exp, mant } => format!(
            "symbolic-float<{},{},{}>",
            crate::semantic::format_figura(*sign, &analysis.types, &analysis.interner),
            crate::semantic::format_figura(*exp, &analysis.types, &analysis.interner),
            crate::semantic::format_figura(*mant, &analysis.types, &analysis.interner)
        ),
        Type::SymbolicSigned { width } => format!(
            "symbolic-signed<{}>",
            crate::semantic::format_figura(*width, &analysis.types, &analysis.interner)
        ),
        Type::SymbolicUnsigned { width } => format!(
            "symbolic-unsigned<{}>",
            crate::semantic::format_figura(*width, &analysis.types, &analysis.interner)
        ),
        Type::SymbolicBits { width } => format!(
            "symbolic-bits<{}>",
            crate::semantic::format_figura(*width, &analysis.types, &analysis.interner)
        ),
        Type::SymbolicDecimal { width, scale } => format!(
            "symbolic-decimal<{},{}>",
            crate::semantic::format_figura(*width, &analysis.types, &analysis.interner),
            crate::semantic::format_figura(*scale, &analysis.types, &analysis.interner)
        ),
        Type::Map(key, value) => format!(
            "map<{},{}>",
            canonical_type_shape(analysis, *key, active),
            canonical_type_shape(analysis, *value, active)
        ),
        Type::Ledger(key, value) => format!(
            "ledger<{},{}>",
            canonical_type_shape(analysis, *key, active),
            canonical_type_shape(analysis, *value, active)
        ),
        Type::Record(fields) => {
            let mut fields = fields
                .iter()
                .map(|(name, ty)| {
                    format!(
                        "{}:{}",
                        analysis.interner.resolve(*name),
                        canonical_type_shape(analysis, *ty, active)
                    )
                })
                .collect::<Vec<_>>();
            fields.sort_unstable();
            format!("record{{{}}}", fields.join(","))
        }
        Type::Set(element) => format!("set<{}>", canonical_type_shape(analysis, *element, active)),
        Type::Promise(element) => format!(
            "promissum<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::PromiseFailable(success, alternate) => format!(
            "promissum-failable<{},{}>",
            canonical_type_shape(analysis, *success, active),
            canonical_type_shape(analysis, *alternate, active)
        ),
        Type::Cursor(element) => format!(
            "cursor<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::AsyncCursor(item, alternate) => format!(
            "async-cursor<{},{}>",
            canonical_type_shape(analysis, *item, active),
            canonical_type_shape(analysis, *alternate, active)
        ),
        Type::Tensor(element, shape) => format!(
            "tensor<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*shape, &analysis.types, &analysis.interner)
        ),
        Type::Vector(element, width) => format!(
            "vector<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*width, &analysis.types, &analysis.interner)
        ),
        Type::Matrix(element, shape) => format!(
            "matrix<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*shape, &analysis.types, &analysis.interner)
        ),
        Type::Sparse(element, shape) => format!(
            "sparsa<{},{}>",
            canonical_type_shape(analysis, *element, active),
            crate::semantic::format_figura(*shape, &analysis.types, &analysis.interner)
        ),
        Type::Atomic(element) => format!(
            "atomic<{}>",
            canonical_type_shape(analysis, *element, active)
        ),
        Type::Range(bound, _) => format!(
            "intervallum<{}>",
            canonical_type_shape(analysis, *bound, active)
        ),
        Type::SizedNumeric(primitive, width) => {
            format!("sized-numeric:{primitive:?}:{}", width.faber_marker())
        }
        Type::ModularWord(width) => format!("modular-word:{}", width.faber_marker()),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            format!(
                "ranged-int:{}:{}:{lo}:{hi}",
                policy.word(),
                width.faber_marker()
            )
        }
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            format!(
                "witness-ranged-int:{}:{}:{}:{}",
                policy.word(),
                width.faber_marker(),
                crate::semantic::format_figura(*lo, &analysis.types, &analysis.interner),
                crate::semantic::format_figura(*hi, &analysis.types, &analysis.interner)
            )
        }
        Type::Bits(width) => format!("bits:{}", width.faber_marker()),
        Type::Pages { count } => format!(
            "pages[{}]",
            crate::semantic::format_figura(*count, &analysis.types, &analysis.interner)
        ),
        Type::SaturatingWord(width) => format!("saturating-word:{}", width.faber_marker()),
        Type::PolicyFloat(policy, width) => {
            format!("policy-float:{}:{}", policy.word(), width.faber_marker())
        }
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => format!(
            "ranged-float:{}",
            radix_types::ranged_float_display(*policy, *width, *lo, *hi, *hi_inclusive)
        ),
        Type::SizedInstant(precision) => format!("sized-instans:{precision:?}"),
        Type::Option(inner) => {
            format!("option<{}>", canonical_type_shape(analysis, *inner, active))
        }
        Type::Ref(mutability, inner) => {
            format!(
                "ref:{mutability:?}<{}>",
                canonical_type_shape(analysis, *inner, active)
            )
        }
        Type::Struct(def_id) => format!("struct:{}", declaration_name(analysis, *def_id)),
        Type::Enum(def_id) => format!("enum:{}", declaration_name(analysis, *def_id)),
        Type::Interface(def_id) => format!("interface:{}", declaration_name(analysis, *def_id)),
        Type::Alias(def_id, resolved) => format!(
            "alias:{}={}",
            declaration_name(analysis, *def_id),
            canonical_type_shape(analysis, *resolved, active)
        ),
        Type::Func(signature) => {
            let params = signature
                .params
                .iter()
                .map(|param| {
                    format!(
                        "{:?}:{}",
                        param.mode,
                        canonical_type_shape(analysis, param.ty, active)
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let error = signature
                .err
                .map(|error| canonical_type_shape(analysis, error, active))
                .unwrap_or_default();
            format!(
                "func<{};{};{};{};{}>",
                params,
                canonical_type_shape(analysis, signature.ret, active),
                error,
                signature.is_async,
                signature.is_generator
            )
        }
        Type::Param(symbol) => format!("param:{}", analysis.interner.resolve(*symbol)),
        Type::Applied(base, args) => {
            let args = args
                .iter()
                .map(|arg| match arg {
                    AppliedArg::Type(ty) => canonical_type_shape(analysis, *ty, active),
                    AppliedArg::Size(index) => {
                        crate::semantic::format_figura(*index, &analysis.types, &analysis.interner)
                    }
                    AppliedArg::Policy(policy) => match policy {
                        radix_types::GenericPolicyArg::Policy(sym) => {
                            format!("via:{}", analysis.interner.resolve(*sym))
                        }
                        radix_types::GenericPolicyArg::Param(sym) => {
                            format!("via-param:{}", analysis.interner.resolve(*sym))
                        }
                        radix_types::GenericPolicyArg::Infer(_) => "via-hole".to_owned(),
                    },
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "applied<{};{}>",
                canonical_type_shape(analysis, *base, active),
                args
            )
        }
        Type::Infer(_) => "infer".to_owned(),
        Type::InferUnion(_) => "infer-union".to_owned(),
        Type::MarkerHole { family, .. } => format!("marker-hole:{family:?}"),
        Type::Union(members) => {
            let mut members = members
                .iter()
                .map(|member| canonical_type_shape(analysis, *member, active))
                .collect::<Vec<_>>();
            members.sort_unstable();
            format!("union<{}>", members.join(","))
        }
        Type::Intersection(members) => {
            let mut members = members
                .iter()
                .map(|member| canonical_type_shape(analysis, *member, active))
                .collect::<Vec<_>>();
            members.sort_unstable();
            format!("intersection<{}>", members.join(","))
        }
        Type::Tuple(members) => format!(
            "tuple<{}>",
            members
                .iter()
                .map(|member| canonical_type_shape(analysis, *member, active))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Type::Complex(elem) => {
            format!("complex<{}>", canonical_type_shape(analysis, *elem, active))
        }
        Type::Rational => "rational".to_owned(),
        Type::Space(def_id) => format!("space<{}>", declaration_name(analysis, *def_id)),
        Type::Point(space) => format!("point<{}>", space_ref_shape(analysis, space, active)),
        Type::Field {
            domain,
            element,
            layout,
        } => format!(
            "field<{}, {}, {layout:?}>",
            space_ref_shape(analysis, domain, active),
            canonical_type_shape(analysis, *element, active)
        ),
        Type::Error => "error".to_owned(),
    };
    active.remove(&type_id.0);
    shape
}

/// Prefer resolver spelling, then imported spelling, then `<external>` for unknown declarations.
/// The fallback means no spelling was found, not that two external declarations share an identity.
fn declaration_name(analysis: &AnalyzedModule, def_id: crate::hir::DefId) -> String {
    analysis
        .resolver
        .get_symbol(def_id)
        .map(|symbol| analysis.interner.resolve(symbol.name).to_owned())
        .or_else(|| {
            analysis
                .resolver
                .imported_spellings(&analysis.interner)
                .by_def
                .get(&def_id)
                .cloned()
        })
        .unwrap_or_else(|| "<external>".to_owned())
}

/// Return the authored variant paths as a sorted spelling multiset.
///
/// The `DefId` is deliberately omitted: each analysis allocates identities in
/// its own namespace, while the authored spelling is the stable comparison
/// fact for this gate. Sorting preserves duplicate references as a multiset. The presentation
/// and interner must come from the same analysis; an empty vector means no variant-path
/// witnesses were carried, not an analysis failure. This does not resolve variant identities.
pub(crate) fn variant_path_spelling_multiset(
    presentation: &crate::hir::HirPresentation,
    interner: &crate::lexer::Interner,
) -> Vec<String> {
    let mut paths = presentation
        .decls
        .variant_paths
        .iter()
        .map(|variant| {
            variant
                .path
                .iter()
                .map(|segment| interner.resolve(*segment))
                .collect::<Vec<_>>()
                .join(".")
        })
        .collect::<Vec<_>>();
    paths.sort_unstable();
    paths
}

/// Attach one preservation refusal with count context; `None` means no actual count was available,
/// as on analysis failure, and omits that named argument rather than inventing a zero.
/// On a cross-locale convert revalidation failure, counterfactually probe
/// whether a user identifier colliding with a target-locale keyword caused
/// it; if proven, replace the generic diagnostic with E1921 naming it.
#[allow(clippy::too_many_arguments)]
fn attribute_collision(
    source_session: &Session,
    prepared_session: &Session,
    effective_emit_pack: &LocalePack,
    name: &str,
    source: &str,
    extra_contract: Option<&ModuleImportContract>,
    allow: bool,
    original: Diagnostic,
) -> Diagnostic {
    use crate::diagnostics::DiagnosticId;
    if !allow
        || !matches!(
            original.diagnostic_id,
            Some(
                DiagnosticId::VariantPathSpellingReanalysisFailed
                    | DiagnosticId::HirMeaningDiverged
            )
        )
    {
        return original;
    }
    let source_id = {
        let mut diags = Vec::new();
        let resolved = peel_raw_source(name, source).ok().and_then(|peeled| {
            crate::driver::resolve_peeled_lex_pack(prepared_session, &peeled, &mut diags)
                .ok()
                .flatten()
        });
        resolved
            .map(|p| p.metadata.id.clone())
            .or_else(|| {
                prepared_session
                    .config
                    .locale_pack
                    .as_ref()
                    .map(|p| p.metadata.id.clone())
            })
            .unwrap_or_else(|| "la".to_owned())
    };
    // Same-locale format never emits E1921; only probe cross-locale converts.
    if source_id == effective_emit_pack.metadata.id {
        return original;
    }
    let candidates =
        super::collision::candidates(source_session, name, source, effective_emit_pack);
    if candidates.is_empty() {
        return original;
    }
    let locale = effective_emit_pack.metadata.id.clone();
    let offender = super::collision::attribute(
        source_session,
        name,
        source,
        effective_emit_pack,
        &candidates,
        |probe_source| {
            reemit_faber_staged_inner(
                source_session,
                effective_emit_pack,
                name,
                probe_source,
                extra_contract,
                false,
                &ReemitGeneratorMode::Normal,
            )
            .output
            .is_some()
        },
    );
    match offender {
        Some(identifier) => {
            Diagnostic::from_id_bridged(DiagnosticId::ConvertTargetLocaleKeywordCollision)
                .with_phase(crate::diagnostics::DiagnosticPhase::Codegen)
                .with_file(name.to_owned())
                .with_arg("identifier", identifier)
                .with_arg("locale", locale)
        }
        None => original,
    }
}

fn revalidation_failure(
    name: &str,
    id: crate::diagnostics::DiagnosticId,
    detail: impl Into<String>,
    expected_count: usize,
    actual_count: Option<usize>,
) -> Diagnostic {
    let mut diagnostic = Diagnostic::from_id_bridged_with_message(
        id,
        format!(
            "canonical Faber output failed re-validation: {}",
            detail.into()
        ),
    )
    .with_phase(crate::diagnostics::DiagnosticPhase::Codegen)
    .with_file(name.to_owned())
    .with_arg("expected_count", expected_count.to_string());
    if let Some(actual_count) = actual_count {
        diagnostic = diagnostic.with_arg("actual_count", actual_count.to_string());
    }
    diagnostic
}

/// Join normalized messages in order for failure detail; does not localize or render source spans.
fn diagnostics_summary(diagnostics: &[Diagnostic]) -> String {
    diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.as_str())
        .collect::<Vec<_>>()
        .join("; ")
}

/// Emit trivia-free Faber from an already-analyzed HIR/type/interner triple.
///
/// All three inputs must belong to the same analysis; this helper does not analyze, validate,
/// resolve imports, or repair missing type facts. It supplies an empty presentation sidecar and
/// the built-in Latin keyword surface, without imported-spelling or kernel-head options.
/// Authored trivia and presentation-only distinctions are therefore unavailable.
///
/// Unlike `reemit_faber`, this returns emitter output directly: no emitted-text reanalysis,
/// authored-form/HIR comparison, or source-inventory check is performed. It prints and writes
/// nothing and runs no external tools.
///
/// # Errors
///
/// Returns `CodegenError` unchanged when the Faber emitter rejects the supplied HIR. Success
/// means emission completed, not that the result passed the full format workflow's gates.
///
/// # Panics
///
/// The emitter can panic on out-of-range type or symbol handles. In-range handles from another
/// analysis are not detected; supplying the original coherent arenas is a caller obligation.
pub fn emit_from_analyzed(
    hir: &crate::hir::HirModule,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
) -> Result<FaberOutput, CodegenError> {
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    // No presentation sidecar on this loose entry: render trivia-free.
    let output = crate::codegen::faber::FaberCodegen::new(types, interner).generate(
        hir,
        &crate::codegen::faber::empty_presentation(),
        &crate::codegen::faber::LocaleKeywordBridge(surface),
    )?;
    Ok(FaberOutput { code: output.code })
}
