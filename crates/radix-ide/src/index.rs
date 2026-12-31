//! Per-document semantic and syntax index powering hover, definition,
//! references, outline symbols, and name-based lookup.
//!
//! Built once per checked document snapshot from [`CheckedDocumentInspection`].
//! When semantic analysis yields HIR (`semantic.hir.is_some()`), the index
//! records resolved definitions, member tables, doc comments from
//! [`HirPresentation`], locale-projected Faber types/signatures, and exact
//! AST/token-backed span-to-symbol occurrences (including type annotations,
//! enum/union variants, loop binders, and `catch` binders). When semantic
//! analysis stops before HIR, `outline_symbols` degrades gracefully to the
//! recovered AST (`radix_module::syntax::Program`).

use crate::ast_spans::{AstSpanFacts, TokenIndex};
use crate::source::{BodyCoordinates, TextSpan, body_span_to_raw, raw_byte_to_body};
use radix_module::diagnostics::{Edition, Span, nearest_char_boundary};
use radix_module::driver::{Config, default_code_pack, peel_raw_source};
use radix_module::hir::visit::{
    HirVisitor, walk_block, walk_cape, walk_expr, walk_field, walk_function, walk_item, walk_local,
    walk_method, walk_pattern, walk_program, walk_stmt,
};
use radix_module::hir::{
    DefId, HirCatch, HirConst, HirEnum, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirImport, HirInterface, HirInterfaceMethod, HirItem, HirItemKind, HirLocal, HirMethod,
    HirModule, HirObjectKey, HirOwnerRef, HirParam, HirParamMode, HirPattern, HirPresentation,
    HirReceiver, HirSchema, HirStatement, HirStatementKind, HirStruct, HirTrivia, HirTypeAlias,
    HirTypeParam, HirVariant,
};
use radix_module::lexer::{
    Interner, KeywordPack, LexOptions, Symbol, TokenKind, keyword_spelling_for_token,
    lex_with_options,
};
use radix_module::locale::LocalePack;
use radix_module::parser::{ParseOptions, parse_with_options};
use radix_module::semantic::types::SpaceRef;
use radix_module::semantic::{
    Resolver, SemanticResult, Type, TypeId, TypeTable, format_faber_type_for_locale,
};
use radix_module::syntax::{
    BindingPattern, CallablePosture, ClassMemberKind, FieldModifier, KernelTier, Program,
    SpaceBinOp, Stmt, StmtKind,
};
use radix_services::CheckedDocumentInspection;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Protocol-neutral symbol classification shared by LSP and MCP adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolKind {
    /// Module or namespace.
    Module,
    /// Class (`class` / `genus`).
    Class,
    /// Method declared on a class or interface.
    Method,
    /// Instance field declared on a class.
    Field,
    /// Enum or tagged union (`enum` / `union`).
    Enum,
    /// Interface (`interface` / `implendum`).
    Interface,
    /// Free function or entry point (`fn` / `main`).
    Function,
    /// Local variable or parameter.
    Variable,
    /// Compile-time constant or static field.
    Constant,
    /// Schema or record-like structure.
    Struct,
    /// Enum or union variant.
    EnumMember,
    /// Type alias or generic type parameter.
    TypeParameter,
}

impl SymbolKind {
    /// Lowercase protocol-neutral label suitable for MCP / CLI output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::Class => "class",
            Self::Method => "method",
            Self::Field => "field",
            Self::Enum => "enum",
            Self::Interface => "interface",
            Self::Function => "function",
            Self::Variable => "variable",
            Self::Constant => "constant",
            Self::Struct => "struct",
            Self::EnumMember => "enum_member",
            Self::TypeParameter => "type_parameter",
        }
    }
}

/// Hierarchical outline entry for one declaration in a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlineSymbol {
    /// Declaration name as authored.
    pub name: String,
    /// Optional signature or type summary.
    pub detail: Option<String>,
    /// Symbol classification.
    pub kind: SymbolKind,
    /// Full enclosing raw-document byte span of the declaration.
    pub full_span: TextSpan,
    /// Tight raw-document byte span of the declaration's identifier.
    pub selection_span: TextSpan,
    /// Nested member declarations (fields, methods, variants, sizes).
    pub children: Vec<OutlineSymbol>,
}

/// Protocol-neutral hover payload anchored to a raw-document byte span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoverInfo {
    /// Markdown hover documentation (fenced signature + optional notes/docs).
    pub markdown: String,
    /// Raw-document byte span of the hovered occurrence.
    pub span: TextSpan,
}

/// Resolved symbol record returned by name-based lookups (`find_symbols`, `definition_by_name`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolHit {
    /// Short declaration name (e.g. `sum`, `Red`).
    pub name: String,
    /// Optional qualified container name (e.g. `Point.sum`, `Color.Red`).
    pub qualified_name: Option<String>,
    /// Symbol classification.
    pub kind: SymbolKind,
    /// Raw-document byte span of the declaration's identifier.
    pub selection_span: TextSpan,
    /// Markdown hover documentation for this symbol.
    pub hover_markdown: String,
}

/// Cross-file reference to an imported module or a named member inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalRef {
    /// Raw-document byte span of the referencing token in this file.
    pub span: TextSpan,
    /// Resolved filesystem path of the target module.
    pub target_path: PathBuf,
    /// Target symbol name inside `target_path`, or `None` when referencing the module itself.
    pub member_name: Option<String>,
}

/// One reference inside a `+++ faber test` section pointing back to an implicitly
/// self-imported `@ public` symbol in the sibling program section of the same file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SelfProgramRef {
    span: TextSpan,
    member_name: String,
}

/// Semantic classification for one exact raw-document identifier span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenSemanticKind {
    /// Local or self-imported symbol resolved in this document.
    Local {
        /// Resolved symbol kind.
        kind: SymbolKind,
        /// Whether this exact span is the symbol's declaration site.
        is_declaration: bool,
        /// Whether this symbol is a function, method, or kernel parameter.
        is_parameter: bool,
    },
    /// Cross-file module namespace reference (`math` in `math.add`).
    ExternalNamespace,
    /// Cross-file imported member reference (`add` in `math.add`).
    ExternalMember,
}

/// Indexed semantic and outline facts for one raw document snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentIndex {
    body_coords: Option<BodyCoordinates>,
    symbols: Vec<OutlineSymbol>,
    defs: BTreeMap<u32, DefRecord>,
    space_member_aliases: BTreeMap<String, DefId>,
    external_space_member_aliases: BTreeMap<String, (PathBuf, String)>,
    param_defs: BTreeSet<u32>,
    occurrences: Vec<SpanOccurrence>,
    external_refs: Vec<ExternalRef>,
    resolved_imports: BTreeMap<String, PathBuf>,
    self_program_refs: Vec<SelfProgramRef>,
    test_section: Option<Box<DocumentIndex>>,
}

/// Resolved definition metadata stored in [`DocumentIndex`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct DefRecord {
    name: String,
    qualified_name: Option<String>,
    is_top_level: bool,
    kind: SymbolKind,
    selection_span: Span,
    hover_markdown: String,
}

/// One span-indexed occurrence inside the peeled body.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SpanOccurrence {
    span: Span,
    target: OccurrenceTarget,
}

/// What a source span points to for hover, definition, and references.
#[derive(Debug, Clone, PartialEq, Eq)]
enum OccurrenceTarget {
    /// A declaration or use of a resolved definition.
    Def { def_id: DefId, is_declaration: bool },
    /// An expression with a resolved type but no single definition target.
    ExprHover { hover_markdown: String },
}

impl DocumentIndex {
    /// Build a [`DocumentIndex`] from one raw document snapshot and its compiler inspection.
    #[must_use]
    pub fn build(
        raw_source: &str,
        body_coords: Option<BodyCoordinates>,
        inspection: &CheckedDocumentInspection,
    ) -> Self {
        let mut index = Self::build_section(raw_source, body_coords, inspection, None);
        if let Some(ts) = &inspection.test_section {
            let test_coords = Some(BodyCoordinates {
                body_byte_offset: ts.byte_offset,
                body_len: ts.content_len,
            });
            let test_index = Self::build_section(
                raw_source,
                test_coords,
                &ts.inspection,
                ts.self_import_specifier.as_deref(),
            );
            index.symbols.extend(test_index.symbols.iter().cloned());
            index.test_section = Some(Box::new(test_index));
        }
        index
    }

    fn build_section(
        raw_source: &str,
        body_coords: Option<BodyCoordinates>,
        inspection: &CheckedDocumentInspection,
        self_import_specifier: Option<&str>,
    ) -> Self {
        let peeled_body = slice_peeled_body(raw_source, body_coords);

        if let (Some(interner), Some(semantic)) = (&inspection.interner, &inspection.semantic)
            && let Some(hir) = &semantic.hir
        {
            let ast_facts = inspection
                .program
                .as_ref()
                .map(|program| AstSpanFacts::collect(program, interner))
                .unwrap_or_default();
            let tokens = TokenIndex::new(peeled_body, inspection.locale_pack.as_ref());
            return build_from_hir(HirBuildInput {
                body_coords,
                body: peeled_body,
                hir,
                semantic,
                interner,
                locale_pack: inspection.locale_pack.as_ref(),
                ast_facts: &ast_facts,
                tokens: &tokens,
                resolved_imports: &inspection.resolved_imports,
                self_import_specifier,
            });
        }

        let symbols =
            if let (Some(program), Some(interner)) = (&inspection.program, &inspection.interner) {
                build_ast_document_symbols(body_coords, program, interner)
            } else {
                Vec::new()
            };

        Self {
            body_coords,
            symbols,
            defs: BTreeMap::new(),
            space_member_aliases: BTreeMap::new(),
            external_space_member_aliases: BTreeMap::new(),
            param_defs: BTreeSet::new(),
            occurrences: Vec::new(),
            external_refs: Vec::new(),
            resolved_imports: inspection.resolved_imports.clone(),
            self_program_refs: Vec::new(),
            test_section: None,
        }
    }

    /// Return the peeled body coordinates captured when this index was built.
    #[must_use]
    pub const fn body_coords(&self) -> Option<BodyCoordinates> {
        self.body_coords
    }

    /// Return hierarchical outline symbols for this document.
    #[must_use]
    pub fn outline_symbols(&self) -> &[OutlineSymbol] {
        &self.symbols
    }

    /// Resolve hover information at raw-document UTF-8 byte offset `raw_byte`.
    #[must_use]
    pub fn hover_at_byte(&self, raw_byte: usize) -> Option<HoverInfo> {
        if let Some(info) = self.local_hover_at_byte(raw_byte) {
            return Some(info);
        }
        let test = self.test_section.as_deref()?;
        if let Some(self_ref) = test.self_program_ref_at_byte(raw_byte)
            && let Some(hit) = self
                .definition_by_name(&self_ref.member_name)
                .into_iter()
                .next()
        {
            return Some(HoverInfo {
                markdown: hit.hover_markdown,
                span: self_ref.span,
            });
        }
        test.local_hover_at_byte(raw_byte)
    }

    fn local_hover_at_byte(&self, raw_byte: usize) -> Option<HoverInfo> {
        let offset = raw_byte_to_body(self.body_coords, raw_byte)?;
        let occ = self.innermost_occurrence_at(offset, false)?;
        let markdown = match &occ.target {
            OccurrenceTarget::Def { def_id, .. } => {
                self.defs.get(&def_id.0)?.hover_markdown.clone()
            }
            OccurrenceTarget::ExprHover { hover_markdown } => hover_markdown.clone(),
        };
        let span = body_span_to_raw(self.body_coords, occ.span);
        Some(HoverInfo { markdown, span })
    }

    /// Resolve single-file go-to-definition at raw-document UTF-8 byte offset `raw_byte`.
    #[must_use]
    pub fn definition_at_byte(&self, raw_byte: usize) -> Option<TextSpan> {
        if let Some(span) = self.local_definition_at_byte(raw_byte) {
            return Some(span);
        }
        let test = self.test_section.as_deref()?;
        if let Some(self_ref) = test.self_program_ref_at_byte(raw_byte)
            && let Some(hit) = self
                .definition_by_name(&self_ref.member_name)
                .into_iter()
                .next()
        {
            return Some(hit.selection_span);
        }
        test.local_definition_at_byte(raw_byte)
    }

    fn local_definition_at_byte(&self, raw_byte: usize) -> Option<TextSpan> {
        let offset = raw_byte_to_body(self.body_coords, raw_byte)?;
        let def_id = self.def_at(offset)?;
        let record = self.defs.get(&def_id.0)?;
        Some(body_span_to_raw(self.body_coords, record.selection_span))
    }

    /// Return the local definition metadata if `raw_byte` falls on a local definition
    /// or a local use of one.
    #[must_use]
    pub fn symbol_at_byte(&self, raw_byte: usize) -> Option<SymbolHit> {
        if let Some(hit) = self.local_symbol_at_byte(raw_byte) {
            return Some(hit);
        }
        let test = self.test_section.as_deref()?;
        if let Some(self_ref) = test.self_program_ref_at_byte(raw_byte)
            && let Some(hit) = self
                .definition_by_name(&self_ref.member_name)
                .into_iter()
                .next()
        {
            return Some(hit);
        }
        test.local_symbol_at_byte(raw_byte)
    }

    fn local_symbol_at_byte(&self, raw_byte: usize) -> Option<SymbolHit> {
        let offset = raw_byte_to_body(self.body_coords, raw_byte)?;
        let def_id = self.def_at(offset)?;
        let record = self.defs.get(&def_id.0)?;
        Some(self.symbol_hit_from_record(record))
    }

    /// Populate an exact-span lookup map of resolved semantic tokens for this document
    /// (and its optional sibling `+++ faber test` section) without per-token allocations.
    pub(crate) fn collect_semantic_token_map(
        &self,
        out: &mut BTreeMap<(usize, usize), TokenSemanticKind>,
    ) {
        for occ in &self.occurrences {
            let OccurrenceTarget::Def {
                def_id,
                is_declaration,
            } = occ.target
            else {
                continue;
            };
            let Some(record) = self.defs.get(&def_id.0) else {
                continue;
            };
            let raw = body_span_to_raw(self.body_coords, occ.span);
            if raw.start >= raw.end {
                continue;
            }
            let entry = TokenSemanticKind::Local {
                kind: record.kind,
                is_declaration,
                is_parameter: self.param_defs.contains(&def_id.0),
            };
            let key = (raw.start, raw.end);
            match out.get(&key) {
                Some(TokenSemanticKind::Local {
                    is_declaration: true,
                    ..
                }) if !is_declaration => {}
                _ => {
                    out.insert(key, entry);
                }
            }
        }

        for ext in &self.external_refs {
            if ext.span.start >= ext.span.end {
                continue;
            }
            let key = (ext.span.start, ext.span.end);
            if matches!(
                out.get(&key),
                Some(TokenSemanticKind::Local {
                    is_declaration: true,
                    ..
                })
            ) {
                continue;
            }
            let entry = if ext.member_name.is_some() {
                TokenSemanticKind::ExternalMember
            } else {
                TokenSemanticKind::ExternalNamespace
            };
            if matches!(out.get(&key), Some(TokenSemanticKind::ExternalMember))
                && matches!(entry, TokenSemanticKind::ExternalNamespace)
            {
                continue;
            }
            out.insert(key, entry);
        }

        if let Some(test) = self.test_section.as_deref() {
            test.collect_semantic_token_map(out);
            for self_ref in &test.self_program_refs {
                if self_ref.span.start >= self_ref.span.end {
                    continue;
                }
                if let Some(kind) = self.definition_kind_by_name(&self_ref.member_name) {
                    out.insert(
                        (self_ref.span.start, self_ref.span.end),
                        TokenSemanticKind::Local {
                            kind,
                            is_declaration: false,
                            is_parameter: false,
                        },
                    );
                }
            }
        }
    }

    fn definition_kind_by_name(&self, name: &str) -> Option<SymbolKind> {
        let mut fallback = None;
        for record in self.defs.values() {
            if record.qualified_name.as_deref() == Some(name) {
                return Some(record.kind);
            }
            if record.name == name {
                if record.qualified_name.is_none() {
                    return Some(record.kind);
                }
                if fallback.is_none() {
                    fallback = Some(record.kind);
                }
            }
        }
        fallback
    }

    /// Return the tightest cross-file [`ExternalRef`] covering `raw_byte`, if any.
    #[must_use]
    pub fn external_ref_at_byte(&self, raw_byte: usize) -> Option<&ExternalRef> {
        if let Some(ext) = self.local_external_ref_at_byte(raw_byte) {
            return Some(ext);
        }
        self.test_section
            .as_deref()
            .and_then(|test| test.local_external_ref_at_byte(raw_byte))
    }

    fn local_external_ref_at_byte(&self, raw_byte: usize) -> Option<&ExternalRef> {
        let mut best: Option<&ExternalRef> = None;
        for ext in &self.external_refs {
            if !text_span_contains_cursor(ext.span, raw_byte) {
                continue;
            }
            let replace = match best {
                None => true,
                Some(current) => {
                    let ext_len = ext.span.end.saturating_sub(ext.span.start);
                    let cur_len = current.span.end.saturating_sub(current.span.start);
                    if ext_len == cur_len {
                        ext.member_name.is_some() && current.member_name.is_none()
                    } else {
                        ext_len < cur_len
                    }
                }
            };
            if replace {
                best = Some(ext);
            }
        }
        best
    }

    /// Return all cross-file resolved import targets captured for this document.
    #[must_use]
    pub fn resolved_imports(&self) -> &BTreeMap<String, PathBuf> {
        &self.resolved_imports
    }

    /// Return `true` if this document includes a `+++ faber test` section.
    #[must_use]
    pub const fn has_test_section(&self) -> bool {
        self.test_section.is_some()
    }

    /// Return all cross-file references inside this document pointing to `target_path`
    /// and matching `member_name`.
    #[must_use]
    pub fn external_refs_to(&self, target_path: &Path, member_name: Option<&str>) -> Vec<TextSpan> {
        let target_norm = normalize_compare_path(target_path);
        let mut spans: Vec<TextSpan> = self
            .external_refs
            .iter()
            .filter(|ext| {
                normalize_compare_path(&ext.target_path) == target_norm
                    && ext.member_name.as_deref() == member_name
            })
            .map(|ext| ext.span)
            .collect();
        if let Some(test) = self.test_section.as_deref() {
            spans.extend(test.external_refs_to(target_path, member_name));
        }
        spans.sort_by_key(|span| (span.start, span.end));
        spans.dedup();
        spans
    }

    /// Resolve single-file references at raw-document UTF-8 byte offset `raw_byte`.
    #[must_use]
    pub fn references_at_byte(&self, raw_byte: usize, include_declaration: bool) -> Vec<TextSpan> {
        if let Some(offset) = raw_byte_to_body(self.body_coords, raw_byte)
            && let Some(target_def) = self.def_at(offset)
        {
            let mut spans = self.references_for_def(target_def, include_declaration);
            if let Some(test) = self.test_section.as_deref() {
                for name in self.reference_names_for_def(target_def) {
                    spans.extend(test.self_program_refs_for(&name));
                }
                spans.sort_by_key(|span| (span.start, span.end));
                spans.dedup();
            }
            return spans;
        }

        let Some(test) = self.test_section.as_deref() else {
            return Vec::new();
        };
        if let Some(self_ref) = test.self_program_ref_at_byte(raw_byte) {
            if self
                .resolve_external_member_def(&self_ref.member_name)
                .is_some()
            {
                return self
                    .external_member_references(&self_ref.member_name, include_declaration)
                    .0;
            }
            return test.self_program_refs_for(&self_ref.member_name);
        }
        test.references_at_byte(raw_byte, include_declaration)
    }

    fn self_program_ref_at_byte(&self, raw_byte: usize) -> Option<&SelfProgramRef> {
        self.self_program_refs
            .iter()
            .filter(|r| text_span_contains_cursor(r.span, raw_byte))
            .min_by_key(|r| r.span.end.saturating_sub(r.span.start))
    }

    fn self_program_refs_for(&self, member_name: &str) -> Vec<TextSpan> {
        let mut spans: Vec<TextSpan> = self
            .self_program_refs
            .iter()
            .filter(|r| r.member_name == member_name)
            .map(|r| r.span)
            .collect();
        spans.sort_by_key(|span| (span.start, span.end));
        spans.dedup();
        spans
    }

    /// Find defined symbols whose short or qualified name matches `query`
    /// (case-insensitive substring match; empty query returns all indexed defs).
    #[must_use]
    pub fn find_symbols(&self, query: &str) -> Vec<SymbolHit> {
        let needle = query.trim().to_ascii_lowercase();
        let mut hits: Vec<SymbolHit> = self
            .defs
            .values()
            .filter(|record| {
                if needle.is_empty() {
                    return true;
                }
                record.name.to_ascii_lowercase().contains(&needle)
                    || record
                        .qualified_name
                        .as_deref()
                        .is_some_and(|q| q.to_ascii_lowercase().contains(&needle))
            })
            .map(|record| self.symbol_hit_from_record(record))
            .collect();
        if let Some(test) = self.test_section.as_deref() {
            hits.extend(test.find_symbols(query));
        }
        hits.sort_by_key(|hit| (hit.selection_span.start, hit.selection_span.end));
        hits
    }

    /// Resolve a top-level (unqualified) declaration matching `name` in the program section.
    ///
    /// Used for cross-file module-member lookups (`storage.representation`) so a
    /// class field with the same short name never shadows a top-level exported item.
    #[must_use]
    pub fn top_level_definition_by_name(&self, name: &str) -> Option<SymbolHit> {
        let mut hits: Vec<SymbolHit> = self
            .defs
            .values()
            .filter(|record| record.qualified_name.is_none() && record.name == name)
            .map(|record| self.symbol_hit_from_record(record))
            .collect();
        hits.sort_by_key(|hit| (hit.selection_span.start, hit.selection_span.end));
        hits.into_iter().next()
    }

    /// Resolve definitions matching `name` exactly by either short name (`sum`)
    /// or qualified `Container.member` name (`Point.sum`, `Color.Red`).
    #[must_use]
    pub fn definition_by_name(&self, name: &str) -> Vec<SymbolHit> {
        let mut hits: Vec<SymbolHit> = self
            .matching_def_ids(name)
            .into_iter()
            .filter_map(|def_id| self.defs.get(&def_id.0))
            .map(|record| self.symbol_hit_from_record(record))
            .collect();
        if let Some(test) = self.test_section.as_deref() {
            hits.extend(test.definition_by_name(name));
        }
        hits.sort_by_key(|hit| (hit.selection_span.start, hit.selection_span.end));
        hits
    }

    /// Resolve all references for definitions matching `name` (`sum` or `Point.sum`).
    #[must_use]
    pub fn references_by_name(&self, name: &str, include_declaration: bool) -> Vec<TextSpan> {
        let def_ids = self.matching_def_ids(name);
        let mut spans = Vec::new();
        for def_id in def_ids {
            spans.extend(self.references_for_def(def_id, include_declaration));
        }
        if let Some(test) = self.test_section.as_deref() {
            spans.extend(test.self_program_refs_for(name.trim()));
            spans.extend(test.references_by_name(name, include_declaration));
        }
        spans.sort_by_key(|span| (span.start, span.end));
        spans.dedup();
        spans
    }

    fn matching_def_ids(&self, name: &str) -> Vec<DefId> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        let mut ids: Vec<DefId> = self
            .defs
            .iter()
            .filter_map(|(&raw_id, record)| {
                let exact =
                    record.name == trimmed || record.qualified_name.as_deref() == Some(trimmed);
                exact.then_some(DefId(raw_id))
            })
            .collect();
        if let Some(&id) = self.space_member_aliases.get(trimmed)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
        ids.sort_by_key(|id| {
            self.defs.get(&id.0).map_or((u32::MAX, u32::MAX), |rec| {
                (rec.selection_span.start, rec.selection_span.end)
            })
        });
        ids
    }

    fn resolve_external_member_def(&self, name: &str) -> Option<DefId> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        if trimmed.contains('.') {
            let mut matches: Vec<DefId> = self
                .defs
                .iter()
                .filter_map(|(&raw_id, record)| {
                    (record.qualified_name.as_deref() == Some(trimmed)).then_some(DefId(raw_id))
                })
                .collect();
            if matches.is_empty()
                && let Some(&id) = self.space_member_aliases.get(trimmed)
                && self.defs.contains_key(&id.0)
            {
                return Some(id);
            }
            matches.sort_by_key(|id| {
                self.defs.get(&id.0).map_or((u32::MAX, u32::MAX), |rec| {
                    (rec.selection_span.start, rec.selection_span.end)
                })
            });
            return matches.into_iter().next();
        }
        let mut matches: Vec<DefId> = self
            .defs
            .iter()
            .filter_map(|(&raw_id, record)| {
                (record.is_top_level && record.name == trimmed).then_some(DefId(raw_id))
            })
            .collect();
        matches.sort_by_key(|id| {
            self.defs.get(&id.0).map_or((u32::MAX, u32::MAX), |rec| {
                (rec.selection_span.start, rec.selection_span.end)
            })
        });
        matches.into_iter().next()
    }

    pub(crate) fn external_space_member_alias(
        &self,
        member_name: &str,
    ) -> Option<&(PathBuf, String)> {
        self.external_space_member_aliases.get(member_name.trim())
    }

    pub(crate) fn external_space_member_aliases_to(
        &self,
        target_path: &Path,
        member_name: &str,
    ) -> Vec<String> {
        let target_norm = normalize_compare_path(target_path);
        self.external_space_member_aliases
            .iter()
            .filter_map(|(alias, (path, target_member))| {
                (normalize_compare_path(path) == target_norm && target_member == member_name)
                    .then(|| alias.clone())
            })
            .collect()
    }

    pub(crate) fn resolves_external_member_locally(&self, member_name: &str) -> bool {
        self.resolve_external_member_def(member_name).is_some()
    }

    pub(crate) fn equivalent_reference_names_at_byte(&self, raw_byte: usize) -> Vec<String> {
        if let Some(id) =
            raw_byte_to_body(self.body_coords, raw_byte).and_then(|offset| self.def_at(offset))
        {
            return self.reference_names_for_def(id);
        }
        if let Some(test) = self.test_section.as_deref()
            && let Some(self_ref) = test.self_program_ref_at_byte(raw_byte)
        {
            return self
                .resolve_external_member_def(&self_ref.member_name)
                .map_or_else(
                    || vec![self_ref.member_name.clone()],
                    |id| self.reference_names_for_def(id),
                );
        }
        Vec::new()
    }

    pub(crate) fn external_member_references(
        &self,
        member_name: &str,
        include_declaration: bool,
    ) -> (Vec<TextSpan>, Vec<String>) {
        let trimmed = member_name.trim();
        let Some(def_id) = self.resolve_external_member_def(trimmed) else {
            return (Vec::new(), vec![trimmed.to_owned()]);
        };
        let mut target_names = self.reference_names_for_def(def_id);
        if target_names.is_empty() {
            target_names.push(trimmed.to_owned());
        }
        let mut spans = self.references_for_def(def_id, include_declaration);
        if let Some(test) = self.test_section.as_deref() {
            for name in &target_names {
                spans.extend(test.self_program_refs_for(name));
            }
        }
        spans.sort_by_key(|span| (span.start, span.end));
        spans.dedup();
        (spans, target_names)
    }

    fn reference_names_for_def(&self, id: DefId) -> Vec<String> {
        let Some(record) = self.defs.get(&id.0) else {
            return Vec::new();
        };
        let mut names = BTreeSet::new();
        if let Some(qualified) = &record.qualified_name {
            names.insert(qualified.clone());
        } else if record.is_top_level {
            names.insert(record.name.clone());
        } else {
            // Local variables, parameters, type parameters, and pattern/catch/loop
            // bindings cannot be referenced from another file or via a self-import.
            return Vec::new();
        }
        names.extend(
            self.space_member_aliases
                .iter()
                .filter_map(|(alias, target)| (*target == id).then(|| alias.clone())),
        );
        names.into_iter().collect()
    }

    fn references_for_def(&self, target_def: DefId, include_declaration: bool) -> Vec<TextSpan> {
        let mut spans: Vec<Span> = self
            .occurrences
            .iter()
            .filter_map(|occ| match occ.target {
                OccurrenceTarget::Def {
                    def_id,
                    is_declaration,
                } if def_id == target_def && (include_declaration || !is_declaration) => {
                    Some(occ.span)
                }
                _ => None,
            })
            .collect();
        spans.sort_by_key(|span| (span.start, span.end));
        spans.dedup();
        spans
            .into_iter()
            .map(|span| body_span_to_raw(self.body_coords, span))
            .collect()
    }

    fn symbol_hit_from_record(&self, record: &DefRecord) -> SymbolHit {
        SymbolHit {
            name: record.name.clone(),
            qualified_name: record.qualified_name.clone(),
            kind: record.kind,
            selection_span: body_span_to_raw(self.body_coords, record.selection_span),
            hover_markdown: record.hover_markdown.clone(),
        }
    }

    fn def_at(&self, body_offset: u32) -> Option<DefId> {
        let occ = self.innermost_occurrence_at(body_offset, true)?;
        match occ.target {
            OccurrenceTarget::Def { def_id, .. } => Some(def_id),
            OccurrenceTarget::ExprHover { .. } => None,
        }
    }

    fn innermost_occurrence_at(
        &self,
        body_offset: u32,
        defs_only: bool,
    ) -> Option<&SpanOccurrence> {
        let mut best: Option<&SpanOccurrence> = None;
        for occ in &self.occurrences {
            if defs_only && !matches!(occ.target, OccurrenceTarget::Def { .. }) {
                continue;
            }
            if !span_contains_cursor(occ.span, body_offset) {
                continue;
            }
            let replace = match best {
                None => true,
                Some(current) => {
                    let occ_len = occ.span.end.saturating_sub(occ.span.start);
                    let cur_len = current.span.end.saturating_sub(current.span.start);
                    if occ_len == cur_len {
                        // On identical spans, prefer a definition reference over bare expression hover.
                        matches!(occ.target, OccurrenceTarget::Def { .. })
                            && !matches!(current.target, OccurrenceTarget::Def { .. })
                    } else {
                        occ_len < cur_len
                    }
                }
            };
            if replace {
                best = Some(occ);
            }
        }
        best
    }
}

fn span_contains_cursor(span: Span, offset: u32) -> bool {
    if span.start > span.end {
        return false;
    }
    if span.start == span.end {
        return offset == span.start;
    }
    offset >= span.start && offset < span.end
}

fn text_span_contains_cursor(span: TextSpan, offset: usize) -> bool {
    if span.start > span.end {
        return false;
    }
    if span.start == span.end {
        return offset == span.start;
    }
    offset >= span.start && offset < span.end
}

fn normalize_compare_path(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| {
        use std::path::Component;
        let mut out = PathBuf::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    if !out.pop() {
                        out.push(comp.as_os_str());
                    }
                }
                Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                    out.push(comp.as_os_str());
                }
            }
        }
        out
    })
}

fn slice_peeled_body(raw_source: &str, coords: Option<BodyCoordinates>) -> &str {
    let Some(coords) = coords else {
        return raw_source;
    };
    let start = usize::try_from(coords.body_byte_offset).unwrap_or(raw_source.len());
    let start = nearest_char_boundary(raw_source, start.min(raw_source.len()));
    let end = nearest_char_boundary(
        raw_source,
        start.saturating_add(coords.body_len).min(raw_source.len()),
    );
    if start <= end {
        &raw_source[start..end]
    } else {
        raw_source
    }
}

/// Ownership metadata linking an enum/union variant back to its parent type.
#[derive(Debug, Clone)]
struct VariantOwner {
    enum_def: DefId,
    enum_name: String,
    variant_name: String,
}

struct HirIndexer<'a> {
    body_coords: Option<BodyCoordinates>,
    body: &'a str,
    semantic: &'a SemanticResult,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    ast_facts: &'a AstSpanFacts,
    tokens: &'a TokenIndex,
    resolved_imports: &'a BTreeMap<String, PathBuf>,
    self_import_specifier: Option<&'a str>,
    item_docs: BTreeMap<u32, String>,
    def_docs: BTreeMap<u32, String>,
    struct_fields: BTreeMap<(u32, String), DefId>,
    struct_methods: BTreeMap<(u32, String), DefId>,
    type_defs_by_name: BTreeMap<String, DefId>,
    enum_variants_by_owner: BTreeMap<(u32, String), DefId>,
    variant_owners: BTreeMap<u32, VariantOwner>,
    bare_variants: BTreeMap<String, Option<DefId>>,
    imported_namespaces_by_def: BTreeMap<u32, PathBuf>,
    imported_namespaces_by_name: BTreeMap<String, PathBuf>,
    imported_items_by_def: BTreeMap<u32, (PathBuf, String)>,
    imported_items_by_local_name: BTreeMap<String, (PathBuf, String)>,
    self_program_items_by_def: BTreeMap<u32, String>,
    self_program_items_by_name: BTreeMap<String, String>,
    symbols: Vec<OutlineSymbol>,
    defs: BTreeMap<u32, DefRecord>,
    space_member_aliases: BTreeMap<String, DefId>,
    space_member_aliases_by_def: BTreeMap<(u32, String), DefId>,
    param_defs: BTreeSet<u32>,
    occurrences: Vec<SpanOccurrence>,
    external_refs: Vec<ExternalRef>,
    self_program_refs: Vec<SelfProgramRef>,
    current_stmt_span: Option<Span>,
}

#[derive(Clone, Copy)]
struct HirBuildInput<'a> {
    body_coords: Option<BodyCoordinates>,
    body: &'a str,
    hir: &'a HirModule,
    semantic: &'a SemanticResult,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    ast_facts: &'a AstSpanFacts,
    tokens: &'a TokenIndex,
    resolved_imports: &'a BTreeMap<String, PathBuf>,
    self_import_specifier: Option<&'a str>,
}

fn build_from_hir(input: HirBuildInput<'_>) -> DocumentIndex {
    let (item_docs, def_docs) = extract_doc_comments(&input.semantic.presentation, input.interner);
    let (struct_fields, struct_methods) = collect_struct_member_maps(input.hir, input.interner);
    let (type_defs_by_name, enum_variants_by_owner, variant_owners, bare_variants) =
        collect_nominal_maps(input.hir, input.interner, input.body.len());
    let mut indexer = HirIndexer {
        body_coords: input.body_coords,
        body: input.body,
        semantic: input.semantic,
        interner: input.interner,
        locale_pack: input.locale_pack,
        ast_facts: input.ast_facts,
        tokens: input.tokens,
        resolved_imports: input.resolved_imports,
        self_import_specifier: input.self_import_specifier,
        item_docs,
        def_docs,
        struct_fields,
        struct_methods,
        type_defs_by_name,
        enum_variants_by_owner,
        variant_owners,
        bare_variants,
        imported_namespaces_by_def: BTreeMap::new(),
        imported_namespaces_by_name: BTreeMap::new(),
        imported_items_by_def: BTreeMap::new(),
        imported_items_by_local_name: BTreeMap::new(),
        self_program_items_by_def: BTreeMap::new(),
        self_program_items_by_name: BTreeMap::new(),
        symbols: Vec::new(),
        defs: BTreeMap::new(),
        space_member_aliases: BTreeMap::new(),
        space_member_aliases_by_def: BTreeMap::new(),
        param_defs: BTreeSet::new(),
        occurrences: Vec::new(),
        external_refs: Vec::new(),
        self_program_refs: Vec::new(),
        current_stmt_span: None,
    };
    indexer.index_module(input.hir);
    let external_space_member_aliases = indexer.build_external_space_member_aliases();
    DocumentIndex {
        body_coords: input.body_coords,
        symbols: indexer.symbols,
        defs: indexer.defs,
        space_member_aliases: indexer.space_member_aliases,
        external_space_member_aliases,
        param_defs: indexer.param_defs,
        occurrences: indexer.occurrences,
        external_refs: indexer.external_refs,
        resolved_imports: input.resolved_imports.clone(),
        self_program_refs: indexer.self_program_refs,
        test_section: None,
    }
}

type MemberDefMap = BTreeMap<(u32, String), DefId>;

type SpaceOriginKey<'a> = Option<(&'a str, Option<&'a str>, &'a [String], &'a str, &'a str)>;

struct SpaceMemberOwner<'a> {
    space_def: DefId,
    member_def: DefId,
    origin: SpaceOriginKey<'a>,
}

enum SpaceMemberLookup<'a> {
    Missing,
    Unique(SpaceMemberOwner<'a>),
    Ambiguous,
}

fn same_space_member_identity(left: &SpaceMemberOwner<'_>, right: &SpaceMemberOwner<'_>) -> bool {
    left.member_def == right.member_def
        || matches!((left.origin, right.origin), (Some(a), Some(b)) if a == b)
}

fn named_space_def<'a>(
    space: &SpaceRef,
    member_owner: &impl Fn(DefId) -> Option<SpaceMemberOwner<'a>>,
) -> Option<DefId> {
    fn resolve<'a>(
        space: &SpaceRef,
        member_owner: &impl Fn(DefId) -> Option<SpaceMemberOwner<'a>>,
    ) -> SpaceMemberLookup<'a> {
        match space {
            SpaceRef::Named(def) => {
                member_owner(*def).map_or(SpaceMemberLookup::Missing, SpaceMemberLookup::Unique)
            }
            SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                resolve(base, member_owner)
            }
            SpaceRef::Mapping { .. } | SpaceRef::Relation { .. } => SpaceMemberLookup::Missing,
            SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => SpaceMemberLookup::Missing,
            SpaceRef::Binary { left, op, right } => {
                let left = resolve(left, member_owner);
                let right = resolve(right, member_owner);
                match (op, left, right) {
                    (
                        SpaceBinOp::Product,
                        SpaceMemberLookup::Unique(owner),
                        SpaceMemberLookup::Missing,
                    )
                    | (
                        SpaceBinOp::Product,
                        SpaceMemberLookup::Missing,
                        SpaceMemberLookup::Unique(owner),
                    ) => SpaceMemberLookup::Unique(owner),
                    (
                        SpaceBinOp::Union | SpaceBinOp::Intersection | SpaceBinOp::Difference,
                        SpaceMemberLookup::Unique(a),
                        SpaceMemberLookup::Unique(b),
                    ) if same_space_member_identity(&a, &b) => SpaceMemberLookup::Unique(a),
                    (_, SpaceMemberLookup::Missing, SpaceMemberLookup::Missing) => {
                        SpaceMemberLookup::Missing
                    }
                    _ => SpaceMemberLookup::Ambiguous,
                }
            }
        }
    }

    match resolve(space, member_owner) {
        SpaceMemberLookup::Unique(owner) => Some(owner.space_def),
        SpaceMemberLookup::Missing | SpaceMemberLookup::Ambiguous => None,
    }
}

fn collect_struct_member_maps(
    hir: &HirModule,
    interner: &Interner,
) -> (MemberDefMap, MemberDefMap) {
    let mut fields = BTreeMap::new();
    let mut methods = BTreeMap::new();
    for item in &hir.items {
        if let HirItemKind::Space(space) = &item.kind {
            for axis in &space.axes {
                fields.insert(
                    (item.def_id.0, interner.resolve(axis.name).to_owned()),
                    axis.def_id,
                );
            }
            for method in &space.methods {
                methods.insert(
                    (item.def_id.0, interner.resolve(method.name).to_owned()),
                    method.def_id,
                );
            }
        } else if let HirItemKind::Struct(strukt) = &item.kind {
            for field in &strukt.fields {
                fields.insert(
                    (item.def_id.0, interner.resolve(field.name).to_owned()),
                    field.def_id,
                );
            }
            for method in &strukt.methods {
                methods.insert(
                    (item.def_id.0, interner.resolve(method.func.name).to_owned()),
                    method.def_id,
                );
            }
        }
    }
    (fields, methods)
}

type NominalMaps = (
    BTreeMap<String, DefId>,
    BTreeMap<(u32, String), DefId>,
    BTreeMap<u32, VariantOwner>,
    BTreeMap<String, Option<DefId>>,
);

fn collect_nominal_maps(hir: &HirModule, interner: &Interner, body_len: usize) -> NominalMaps {
    let mut type_defs_by_name = BTreeMap::new();
    let mut enum_variants_by_owner = BTreeMap::new();
    let mut variant_owners = BTreeMap::new();
    let mut bare_variants: BTreeMap<String, Option<DefId>> = BTreeMap::new();

    for item in &hir.items {
        if is_synthesized_item(item, body_len) {
            continue;
        }
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                type_defs_by_name.insert(interner.resolve(strukt.name).to_owned(), item.def_id);
            }
            HirItemKind::Enum(enm) => {
                let enum_name = interner.resolve(enm.name).to_owned();
                type_defs_by_name.insert(enum_name.clone(), item.def_id);
                for variant in &enm.variants {
                    let variant_name = interner.resolve(variant.name).to_owned();
                    enum_variants_by_owner
                        .insert((item.def_id.0, variant_name.clone()), variant.def_id);
                    variant_owners.insert(
                        variant.def_id.0,
                        VariantOwner {
                            enum_def: item.def_id,
                            enum_name: enum_name.clone(),
                            variant_name: variant_name.clone(),
                        },
                    );
                    bare_variants
                        .entry(variant_name)
                        .and_modify(|slot| *slot = None)
                        .or_insert(Some(variant.def_id));
                }
            }
            HirItemKind::Interface(iface) => {
                type_defs_by_name.insert(interner.resolve(iface.name).to_owned(), item.def_id);
            }
            HirItemKind::TypeAlias(alias) => {
                type_defs_by_name.insert(interner.resolve(alias.name).to_owned(), item.def_id);
            }
            HirItemKind::Schema(schema) => {
                type_defs_by_name.insert(interner.resolve(schema.name).to_owned(), item.def_id);
            }
            HirItemKind::Space(space) => {
                type_defs_by_name.insert(interner.resolve(space.name).to_owned(), item.def_id);
            }
            HirItemKind::Function(_) | HirItemKind::Constant(_) | HirItemKind::Import(_) => {}
        }
    }

    (
        type_defs_by_name,
        enum_variants_by_owner,
        variant_owners,
        bare_variants,
    )
}

fn extract_doc_comments(
    presentation: &HirPresentation,
    interner: &Interner,
) -> (BTreeMap<u32, String>, BTreeMap<u32, String>) {
    let mut attachments_by_anchor = BTreeMap::new();
    for attachment in &presentation.trivia.attachments {
        if let Some(doc) = format_leading_comment_block(&attachment.leading, interner) {
            attachments_by_anchor.insert(attachment.anchor.0, doc);
        }
    }

    let mut item_docs = BTreeMap::new();
    let mut def_docs = BTreeMap::new();
    for owner in &presentation.trivia.owners {
        let Some(doc) = attachments_by_anchor.get(&owner.id.0) else {
            continue;
        };
        match owner.semantic {
            Some(HirOwnerRef::Hir(hir_id)) => {
                item_docs.insert(hir_id.0, doc.clone());
            }
            Some(HirOwnerRef::Def(def_id)) => {
                def_docs.insert(def_id.0, doc.clone());
            }
            None => {}
        }
    }
    (item_docs, def_docs)
}

/// Extract the comment block immediately preceding a declaration from leading trivia.
///
/// Blank lines separate detached file-top comments from attached doc comments, so
/// we walk backward from the end of `leading` and stop at the first blank-line gap.
fn format_leading_comment_block(leading: &[HirTrivia], interner: &Interner) -> Option<String> {
    let mut lines: Vec<&str> = Vec::new();
    let mut consecutive_newlines = 0_usize;
    for trivia in leading.iter().rev() {
        match trivia {
            HirTrivia::CommentLine { text, .. } => {
                consecutive_newlines = 0;
                let raw = interner.resolve(*text);
                let stripped = raw.strip_prefix('#').unwrap_or(raw);
                let cleaned = stripped.strip_prefix(' ').unwrap_or(stripped).trim_end();
                lines.push(cleaned);
            }
            HirTrivia::Newline { .. } => {
                consecutive_newlines += 1;
                if consecutive_newlines >= 2 && !lines.is_empty() {
                    break;
                }
            }
        }
    }
    if lines.is_empty() {
        return None;
    }
    lines.reverse();
    Some(lines.join("\n"))
}

impl HirIndexer<'_> {
    fn index_module(&mut self, hir: &HirModule) {
        // First pass: register top-level declarations, members, and document symbols.
        // Synthesized self-imports appended after authored test content have
        // `item.span.end > self.body.len()`, so register their bindings first.
        for item in &hir.items {
            if let HirItemKind::Import(import) = &item.kind
                && self.self_import_specifier == Some(self.interner.resolve(import.path))
            {
                self.register_self_program_import(import);
                continue;
            }
            if is_synthesized_item(item, self.body.len()) {
                continue;
            }
            self.register_top_level_item(item);
        }

        if let Some(entry) = &hir.entry
            && !is_empty_zero_span(entry.span)
        {
            let full_span = self.raw_span(entry.span);
            let name = self
                .entry_name(entry.span)
                .unwrap_or_else(|| "main".to_owned());
            let selection_span = self
                .tokens
                .first_ident_in(entry.span, &name)
                .unwrap_or(entry.span);
            let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
            self.symbols.push(OutlineSymbol {
                name: name.clone(),
                detail: self.entry_detail(&name, hir.entry_is_async),
                kind: SymbolKind::Function,
                full_span,
                selection_span: selection_raw,
                children: Vec::new(),
            });
        }

        // Second pass: walk all HIR bodies for locals, params, loops, catches, and uses.
        walk_program(self, hir);

        // Third pass: index syntactic type-position references and match variant paths.
        self.index_ast_type_and_pattern_refs();
    }

    fn index_ast_type_and_pattern_refs(&mut self) {
        for (type_name, span) in &self.ast_facts.type_name_refs {
            if let Some(&def_id) = self.type_defs_by_name.get(type_name) {
                self.register_ref(def_id, *span);
            } else if let Some(exported_name) =
                self.self_program_items_by_name.get(type_name).cloned()
            {
                self.register_self_program_ref(*span, exported_name);
            } else if let Some((target_path, exported_name)) =
                self.imported_items_by_local_name.get(type_name).cloned()
            {
                self.register_external_ref(*span, target_path, Some(exported_name));
            }
        }
        for ((ns_name, ns_span), (member_name, member_span)) in &self.ast_facts.qualified_type_refs
        {
            if let Some(target_path) = self.imported_namespaces_by_name.get(ns_name).cloned() {
                self.register_external_ref(*ns_span, target_path.clone(), None);
                self.register_external_ref(*member_span, target_path, Some(member_name.clone()));
            }
        }
        for path in &self.ast_facts.pattern_paths {
            match path.segments.as_slice() {
                [(variant_name, span)] => {
                    if let Some(Some(variant_def)) = self.bare_variants.get(variant_name) {
                        self.register_ref(*variant_def, *span);
                    }
                }
                [(enum_name, enum_span), (variant_name, variant_span)] => {
                    if let Some(&enum_def) = self.type_defs_by_name.get(enum_name) {
                        self.register_ref(enum_def, *enum_span);
                        if let Some(&variant_def) = self
                            .enum_variants_by_owner
                            .get(&(enum_def.0, variant_name.clone()))
                        {
                            self.register_ref(variant_def, *variant_span);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn kw(&self, kind: TokenKind) -> String {
        keyword_for_locale(self.locale_pack, kind)
    }

    fn entry_detail(&self, name: &str, is_async: bool) -> Option<String> {
        if is_async {
            Some(format!("{name} {}", self.kw(TokenKind::Fiet)))
        } else {
            None
        }
    }

    fn entry_name(&self, span: Span) -> Option<String> {
        let start = usize::try_from(span.start).ok()?;
        let end = usize::try_from(span.end).ok()?;
        let slice = self.body.get(start..end.min(self.body.len()))?;
        let trimmed = slice.trim_start();
        let ident_len = trimmed
            .char_indices()
            .find(|(_, ch)| !is_ident_char(*ch))
            .map_or(trimmed.len(), |(idx, _)| idx);
        let word = &trimmed[..ident_len];
        if word.is_empty() {
            None
        } else {
            Some(word.to_owned())
        }
    }

    fn exact_decl_name_span(&self, enclosing: Span, name: &str) -> Span {
        self.ast_facts
            .decl_name_span(enclosing)
            .or_else(|| self.tokens.first_ident_in(enclosing, name))
            .unwrap_or(enclosing)
    }

    fn raw_span(&self, span: Span) -> TextSpan {
        body_span_to_raw(self.body_coords, span)
    }

    fn format_type(&self, type_id: TypeId) -> String {
        format_type_with_resolver(
            type_id,
            &self.semantic.types,
            &self.semantic.resolver,
            self.interner,
            self.locale_pack,
        )
    }

    fn register_def(&mut self, def_id: DefId, record: DefRecord) {
        let selection_span = record.selection_span;
        self.defs.insert(def_id.0, record);
        if !is_empty_zero_span(selection_span) {
            self.occurrences.push(SpanOccurrence {
                span: selection_span,
                target: OccurrenceTarget::Def {
                    def_id,
                    is_declaration: true,
                },
            });
        }
    }

    fn register_ref(&mut self, def_id: DefId, span: Span) {
        if !is_empty_zero_span(span) && self.defs.contains_key(&def_id.0) {
            self.occurrences.push(SpanOccurrence {
                span,
                target: OccurrenceTarget::Def {
                    def_id,
                    is_declaration: false,
                },
            });
        }
    }

    fn register_self_program_ref(&mut self, span: Span, member_name: String) {
        if !is_empty_zero_span(span)
            && usize::try_from(span.end).is_ok_and(|end| end <= self.body.len())
        {
            self.self_program_refs.push(SelfProgramRef {
                span: self.raw_span(span),
                member_name,
            });
        }
    }

    fn register_self_program_import(&mut self, import: &HirImport) {
        for imported in &import.items {
            let exported_name = self.interner.resolve(imported.name).to_owned();
            let local_name = imported.alias.map_or_else(
                || exported_name.clone(),
                |a| self.interner.resolve(a).to_owned(),
            );
            self.self_program_items_by_def
                .insert(imported.def_id.0, exported_name.clone());
            self.self_program_items_by_name
                .insert(local_name, exported_name);
        }
    }

    fn register_external_ref(
        &mut self,
        span: Span,
        target_path: PathBuf,
        member_name: Option<String>,
    ) {
        if !is_empty_zero_span(span) {
            self.external_refs.push(ExternalRef {
                span: self.raw_span(span),
                target_path,
                member_name,
            });
        }
    }

    fn register_import_item(&mut self, item: &HirItem, import: &HirImport) {
        if import.target.is_some() {
            return;
        }
        let import_path = self.interner.resolve(import.path).to_owned();
        let target_from_path = self.resolved_imports.get(&import_path).cloned();

        if import.selective {
            let Some(target_path) = target_from_path else {
                return;
            };
            self.register_external_ref(item.span, target_path.clone(), None);
            for imported in &import.items {
                let exported_name = self.interner.resolve(imported.name).to_owned();
                let local_name = imported.alias.map_or_else(
                    || exported_name.clone(),
                    |a| self.interner.resolve(a).to_owned(),
                );
                self.imported_items_by_def.insert(
                    imported.def_id.0,
                    (target_path.clone(), exported_name.clone()),
                );
                self.imported_items_by_local_name.insert(
                    local_name.clone(),
                    (target_path.clone(), exported_name.clone()),
                );
                if let Some(ident_span) = self.tokens.first_ident_in(item.span, &exported_name) {
                    self.register_external_ref(
                        ident_span,
                        target_path.clone(),
                        Some(exported_name.clone()),
                    );
                }
                if local_name != exported_name
                    && let Some(alias_span) = self.tokens.last_ident_in(item.span, &local_name)
                {
                    self.register_external_ref(
                        alias_span,
                        target_path.clone(),
                        Some(exported_name),
                    );
                }
            }
            return;
        }

        for imported in &import.items {
            let local_name = imported.alias.unwrap_or(imported.name);
            let local_spelling = self.interner.resolve(local_name).to_owned();
            let target_path = self
                .resolved_imports
                .get(&local_spelling)
                .cloned()
                .or_else(|| target_from_path.clone());
            let Some(target_path) = target_path else {
                continue;
            };
            self.imported_namespaces_by_def
                .insert(imported.def_id.0, target_path.clone());
            self.imported_namespaces_by_name
                .insert(local_spelling, target_path.clone());
            self.register_external_ref(item.span, target_path, None);
        }
    }

    fn register_top_level_item(&mut self, item: &HirItem) {
        let doc = self.item_docs.get(&item.id.0).cloned();
        match &item.kind {
            HirItemKind::Function(func) => {
                self.register_function_item(item, func, doc.as_deref());
            }
            HirItemKind::Struct(strukt) => {
                self.register_struct_item(item, strukt, doc.as_deref());
            }
            HirItemKind::Enum(enm) => {
                self.register_enum_item(item, enm, doc.as_deref());
            }
            HirItemKind::Interface(iface) => {
                self.register_interface_item(item, iface, doc.as_deref());
            }
            HirItemKind::TypeAlias(alias) => {
                self.register_type_alias_item(item, alias, doc.as_deref());
            }
            HirItemKind::Schema(schema) => {
                self.register_schema_item(item, schema, doc.as_deref());
            }
            HirItemKind::Constant(constant) => {
                self.register_const_item(item, constant, doc.as_deref());
            }
            HirItemKind::Import(import) => {
                self.register_import_item(item, import);
            }
            HirItemKind::Space(space) => {
                self.register_space_item(item, space, doc.as_deref());
            }
        }
    }

    fn register_space_item(
        &mut self,
        item: &HirItem,
        space: &radix_module::hir::HirSpaceDecl,
        doc: Option<&str>,
    ) {
        let name = self.interner.resolve(space.name).to_owned();
        if space.derived.is_some()
            && let Some(domain) = self.semantic.types.space_domain(item.def_id)
        {
            for axis in &domain.axes {
                let axis_name = self.interner.resolve(axis.name).to_owned();
                self.space_member_aliases_by_def
                    .insert((item.def_id.0, axis_name.clone()), axis.def_id);
                self.space_member_aliases
                    .insert(format!("{name}.{axis_name}"), axis.def_id);
            }
            for method in &domain.methods {
                let method_name = self.interner.resolve(method.name).to_owned();
                self.space_member_aliases_by_def
                    .insert((item.def_id.0, method_name.clone()), method.def_id);
                self.space_member_aliases
                    .insert(format!("{name}.{method_name}"), method.def_id);
            }
        }
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let keyword = self
            .locale_pack
            .map_or("spatium", |pack| pack.contextual_keyword_surface("spatium"));
        let header = format!(
            "{keyword} {name}{}",
            self.format_type_params(&space.type_params)
        );
        let hover = build_hover_markdown(&header, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Struct,
                selection_span,
                hover_markdown: hover,
            },
        );
        let mut children = Vec::new();
        for axis in &space.axes {
            let aname = self.interner.resolve(axis.name).to_owned();
            let aspan = self.exact_decl_name_span(axis.span, &aname);
            let a_hover = build_hover_markdown(
                &format!("{aname}: {}", self.format_type(axis.ty)),
                self.def_docs.get(&axis.def_id.0).map(String::as_str),
                None,
            );
            self.register_def(
                axis.def_id,
                DefRecord {
                    name: aname.clone(),
                    qualified_name: Some(format!("{name}.{aname}")),
                    is_top_level: false,
                    kind: SymbolKind::Field,
                    selection_span: aspan,
                    hover_markdown: a_hover,
                },
            );
            let full_span = self.raw_span(axis.span);
            children.push(OutlineSymbol {
                name: aname,
                detail: Some(self.format_type(axis.ty)),
                kind: SymbolKind::Field,
                full_span,
                selection_span: clamp_selection_span(full_span, self.raw_span(aspan)),
                children: Vec::new(),
            });
        }
        for method in &space.methods {
            let mname = self.interner.resolve(method.name).to_owned();
            let mspan = self.exact_decl_name_span(method.span, &mname);
            let m_hover = build_hover_markdown(
                &format!("{mname}() -> {}", self.format_type(method.ret_ty)),
                self.def_docs.get(&method.def_id.0).map(String::as_str),
                None,
            );
            self.register_def(
                method.def_id,
                DefRecord {
                    name: mname.clone(),
                    qualified_name: Some(format!("{name}.{mname}")),
                    is_top_level: false,
                    kind: SymbolKind::Method,
                    selection_span: mspan,
                    hover_markdown: m_hover,
                },
            );
            let full_span = self.raw_span(method.span);
            children.push(OutlineSymbol {
                name: mname,
                detail: Some(self.format_type(method.ret_ty)),
                kind: SymbolKind::Method,
                full_span,
                selection_span: clamp_selection_span(full_span, self.raw_span(mspan)),
                children: Vec::new(),
            });
        }
        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: None,
            kind: SymbolKind::Struct,
            full_span,
            selection_span: selection_raw,
            children,
        });
    }

    fn register_function_item(&mut self, item: &HirItem, func: &HirFunction, doc: Option<&str>) {
        if func.field_walk_instance {
            return;
        }
        let name = self.interner.resolve(func.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let tier = item
            .annotations
            .iter()
            .map(|ann| ann.kernel_tier(self.interner))
            .max()
            .unwrap_or_default();
        let sig = self.format_function_signature(func, None, tier);
        let extra = self.callable_extra_notes(item.def_id, func);
        let hover = build_hover_markdown(&sig, doc, extra.as_deref());
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Function,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: Some(sig),
            kind: SymbolKind::Function,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        });
    }

    fn register_struct_item(&mut self, item: &HirItem, strukt: &HirStruct, doc: Option<&str>) {
        let name = self.interner.resolve(strukt.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let header = format!(
            "{} {name}{}",
            self.kw(TokenKind::Genus),
            self.format_type_params(&strukt.type_params)
        );
        let hover = build_hover_markdown(&header, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Class,
                selection_span,
                hover_markdown: hover,
            },
        );

        let mut children = Vec::new();
        for field in &strukt.fields {
            children.push(self.register_struct_field(&name, field));
        }
        for method in &strukt.methods {
            children.push(self.register_struct_method(&name, method));
        }

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: None,
            kind: SymbolKind::Class,
            full_span,
            selection_span: selection_raw,
            children,
        });
    }

    fn register_struct_field(&mut self, owner_name: &str, field: &HirField) -> OutlineSymbol {
        let name = self.interner.resolve(field.name).to_owned();
        let selection_span = self.exact_decl_name_span(field.span, &name);
        let modifier = match field.modifier {
            Some(FieldModifier::Let) => format!("{} ", self.kw(TokenKind::Sit)),
            Some(FieldModifier::Mut) => format!("{} ", self.kw(TokenKind::Varia)),
            Some(FieldModifier::Const) => format!("{} ", self.kw(TokenKind::Fixum)),
            None => String::new(),
        };
        let ty_text = self.format_type(field.ty);
        let sig = format!("{modifier}{ty_text} {name}");
        let doc = self.def_docs.get(&field.def_id.0).cloned();
        let hover = build_hover_markdown(&sig, doc.as_deref(), None);
        let kind = if field.is_static() {
            SymbolKind::Constant
        } else {
            SymbolKind::Field
        };
        self.register_def(
            field.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: Some(format!("{owner_name}.{name}")),
                is_top_level: false,
                kind,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(field.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        OutlineSymbol {
            name,
            detail: Some(ty_text),
            kind,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        }
    }

    fn register_struct_method(&mut self, owner_name: &str, method: &HirMethod) -> OutlineSymbol {
        let name = self.interner.resolve(method.func.name).to_owned();
        let selection_span = self.exact_decl_name_span(method.span, &name);
        let tier = method
            .annotations
            .iter()
            .map(|ann| ann.kernel_tier(self.interner))
            .max()
            .unwrap_or_default();
        let sig = self.format_function_signature(&method.func, Some(method.receiver), tier);
        let doc = self.def_docs.get(&method.def_id.0).cloned();
        let extra = self.callable_extra_notes(method.def_id, &method.func);
        let hover = build_hover_markdown(&sig, doc.as_deref(), extra.as_deref());
        self.register_def(
            method.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: Some(format!("{owner_name}.{name}")),
                is_top_level: false,
                kind: SymbolKind::Method,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(method.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        OutlineSymbol {
            name,
            detail: Some(sig),
            kind: SymbolKind::Method,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        }
    }

    fn register_enum_item(&mut self, item: &HirItem, enm: &HirEnum, doc: Option<&str>) {
        let name = self.interner.resolve(enm.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let kw = if enm.variants.iter().any(|v| !v.fields.is_empty())
            || !enm.commune_fields.is_empty()
        {
            self.kw(TokenKind::Discretio)
        } else {
            self.kw(TokenKind::Ordo)
        };
        let header = format!("{kw} {name}{}", self.format_type_params(&enm.type_params));
        let hover = build_hover_markdown(&header, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Enum,
                selection_span,
                hover_markdown: hover,
            },
        );

        let mut children = Vec::new();
        for variant in &enm.variants {
            children.push(self.register_enum_variant(&name, variant));
        }

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: None,
            kind: SymbolKind::Enum,
            full_span,
            selection_span: selection_raw,
            children,
        });
    }

    fn register_enum_variant(&mut self, owner_name: &str, variant: &HirVariant) -> OutlineSymbol {
        let name = self.interner.resolve(variant.name).to_owned();
        let selection_span = self.exact_decl_name_span(variant.span, &name);
        let sig = if variant.fields.is_empty() {
            format!("{owner_name}.{name}")
        } else {
            let fields: Vec<String> = variant
                .fields
                .iter()
                .map(|field| {
                    format!(
                        "{} {}",
                        self.format_type(field.ty),
                        self.interner.resolve(field.name)
                    )
                })
                .collect();
            format!("{owner_name}.{name} {{ {} }}", fields.join(", "))
        };
        let doc = self.def_docs.get(&variant.def_id.0).cloned();
        let hover = build_hover_markdown(&sig, doc.as_deref(), None);
        self.register_def(
            variant.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: Some(format!("{owner_name}.{name}")),
                is_top_level: false,
                kind: SymbolKind::EnumMember,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(variant.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        OutlineSymbol {
            name,
            detail: (!variant.fields.is_empty()).then_some(sig),
            kind: SymbolKind::EnumMember,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        }
    }

    fn register_interface_item(&mut self, item: &HirItem, iface: &HirInterface, doc: Option<&str>) {
        let name = self.interner.resolve(iface.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let header = format!(
            "{} {name}{}",
            self.kw(TokenKind::Implendum),
            self.format_type_params(&iface.type_params)
        );
        let hover = build_hover_markdown(&header, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Interface,
                selection_span,
                hover_markdown: hover,
            },
        );

        let mut children = Vec::new();
        for size in &iface.sizes {
            children.push(self.register_interface_size(&name, size.def_id, size.name, size.span));
        }
        for method in &iface.methods {
            children.push(self.register_interface_method(&name, method));
        }

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: None,
            kind: SymbolKind::Interface,
            full_span,
            selection_span: selection_raw,
            children,
        });
    }

    fn register_interface_size(
        &mut self,
        owner_name: &str,
        def_id: DefId,
        name_sym: Symbol,
        span: Span,
    ) -> OutlineSymbol {
        let name = self.interner.resolve(name_sym).to_owned();
        let selection_span = self.exact_decl_name_span(span, &name);
        let size_kw = self.kw(TokenKind::Magnitudo);
        let sig = format!("{} {size_kw} {name}", self.kw(TokenKind::Fixum));
        let doc = self.def_docs.get(&def_id.0).cloned();
        let hover = build_hover_markdown(&sig, doc.as_deref(), None);
        self.register_def(
            def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: Some(format!("{owner_name}.{name}")),
                is_top_level: false,
                kind: SymbolKind::Constant,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        OutlineSymbol {
            name,
            detail: Some(size_kw),
            kind: SymbolKind::Constant,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        }
    }

    fn register_interface_method(
        &mut self,
        owner_name: &str,
        method: &HirInterfaceMethod,
    ) -> OutlineSymbol {
        let name = self.interner.resolve(method.name).to_owned();
        let selection_span = self.exact_decl_name_span(method.span, &name);
        let params: Vec<String> = method
            .params
            .iter()
            .map(|param| self.format_param(param))
            .collect();
        let mut sig = format!(
            "{} {name}({})",
            self.kw(TokenKind::Functio),
            params.join(", ")
        );
        self.append_posture_and_modifiers(
            &mut sig,
            method.posture,
            method.is_pure,
            method.is_readonly,
            method.is_static,
        );
        if let Some(ret_ty) = method.ret_ty {
            sig.push_str(" → ");
            sig.push_str(&self.format_type(ret_ty));
        }
        if let Some(err_ty) = method.err_ty {
            sig.push_str(" ⇥ ");
            sig.push_str(&self.format_type(err_ty));
        }
        let doc = self.def_docs.get(&method.def_id.0).cloned();
        let hover = build_hover_markdown(&sig, doc.as_deref(), None);
        self.register_def(
            method.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: Some(format!("{owner_name}.{name}")),
                is_top_level: false,
                kind: SymbolKind::Method,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(method.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        OutlineSymbol {
            name,
            detail: Some(sig),
            kind: SymbolKind::Method,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        }
    }

    fn register_type_alias_item(
        &mut self,
        item: &HirItem,
        alias: &HirTypeAlias,
        doc: Option<&str>,
    ) {
        let name = self.interner.resolve(alias.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let target = self.format_type(alias.ty);
        let sig = format!(
            "{} {name}{} = {target}",
            self.kw(TokenKind::Typus),
            self.format_type_params(&alias.type_params)
        );
        let hover = build_hover_markdown(&sig, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::TypeParameter,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: Some(target),
            kind: SymbolKind::TypeParameter,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        });
    }

    fn register_schema_item(&mut self, item: &HirItem, schema: &HirSchema, doc: Option<&str>) {
        let name = self.interner.resolve(schema.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let sig = format!("{} {name}", self.kw(TokenKind::Schema));
        let hover = build_hover_markdown(&sig, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Struct,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: None,
            kind: SymbolKind::Struct,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        });
    }

    fn register_const_item(&mut self, item: &HirItem, constant: &HirConst, doc: Option<&str>) {
        let name = self.interner.resolve(constant.name).to_owned();
        let selection_span = self.exact_decl_name_span(item.span, &name);
        let resolved_ty = constant.ty.or(constant.value.ty);
        let ty_text = resolved_ty.map_or_else(|| "_".to_owned(), |ty| self.format_type(ty));
        let kw = if constant.statica.is_some() {
            self.kw(TokenKind::Fixum)
        } else if constant.mutable {
            self.kw(TokenKind::Varia)
        } else {
            self.kw(TokenKind::Sit)
        };
        let sig = format!("{kw} {ty_text} {name}");
        let hover = build_hover_markdown(&sig, doc, None);
        self.register_def(
            item.def_id,
            DefRecord {
                name: name.clone(),
                qualified_name: None,
                is_top_level: true,
                kind: SymbolKind::Constant,
                selection_span,
                hover_markdown: hover,
            },
        );

        let full_span = self.raw_span(item.span);
        let selection_raw = clamp_selection_span(full_span, self.raw_span(selection_span));
        self.symbols.push(OutlineSymbol {
            name,
            detail: Some(ty_text),
            kind: SymbolKind::Constant,
            full_span,
            selection_span: selection_raw,
            children: Vec::new(),
        });
    }

    fn format_type_params(&self, params: &[HirTypeParam]) -> String {
        if params.is_empty() {
            return String::new();
        }
        let items: Vec<&str> = params
            .iter()
            .map(|param| self.interner.resolve(param.name))
            .collect();
        format!("<{}>", items.join(", "))
    }

    fn format_param(&self, param: &HirParam) -> String {
        let mode = match param.mode {
            HirParamMode::Owned => String::new(),
            HirParamMode::Ref => format!("{} ", self.kw(TokenKind::De)),
            HirParamMode::Mut => format!("{} ", self.kw(TokenKind::In)),
            HirParamMode::From => format!("{} ", self.kw(TokenKind::Ex)),
            HirParamMode::Axis => format!("{} ", self.kw(TokenKind::Axis)),
        };
        let ty = self.format_type(param.ty);
        let name = self.interner.resolve(param.name);
        if !mode.is_empty() && ty.starts_with(&mode) {
            format!("{ty} {name}")
        } else {
            format!("{mode}{ty} {name}")
        }
    }

    fn format_function_signature(
        &self,
        func: &HirFunction,
        _receiver: Option<HirReceiver>,
        tier: KernelTier,
    ) -> String {
        let head = if func.is_kernel {
            self.kw(TokenKind::Nucleum)
        } else {
            self.kw(TokenKind::Functio)
        };
        let name = self.interner.resolve(func.name);
        let type_params = self.format_type_params(&func.type_params);
        let params: Vec<String> = func
            .params
            .iter()
            .map(|param| self.format_param(param))
            .collect();
        let mut sig = format!("{head} {name}{type_params}({})", params.join(", "));
        if func.is_kernel {
            match tier {
                KernelTier::Default => {}
                KernelTier::Relaxed => {
                    sig.push(' ');
                    sig.push_str(&self.kw(TokenKind::Laxus));
                }
                KernelTier::Unsafe => {
                    sig.push(' ');
                    sig.push_str(&self.kw(TokenKind::Intutus));
                }
            }
        }
        self.append_posture_and_modifiers(
            &mut sig,
            func.posture,
            func.is_pure,
            func.is_readonly,
            func.is_static,
        );
        if let Some(ret_ty) = func.ret_ty {
            sig.push_str(" → ");
            sig.push_str(&self.format_type(ret_ty));
        }
        if let Some(err_ty) = func.err_ty {
            sig.push_str(" ⇥ ");
            sig.push_str(&self.format_type(err_ty));
        }
        sig
    }

    fn append_posture_and_modifiers(
        &self,
        sig: &mut String,
        posture: CallablePosture,
        is_pure: bool,
        is_readonly: bool,
        is_static: bool,
    ) {
        match posture {
            CallablePosture::SyncFinite => {}
            CallablePosture::AsyncFinite => {
                sig.push(' ');
                sig.push_str(&self.kw(TokenKind::Fiet));
            }
            CallablePosture::SyncStream => {
                sig.push(' ');
                sig.push_str(&self.kw(TokenKind::Fiunt));
            }
            CallablePosture::AsyncStream => {
                sig.push(' ');
                sig.push_str(&self.kw(TokenKind::Fiet));
                sig.push(' ');
                sig.push_str(&self.kw(TokenKind::Fiunt));
            }
        }
        if is_pure {
            sig.push(' ');
            sig.push_str(&self.kw(TokenKind::Purus));
        }
        if is_readonly {
            sig.push(' ');
            sig.push_str(&self.kw(TokenKind::Immutata));
        }
        if is_static {
            sig.push(' ');
            sig.push_str(&self.kw(TokenKind::Generis));
        }
    }

    fn callable_extra_notes(&self, def_id: DefId, func: &HirFunction) -> Option<String> {
        let mut notes = Vec::new();
        if let Some(elig) = self.semantic.kernel_eligibility.get(def_id)
            && !func.is_kernel
            && elig.is_eligible()
        {
            notes.push("kernel-eligible helper".to_owned());
        }
        if notes.is_empty() {
            None
        } else {
            Some(notes.join(" · "))
        }
    }

    fn resolve_nominal_def(&self, mut ty: TypeId) -> Option<DefId> {
        loop {
            match self.semantic.types.get(ty) {
                Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                    return Some(*def_id);
                }
                Type::Alias(_, inner) | Type::Applied(inner, _) => ty = *inner,
                _ => return None,
            }
        }
    }

    fn lookup_space_member_owner<'a>(
        &'a self,
        space_def: DefId,
        member_name: &str,
        is_method: bool,
    ) -> Option<SpaceMemberOwner<'a>> {
        let member_map = if is_method {
            &self.struct_methods
        } else {
            &self.struct_fields
        };
        if let Some(domain) = self.semantic.types.space_domain(space_def) {
            let found = if is_method {
                domain
                    .methods
                    .iter()
                    .find(|method| self.interner.resolve(method.name) == member_name)
                    .map(|method| (method.def_id, method.origin.as_ref()))
            } else {
                domain
                    .axes
                    .iter()
                    .find(|axis| self.interner.resolve(axis.name) == member_name)
                    .map(|axis| (axis.def_id, axis.origin.as_ref()))
            };
            if let Some((member_def, origin)) = found {
                return Some(SpaceMemberOwner {
                    space_def,
                    member_def,
                    origin: origin.map(|origin| {
                        (
                            origin.provider.as_str(),
                            origin.package.as_deref(),
                            origin.module_path.as_slice(),
                            origin.space.as_str(),
                            origin.member.as_str(),
                        )
                    }),
                });
            }
            return member_map
                .get(&(space_def.0, member_name.to_owned()))
                .map(|&member_def| SpaceMemberOwner {
                    space_def,
                    member_def,
                    origin: None,
                });
        }
        member_map
            .get(&(space_def.0, member_name.to_owned()))
            .or_else(|| {
                self.space_member_aliases_by_def
                    .get(&(space_def.0, member_name.to_owned()))
            })
            .map(|&member_def| SpaceMemberOwner {
                space_def,
                member_def,
                origin: None,
            })
    }

    fn resolve_receiver_struct_def(
        &self,
        expr: &HirExpression,
        member_name: &str,
        is_method: bool,
    ) -> Option<DefId> {
        let mut ty = expr.ty?;
        loop {
            match self.semantic.types.get(ty) {
                Type::Struct(def_id) => return Some(*def_id),
                Type::Point(space) => {
                    return named_space_def(space, &|space_def| {
                        self.lookup_space_member_owner(space_def, member_name, is_method)
                    });
                }
                Type::Alias(_, inner) | Type::Applied(inner, _) => ty = *inner,
                _ => return None,
            }
        }
    }

    fn resolve_imported_space_member_target(
        &self,
        owner_space_def: DefId,
        member_name: &str,
    ) -> Option<(PathBuf, String)> {
        for surface in self.semantic.resolver.imported_space_surfaces() {
            if surface.space_def_id == owner_space_def {
                let namespace = self.interner.resolve(surface.namespace);
                if let Some(path) = self
                    .resolved_imports
                    .get(namespace)
                    .cloned()
                    .or_else(|| self.imported_namespaces_by_name.get(namespace).cloned())
                {
                    let owner = self.interner.resolve(surface.canonical_name);
                    return Some((path, format!("{owner}.{member_name}")));
                }
            }
        }
        None
    }

    fn build_external_space_member_aliases(&self) -> BTreeMap<String, (PathBuf, String)> {
        let mut aliases = BTreeMap::new();
        for (qualified_alias, &member_def) in &self.space_member_aliases {
            if self.defs.contains_key(&member_def.0) {
                continue;
            }
            let Some(member_name) = qualified_alias.rsplit('.').next() else {
                continue;
            };
            let Some(owner_space_def) = self.semantic.resolver.space_member_owner(member_def)
            else {
                continue;
            };
            if let Some(target) =
                self.resolve_imported_space_member_target(owner_space_def, member_name)
            {
                aliases.insert(qualified_alias.clone(), target);
            }
        }
        aliases
    }

    fn register_self_program_member(&mut self, struct_def: DefId, name: &str, span: Span) {
        let mut member_owner = struct_def;
        if let Some(&member) = self
            .space_member_aliases_by_def
            .get(&(struct_def.0, name.to_owned()))
        {
            if self.defs.contains_key(&member.0) {
                self.register_ref(member, span);
                return;
            }
            if let Some(imported_owner) = self.semantic.resolver.space_member_owner(member) {
                member_owner = imported_owner;
            }
        }
        if let Some((path, member_name)) =
            self.resolve_imported_space_member_target(member_owner, name)
        {
            self.register_external_ref(span, path, Some(member_name));
            return;
        }
        if let Some(local_name) =
            def_name_in_resolver(struct_def, &self.semantic.resolver, self.interner)
            && !self.type_defs_by_name.contains_key(&local_name)
            && let Some(owner) = self.self_program_items_by_name.get(&local_name).cloned()
        {
            self.register_self_program_ref(span, format!("{owner}.{name}"));
        }
    }

    fn index_scoped_binding(
        &mut self,
        def_id: DefId,
        sym: Symbol,
        enclosing_span: Span,
        header_range: Span,
        explicit_ty: Option<TypeId>,
        mutable_override: Option<bool>,
    ) {
        if self.defs.contains_key(&def_id.0) {
            return;
        }
        let name = self.interner.resolve(sym).to_owned();
        let symbol = self.semantic.resolver.get_symbol(def_id);
        let selection_span = self
            .ast_facts
            .loop_binder_span(enclosing_span, &name)
            .or_else(|| self.ast_facts.decl_name_span(header_range))
            .or_else(|| self.tokens.first_ident_in(header_range, &name))
            .or_else(|| {
                symbol
                    .map(|s| s.span)
                    .filter(|span| !is_empty_zero_span(*span))
            })
            .unwrap_or(header_range);
        let resolved_ty = explicit_ty.or_else(|| symbol.and_then(|s| s.ty));
        let ty_text = resolved_ty.map_or_else(|| "_".to_owned(), |ty| self.format_type(ty));
        let is_mut = mutable_override.unwrap_or_else(|| symbol.is_some_and(|s| s.mutable));
        let kw = if is_mut {
            self.kw(TokenKind::Varia)
        } else {
            self.kw(TokenKind::Sit)
        };
        let hover = build_hover_markdown(&format!("{kw} {ty_text} {name}"), None, None);
        self.register_def(
            def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::Variable,
                selection_span,
                hover_markdown: hover,
            },
        );
    }
}

impl HirVisitor for HirIndexer<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if is_synthesized_item(item, self.body.len()) {
            return;
        }
        walk_item(self, item);
    }

    fn visit_function(&mut self, function: &HirFunction) {
        if function.field_walk_instance {
            return;
        }
        walk_function(self, function);
    }

    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        let name = self.interner.resolve(type_param.name).to_owned();
        let selection_span = self.exact_decl_name_span(type_param.span, &name);
        let hover = build_hover_markdown(&format!("type parameter {name}"), None, None);
        self.register_def(
            type_param.def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::TypeParameter,
                selection_span,
                hover_markdown: hover,
            },
        );
    }

    fn visit_param(&mut self, param: &HirParam) {
        let name = self.interner.resolve(param.name).to_owned();
        let selection_span = self.exact_decl_name_span(param.span, &name);
        let sig = self.format_param(param);
        let hover = build_hover_markdown(&sig, None, None);
        self.param_defs.insert(param.def_id.0);
        self.register_def(
            param.def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::Variable,
                selection_span,
                hover_markdown: hover,
            },
        );
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_field(&mut self, field: &HirField) {
        walk_field(self, field);
    }

    fn visit_method(&mut self, method: &HirMethod) {
        walk_method(self, method);
    }

    fn visit_block(&mut self, block: &radix_module::hir::HirBlock) {
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        let prev = self.current_stmt_span;
        self.current_stmt_span = Some(stmt.span);
        if let HirStatementKind::Local(local) = &stmt.kind {
            self.index_local(stmt.span, local);
            if let Some(init) = &local.init {
                self.visit_expr(init);
            }
            self.current_stmt_span = prev;
            return;
        }
        walk_stmt(self, stmt);
        self.current_stmt_span = prev;
    }

    fn visit_local(&mut self, local: &HirLocal) {
        let fallback_span = self
            .semantic
            .resolver
            .get_symbol(local.def_id)
            .map(|sym| sym.span)
            .unwrap_or_default();
        self.index_local(fallback_span, local);
        walk_local(self, local);
    }

    fn visit_cape(&mut self, catch: &HirCatch) {
        let header_range = header_span_before_body(catch.span, catch.body.span);
        let selection_span = self
            .ast_facts
            .decl_name_span(catch.span)
            .or_else(|| {
                let name = self.interner.resolve(catch.binding_name);
                self.tokens.last_ident_in(header_range, name)
            })
            .unwrap_or(header_range);
        let name = self.interner.resolve(catch.binding_name).to_owned();
        let resolved_ty = catch.binding_ty.or_else(|| {
            self.semantic
                .resolver
                .get_symbol(catch.binding_def_id)
                .and_then(|sym| sym.ty)
        });
        let ty_text = resolved_ty.map_or_else(|| "_".to_owned(), |ty| self.format_type(ty));
        let hover = build_hover_markdown(
            &format!("{} {ty_text} {name}", self.kw(TokenKind::Sit)),
            None,
            None,
        );
        self.register_def(
            catch.binding_def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::Variable,
                selection_span,
                hover_markdown: hover,
            },
        );
        walk_cape(self, catch);
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::Alias(def_id, sym, inner) => {
                self.index_resolver_binding(*def_id, *sym);
                self.visit_pattern(inner);
            }
            HirPattern::Binding(def_id, sym)
            | HirPattern::TypeTest {
                binding: Some((def_id, sym)),
                ..
            }
            | HirPattern::Family {
                binding: Some((def_id, sym)),
                ..
            } => {
                self.index_resolver_binding(*def_id, *sym);
            }
            _ => walk_pattern(self, pattern),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(exported_name) = self.self_program_items_by_def.get(&def_id.0).cloned()
                {
                    self.register_self_program_ref(expr.span, exported_name);
                } else if let Some((target_path, exported_name)) =
                    self.imported_items_by_def.get(&def_id.0).cloned()
                {
                    self.register_external_ref(expr.span, target_path, Some(exported_name));
                } else if let Some(target_path) =
                    self.imported_namespaces_by_def.get(&def_id.0).cloned()
                {
                    self.register_external_ref(expr.span, target_path, None);
                } else if let Some(owner) = self.variant_owners.get(&def_id.0).cloned() {
                    let enum_span = self.tokens.first_ident_in(expr.span, &owner.enum_name);
                    let variant_span = self.tokens.last_ident_in(expr.span, &owner.variant_name);
                    if let (Some(e_span), Some(v_span)) = (enum_span, variant_span)
                        && e_span.end < v_span.start
                    {
                        self.register_ref(owner.enum_def, e_span);
                        self.register_ref(*def_id, v_span);
                    } else {
                        self.register_ref(*def_id, expr.span);
                    }
                } else {
                    self.register_ref(*def_id, expr.span);
                }
            }
            HirExpressionKind::For {
                coordinates,
                binding,
                binding_name,
                binding_ty,
                body,
                ..
            } => {
                let enclosing = self.current_stmt_span.unwrap_or(expr.span);
                let header_range = header_span_before_body(enclosing, body.span);
                self.index_scoped_binding(
                    *binding,
                    *binding_name,
                    enclosing,
                    header_range,
                    *binding_ty,
                    None,
                );
                for (coord_def, coord_name) in coordinates {
                    self.index_scoped_binding(
                        *coord_def,
                        *coord_name,
                        enclosing,
                        header_range,
                        None,
                        None,
                    );
                }
            }
            HirExpressionKind::ForLockstep {
                coordinates,
                bindings,
                body,
                ..
            } => {
                let enclosing = self.current_stmt_span.unwrap_or(expr.span);
                let header_range = header_span_before_body(enclosing, body.span);
                for (bind_def, bind_name) in bindings {
                    self.index_scoped_binding(
                        *bind_def,
                        *bind_name,
                        enclosing,
                        header_range,
                        None,
                        None,
                    );
                }
                for (coord_def, coord_name) in coordinates {
                    self.index_scoped_binding(
                        *coord_def,
                        *coord_name,
                        enclosing,
                        header_range,
                        None,
                        None,
                    );
                }
            }
            HirExpressionKind::ForFields {
                name_binding,
                name_binding_name,
                value_binding,
                value_binding_name,
                authored_body,
                ..
            } => {
                let enclosing = self.current_stmt_span.unwrap_or(expr.span);
                let header_range = header_span_before_body(enclosing, authored_body.span);
                self.index_scoped_binding(
                    *name_binding,
                    *name_binding_name,
                    enclosing,
                    header_range,
                    None,
                    None,
                );
                self.index_scoped_binding(
                    *value_binding,
                    *value_binding_name,
                    enclosing,
                    header_range,
                    None,
                    None,
                );
            }
            HirExpressionKind::ForRange { bindings, body, .. } => {
                let enclosing = self.current_stmt_span.unwrap_or(expr.span);
                let header_range = header_span_before_body(enclosing, body.span);
                for (bind_def, bind_name) in bindings {
                    self.index_scoped_binding(
                        *bind_def,
                        *bind_name,
                        enclosing,
                        header_range,
                        None,
                        None,
                    );
                }
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                if let Some(def_id) = self.resolve_nominal_def(*target) {
                    if let Some(def_name) =
                        def_name_in_resolver(def_id, &self.semantic.resolver, self.interner)
                        && let Some(type_span) = self.tokens.first_ident_in(expr.span, &def_name)
                    {
                        if self.defs.contains_key(&def_id.0) {
                            self.register_ref(def_id, type_span);
                        } else if let Some(exported_name) =
                            self.self_program_items_by_name.get(&def_name).cloned()
                        {
                            self.register_self_program_ref(type_span, exported_name);
                        } else if let Some((target_path, exported_name)) =
                            self.imported_items_by_local_name.get(&def_name).cloned()
                        {
                            self.register_external_ref(type_span, target_path, Some(exported_name));
                        } else {
                            let prefix = Span {
                                start: expr.span.start,
                                end: type_span.start,
                            };
                            if let Some((ns_span, target_path)) = self
                                .imported_namespaces_by_name
                                .iter()
                                .find_map(|(ns_name, target_path)| {
                                    self.tokens
                                        .last_ident_in(prefix, ns_name)
                                        .map(|ns_span| (ns_span, target_path.clone()))
                                })
                            {
                                self.register_external_ref(ns_span, target_path.clone(), None);
                                self.register_external_ref(type_span, target_path, Some(def_name));
                            }
                        }
                    }
                    if let Some(entries) = entries {
                        for entry in entries {
                            if let HirObjectKey::Ident(field_sym) = entry.key {
                                let field_name = self.interner.resolve(field_sym).to_owned();
                                if let Some(&field_def) =
                                    self.struct_fields.get(&(def_id.0, field_name.clone()))
                                {
                                    let val_start = entry
                                        .value
                                        .as_ref()
                                        .map_or(expr.span.end, |val| val.span.start);
                                    let search = Span {
                                        start: expr.span.start,
                                        end: val_start.min(expr.span.end),
                                    };
                                    if let Some(field_span) =
                                        self.tokens.last_ident_in(search, &field_name)
                                    {
                                        self.register_ref(field_def, field_span);
                                    }
                                }
                            }
                        }
                    }
                }
                self.visit_expr(source);
                if let Some(entries) = entries {
                    for entry in entries {
                        if let Some(val) = &entry.value {
                            self.visit_expr(val);
                        }
                    }
                }
                if let Some(ty) = expr.ty {
                    self.record_expr_hover(expr.span, ty);
                }
                return;
            }
            HirExpressionKind::Struct(def_id, fields) => {
                if let Some(def_name) =
                    def_name_in_resolver(*def_id, &self.semantic.resolver, self.interner)
                    && let Some(type_span) = self.tokens.first_ident_in(expr.span, &def_name)
                {
                    self.register_ref(*def_id, type_span);
                }
                for (field_sym, field_expr) in fields {
                    let field_name = self.interner.resolve(*field_sym).to_owned();
                    if let Some(&field_def) =
                        self.struct_fields.get(&(def_id.0, field_name.clone()))
                    {
                        let search = Span {
                            start: expr.span.start,
                            end: field_expr.span.start.min(expr.span.end),
                        };
                        if let Some(field_span) = self.tokens.last_ident_in(search, &field_name) {
                            self.register_ref(field_def, field_span);
                        }
                    }
                    self.visit_expr(field_expr);
                }
                if let Some(ty) = expr.ty {
                    self.record_expr_hover(expr.span, ty);
                }
                return;
            }
            HirExpressionKind::Field(recv, field_sym) => {
                let field_name = self.interner.resolve(*field_sym).to_owned();
                let member_search = Span {
                    start: recv.span.end.min(expr.span.end),
                    end: expr.span.end,
                };
                if let HirExpressionKind::Path(recv_def) = recv.kind
                    && let Some(target_path) =
                        self.imported_namespaces_by_def.get(&recv_def.0).cloned()
                {
                    if let Some(member_span) =
                        self.tokens.first_ident_in(member_search, &field_name)
                    {
                        self.register_external_ref(member_span, target_path, Some(field_name));
                    }
                } else if let Some(struct_def) =
                    self.resolve_receiver_struct_def(recv, &field_name, false)
                    && let Some(member_span) =
                        self.tokens.first_ident_in(member_search, &field_name)
                {
                    if let Some(&field_def) =
                        self.struct_fields.get(&(struct_def.0, field_name.clone()))
                    {
                        self.register_ref(field_def, member_span);
                    } else {
                        self.register_self_program_member(struct_def, &field_name, member_span);
                    }
                }
            }
            HirExpressionKind::MethodCall(recv, method_sym, _, _, _) => {
                let method_name = self.interner.resolve(*method_sym).to_owned();
                let member_search = Span {
                    start: recv.span.end.min(expr.span.end),
                    end: expr.span.end,
                };
                if let HirExpressionKind::Path(recv_def) = recv.kind
                    && let Some(target_path) =
                        self.imported_namespaces_by_def.get(&recv_def.0).cloned()
                {
                    if let Some(member_span) =
                        self.tokens.first_ident_in(member_search, &method_name)
                    {
                        self.register_external_ref(member_span, target_path, Some(method_name));
                    }
                } else if let Some(struct_def) =
                    self.resolve_receiver_struct_def(recv, &method_name, true)
                    && let Some(member_span) =
                        self.tokens.first_ident_in(member_search, &method_name)
                {
                    if let Some(&method_def) = self
                        .struct_methods
                        .get(&(struct_def.0, method_name.clone()))
                    {
                        self.register_ref(method_def, member_span);
                    } else {
                        self.register_self_program_member(struct_def, &method_name, member_span);
                    }
                }
            }
            _ => {}
        }

        if let Some(ty) = expr.ty
            && !is_empty_zero_span(expr.span)
        {
            self.record_expr_hover(expr.span, ty);
        }

        walk_expr(self, expr);
    }
}

impl HirIndexer<'_> {
    fn index_local(&mut self, stmt_span: Span, local: &HirLocal) {
        let name = self.interner.resolve(local.name).to_owned();
        let header_stop = local
            .init
            .as_ref()
            .map_or(stmt_span.end, |init| init.span.start);
        let search_span = Span {
            start: stmt_span.start,
            end: header_stop.min(stmt_span.end),
        };
        let selection_span = self
            .ast_facts
            .decl_name_span(stmt_span)
            .or_else(|| self.tokens.last_ident_in(search_span, &name))
            .or_else(|| self.tokens.first_ident_in(stmt_span, &name))
            .unwrap_or(stmt_span);
        let resolved_ty = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
            .or_else(|| {
                self.semantic
                    .resolver
                    .get_symbol(local.def_id)
                    .and_then(|sym| sym.ty)
            });
        let ty_text = resolved_ty.map_or_else(|| "_".to_owned(), |ty| self.format_type(ty));
        let kw = if local.mutable {
            self.kw(TokenKind::Varia)
        } else {
            self.kw(TokenKind::Sit)
        };
        let sig = format!("{kw} {ty_text} {name}");
        let hover = build_hover_markdown(&sig, None, None);
        self.register_def(
            local.def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::Variable,
                selection_span,
                hover_markdown: hover,
            },
        );
    }

    fn index_resolver_binding(&mut self, def_id: DefId, sym: Symbol) {
        if self.defs.contains_key(&def_id.0) {
            return;
        }
        let name = self.interner.resolve(sym).to_owned();
        let Some(symbol) = self.semantic.resolver.get_symbol(def_id) else {
            return;
        };
        let selection_span = self
            .tokens
            .first_ident_in(symbol.span, &name)
            .unwrap_or(symbol.span);
        let ty_text = symbol
            .ty
            .map_or_else(|| "_".to_owned(), |ty| self.format_type(ty));
        let kw = if symbol.mutable {
            self.kw(TokenKind::Varia)
        } else {
            self.kw(TokenKind::Sit)
        };
        let hover = build_hover_markdown(&format!("{kw} {ty_text} {name}"), None, None);
        self.register_def(
            def_id,
            DefRecord {
                name,
                qualified_name: None,
                is_top_level: false,
                kind: SymbolKind::Variable,
                selection_span,
                hover_markdown: hover,
            },
        );
    }

    fn record_expr_hover(&mut self, span: Span, ty: TypeId) {
        let rendered = self.format_type(ty);
        self.occurrences.push(SpanOccurrence {
            span,
            target: OccurrenceTarget::ExprHover {
                hover_markdown: build_hover_markdown(&rendered, None, None),
            },
        });
    }
}

fn keyword_for_locale(locale_pack: Option<&LocalePack>, kind: TokenKind) -> String {
    let fallback = keyword_spelling_for_token(&kind);
    let word = match locale_pack {
        Some(pack) => pack.keyword_surface(kind).or(fallback).unwrap_or(""),
        None => fallback.unwrap_or(""),
    };
    word.to_owned()
}

fn format_type_with_resolver(
    type_id: TypeId,
    types: &TypeTable,
    resolver: &Resolver,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> String {
    let resolve_def = |def_id: DefId| {
        def_name_in_resolver(def_id, resolver, interner)
            .unwrap_or_else(|| format!("def#{def_id:?}"))
    };
    format_faber_type_for_locale(type_id, types, interner, locale_pack, &resolve_def)
}

fn def_name_in_resolver(def_id: DefId, resolver: &Resolver, interner: &Interner) -> Option<String> {
    resolver
        .get_symbol(def_id)
        .map(|sym| interner.resolve(sym.name).to_owned())
}

fn build_hover_markdown(code_header: &str, doc: Option<&str>, extra: Option<&str>) -> String {
    let mut out = format!("```faber\n{code_header}\n```");
    if let Some(extra) = extra.filter(|text| !text.is_empty()) {
        out.push_str("\n\n_");
        out.push_str(extra);
        out.push('_');
    }
    if let Some(doc) = doc.filter(|text| !text.is_empty()) {
        out.push_str("\n\n---\n\n");
        out.push_str(doc);
    }
    out
}

fn header_span_before_body(enclosing: Span, body: Span) -> Span {
    let end = if body.span_is_inside(enclosing) {
        body.start
    } else {
        enclosing.end
    };
    Span {
        start: enclosing.start,
        end: end.max(enclosing.start),
    }
}

trait SpanExt {
    fn span_is_inside(self, outer: Span) -> bool;
}

impl SpanExt for Span {
    fn span_is_inside(self, outer: Span) -> bool {
        self.start > outer.start && self.start <= outer.end
    }
}

fn is_empty_zero_span(span: Span) -> bool {
    span.start == 0 && span.end == 0
}

fn is_synthesized_item(item: &HirItem, body_len: usize) -> bool {
    is_empty_zero_span(item.span) || usize::try_from(item.span.end).is_ok_and(|end| end > body_len)
}

fn clamp_selection_span(outer: TextSpan, selection: TextSpan) -> TextSpan {
    if selection.start >= outer.start
        && selection.end <= outer.end
        && selection.start <= selection.end
    {
        selection
    } else {
        outer
    }
}

fn is_ident_char(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

/// Fast syntax-only symbol lookup for uncached workspace files.
///
/// Peels frontmatter and parses only the AST (both `+++ faber` and optional
/// `+++ faber test` sections) without import discovery or semantic typechecking,
/// matching [`DocumentIndex::find_symbols`] case-insensitive substring behavior.
#[must_use]
pub fn find_symbols_syntax_only(
    name: &str,
    raw_source: &str,
    query: &str,
    compiler_config: &Config,
) -> Vec<SymbolHit> {
    let needle = query.trim().to_ascii_lowercase();
    let Ok(peeled) = peel_raw_source(name, raw_source) else {
        return Vec::new();
    };
    let edition = peeled
        .frontmatter
        .as_ref()
        .and_then(|fm| fm.edition())
        .and_then(|raw| raw.parse::<Edition>().ok())
        .unwrap_or(compiler_config.edition);
    let declared_locale = peeled.frontmatter.as_ref().and_then(|fm| fm.locale());
    let owned_pack: Option<LocalePack> = match declared_locale {
        Some("la") => None,
        Some(locale) => {
            if compiler_config
                .locale_pack
                .as_ref()
                .is_some_and(|p| p.metadata.id == locale)
            {
                None
            } else {
                compiler_config
                    .locale_pack_loader
                    .as_ref()
                    .and_then(|loader| loader.load(locale).ok())
                    .or_else(|| {
                        (locale == "en")
                            .then(|| default_code_pack(compiler_config).ok())
                            .flatten()
                    })
            }
        }
        None => {
            if compiler_config.locale_pack.is_some() {
                None
            } else {
                default_code_pack(compiler_config).ok()
            }
        }
    };
    let effective_pack: Option<&LocalePack> = if declared_locale == Some("la") {
        None
    } else {
        owned_pack.as_ref().or(compiler_config.locale_pack.as_ref())
    };
    let keyword_pack = effective_pack.map(|pack| pack as &dyn KeywordPack);
    let lex_options = LexOptions { edition };
    let parse_options = ParseOptions {
        allow_bodyless_functions: false,
        edition,
    };

    let mut hits = Vec::new();
    if peeled.has_program && !peeled.body.trim().is_empty() {
        let coords = Some(BodyCoordinates {
            body_byte_offset: peeled.body_byte_offset,
            body_len: peeled.body.len(),
        });
        collect_syntax_section_hits(
            peeled.body,
            coords,
            keyword_pack,
            lex_options,
            parse_options,
            &needle,
            &mut hits,
        );
    }
    if let Some(test) = peeled.test
        && !test.content.trim().is_empty()
    {
        let coords = Some(BodyCoordinates {
            body_byte_offset: test.byte_offset,
            body_len: test.content.len(),
        });
        collect_syntax_section_hits(
            test.content,
            coords,
            keyword_pack,
            lex_options,
            parse_options,
            &needle,
            &mut hits,
        );
    }
    hits.sort_by_key(|hit| (hit.selection_span.start, hit.selection_span.end));
    hits
}

fn collect_syntax_section_hits(
    body: &str,
    coords: Option<BodyCoordinates>,
    keyword_pack: Option<&dyn KeywordPack>,
    lex_options: LexOptions,
    parse_options: ParseOptions,
    needle: &str,
    out: &mut Vec<SymbolHit>,
) {
    let lexed = lex_with_options(body, keyword_pack, lex_options);
    let parsed = parse_with_options(lexed, parse_options);
    let Some(program) = parsed.program.as_ref() else {
        return;
    };
    for stmt in &program.statements {
        if matches!(stmt.kind, StmtKind::Entry(_)) {
            continue;
        }
        if let Some(sym) = ast_stmt_symbol(coords, stmt, &parsed.interner) {
            push_matching_outline_hits(&sym, None, needle, out);
        }
    }
}

fn push_matching_outline_hits(
    sym: &OutlineSymbol,
    container: Option<&str>,
    needle: &str,
    out: &mut Vec<SymbolHit>,
) {
    let qualified_name = container.map(|parent| format!("{parent}.{}", sym.name));
    let matches = needle.is_empty()
        || sym.name.to_ascii_lowercase().contains(needle)
        || qualified_name
            .as_deref()
            .is_some_and(|q| q.to_ascii_lowercase().contains(needle));
    if matches {
        let hover_markdown = format!("```faber\n{}\n```", sym.name);
        out.push(SymbolHit {
            name: sym.name.clone(),
            qualified_name,
            kind: sym.kind,
            selection_span: sym.selection_span,
            hover_markdown,
        });
    }
    for child in &sym.children {
        push_matching_outline_hits(child, Some(&sym.name), needle, out);
    }
}

/// AST fallback for document outline symbols when semantic analysis stopped before HIR.
fn build_ast_document_symbols(
    body_coords: Option<BodyCoordinates>,
    program: &Program,
    interner: &Interner,
) -> Vec<OutlineSymbol> {
    program
        .statements
        .iter()
        .filter_map(|stmt| ast_stmt_symbol(body_coords, stmt, interner))
        .collect()
}

fn ast_stmt_symbol(
    body_coords: Option<BodyCoordinates>,
    stmt: &Stmt,
    interner: &Interner,
) -> Option<OutlineSymbol> {
    let full_span = body_span_to_raw(body_coords, stmt.span);
    match &stmt.kind {
        StmtKind::Func(func) => Some(OutlineSymbol {
            name: interner.resolve(func.name.name).to_owned(),
            detail: None,
            kind: SymbolKind::Function,
            full_span,
            selection_span: clamp_selection_span(
                full_span,
                body_span_to_raw(body_coords, func.name.span),
            ),
            children: Vec::new(),
        }),
        StmtKind::Class(class) => {
            let children = class
                .members
                .iter()
                .map(|member| {
                    let m_span = body_span_to_raw(body_coords, member.span);
                    match &member.kind {
                        ClassMemberKind::Field(field) => OutlineSymbol {
                            name: interner.resolve(field.name.name).to_owned(),
                            detail: None,
                            kind: if field.modifier == Some(FieldModifier::Const) {
                                SymbolKind::Constant
                            } else {
                                SymbolKind::Field
                            },
                            full_span: m_span,
                            selection_span: clamp_selection_span(
                                m_span,
                                body_span_to_raw(body_coords, field.name.span),
                            ),
                            children: Vec::new(),
                        },
                        ClassMemberKind::ConstSize { name, .. } => OutlineSymbol {
                            name: interner.resolve(name.name).to_owned(),
                            detail: Some("size".to_owned()),
                            kind: SymbolKind::Constant,
                            full_span: m_span,
                            selection_span: clamp_selection_span(
                                m_span,
                                body_span_to_raw(body_coords, name.span),
                            ),
                            children: Vec::new(),
                        },
                        ClassMemberKind::Method(method) => OutlineSymbol {
                            name: interner.resolve(method.name.name).to_owned(),
                            detail: None,
                            kind: SymbolKind::Method,
                            full_span: m_span,
                            selection_span: clamp_selection_span(
                                m_span,
                                body_span_to_raw(body_coords, method.name.span),
                            ),
                            children: Vec::new(),
                        },
                    }
                })
                .collect();
            Some(OutlineSymbol {
                name: interner.resolve(class.name.name).to_owned(),
                detail: None,
                kind: SymbolKind::Class,
                full_span,
                selection_span: clamp_selection_span(
                    full_span,
                    body_span_to_raw(body_coords, class.name.span),
                ),
                children,
            })
        }
        StmtKind::Interface(iface) => {
            let mut children = Vec::new();
            for size in &iface.sizes {
                let s_span = body_span_to_raw(body_coords, size.span);
                children.push(OutlineSymbol {
                    name: interner.resolve(size.name.name).to_owned(),
                    detail: Some("size".to_owned()),
                    kind: SymbolKind::Constant,
                    full_span: s_span,
                    selection_span: clamp_selection_span(
                        s_span,
                        body_span_to_raw(body_coords, size.name.span),
                    ),
                    children: Vec::new(),
                });
            }
            for method in &iface.methods {
                let m_span = body_span_to_raw(body_coords, method.span);
                children.push(OutlineSymbol {
                    name: interner.resolve(method.name.name).to_owned(),
                    detail: None,
                    kind: SymbolKind::Method,
                    full_span: m_span,
                    selection_span: clamp_selection_span(
                        m_span,
                        body_span_to_raw(body_coords, method.name.span),
                    ),
                    children: Vec::new(),
                });
            }
            Some(OutlineSymbol {
                name: interner.resolve(iface.name.name).to_owned(),
                detail: None,
                kind: SymbolKind::Interface,
                full_span,
                selection_span: clamp_selection_span(
                    full_span,
                    body_span_to_raw(body_coords, iface.name.span),
                ),
                children,
            })
        }
        StmtKind::Enum(enm) => {
            let children = enm
                .members
                .iter()
                .map(|member| {
                    let m_span = body_span_to_raw(body_coords, member.span);
                    OutlineSymbol {
                        name: interner.resolve(member.name.name).to_owned(),
                        detail: None,
                        kind: SymbolKind::EnumMember,
                        full_span: m_span,
                        selection_span: clamp_selection_span(
                            m_span,
                            body_span_to_raw(body_coords, member.name.span),
                        ),
                        children: Vec::new(),
                    }
                })
                .collect();
            Some(OutlineSymbol {
                name: interner.resolve(enm.name.name).to_owned(),
                detail: None,
                kind: SymbolKind::Enum,
                full_span,
                selection_span: clamp_selection_span(
                    full_span,
                    body_span_to_raw(body_coords, enm.name.span),
                ),
                children,
            })
        }
        StmtKind::Union(union) => {
            let children = union
                .variants
                .iter()
                .map(|variant| {
                    let v_span = body_span_to_raw(body_coords, variant.span);
                    OutlineSymbol {
                        name: interner.resolve(variant.name.name).to_owned(),
                        detail: None,
                        kind: SymbolKind::EnumMember,
                        full_span: v_span,
                        selection_span: clamp_selection_span(
                            v_span,
                            body_span_to_raw(body_coords, variant.name.span),
                        ),
                        children: Vec::new(),
                    }
                })
                .collect();
            Some(OutlineSymbol {
                name: interner.resolve(union.name.name).to_owned(),
                detail: None,
                kind: SymbolKind::Enum,
                full_span,
                selection_span: clamp_selection_span(
                    full_span,
                    body_span_to_raw(body_coords, union.name.span),
                ),
                children,
            })
        }
        StmtKind::TypeAlias(alias) => Some(OutlineSymbol {
            name: interner.resolve(alias.name.name).to_owned(),
            detail: None,
            kind: SymbolKind::TypeParameter,
            full_span,
            selection_span: clamp_selection_span(
                full_span,
                body_span_to_raw(body_coords, alias.name.span),
            ),
            children: Vec::new(),
        }),
        StmtKind::Schema(schema) => Some(OutlineSymbol {
            name: interner.resolve(schema.name.name).to_owned(),
            detail: None,
            kind: SymbolKind::Struct,
            full_span,
            selection_span: clamp_selection_span(
                full_span,
                body_span_to_raw(body_coords, schema.name.span),
            ),
            children: Vec::new(),
        }),
        StmtKind::Space(space) => Some(OutlineSymbol {
            name: interner.resolve(space.name.name).to_owned(),
            detail: None,
            kind: SymbolKind::Struct,
            full_span,
            selection_span: clamp_selection_span(
                full_span,
                body_span_to_raw(body_coords, space.name.span),
            ),
            children: Vec::new(),
        }),
        StmtKind::Var(var) => {
            let BindingPattern::Ident(ident) = &var.binding else {
                return None;
            };
            Some(OutlineSymbol {
                name: interner.resolve(ident.name).to_owned(),
                detail: None,
                kind: if var.compile_time {
                    SymbolKind::Constant
                } else {
                    SymbolKind::Variable
                },
                full_span,
                selection_span: clamp_selection_span(
                    full_span,
                    body_span_to_raw(body_coords, ident.span),
                ),
                children: Vec::new(),
            })
        }
        StmtKind::Entry(_) => Some(OutlineSymbol {
            name: "main".to_owned(),
            detail: None,
            kind: SymbolKind::Function,
            full_span,
            selection_span: full_span,
            children: Vec::new(),
        }),
        _ => None,
    }
}
