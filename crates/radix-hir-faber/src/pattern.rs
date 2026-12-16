//! Match-arm layout and recursive pattern spelling for Faber re-emission.
//!
//! The expression writer supplies ordered `HirMatchArm` values, a flag for witnessed `elige`
//! syntax, and the module's name/import/presentation facts. This module writes braced arms
//! and patterns; subject expressions and the enclosing match header belong to `expr`.
//! Pattern arity, binding validity, and exhaustiveness must already be established upstream:
//! no such checks or diagnostics occur here, and an empty arm list writes nothing.
//!
//! Binding symbols prefer the collected definition name. Variant paths prefer authored
//! witnesses, then necessary qualifiers; literals delegate to `literal`. Block bodies reuse
//! `stmt` trivia slots. Rendering appends to the supplied writer and can record deferred type
//! errors through delegated writers; it performs no I/O or semantic analysis.

use crate::stmt::CompactBlockMode;
use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, FormatStyle};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirMatchArm, HirPattern};
use radix_lexer::{Symbol, TokenKind};
use radix_semantic::TensorFamilyKind;

impl super::FaberCodegen<'_> {
    /// Write `discerne` arms from lowered pattern data.
    ///
    /// Arm bodies may already be lowered blocks or single expressions. This
    /// function preserves that distinction only as far as the grammar requires:
    /// every arm is braced, and non-block bodies are emitted as one expression
    /// statement inside the arm. Arm order is retained and no default is synthesized.
    ///
    /// `authored_elige` must reflect the enclosing expression's `elige` witness; `authored_default`
    /// is true when either `elige` or `discerne` carried an authored `ceterum` (`default`) clause.
    /// Only a final all-wildcard arm becomes `ceterum` when `authored_default` is set; all other
    /// arms use `casu`. Each arm's pattern count must already match its subjects. Block-end trivia
    /// is emitted just before the arm brace; this helper owns neither an outer brace nor subjects.
    pub(super) fn write_match_arms(
        &self,
        arms: &[HirMatchArm],
        authored_elige: bool,
        authored_default: bool,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (idx, arm) in arms.iter().enumerate() {
            // An authored `ceterum` (`default`) lowers to a trailing all-wildcard
            // arm; re-emit the authored default spelling instead of `casu _`.
            let is_default = authored_default
                && idx + 1 == arms.len()
                && !arm.patterns.is_empty()
                && arm
                    .patterns
                    .iter()
                    .all(|pattern| matches!(pattern, HirPattern::Wildcard));
            if is_default {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ceterum));
            } else {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Casu));
                writer.write(" ");
                if let (true, [HirPattern::Or(alts)]) = (authored_elige, arm.patterns.as_slice()) {
                    for (index, alt) in alts.iter().enumerate() {
                        if index > 0 {
                            writer.write(", ");
                        }
                        self.write_pattern(alt, names, surface, writer);
                    }
                } else {
                    self.write_arm_patterns(&arm.patterns, names, surface, writer);
                }
            }
            let compact_mode = match self.format_style {
                FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
                FormatStyle::Common => Some(CompactBlockMode::ThenOnly),
                FormatStyle::Preserve | FormatStyle::Canonical => None,
            };
            if let Some(mode) = compact_mode
                && let HirExpressionKind::Block(block) = &arm.body.kind
                && self.try_write_compact_block_body(block, false, mode, names, surface, writer)
            {
                writer.newline();
                continue;
            }
            if let HirExpressionKind::Block(block) = &arm.body.kind {
                self.write_braced_block_from(block, 0, true, true, names, surface, writer);
                writer.newline();
                continue;
            }
            writer.writeln(" {");
            writer.indented(|writer| {
                self.write_match_arm_body(&arm.body, names, surface, writer);
            });
            writer.writeln("}");
        }
    }

    /// Write one pattern in canonical Faber syntax.
    ///
    /// Pattern output is intentionally name-policy aware but not token
    /// preserving. It uses resolved names for bindings and variants where
    /// available, then delegates literal payloads to the shared literal writer. Symbols and
    /// type IDs must use the generator's arenas. Empty payload lists omit `sit`; an absent
    /// type-test binding omits its binder. A type-test candidate definition takes precedence
    /// over rendering its semantic type. Empty `Or` lists print nothing and are not validated.
    pub(super) fn write_pattern(
        &self,
        pattern: &HirPattern,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match pattern {
            HirPattern::Wildcard => writer.write("_"),
            HirPattern::Binding(def_id, name) => {
                let name = Self::resolved_binding_symbol(*def_id, *name, names);
                writer.write(&self.symbol_to_string(name));
            }
            HirPattern::Alias(def_id, name, pattern) => {
                self.write_pattern(pattern, names, surface, writer);
                let name = Self::resolved_binding_symbol(*def_id, *name, names);
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Ut));
                writer.write(" ");
                writer.write(&self.symbol_to_string(name));
            }
            HirPattern::Or(patterns) => {
                for (index, pattern) in patterns.iter().enumerate() {
                    if index > 0 {
                        writer.write(" ");
                        writer.write(surface.keyword(TokenKind::Aut));
                        writer.write(" ");
                    }
                    self.write_pattern(pattern, names, surface, writer);
                }
            }
            HirPattern::Variant(def_id, patterns) => {
                let spelling = self.variant_pattern_spelling(*def_id, names, surface);
                writer.write(&spelling);
                if !patterns.is_empty() {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Sit));
                    writer.write(" ");
                    self.write_binding_patterns(patterns, names, surface, writer);
                }
            }
            HirPattern::Family {
                family, binding, ..
            } => {
                let family = match family {
                    radix_hir::HirPatternFamily::Record => {
                        surface.type_surface(TypeBindingKind::Ratio)
                    }
                    radix_hir::HirPatternFamily::Tensor => surface
                        .type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor)),
                };
                writer.write(family);
                if let Some((def_id, name)) = binding {
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Ut));
                    writer.write(" ");
                    let name = Self::resolved_binding_symbol(*def_id, *name, names);
                    writer.write(&self.symbol_to_string(name));
                }
            }
            HirPattern::TypeTest {
                ty,
                binding,
                candidate,
            } => {
                if let Some(candidate) = candidate {
                    writer.write(&self.name_for_def_imported(*candidate, names));
                } else {
                    writer.write(&self.type_to_faber(*ty, names, surface));
                }
                if let Some((def_id, name)) = binding {
                    writer.write(" ");
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Sit));
                    writer.write(" ");
                    let name = Self::resolved_binding_symbol(*def_id, *name, names);
                    writer.write(&self.symbol_to_string(name));
                }
            }
            HirPattern::Literal(lit) => {
                self.write_literal(lit, surface, writer);
            }
            HirPattern::NegatedLiteral(lit) => {
                writer.write("-");
                self.write_literal(lit, surface, writer);
            }
        }
    }

    /// Resolve the canonical spelling for a variant pattern.
    ///
    /// Precedence is authored path, ambiguous-local qualifier, required imported union path,
    /// required-imported spellings fall through; authored fault-family heads are projected through
    /// the target surface, while other authored paths remain as supplied.
    fn variant_pattern_spelling(
        &self,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
    ) -> String {
        self.presentation
            .decls
            .authored_variant_spellings
            .get(&def_id)
            .and_then(|spelling| {
                self.localize_fault_variant_path(spelling, names, surface)
                    .or_else(|| Some(spelling.clone()))
            })
            .or_else(|| {
                self.module_defs
                    .qualified_local_variants
                    .get(&def_id)
                    .cloned()
            })
            .or_else(|| {
                self.module_defs
                    .needs_imported_variant_union_path(def_id)
                    .then(|| {
                        self.imported
                            .patterns
                            .get(&def_id)
                            .cloned()
                            .unwrap_or_default()
                    })
                    .filter(|spelling| !spelling.is_empty())
            })
            .unwrap_or_else(|| self.name_for_def_imported(def_id, names))
    }

    /// Append arm-head patterns in subject order, separated by localized `cum`.
    /// Empty input writes nothing; matching subject arity is the caller's responsibility.
    fn write_arm_patterns(
        &self,
        patterns: &[HirPattern],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (idx, pattern) in patterns.iter().enumerate() {
            if idx > 0 {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Cum));
                writer.write(" ");
            }
            self.write_pattern(pattern, names, surface, writer);
        }
    }

    /// Append a variant's ordered payload patterns as a comma list, without outer delimiters.
    /// Empty input writes nothing; the caller controls whether the preceding `sit` is needed.
    fn write_binding_patterns(
        &self,
        patterns: &[HirPattern],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (idx, pattern) in patterns.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if matches!(pattern, HirPattern::Wildcard) {
                // A payload slot that binds nothing is the name hole, never `_`.
                writer.write("?");
                continue;
            }
            self.write_pattern(pattern, names, surface, writer);
        }
    }

    /// Print block contents without adding braces, or one non-block expression and a newline.
    /// The arm wrapper owns indentation and block-end trivia so the structural end is not doubled.
    pub(super) fn write_match_arm_body(
        &self,
        body: &HirExpression,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let HirExpressionKind::Block(block) = &body.kind {
            self.write_block(block, names, surface, writer);
        } else {
            self.write_expr(body, names, surface, writer);
            writer.newline();
        }
    }
}
