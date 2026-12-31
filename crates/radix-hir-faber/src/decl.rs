//! Declaration rendering for the Faber HIR source emitter, not declaration analysis.
//!
//! `crate::module` supplies analyzed items, a collected definition-to-symbol name table, and
//! a keyword surface after installing the matching `HirPresentation` on `FaberCodegen`.
//! Symbols and type IDs must belong to that generator's interner and type arena. This file
//! appends declaration text to a `CodeWriter`; it does not resolve names, check conformance,
//! load imports, or invoke a parser or toolchain. Semantic declaration lowering lives in
//! `radix-semantic`; whole-module ordering, suite reconstruction, and item trivia live in
//! `crate::module`. Nested member trivia is emitted here.
//!
//! HIR list order is retained; struct fields precede methods, and union shared fields precede
//! variants. Authored type forms are keyed by carrying definition and occurrence slot, not by
//! type ID alone; absent sites use canonical spelling. Presentation witnesses also distinguish
//! kernel heads, ordinal enums, and awaited bindings. A kernel marker remains the semantic
//! authority even when presentation selects a keyword head. Function rendering temporarily
//! installs parameter-ordinal names for runtime extents and clears them on return; it is not a
//! nested scope that restores an enclosing function.
//!
//! Helpers write partial text rather than returning diagnostics. Malformed authored type forms
//! and unrepresentable runtime extents or slot ordinals record a deferred error;
//! `FaberCodegen::generate` returns it instead of the buffer. Missing name entries may use the
//! name renderer's synthetic fallback, so this layer is not a general HIR validator. Invalid
//! symbol or type/index arena handles can panic. No files or processes are touched, but
//! delegated expression rendering also appends thread-local conversion-emission observations.
//! Annotation, type, expression, and block rendering live in `crate::annotation`, `crate::types`,
//! `crate::expr`, and `crate::stmt`, respectively; `crate::module` owns the final output boundary.

use crate::state::DefWitnessFlags;
use crate::stmt::CompactBlockMode;
use crate::surface::{KeywordSurface, TypeBindingKind};
use handroll::FxHashMap;
use radix_codegen_shared::{CodeWriter, FormatStyle};
use radix_hir::{
    DefId, HirAnnotation, HirAvailability, HirBlock, HirConst, HirEnum, HirExpressionKind,
    HirFunction, HirFunctionModifierKind, HirImport, HirInterface, HirItem, HirItemKind,
    HirOwnerRef, HirParam, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind,
    HirStatementKind, HirStruct, HirTestModifier, HirTypeParam, HirTypeParamConstraint,
    HirTypeParamDomain, HirTypeSite, HirTypeSlot,
};
use radix_lexer::{Interner, Symbol, TokenKind};
use radix_syntax::{CallablePosture, GenericParamKind, SpaceConstraintPolarity};
use radix_types::{AppliedArg, ContractRef, Primitive, SemanticGenericParamDefault, TypeId};

impl super::FaberCodegen<'_> {
    /// Append one item with its annotations, leaving a terminating newline.
    ///
    /// The caller handles the item's leading trivia, suite wrappers, and inter-item spacing.
    /// `names` and installed presentation must describe this item's HIR and arenas. The
    /// item's definition owns alias, schema-column, and constant type sites. Functions choose
    /// their annotation run together with the head to avoid duplicating a kernel marker.
    /// Type-rendering errors remain deferred to `FaberCodegen::generate`. This dispatcher does
    /// not repeat that method's recovery-HIR gates, filter builtin declarations, or validate
    /// item legality. It writes at the caller's current indentation without a blank separator.
    ///
    /// # Panics
    ///
    /// Panics if rendering reaches a symbol or type/index ID outside its companion arena.
    pub(super) fn generate_item(
        &self,
        item: &HirItem,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // Function items write their annotation run inside the match arm: the
        // The kernel declaration head can carry the `nucleum` marker instead of an
        // annotation line, so the run the function emits is chosen there.
        // Every other item kind writes its annotations here.
        if !matches!(item.kind, HirItemKind::Function(_)) {
            self.write_hir_annotations(
                &item.annotations,
                names,
                surface,
                Some(item.def_id),
                writer,
            );
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                let skip_route_marker = self.answer_head_info(&item.annotations).is_some();
                let skip_kernel_marker = !skip_route_marker
                    && self.emits_kernel_head(&item.annotations, Some(item.def_id));
                self.write_function_annotations(
                    &item.annotations,
                    skip_kernel_marker,
                    skip_route_marker,
                    names,
                    surface,
                    Some(item.def_id),
                    writer,
                );
                self.generate_function(
                    func,
                    &item.annotations,
                    Some(item.def_id),
                    names,
                    surface,
                    writer,
                );
            }
            HirItemKind::Struct(s) => {
                self.generate_struct(item.def_id, s, names, surface, writer);
            }
            HirItemKind::Enum(e) => {
                self.generate_enum(item.def_id, e, names, surface, writer);
            }
            HirItemKind::Interface(i) => {
                self.generate_interface(i, names, surface, writer);
            }
            HirItemKind::TypeAlias(a) => {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Typus));
                writer.write(" ");
                writer.write(&self.symbol_to_string(a.name));
                self.write_generic_params(&a.type_params, names, surface, writer);
                writer.write(" = ");
                let site = HirTypeSite {
                    owner: HirOwnerRef::Def(item.def_id),
                    slot: HirTypeSlot::AliasBody,
                };
                let ty = self.render_type_at(&site, a.ty, names, surface);
                writer.write(&ty);
                writer.newline();
            }
            HirItemKind::Schema(schema) => {
                writer.write(surface.keyword(TokenKind::Schema));
                writer.write(" ");
                writer.write(&self.symbol_to_string(schema.name));
                writer.writeln(" {");
                // Column order is already structural in HIR. Nullability is carried by the
                // type spelling; neither metadata flag nor stored order index adds syntax.
                writer.indented(|writer| {
                    for (ordinal, column) in schema.columns.iter().enumerate() {
                        writer.write(surface.keyword(TokenKind::Columna));
                        writer.write(" ");
                        let site = HirTypeSite {
                            owner: HirOwnerRef::Def(item.def_id),
                            slot: HirTypeSlot::Field(
                                self.slot_ordinal(ordinal, "schema column count"),
                            ),
                        };
                        let rendered = self.render_type_at(&site, column.ty, names, surface);
                        writer.write(&rendered);
                        writer.write(" ");
                        writer.write(&self.symbol_to_string(column.name));
                        if column.source != column.name {
                            writer.write(" : ");
                            writer.write(&self.symbol_to_string(column.source));
                        }
                        writer.newline();
                    }
                });
                writer.write("}");
                writer.newline();
            }
            HirItemKind::Space(space) => {
                self.generate_space(space, names, surface, writer);
            }
            HirItemKind::Constant(c) => {
                self.write_constant_item(c, item.def_id, names, surface, writer);
            }
            HirItemKind::Import(import) => {
                self.write_import_item(import, surface, writer);
            }
        }
    }

    /// Append a module binding or compile-time constant, ending with a newline.
    ///
    /// `def_id` is the carrying item's definition and the key for its declared type and
    /// awaited-binding witness. `ty == None` omits the type. Conversion assignment takes
    /// precedence over other initializer forms; compile-time constants otherwise prefer
    /// their retained authored initializer, falling back to the current value if absent.
    /// Runtime bindings use the awaited arrow only when presentation records it; `is_await`
    /// alone does not select that spelling. A mutable binding prints `varia` only without
    /// compile-time `statica` facts; all other heads print `fixum`. This renderer does not
    /// evaluate the initializer or enforce the semantic ban on runtime module stores.
    fn write_constant_item(
        &self,
        constant: &HirConst,
        def_id: DefId,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let await_assignment = self
            .presentation
            .decls
            .has_flag(def_id, DefWitnessFlags::AWAIT_ASSIGNMENT);
        let size_decl = constant
            .statica
            .as_ref()
            .is_some_and(|statica| statica.size_decl);
        if size_decl {
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Fixum));
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Magnitudo));
            writer.write(" ");
        } else {
            // Compile-time module constants use `fixum`, like genus constant members.
            writer.write(surface.contextual_keyword(
                if constant.statica.is_none() && constant.mutable {
                    radix_lexer::KeywordId::Varia
                } else {
                    radix_lexer::KeywordId::Fixum
                },
            ));
            writer.write(" ");
            if let Some(ty) = constant.ty {
                let site = HirTypeSite {
                    owner: HirOwnerRef::Def(def_id),
                    slot: HirTypeSlot::Declared,
                };
                // The authored form at this site is the sole authority for
                // concrete versus hole spelling. An absent site is a
                // synthesized/hand-built binding and uses the canonical
                // concrete fallback inside `type_to_faber_at`.
                let rendered = self.render_type_at(&site, ty, names, surface);
                writer.write(&rendered);
                writer.write(" ");
            }
        }
        writer.write(&self.symbol_to_string(constant.name));
        if let HirExpressionKind::ShapedConversionAssign(assignment) = &constant.value.kind {
            self.write_shaped_assignment_tail(assignment, names, surface, writer);
        } else if let HirExpressionKind::ConversionAssign {
            source,
            recovery,
            params,
            ..
        } = &constant.value.kind
        {
            // Lowering stores the binding as the assignment target, so only
            // the source, conversion parameters, and recovery follow `↤` here.
            writer.write(" ↤ ");
            self.write_conversion_assign_source(
                source,
                params,
                recovery.is_some(),
                names,
                surface,
                writer,
            );
            self.write_conversion_assign_via(params, surface, writer);
            if let Some(recovery) = recovery {
                writer.write(" ⊥ ");
                self.write_expr_prec(recovery, 11, names, surface, writer);
            }
        } else if let Some(statica) = &constant.statica {
            // A module constant is a compile-time fact: `fixum T NAME =
            // value`, re-emitted from its authored (unfolded) initializer.
            writer.write(" = ");
            let value = statica.authored.as_deref().unwrap_or(&constant.value);
            self.write_expr(value, names, surface, writer);
        } else {
            writer.write(if await_assignment { " ↢ " } else { " ← " });
            self.write_expr(&constant.value, names, surface, writer);
        }
        writer.newline();
    }

    /// Append a canonical import declaration without resolving or loading its path.
    ///
    /// Selective imports use the existing flat object-pattern shape; ordinary imports emit one
    /// module binding per source binding. Private imports omit an explicit `sit` when the binding
    /// equals the parser's path-derived default, while public imports retain it as the named
    /// re-export surface and target-native imports require it explicitly. The caller handles
    /// annotations; each emitted declaration ends with a newline. A target-native import writes its retained target word after
    /// `importa` and before the path (`importa_sugar` arm 2); compiling targets
    /// refuse mismatches upstream via `radix-semantic::passes::import_target`.
    fn write_import_item(
        &self,
        import: &HirImport,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let write_head = |writer: &mut CodeWriter| {
            writer.write(surface.keyword(TokenKind::Importa));
            writer.write(" ");
            if let Some(target) = import.target {
                // Target-native form: the target word replaces `ex` and precedes the path
                // (`importa <target> "<path>" …`).
                writer.write(&self.symbol_to_string(target));
                writer.write(" ");
            } else {
                writer.write(surface.keyword(TokenKind::Ex));
                writer.write(" ");
            }
            self.write_symbol_literal(import.path, writer);
            if import.visibility == radix_syntax::Visibility::Public {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Publica));
            }
        };

        write_head(writer);
        if import.selective {
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Sit));
            writer.write(" {");
            for (idx, item) in import.items.iter().enumerate() {
                if idx > 0 {
                    writer.write(",");
                }
                writer.write(" ");
                let source_name = self.symbol_to_string(item.name);
                let projected_name = self
                    .project_namespace_member(import.path, item.name, surface)
                    .unwrap_or_else(|| source_name.clone());
                writer.write(&projected_name);
                if let Some(alias) = item.alias {
                    let alias_name = self.symbol_to_string(alias);
                    if alias_name != projected_name {
                        writer.write(" ");
                        writer.write(surface.keyword(TokenKind::Ut));
                        writer.write(" ");
                        writer.write(&alias_name);
                    }
                } else if projected_name != source_name
                    && !self
                        .module_defs
                        .selective_def_renames
                        .contains_key(&item.def_id)
                {
                    // A local binding already occupies `projected_name`, so local uses kept
                    // `source_name`; preserve them via an explicit alias.
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Ut));
                    writer.write(" ");
                    writer.write(&source_name);
                }
            }
            if !import.items.is_empty() {
                writer.write(" ");
            }
            writer.write("}");
            writer.newline();
            return;
        }

        let default_name = self.default_import_binding_name(import.path);
        if let Some(first) = import.items.first() {
            let local = first.alias.unwrap_or(first.name);
            if import.items.len() > 1
                && import
                    .items
                    .iter()
                    .all(|item| item.alias.unwrap_or(item.name) == local)
            {
                if import.target.is_some()
                    || import.visibility == radix_syntax::Visibility::Public
                    || default_name.as_deref() != Some(self.interner.resolve(local))
                {
                    writer.write(" ");
                    writer.write(surface.keyword(TokenKind::Sit));
                    writer.write(" ");
                    writer.write(&self.symbol_to_string(local));
                }
                writer.newline();
                return;
            }
        }
        for (idx, item) in import.items.iter().enumerate() {
            if idx > 0 {
                writer.newline();
                write_head(writer);
            }
            let local = item.alias.unwrap_or(item.name);
            if import.target.is_some()
                || import.visibility == radix_syntax::Visibility::Public
                || default_name.as_deref() != Some(self.interner.resolve(local))
            {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Sit));
                writer.write(" ");
                writer.write(&self.symbol_to_string(local));
            }
            writer.newline();
        }
        if import.items.is_empty() {
            writer.newline();
        }
    }

    /// Reproduce the parser's path-segment default convention for canonical source output. HIR
    /// keeps the effective local binding, but not whether it was explicitly written; equality
    /// with this name is therefore the canonical signal to omit the redundant marker.
    fn default_import_binding_name(&self, path: Symbol) -> Option<String> {
        let path = self.interner.resolve(path);
        let segment = path
            .rsplit('/')
            .next()?
            .rsplit(':')
            .next()?
            .trim_end_matches(".fab");
        (!segment.is_empty()).then(|| segment.to_owned())
    }

    /// Append a function or synthetic test declaration, but not its annotation run.
    ///
    /// The caller emits annotations using the same kernel-head decision. `owner` is the
    /// function/method definition used for result-type sites and head presentation; `None`
    /// uses canonical result types and can select a kernel head only through normalization.
    /// Parameter types still use each parameter's own definition for authored-site lookup.
    /// A missing body means a signature-only declaration, not an empty block. Kernel spelling
    /// comes from annotations and presentation, not from `func.is_kernel` alone.
    ///
    /// Replaces the runtime parameter-name map before rendering dependent types and the body,
    /// then clears it on either normal return path; any enclosing map is not restored. Only
    /// ordinary `params` enter this map, not the separate CLI argument binding. Test metadata
    /// selects `proba` and bypasses the ordinary signature. Type errors are deferred to
    /// `FaberCodegen::generate`; the resulting declaration ends with a newline. Callers must
    /// provide this HIR's name map, type arena, interner, and presentation together.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range symbols or type/index IDs reached during rendering. The temporary
    /// parameter-name map is not restored on unwinding.
    pub(super) fn generate_function(
        &self,
        func: &HirFunction,
        annotations: &[HirAnnotation],
        owner: Option<DefId>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // Runtime extent identities carry ordinals rather than spellings. Install the whole
        // formal list before any signature type can ask for a parameter's source name.
        let param_names = func
            .params
            .iter()
            .enumerate()
            .filter_map(|(ordinal, param)| Some((u32::try_from(ordinal).ok()?, param.name)))
            .collect();
        self.render_state
            .borrow_mut()
            .set_parameter_names(param_names);
        if func.test.is_some() {
            self.generate_proba_function(func, names, surface, writer);
            self.render_state.borrow_mut().clear_parameter_names();
            return;
        }

        // The caller has already omitted the marker from the annotation run when its
        // semantic role is represented by the keyword head instead.
        let answer_head = self.answer_head_info(annotations);
        let kernel_head = answer_head.is_none() && self.emits_kernel_head(annotations, owner);
        if let Some((route, _)) = answer_head {
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Responsum));
            writer.write(" '");
            writer.write(self.interner.resolve(route));
            writer.write("' ");
        } else {
            if kernel_head {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Nucleum));
            } else {
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Functio));
            }
            writer.write(" ");
            writer.write(&self.symbol_to_string(func.name));
            self.write_generic_params(&func.type_params, names, surface, writer);
        }
        writer.write("(");
        self.write_param_list(&func.params, names, surface, writer);
        writer.write(")");
        if let Some(cli_args) = &func.cli_args {
            // `functio f() argumenta args` sugar: the CLI bundle param is not
            // part of `params`, so its binding re-emits in the postfix slot.
            writer.write(" ");
            writer.write(surface.keyword(TokenKind::Argumenta));
            writer.write(" ");
            writer.write(&self.symbol_to_string(cli_args.name));
        }
        self.write_function_modifier_bindings(func, surface, writer);
        self.write_callable_purity_modifiers(
            func.is_readonly,
            func.is_capturing,
            func.is_pure,
            func.is_static,
            surface,
            writer,
        );
        if func.is_arena {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Arena));
        }
        if let Some((_, true)) = answer_head {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Externa));
        }
        if kernel_head {
            // The keyword head's mode word owns the slot between the modifier
            // run and the posture: `kernel name(..) [mode]`, the exact shape
            // the parser's kernel mode slot reads back.
            self.write_kernel_head_mode(annotations, surface, writer);
        }
        // Legacy annotations already encode posture; adding a postfix word would duplicate
        // that authored effect syntax rather than merely choosing canonical layout.
        if !has_legacy_posture_annotation(annotations, self.interner) {
            self.write_callable_posture(func.posture, surface, writer);
        }
        self.write_function_result_types(func.ret_ty, func.err_ty, owner, names, surface, writer);
        let compact_mode = match self.format_style {
            FormatStyle::Compact => Some(CompactBlockMode::ThereforeOrThen),
            FormatStyle::Preserve | FormatStyle::Canonical | FormatStyle::Common => None,
        };
        self.write_optional_block_body(func.body.as_ref(), compact_mode, names, surface, writer);
        self.render_state.borrow_mut().clear_parameter_names();
    }

    /// Append localized `immutata`, `captura`, `purus`, and `generis` qualifiers in grammar order.
    pub(super) fn write_callable_purity_modifiers(
        &self,
        is_readonly: bool,
        is_capturing: bool,
        is_pure: bool,
        is_static: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (enabled, kind) in [
            (is_readonly, TokenKind::Immutata),
            (is_capturing, TokenKind::Captura),
            (is_pure, TokenKind::Purus),
            (is_static, TokenKind::Generis),
        ] {
            if enabled {
                writer.write(" ");
                writer.write(surface.keyword(kind));
            }
        }
    }

    /// Return `(route, is_external)` when a route annotation should emit as the
    /// `answer '<route>' (...)` declaration head rather than legacy `@ answer`.
    fn answer_head_info(&self, annotations: &[HirAnnotation]) -> Option<(Symbol, bool)> {
        annotations.iter().find_map(|annotation| {
            let route = annotation.authored_ad_route(self.interner)?;
            let external = annotation.is_route_external(self.interner);
            let head_form = annotation.is_route_head_form(self.interner);
            (head_form || external).then_some((route, external))
        })
    }

    /// Decide whether a kernel marker is represented by the declaration's keyword head.
    ///
    /// A marker is required even if presentation or normalization requests a head. With one,
    /// normalization wins; otherwise `owner` must be in `kernel_head_defs`. Missing owner or
    /// presentation retains the annotation form. This predicate must also control marker
    /// filtering in the annotation writer so the semantic marker is represented exactly once.
    /// Normalized input must not carry conflicting kernel markers: filtering drops every marker,
    /// while mode selection below consults only the first. This predicate checks neither mode
    /// validity nor whether the function can execute on a device.
    fn emits_kernel_head(&self, annotations: &[HirAnnotation], owner: Option<DefId>) -> bool {
        if !annotations.iter().any(|a| self.is_nucleum_annotation(a)) {
            return false;
        }
        !self.format_style.is_preserve()
            || self.normalizers.normalizes_kernel_heads()
            || owner.is_some_and(|def_id| {
                self.presentation
                    .decls
                    .has_flag(def_id, DefWitnessFlags::KERNEL_HEAD)
            })
    }

    /// Append a localized mode word from the first kernel marker, with a preceding space.
    ///
    /// A default tier or absent marker writes nothing. The caller places this slot after
    /// signature modifiers and before posture; this helper does not check whether the marker's
    /// fields are compatible.
    fn write_kernel_head_mode(
        &self,
        annotations: &[HirAnnotation],
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let Some(marker) = annotations.iter().find(|a| self.is_nucleum_annotation(a)) else {
            return;
        };
        if let Some(keyword_id) = marker.kernel_tier(self.interner).keyword_id() {
            writer.write(" ");
            writer.write(surface.contextual_keyword(keyword_id));
        }
    }

    /// Reconstruct signature modifiers from runtime-provided locals and presentation facts.
    ///
    /// Body statement order is the lowered authored order. Only locals whose definitions are
    /// in `function_modifier_bindings` contribute an `errors`, `options`, or `exit` binding;
    /// other runtime locals are not signature modifiers. No body or an empty witness map
    /// writes nothing. The block writer omits these locals, so they must be represented here.
    /// Only direct body statements participate; nested locals are not signature modifiers.
    /// The witness map must describe this function's lowered bindings and is not modified.
    fn write_function_modifier_bindings(
        &self,
        func: &HirFunction,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if self.presentation.bindings.function_modifiers.is_empty() {
            return;
        }
        let Some(body) = &func.body else {
            return;
        };
        for stmt in &body.statements {
            let HirStatementKind::Local(local) = &stmt.kind else {
                continue;
            };
            if !local.runtime_provided {
                continue;
            }
            let Some(kind) = self
                .presentation
                .bindings
                .function_modifiers
                .get(&local.def_id)
            else {
                continue;
            };
            writer.write(" ");
            writer.write(surface.keyword(match kind {
                HirFunctionModifierKind::Errors => TokenKind::Errata,
                HirFunctionModifierKind::Options => TokenKind::Optiones,
                HirFunctionModifierKind::Exit => TokenKind::Exitus,
            }));
            writer.write(" ");
            writer.write(&self.symbol_to_string(local.name));
        }
    }

    /// Append a source-level `proba` declaration from a synthetic HIR function.
    ///
    /// Test metadata supplies the quoted name and ordered modifiers; without metadata this
    /// uses `func.name` and no modifiers. Ordinary parameters, generics, posture, and result
    /// types are not printed. `body == None` leaves a bodyless line. The caller owns annotations,
    /// suite nesting, and any runtime parameter-name context needed by body types. Names and
    /// modifier strings must already be safe in double quotes; this path does not choose the
    /// more general text-literal delimiter policy or rebuild escapes. Type failures in the
    /// body remain deferred to `FaberCodegen::generate`.
    ///
    /// # Panics
    ///
    /// Panics if a name, modifier, or rendered body references an out-of-range arena handle.
    pub(super) fn generate_proba_function(
        &self,
        func: &HirFunction,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // HIR stores test modifiers separately from the function signature so
        // the backend can recover canonical `proba "name" ... {}` syntax.
        writer.write(surface.keyword(TokenKind::Proba));
        writer.write(" ");
        if let Some(test) = &func.test {
            self.write_quoted_text(self.interner.resolve(test.name), writer);
            for modifier in &test.modifiers {
                writer.write(" ");
                self.write_test_modifier(modifier, surface, writer);
            }
            if test.is_async {
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Fiet));
            }
        } else {
            self.write_quoted_text(self.interner.resolve(func.name), writer);
        }

        self.write_optional_block_body(func.body.as_ref(), None, names, surface, writer);
    }

    /// Append the canonical separator and leading trivia before a container member.
    ///
    /// Comments following a prior member always get one blank line above them and stay attached
    /// to the member below them. Without comments, `always_separate` forces a blank line (e.g.
    /// methods, or the boundary after `@ shared` / interface sizes), while bare groupable members
    /// (fields, enum/union variants, associated sizes) pack tightly with no blank line between them.
    fn write_member_separator_and_trivia(
        &self,
        def_id: DefId,
        follows_member: bool,
        always_separate: bool,
        annotation_follows: bool,
        writer: &mut CodeWriter,
    ) {
        if self.presentation.trivia.for_def(def_id).is_some() {
            if follows_member {
                writer.newline();
            }
            self.write_member_trivia_at_boundary(def_id, annotation_follows, true, true, writer);
        } else if follows_member && always_separate {
            writer.newline();
        }
    }

    /// Append member trivia after applying a declaration-owned block boundary.
    fn write_member_trivia_at_boundary(
        &self,
        def_id: DefId,
        annotation_follows: bool,
        trim_leading: bool,
        trim_trailing: bool,
        writer: &mut CodeWriter,
    ) {
        let Some(trivia) = self.presentation.trivia.for_def(def_id) else {
            return;
        };
        let trivia = if annotation_follows {
            crate::trivia::without_following_annotation(trivia)
        } else {
            trivia
        };
        let trimmed = crate::trivia::trim_boundary_newlines(trivia, trim_leading, trim_trailing);
        if !trimmed.is_empty() {
            crate::trivia::write_leading_trivia(trimmed, self.interner, writer);
        }
    }

    /// Append leading trivia for a union's shared field at a zero-based ordinal.
    ///
    /// `def_id` identifies the union item, not a field definition. The ordinal follows
    /// `commune_fields` order in that HIR. Missing presentation attachments write nothing.
    /// The caller must keep this ordinal aligned with field/type emission; fields have no
    /// independent definition identity in this list. No field or annotation text is written.
    ///
    /// # Panics
    ///
    /// Panics if an attached comment symbol is outside the generator's interner.
    pub(super) fn write_union_shared_field_trivia(
        &self,
        def_id: DefId,
        ordinal: u32,
        follows_member: bool,
        writer: &mut CodeWriter,
    ) {
        if let Some(trivia) = self
            .presentation
            .trivia
            .for_union_shared_field(def_id, ordinal)
        {
            if follows_member {
                writer.newline();
            }
            let trimmed = crate::trivia::trim_boundary_newlines(trivia, true, true);
            if !trimmed.is_empty() {
                crate::trivia::write_leading_trivia(trimmed, self.interner, writer);
            }
        }
    }

    /// Append a `genus` declaration with ordered fields, contracts, and methods.
    ///
    /// The caller handles item annotations and trivia. `def_id` is the struct item's identity:
    /// its field types use that owner plus field ordinal, whereas field annotations and
    /// leading trivia use each field's own definition. Missing initializers/modifiers omit
    /// their syntax; empty contract lists omit `implet`. Methods share the ordinary function
    /// head policy. All fields are printed before all methods, retaining order within each
    /// list; this is not reconstruction of an interleaved authored member sequence. Bare fields
    /// pack tightly with no blank lines between them (commented fields get a blank line above
    /// their comment; methods always separate from fields and each other); none is written before
    /// the first field. Field
    /// modifiers map HIR `Fixum` to `sit`, `Varia` to `varia`, and `Const` to `fixum`, before
    /// localization. Type-form failures are deferred to `FaberCodegen::generate`.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range symbols or type/index IDs in declarations, trivia, or bodies.
    pub(super) fn generate_struct(
        &self,
        def_id: DefId,
        s: &HirStruct,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Genus));
        writer.write(" ");
        writer.write(&self.symbol_to_string(s.name));

        self.write_generic_params(&s.type_params, names, surface, writer);

        if !s.implements.is_empty() {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Implet));
            writer.write(" ");
            for (i, contract) in s.implements.iter().enumerate() {
                if i > 0 {
                    writer.write(", ");
                }
                self.write_contract_ref(contract, names, surface, writer);
            }
        }

        writer.writeln(" {");
        writer.indented(|writer| {
            for (ordinal, field) in s.fields.iter().enumerate() {
                self.write_member_separator_and_trivia(
                    field.def_id,
                    ordinal > 0,
                    false,
                    !field.annotations.is_empty(),
                    writer,
                );
                self.write_hir_annotations(
                    &field.annotations,
                    names,
                    surface,
                    Some(field.def_id),
                    writer,
                );
                if let Some(modifier) = field.modifier {
                    writer.write(surface.keyword(match modifier {
                        radix_syntax::FieldModifier::Let => TokenKind::Sit,
                        radix_syntax::FieldModifier::Mut => TokenKind::Varia,
                        radix_syntax::FieldModifier::Const => TokenKind::Fixum,
                    }));
                    writer.write(" ");
                }
                let field_ordinal = self.slot_ordinal(ordinal, "struct field count");
                let struct_site = HirTypeSite {
                    owner: HirOwnerRef::Def(def_id),
                    slot: HirTypeSlot::Field(field_ordinal),
                };
                // Serialized FHIR artifacts remap struct field sites onto the enclosing
                // struct DefId, while in-memory lowered HIR keeps them on the field DefId.
                let site = if self
                    .presentation
                    .authored_type_forms
                    .contains_key(&struct_site)
                {
                    struct_site
                } else {
                    HirTypeSite {
                        owner: HirOwnerRef::Def(field.def_id),
                        slot: HirTypeSlot::Field(field_ordinal),
                    }
                };
                if self
                    .presentation
                    .decls
                    .has_flag(field.def_id, DefWitnessFlags::ASSOCIATED_SIZE)
                {
                    writer.write(surface.keyword(TokenKind::Magnitudo));
                } else {
                    let rendered = self.render_type_at(&site, field.ty, names, surface);
                    writer.write(&rendered);
                }
                writer.write(" ");
                writer.write(&self.symbol_to_string(field.name));
                self.write_sponte_marker(field.sponte, surface, writer);
                if let Some(init) = &field.init {
                    writer.write(" = ");
                    self.write_expr(init, names, surface, writer);
                }
                writer.newline();
            }

            for (ordinal, method) in s.methods.iter().enumerate() {
                // Methods are nested declarations: separate them from fields and each other,
                // but never manufacture an empty line at the class body's opening edge.
                let follows_member = !s.fields.is_empty() || ordinal > 0;
                self.write_member_separator_and_trivia(
                    method.def_id,
                    follows_member,
                    true,
                    !method.annotations.is_empty(),
                    writer,
                );
                let skip_kernel_marker =
                    self.emits_kernel_head(&method.annotations, Some(method.def_id));
                self.write_function_annotations(
                    &method.annotations,
                    skip_kernel_marker,
                    false,
                    names,
                    surface,
                    Some(method.def_id),
                    writer,
                );
                self.generate_function(
                    &method.func,
                    &method.annotations,
                    Some(method.def_id),
                    names,
                    surface,
                    writer,
                );
            }
        });
        writer.writeln("}");
    }

    /// Append one test modifier without an initial space or final newline.
    ///
    /// String payloads use the shared quoted-text writer; numeric limits/counts are printed
    /// as stored, without range checks. Ordering and separators belong to the test writer.
    /// This prints modifier metadata only; it does not skip, time, or execute a test.
    fn write_test_modifier(
        &self,
        modifier: &HirTestModifier,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match modifier {
            HirTestModifier::ExpectedFailure => {
                writer.write(surface.keyword(TokenKind::Erratur));
            }
            HirTestModifier::Skip(reason) => {
                self.write_quoted_test_token(TokenKind::Omitte, *reason, surface, writer);
            }
            HirTestModifier::Future(reason) => {
                self.write_quoted_test_token(TokenKind::Futurum, *reason, surface, writer);
            }
            HirTestModifier::Only => {
                writer.write(surface.keyword(TokenKind::Solum));
            }
            HirTestModifier::Tag(tag) => {
                self.write_quoted_test_token(TokenKind::Tag, *tag, surface, writer);
            }
            HirTestModifier::Timeout(n) => {
                writer.write(surface.keyword(TokenKind::Temporis));
                writer.write(" ");
                writer.write(&n.to_string());
            }
            HirTestModifier::Measure => {
                writer.write(surface.keyword(TokenKind::Metior));
            }
            HirTestModifier::Repeat(n) => {
                writer.write(surface.keyword(TokenKind::Repete));
                writer.write(" ");
                writer.write(&n.to_string());
            }
            HirTestModifier::Flaky(n) => {
                writer.write(surface.keyword(TokenKind::Fragilis));
                writer.write(" ");
                writer.write(&n.to_string());
            }
            HirTestModifier::OnlyIn(env) => {
                self.write_quoted_test_token(TokenKind::SolumIn, *env, surface, writer);
            }
        }
    }

    /// Append a union, or an `ordo` enumeration when presentation records that authored form.
    ///
    /// `def_id` identifies the enum item and owns shared-field type/trivia sites; each variant
    /// owns its payload-field type sites. Variant order comes from HIR. An `ordo_enums` entry,
    /// even an empty one, selects `ordo`; retained discriminants are matched by variant ID.
    /// Missing entries or values do not synthesize discriminants. The caller handles item
    /// annotations/trivia; type-form errors are deferred to `FaberCodegen::generate`. Shared
    /// fields appear once, beneath one `@ commune` marker, never copied into variant payloads.
    /// Empty variants have no payload braces; nonempty payloads use named-field blocks. Bare
    /// variants pack tightly with no blank lines between them (commented variants get a blank
    /// line above their comment); none is written before the first variant. An empty variant list
    /// still emits the declaration's braces, without
    /// a synthetic member.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range symbols or type/index IDs in fields, discriminants, or trivia.
    pub(super) fn generate_enum(
        &self,
        def_id: DefId,
        e: &HirEnum,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // Authored `ordo` enumerations lower into the union-shaped HIR; the
        // presentation facts mark which items re-sugar with the `ordo`
        // vocabulary and their member discriminants.
        let ordo_members = self.presentation.decls.ordo_enums.get(&def_id);
        // Enum variants are normalized to the block form that remains valid
        // for both plain variants and variants carrying named fields.
        writer.write(if ordo_members.is_some() {
            surface.keyword(TokenKind::Ordo)
        } else {
            surface.contextual_keyword(radix_lexer::KeywordId::Discretio)
        });
        writer.write(" ");
        writer.write(&self.symbol_to_string(e.name));

        self.write_generic_params(&e.type_params, names, surface, writer);

        writer.writeln(" {");
        writer.indented(|writer| {
            if !e.commune_fields.is_empty() {
                // The source's `@ commune` annotation belongs to the first
                // shared-field declaration. Its leading comments must precede
                // that annotation so they remain in a legal attachment slot.
                self.write_union_shared_field_trivia(def_id, 0, false, writer);
                writer.write("@ ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Commune));
                if self.format_style.is_canonical() {
                    writer.write(" {}");
                }
                writer.newline();
                for (ordinal, field) in e.commune_fields.iter().enumerate() {
                    if ordinal > 0 {
                        self.write_union_shared_field_trivia(
                            def_id,
                            self.slot_ordinal(ordinal, "commune field count"),
                            true,
                            writer,
                        );
                    }
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Def(def_id),
                        slot: HirTypeSlot::Field(self.slot_ordinal(ordinal, "commune field count")),
                    };
                    let rendered = self.render_type_at(&site, field.ty, names, surface);
                    writer.write(&rendered);
                    writer.write(" ");
                    writer.write(&self.symbol_to_string(field.name));
                    writer.newline();
                }
            }
            for (idx, variant) in e.variants.iter().enumerate() {
                let follows_member = !e.commune_fields.is_empty() || idx > 0;
                let after_shared = !e.commune_fields.is_empty() && idx == 0;
                self.write_member_separator_and_trivia(
                    variant.def_id,
                    follows_member,
                    after_shared,
                    self.deprecations.def(variant.def_id).is_some(),
                    writer,
                );
                if let Some(deprecation) = self.deprecations.def(variant.def_id) {
                    self.write_hir_deprecation(deprecation, surface, writer);
                }
                writer.write(&self.symbol_to_string(variant.name));
                if let Some(value) = ordo_members
                    .and_then(|members| members.iter().find(|m| m.def_id == variant.def_id))
                    .and_then(|member| member.value.as_ref())
                {
                    writer.write(" = ");
                    match value {
                        radix_hir::HirEnumValuePresentation::Integer(int) => {
                            writer.write(&int.to_string());
                        }
                        radix_hir::HirEnumValuePresentation::String(text) => {
                            self.write_text_literal(*text, writer);
                        }
                    }
                }
                if !variant.fields.is_empty() {
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        for (ordinal, field) in variant.fields.iter().enumerate() {
                            let site = HirTypeSite {
                                owner: HirOwnerRef::Def(variant.def_id),
                                slot: HirTypeSlot::Field(
                                    self.slot_ordinal(ordinal, "variant field count"),
                                ),
                            };
                            let rendered = self.render_type_at(&site, field.ty, names, surface);
                            writer.write(&rendered);
                            writer.write(" ");
                            writer.write(&self.symbol_to_string(field.name));
                            writer.newline();
                        }
                    });
                    writer.write("}");
                }
                // Separators belong to the enclosing variant list, outside any payload
                // block; omitting a final comma gives one canonical spelling for both forms.
                if idx + 1 < e.variants.len() {
                    writer.writeln(",");
                } else {
                    writer.newline();
                }
            }
        });
        writer.writeln("}");
    }

    /// Append an `implendum` contract and its ordered bodyless method signatures.
    ///
    /// The caller handles the item's annotations and trivia. Each method emits retained
    /// availability, parameter sites, and posture. Result types deliberately use canonical
    /// rendering without an owner lookup, matching lowering's signature-only result types.
    /// This does not install a function parameter-name context or check implementations.
    /// Only availability and resolved posture survive from interface-method annotations in
    /// HIR, so this path cannot reproduce other authored annotation records. Rendering
    /// failures, including unspellable runtime extents, remain deferred to module generation.
    /// An empty method list emits an empty declaration, not an implementation.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range symbols or type/index IDs in signatures or attached trivia.
    pub(super) fn generate_interface(
        &self,
        i: &HirInterface,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // Interface methods are declarations only. Bodies belong to concrete
        // functions and methods, so the backend emits signatures and effects.
        // Associated size rows print first, bodyless like the contract's method
        // rows; the parser groups them the same way, so roundtrip is stable.
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Implendum));
        writer.write(" ");
        writer.write(&self.symbol_to_string(i.name));

        self.write_generic_params(&i.type_params, names, surface, writer);

        writer.writeln(" {");
        writer.indented(|writer| {
            for (idx, size) in i.sizes.iter().enumerate() {
                self.write_member_separator_and_trivia(
                    size.def_id,
                    idx > 0,
                    false,
                    !size.annotations.is_empty(),
                    writer,
                );
                self.write_hir_annotations(
                    &size.annotations,
                    names,
                    surface,
                    Some(size.def_id),
                    writer,
                );
                writer.write(surface.keyword(TokenKind::Fixum));
                writer.write(" ");
                writer.write(surface.keyword(TokenKind::Magnitudo));
                writer.write(" ");
                writer.write(&self.symbol_to_string(size.name));
                writer.newline();
            }
            for (idx, method) in i.methods.iter().enumerate() {
                let deprecation = self.deprecations.def(method.def_id);
                let follows_member = !i.sizes.is_empty() || idx > 0;
                let after_sizes = !i.sizes.is_empty() && idx == 0;
                self.write_member_separator_and_trivia(
                    method.def_id,
                    follows_member,
                    after_sizes,
                    !method.availability.is_empty() || deprecation.is_some(),
                    writer,
                );
                if let Some(deprecation) = deprecation {
                    self.write_hir_deprecation(deprecation, surface, writer);
                }
                for availability in &method.availability {
                    self.write_availability(availability, surface, writer);
                }
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Functio));
                writer.write(" ");
                writer.write(&self.symbol_to_string(method.name));
                writer.write("(");
                self.write_param_list(&method.params, names, surface, writer);
                writer.write(")");
                self.write_callable_purity_modifiers(
                    method.is_readonly,
                    method.is_capturing,
                    method.is_pure,
                    method.is_static,
                    surface,
                    writer,
                );
                self.write_callable_posture(method.posture, surface, writer);
                self.write_function_result_types(
                    method.ret_ty,
                    method.err_ty,
                    Some(method.def_id),
                    names,
                    surface,
                    writer,
                );
                writer.newline();
            }
        });
        writer.writeln("}");
    }

    /// Append one availability annotation and its terminating newline.
    ///
    /// No target means no target field; no reason means no reason field. When both are absent,
    /// the marker stays bare. Absence of a target is not a claim of availability: this is the
    /// retained unavailable-on-all-targets marker. This projects metadata without validating
    /// target names; family and record keys are projected through the active surface.
    /// A reason uses the shared text-literal policy, not bare symbol spelling.
    fn write_availability(
        &self,
        availability: &HirAvailability,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match availability {
            HirAvailability::NotYet { target, reason } => {
                writer.write("@ ");
                // Surface-projected spelling: the availability family is a
                // contextual keyword (`unstable` under `en`, `nondum` under
                // `la`); a hardcoded Latin spelling fails PARSE018 on re-parse.
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Nondum));
                if target.is_none() && reason.is_none() {
                    // Bare `@ nondum` is the legal spelling when neither field
                    // is authored; an empty braced record is not the canonical
                    // shape and would print noise (`{  }`) after the keyword.
                    writer.newline();
                    return;
                }
                writer.write(" { ");
                if let Some(target) = target {
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Target));
                    writer.write(" = ");
                    writer.write(&self.symbol_to_string(*target));
                }
                if target.is_some() && reason.is_some() {
                    writer.write(", ");
                }
                if let Some(reason) = reason {
                    writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Ratio));
                    writer.write(" = ");
                    self.write_text_literal(*reason, writer);
                }
                writer.writeln(" }");
            }
        }
    }

    /// Append a type-first parameter with its mode, `sponte` flag, and optional default.
    ///
    /// The type site combines the parameter's own definition with the supplied ordinal slot,
    /// not the enclosing function's definition. `default == None` omits `vel` and its value.
    /// A reference type already carries its mode, so a separate HIR mode is emitted only for
    /// non-reference types. The mode's `Ex` variant prints the `Own` token, whereas `Owned`
    /// needs no prefix. The mode and type must already be coherent: no mismatch is rejected
    /// here. Authored type errors remain deferred to the generation result.
    fn write_param(
        &self,
        param: &HirParam,
        slot: HirTypeSlot,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        // A reference type already renders its access marker. Imported/synthetic signatures
        // may carry only a separate HIR mode, so put that marker before the non-reference
        // type rather than duplicating it for references.
        let type_carries_mode = matches!(self.types.get(param.ty), radix_types::Type::Ref(..));
        if !type_carries_mode {
            let marker = match param.mode {
                radix_hir::HirParamMode::Ref => Some(TokenKind::De),
                radix_hir::HirParamMode::Mut => Some(TokenKind::In),
                radix_hir::HirParamMode::From => Some(TokenKind::Own),
                radix_hir::HirParamMode::Axis => Some(TokenKind::Axis),
                radix_hir::HirParamMode::Owned => None,
            };
            if let Some(marker) = marker {
                writer.write(surface.keyword(marker));
                writer.write(" ");
            }
        }
        let site = HirTypeSite {
            owner: HirOwnerRef::Def(param.def_id),
            slot,
        };
        let rendered = self.render_type_at(&site, param.ty, names, surface);
        writer.write(&rendered);
        writer.write(" ");
        writer.write(&self.symbol_to_string(param.name));
        self.write_sponte_marker(param.sponte, surface, writer);
        if let Some(default) = &param.default {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Vel));
            writer.write(" ");
            self.write_expr(default, names, surface, writer);
        }
    }

    /// Append a space and the localized `sponte` marker when enabled; otherwise write nothing.
    ///
    /// Shared by field, parameter, and closure-parameter emission. The caller has already
    /// established that the flag is legal at that position; this helper only spells it.
    /// It consumes no arena handles, changes no generator state, and adds no newline.
    pub(super) fn write_sponte_marker(
        &self,
        sponte: bool,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if sponte {
            writer.write(" ");
            writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Sponte));
        }
    }

    /// Append comma-separated parameters in declaration order, without parentheses.
    ///
    /// Empty input writes nothing. Zero-based ordinals become `Parameter` type slots under
    /// each parameter's definition. An ordinal that cannot fit in `u32` records a deferred
    /// error through `slot_ordinal` instead of aborting the local writer.
    fn write_param_list(
        &self,
        params: &[HirParam],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        for (idx, param) in params.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            self.write_param(
                param,
                HirTypeSlot::Parameter(self.slot_ordinal(idx, "parameter count")),
                names,
                surface,
                writer,
            );
        }
    }

    /// Append the optional normal-result (`→`) and alternate-exit (`⇥`) clauses, in that order.
    ///
    /// Each `None` omits its clause; this helper never inserts a default result type. An owner
    /// enables `Return`/`Error` authored-site lookup. With no owner, both types use canonical
    /// rendering, as interface signatures do. Site errors are deferred to the outer result.
    fn write_function_result_types(
        &self,
        ret_ty: Option<TypeId>,
        err_ty: Option<TypeId>,
        owner: Option<DefId>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(ret) = ret_ty {
            writer.write(" → ");
            let rendered = owner.map_or_else(
                || self.type_to_faber(ret, names, surface),
                |owner| {
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Def(owner),
                        slot: HirTypeSlot::Return,
                    };
                    self.render_type_at(&site, ret, names, surface)
                },
            );
            writer.write(&rendered);
        }
        if let Some(err) = err_ty {
            writer.write(" ⇥ ");
            let rendered = owner.map_or_else(
                || self.type_to_faber(err, names, surface),
                |owner| {
                    let site = HirTypeSite {
                        owner: HirOwnerRef::Def(owner),
                        slot: HirTypeSlot::Error,
                    };
                    self.render_type_at(&site, err, names, surface)
                },
            );
            writer.write(&rendered);
        }
    }

    /// Finish a declaration with an indented body or a signature-only newline.
    ///
    /// `None` is a bodyless declaration, distinct from `Some` containing an empty block.
    /// Block-end trivia stays inside the braces after statements and any tail expression;
    /// moving it past the closing brace would change its attachment on re-emission.
    fn write_optional_block_body(
        &self,
        body: Option<&HirBlock>,
        compact_mode: Option<CompactBlockMode>,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if let Some(body) = body {
            if let Some(mode) = compact_mode
                && self.try_write_compact_block_body(body, false, mode, names, surface, writer)
            {
                writer.newline();
                return;
            }
            self.write_braced_block_from(body, 0, true, true, names, surface, writer);
            writer.newline();
        } else {
            writer.newline();
        }
    }

    /// Append the localized postfix word for a callable's async/stream posture.
    ///
    /// Synchronous finite posture is implicit and writes nothing. The caller must suppress
    /// this helper when legacy annotations already carry the posture, to avoid duplicate syntax.
    fn write_callable_posture(
        &self,
        posture: CallablePosture,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match posture {
            CallablePosture::SyncFinite => {}
            CallablePosture::AsyncFinite => {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Fiet));
            }
            CallablePosture::SyncStream => {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Fiunt));
            }
            CallablePosture::AsyncStream => {
                writer.write(" ");
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Flumen));
            }
        }
    }

    /// Append a localized test-modifier keyword and a double-quoted interned payload.
    ///
    /// The caller supplies a modifier kind with a string argument. Quoting delegates to
    /// `write_quoted_text` without adding escapes; this is not an arbitrary-string encoder.
    fn write_quoted_test_token(
        &self,
        kind: TokenKind,
        token: Symbol,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.keyword(kind));
        writer.write(" ");
        self.write_quoted_text(self.interner.resolve(token), writer);
    }

    /// Append a declaration's generic parameter list, or nothing for an empty list.
    ///
    /// Parameters and `implet` intersection bounds retain their stored order. A `Float`
    /// constraint prints the type surface's float spelling before the name; other constraint
    /// metadata does not create a clause.
    /// Missing defaults omit `=`, while type defaults use canonical, not site-aware, rendering.
    /// Magnitude parameters print their `magnitudo` head but no inline constraint; their defaults
    /// print numeric values. Type-parameter `Implet` bounds must be nonempty to form a useful
    /// clause. This helper does not validate bounds, parameter/default kind agreement, or
    /// references between parameters; generic names are not looked up in the local name map.
    fn write_generic_params(
        &self,
        params: &[HirTypeParam],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_generic_params_with_witnesses(params, &[], names, surface, writer);
    }

    fn write_generic_params_with_witnesses(
        &self,
        params: &[HirTypeParam],
        witnesses: &[Option<radix_syntax::SpaceParamKind>],
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        if params.is_empty() {
            return;
        }
        writer.write("<");
        for (i, param) in params.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            if let Some(Some(kind)) = witnesses.get(i) {
                let keyword = match kind {
                    radix_syntax::SpaceParamKind::Space => radix_lexer::KeywordId::Spatium,
                    radix_syntax::SpaceParamKind::Point => radix_lexer::KeywordId::Punctum,
                };
                writer.write(surface.contextual_keyword(keyword));
                writer.write(" ");
            }
            match param.kind {
                GenericParamKind::Type => {
                    match param.constraint {
                        HirTypeParamConstraint::Float => {
                            writer.write(
                                surface.type_surface(TypeBindingKind::Primitive(Primitive::Float)),
                            );
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Signed => {
                            writer.write(surface.keyword(TokenKind::Signatus));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Unsigned => {
                            writer.write(surface.keyword(TokenKind::Insignatus));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Bits => {
                            writer.write(surface.keyword(TokenKind::Bits));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Word => {
                            writer.write(surface.keyword(TokenKind::Verbum));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Page => {
                            writer.write(surface.keyword(TokenKind::Pagina));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Decimal => {
                            writer.write(surface.type_surface(TypeBindingKind::ParamDecimal));
                            writer.write(" ");
                        }
                        HirTypeParamConstraint::Any
                        | HirTypeParamConstraint::OneOf(_)
                        | HirTypeParamConstraint::Implements(_) => {}
                    }
                    writer.write(&self.symbol_to_string(param.name));
                    if let HirTypeParamConstraint::Implements(bounds) = &param.constraint {
                        writer.write(" ");
                        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Implet));
                        writer.write(" ");
                        for (i, bound) in bounds.iter().enumerate() {
                            if i > 0 {
                                writer.write(" ∩ ");
                            }
                            self.write_contract_ref(bound, names, surface, writer);
                        }
                    }
                }
                GenericParamKind::Size => {
                    writer.write(surface.keyword(TokenKind::Magnitudo));
                    writer.write(" ");
                    writer.write(&self.symbol_to_string(param.name));
                }
                GenericParamKind::Policy => {
                    writer.write(surface.keyword(TokenKind::Via));
                    writer.write(" ");
                    writer.write(&self.symbol_to_string(param.name));
                }
            }
            if let Some(domain) = &param.domain {
                writer.write(" ∈ ");
                match domain {
                    HirTypeParamDomain::Named { enum_name, .. } => {
                        writer.write(&self.symbol_to_string(*enum_name));
                    }
                    HirTypeParamDomain::Members(members) => {
                        writer.write("[");
                        for (index, member) in members.iter().enumerate() {
                            if index > 0 {
                                writer.write(", ");
                            }
                            writer.write(&self.symbol_to_string(*member));
                        }
                        writer.write("]");
                    }
                }
            }
            if let Some(default) = &param.default {
                writer.write(" = ");
                match default {
                    SemanticGenericParamDefault::Type(ty) => {
                        writer.write(&self.type_to_faber(*ty, names, surface));
                    }
                    SemanticGenericParamDefault::Size(value) => {
                        writer.write(&value.to_string());
                    }
                    SemanticGenericParamDefault::PolicyName(member) => {
                        writer.write(&self.symbol_to_string(*member));
                    }
                    SemanticGenericParamDefault::Policy(radix_types::GenericPolicyArg::Policy(
                        member,
                    ))
                    | SemanticGenericParamDefault::Policy(radix_types::GenericPolicyArg::Param(
                        member,
                    )) => {
                        writer.write(&self.symbol_to_string(*member));
                    }
                    // A policy default is always a spelled member; a hole never
                    // survives lowering, so this arm is defensive only.
                    SemanticGenericParamDefault::Policy(radix_types::GenericPolicyArg::Infer(
                        _,
                    )) => {
                        writer.write("_");
                    }
                }
            }
        }
        writer.write(">");
    }

    /// Listed policy domains canonicalize these built-in identities during lowering.
    pub(crate) fn scoped_policy_word(
        &self,
        member: Symbol,
        surface: &impl KeywordSurface,
    ) -> String {
        let word = self.symbol_to_string(member);
        match radix_lexer::KeywordId::from_canonical_key(&word) {
            Some(
                id @ (radix_lexer::KeywordId::Summa
                | radix_lexer::KeywordId::Factum
                | radix_lexer::KeywordId::Maxima
                | radix_lexer::KeywordId::Minima
                | radix_lexer::KeywordId::Ascendens
                | radix_lexer::KeywordId::Descendens
                | radix_lexer::KeywordId::Inferior
                | radix_lexer::KeywordId::Superior),
            ) => surface.contextual_keyword(id).to_owned(),
            _ => word,
        }
    }

    /// Append a resolved contract reference in an `implet` clause.
    ///
    /// Imported qualified spellings take precedence over the local name table, whose missing
    /// entries use the name renderer's synthetic fallback. Empty arguments omit angle brackets;
    /// nonempty arguments retain order and use canonical type spelling without authored sites.
    fn write_contract_ref(
        &self,
        contract: &ContractRef,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(&self.name_for_def_imported(contract.contract, names));
        if contract.args.is_empty() {
            return;
        }
        writer.write("<");
        for (i, arg) in contract.args.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            writer.write(&self.type_to_faber(*arg, names, surface));
        }
        writer.write(">");
    }

    /// Append a `spatium` (`space`) declaration: either a derived domain algebra
    /// equation (`spatium Name = space_expr`) or a braced body of ordered axes,
    /// `cum`/`sine` (`with`/`without`) constraints, and `∴` expression methods.
    pub(super) fn generate_space(
        &self,
        space: &HirSpaceDecl,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Spatium));
        writer.write(" ");
        writer.write(&self.symbol_to_string(space.name));
        self.write_generic_params_with_witnesses(
            &space.type_params,
            &space.witness_kinds,
            names,
            surface,
            writer,
        );
        if !space.value_params.is_empty() {
            writer.write("(");
            self.write_param_list(&space.value_params, names, surface, writer);
            writer.write(")");
        }

        if let Some(derived) = &space.derived {
            writer.write(" = ");
            self.write_space_expr(derived, names, surface, writer);
            writer.newline();
            return;
        }

        writer.writeln(" {");
        writer.indented(|writer| {
            for (ordinal, axis) in space.axes.iter().enumerate() {
                self.write_member_separator_and_trivia(
                    axis.def_id,
                    ordinal > 0,
                    false,
                    !axis.annotations.is_empty(),
                    writer,
                );
                self.write_hir_annotations(
                    &axis.annotations,
                    names,
                    surface,
                    Some(axis.def_id),
                    writer,
                );
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Axis));
                writer.write(" ");
                let site = HirTypeSite {
                    owner: HirOwnerRef::Def(axis.def_id),
                    slot: HirTypeSlot::Field(self.slot_ordinal(ordinal, "space axis count")),
                };
                let rendered = self.render_type_at(&site, axis.ty, names, surface);
                writer.write(&rendered);
                writer.write(" ");
                writer.write(&self.symbol_to_string(axis.name));
                writer.write(" ∈ ");
                self.write_space_axis_domain(&axis.domain, names, surface, writer);
                writer.newline();
            }

            for (ordinal, constraint) in space.constraints.iter().enumerate() {
                if ordinal == 0 && !space.axes.is_empty() {
                    writer.newline();
                }
                self.write_hir_annotations(&constraint.annotations, names, surface, None, writer);
                self.write_space_constraint_body(constraint, names, surface, writer);
                writer.newline();
            }

            for (ordinal, method) in space.methods.iter().enumerate() {
                let follows_member =
                    !space.axes.is_empty() || !space.constraints.is_empty() || ordinal > 0;
                let after_prior_group =
                    (!space.axes.is_empty() || !space.constraints.is_empty()) && ordinal == 0;
                self.write_member_separator_and_trivia(
                    method.def_id,
                    follows_member,
                    after_prior_group,
                    !method.annotations.is_empty(),
                    writer,
                );
                self.write_hir_annotations(
                    &method.annotations,
                    names,
                    surface,
                    Some(method.def_id),
                    writer,
                );
                writer.write(surface.contextual_keyword(radix_lexer::KeywordId::Functio));
                writer.write(" ");
                writer.write(&self.symbol_to_string(method.name));
                writer.write("() → ");
                let site = HirTypeSite {
                    owner: HirOwnerRef::Def(method.def_id),
                    slot: HirTypeSlot::Return,
                };
                let rendered = self.render_type_at(&site, method.ret_ty, names, surface);
                writer.write(&rendered);
                writer.write(" ∴ ");
                self.write_expr(&method.body, names, surface, writer);
                writer.newline();
            }
        });
        writer.writeln("}");
    }

    /// Append `(with | without) <predicate>` without annotations or trailing newline.
    fn write_space_constraint_body(
        &self,
        constraint: &HirSpaceConstraint,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        let keyword = match constraint.polarity {
            SpaceConstraintPolarity::With => {
                surface.contextual_keyword(radix_lexer::KeywordId::Cum)
            }
            SpaceConstraintPolarity::Without => {
                surface.contextual_keyword(radix_lexer::KeywordId::Sine)
            }
        };
        writer.write(keyword);
        writer.write(" ");
        self.write_expr(&constraint.predicate, names, surface, writer);
    }

    /// Append a computational space domain algebra expression (`space_expr`).
    pub(super) fn write_space_expr(
        &self,
        expr: &HirSpaceExpr,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        self.write_space_expr_prec(expr, 0, names, surface, writer);
    }

    /// Append a `HirSpaceExpr` preserving explicit grouping and operator precedence:
    /// postfix (`S<...>`, `S { ... }`) 4 > `×` 3 > `∩` 2 > (`∪`, `∖`) 1 > `→` 0.
    /// The set operators associate left; `→` associates right.
    fn write_space_expr_prec(
        &self,
        expr: &HirSpaceExpr,
        parent_prec: u8,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match &expr.kind {
            HirSpaceExprKind::Relation { left, right } => {
                if parent_prec > 0 {
                    writer.write("(");
                }
                self.write_space_expr_prec(left, 1, names, surface, writer);
                writer.write(" ↔ ");
                self.write_space_expr_prec(right, 1, names, surface, writer);
                if parent_prec > 0 {
                    writer.write(")");
                }
            }
            HirSpaceExprKind::Mapping { domain, codomain } => {
                let needs_parens = parent_prec > 0;
                if needs_parens {
                    writer.write("(");
                }
                self.write_space_expr_prec(domain, 1, names, surface, writer);
                writer.write(" → ");
                self.write_space_expr_prec(
                    codomain,
                    u8::from(matches!(codomain.kind, HirSpaceExprKind::Relation { .. })),
                    names,
                    surface,
                    writer,
                );
                if needs_parens {
                    writer.write(")");
                }
            }
            HirSpaceExprKind::Named { def_id, path } => {
                if !path.is_empty() {
                    writer.write(&self.render_imported_type_path(*def_id, path, surface));
                } else if let Some(id) = def_id {
                    writer.write(&self.name_for_def_imported(*id, names));
                }
            }
            HirSpaceExprKind::Paren(inner) => {
                writer.write("(");
                self.write_space_expr_prec(inner, 0, names, surface, writer);
                writer.write(")");
            }
            HirSpaceExprKind::Specialize { base, args } => {
                self.write_space_expr_prec(base, 4, names, surface, writer);
                writer.write("<");
                for (idx, arg) in args.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    self.write_space_applied_arg(arg, names, surface, writer);
                }
                writer.write(">");
            }
            HirSpaceExprKind::Apply { base, args } => {
                self.write_space_expr_prec(base, 4, names, surface, writer);
                writer.write("(");
                for (index, arg) in args.iter().enumerate() {
                    if index > 0 {
                        writer.write(", ");
                    }
                    self.write_expr(arg, names, surface, writer);
                }
                writer.write(")");
            }
            HirSpaceExprKind::Binder {
                op,
                binder,
                domain,
                body,
                ..
            } => {
                writer.write(match op {
                    radix_syntax::SpaceBinderOp::Sum => "∑ ",
                    radix_syntax::SpaceBinderOp::Product => "∏ ",
                });
                writer.write(&self.symbol_to_string(*binder));
                writer.write(" ∈ ");
                // Unparenthesized trailing refinements are disallowed in binder domains
                // so `{ ... }` always opens the binder body; wrap synthetic bare refinements.
                let wrap_domain = space_expr_ends_with_unparenthesized_refinement(domain);
                if wrap_domain {
                    writer.write("(");
                }
                self.write_space_expr_prec(domain, 0, names, surface, writer);
                if wrap_domain {
                    writer.write(")");
                }
                writer.write(" { ");
                self.write_space_expr_prec(body, 0, names, surface, writer);
                writer.write(" }");
            }
            HirSpaceExprKind::Refine { base, constraints } => {
                self.write_space_expr_prec(base, 4, names, surface, writer);
                if constraints.is_empty() {
                    writer.write(" {}");
                } else if constraints.len() == 1 && constraints[0].annotations.is_empty() {
                    writer.write(" { ");
                    self.write_space_constraint_body(&constraints[0], names, surface, writer);
                    writer.write(" }");
                } else {
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        for constraint in constraints {
                            self.write_hir_annotations(
                                &constraint.annotations,
                                names,
                                surface,
                                None,
                                writer,
                            );
                            self.write_space_constraint_body(constraint, names, surface, writer);
                            writer.newline();
                        }
                    });
                    writer.write("}");
                }
            }
            HirSpaceExprKind::Binary { left, op, right } => {
                let my_prec = crate::types::space_binop_precedence(*op);
                let needs_parens = my_prec < parent_prec;
                if needs_parens {
                    writer.write("(");
                }
                self.write_space_expr_prec(left, my_prec, names, surface, writer);
                writer.write(" ");
                writer.write(crate::types::space_binop_symbol(*op));
                writer.write(" ");
                self.write_space_expr_prec(right, my_prec + 1, names, surface, writer);
                if needs_parens {
                    writer.write(")");
                }
            }
        }
    }

    fn write_space_applied_arg(
        &self,
        arg: &AppliedArg,
        names: &FxHashMap<DefId, Symbol>,
        surface: &impl KeywordSurface,
        writer: &mut CodeWriter,
    ) {
        match arg {
            AppliedArg::Type(id) => writer.write(&self.type_to_faber(*id, names, surface)),
            AppliedArg::Size(id) => writer.write(&self.generic_size_arg_to_faber(*id, surface)),
            AppliedArg::Policy(policy) => {
                writer.write(&self.generic_policy_arg_to_faber(*policy, surface));
            }
        }
    }
}

fn space_expr_ends_with_unparenthesized_refinement(expr: &HirSpaceExpr) -> bool {
    match &expr.kind {
        HirSpaceExprKind::Refine { .. } => true,
        HirSpaceExprKind::Mapping { codomain: tail, .. }
        | HirSpaceExprKind::Relation { right: tail, .. }
        | HirSpaceExprKind::Binary { right: tail, .. } => {
            space_expr_ends_with_unparenthesized_refinement(tail)
        }
        HirSpaceExprKind::Named { .. }
        | HirSpaceExprKind::Paren(_)
        | HirSpaceExprKind::Specialize { .. }
        | HirSpaceExprKind::Apply { .. }
        | HirSpaceExprKind::Binder { .. } => false,
    }
}

/// Whether a canonical `futura` or `cursor` annotation already represents callable posture.
///
/// Only family spelling is inspected, not fields or resolved posture. `interner` must own
/// those symbols; empty input returns false. Ordinary function emission uses this to avoid
/// adding postfix effect syntax beside the retained legacy annotation. A different family
/// returns false even if other metadata indicates an async or streaming callable.
///
/// # Panics
///
/// Panics if a family symbol is outside `interner`.
fn has_legacy_posture_annotation(annotations: &[HirAnnotation], interner: &Interner) -> bool {
    annotations.iter().any(|annotation| {
        let family = interner.resolve(annotation.family);
        family == "futura" || family == "cursor"
    })
}
