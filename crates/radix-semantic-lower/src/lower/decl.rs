//! Lower declaration syntax into item-shaped HIR before typechecking.
//!
//! The item dispatcher in `lower/mod.rs` supplies a statement and its matching declaration
//! payload: the statement supplies item annotations and the outer span, while the payload
//! supplies the declaration itself. Both must belong to the lowerer's program and its
//! collected/resolved names, interner, and type table. Helpers here assemble signatures,
//! member ownership, local binding scopes, and bodies; expression, statement, type, and
//! annotation normalization live in the sibling lowering modules. Type compatibility,
//! interface conformance, and final target legality belong to later semantic passes.
//!
//! Existing item and parent-qualified variant `DefId`s are reused where available. Missing entries
//! fall back to synthetic IDs; parameters, members, and injected bindings also receive fresh IDs.
//! IDs and symbols are local to this run and its companion arenas, not persistent source keys.
//! Generic scopes surround the declarations that need them. Standalone callable parameters
//! enter a local scope incrementally for dependent signature types; methods instead bind the
//! completed parameter row for their bodies. Helpers balance the scopes they push, but do not
//! restore the current diagnostic span. Signature types are lowered where supplied; HIR
//! expression types may still be absent, and absent return/error clauses stay optional.
//!
//! Besides returning items, this file interns types and names, registers shared union fields and
//! conversion pairs in the resolver, and records trivia and authored forms in `HirPresentation`.
//! Runtime-provided modifier locals are declarations without initializers, not ordinary
//! uninitialized source variables. Keep the resulting HIR with its resolver, arenas, and sidecar.
//! These local scopes belong to `Lowerer`, not the resolver; conversion enrollment uses the
//! resolver's already-active scope rather than opening a callable scope there.
//!
//! Invalid declaration shapes accumulate `LowerError`s; most helpers still return `Some(item)`.
//! Unsupported top-level patterns return `None`; missing initializers produce error expressions.
//! Callers using these helpers directly must establish diagnostic span context, as
//! `lower_program` does, and inspect `take_errors`: a returned item is not proof of validity. The
//! semantic coordinator in `lib.rs` stops on lowering errors before typechecking. This phase
//! performs no file reads or process execution; compile-time initializers and imports remain HIR
//! for later consumers. The next semantic phase is `passes/typecheck`; presentation consumers
//! must also retain the source-form and trivia records established here.

use super::Lowerer;
use crate::scope::{AssocSizeSupply, AssocSizeSupplyRow};
use crate::{CommuneField, Primitive, SemanticMutability, Type, TypeId};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    DefId, HirAnnotation, HirBlock, HirConst, HirEnum, HirExpression, HirExpressionKind, HirField,
    HirFunction, HirImport, HirImportItem, HirInterface, HirInterfaceMethod, HirInterfaceSize,
    HirItem, HirItemKind, HirLocal, HirMethod, HirOwnerRef, HirParam, HirParamMode, HirReceiver,
    HirSchema, HirSchemaColumn, HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr,
    HirSpaceExprKind, HirSpaceMethod, HirStatement, HirStatementKind, HirStruct,
    HirTriviaOwnerKind, HirTypeAlias, HirTypeParam, HirTypeParamConstraint, HirTypeParamDomain,
    HirTypeSite, HirTypeSlot, HirVariant, HirVariantField,
    visit::{HirVisitor, walk_expr, walk_stmt},
};
use radix_lexer::{Span, Symbol};
use radix_syntax::{
    AstMutability, AstParamMode, BindingPattern, CallablePosture, ClassDecl, ClassMember,
    ClassMemberKind, EnumDecl, EnumValue, FuncDecl, ImportClause, ImportDecl, ImportKind,
    InterfaceDecl, InterfaceMethod, Param, SchemaDecl, SizeDecl, SpaceDecl, Stmt, TypeAliasDecl,
    TypeParam, UnionDecl, VarDecl, Variant,
};

/// Runtime-supplied modifier binding as `(definition, binding name, source span)`.
/// Its type is supplied as `ignotum` when materialized into the body.
type ModifierLocal = (DefId, Symbol, Span);

/// Construct an untyped recovery value so a rejected initializer still has a HIR node.
/// This allocates an ID but does not itself emit the diagnostic; the caller supplies it.
fn error_expr(lowerer: &mut Lowerer, span: Span) -> HirExpression {
    HirExpression {
        id: lowerer.next_hir_id(),
        kind: HirExpressionKind::Error,
        ty: None,
        span,
    }
}

/// Map a parameter's syntax mode when no type-position marker takes precedence.
/// Axis parameters are preserved separately from ordinary ownership/reference modes.
fn lower_param_mode(mode: AstParamMode) -> HirParamMode {
    match mode {
        AstParamMode::Owned => HirParamMode::Owned,
        AstParamMode::Ref => HirParamMode::Ref,
        AstParamMode::Mut => HirParamMode::Mut,
        AstParamMode::From => HirParamMode::From,
        AstParamMode::Axis => HirParamMode::Axis,
    }
}

/// Stable diagnostic argument spelling for callable posture, independent of reader locale.
fn callable_posture_label(posture: CallablePosture) -> &'static str {
    match posture {
        CallablePosture::SyncFinite => "sync_finite",
        CallablePosture::AsyncFinite => "async_finite",
        CallablePosture::SyncStream => "sync_stream",
        CallablePosture::AsyncStream => "async_stream",
    }
}

impl Lowerer<'_> {
    /// Reject mutable-reference parameters on explicitly readonly declarations.
    /// Axis mode takes precedence in HIR, so also inspect the written access marker.
    fn check_readonly_params(&mut self, readonly: bool, params: &[HirParam], authored: &[Param]) {
        if readonly {
            for (param, source) in params.iter().zip(authored) {
                if param.mode == HirParamMode::Mut
                    || source.mode == AstParamMode::Mut
                    || source.ty.mode == Some(radix_syntax::TypeMode::Mut)
                {
                    self.push_error(
                        radix_diagnostics::DiagnosticId::ReadonlyMutParamForbidden,
                        crate::SemanticErrorKind::TypeMismatch,
                        Vec::new(),
                        param.span,
                    );
                }
            }
        }
    }

    /// Lower a module-scope static size into an ordinary compile-time constant item.
    /// It is not an executable implicit-entry local; its value is pre-scanned for
    /// signature type lowering, including signatures written before the declaration.
    pub(super) fn lower_module_size(&mut self, stmt: &Stmt, decl: &SizeDecl) -> Option<HirItem> {
        if !decl.is_static {
            return None;
        }
        let def_id = self.def_id_for(decl.name.name);
        let ty = self.types.primitive(Primitive::Int);
        let value = self.lower_compile_time_initializer(&decl.init);
        Some(HirItem {
            annotations: Vec::new(),
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Constant(HirConst {
                name: decl.name.name,
                ty: Some(ty),
                value,
                mutable: false,
                is_await: false,
                statica: Some(radix_hir::HirStatic {
                    authored: None,
                    size_decl: true,
                }),
            }),
            span: stmt.span,
        })
    }

    // CALLABLE POSTURE

    /// Combine written posture with `futura`/`cursor` markers without hiding disagreement.
    ///
    /// Synchronous finite posture is the default that annotations may refine. A different
    /// non-default written posture emits a conflict diagnostic and wins for recovery; no
    /// annotation leaves the written posture unchanged.
    fn resolve_callable_posture(
        &mut self,
        written: CallablePosture,
        annotations: &[HirAnnotation],
        span: Span,
    ) -> CallablePosture {
        let annotation_async = Self::annotation_family_is(
            annotations,
            self.interner,
            radix_syntax::AnnotationFamily::Future,
        );
        let annotation_generator = Self::annotation_family_is(
            annotations,
            self.interner,
            radix_syntax::AnnotationFamily::Stream,
        );
        let annotated = match (annotation_async, annotation_generator) {
            (false, false) => None,
            (true, false) => Some(CallablePosture::AsyncFinite),
            (false, true) => Some(CallablePosture::SyncStream),
            (true, true) => Some(CallablePosture::AsyncStream),
        };

        let Some(annotated) = annotated else {
            return written;
        };

        if written == CallablePosture::SyncFinite || written == annotated {
            return annotated;
        }

        self.error_with_args_at(
            radix_diagnostics::DiagnosticId::CallablePostureConflict,
            vec![
                DiagnosticArg::new("annotation_posture", callable_posture_label(annotated)),
                DiagnosticArg::new("written_posture", callable_posture_label(written)),
            ],
            span,
        );
        written
    }

    // PARAMETER AND MODIFIER SCOPE

    /// Allocate a generic row with float-marker constraints and lowered optional defaults.
    ///
    /// Does not push the row into scope or resolve contract bounds. Callers do that afterward, so
    /// default types lower in the scope that was already active. Sibling parameters in this
    /// newly allocated row are not yet visible to those defaults. Missing defaults stay `None`;
    /// the parser, not this helper, enforces the default's type-versus-size variant. A recovered
    /// default type does not alter the numeric constraint recorded by its source marker.
    fn lower_type_params(&mut self, params: &[TypeParam]) -> Vec<HirTypeParam> {
        params
            .iter()
            .map(|param| {
                // Resolve a scoped policy domain (`via P ∈ MyEnum` /
                // `via P ∈ [a, b]`) to bare member spellings. The shared
                // helper also reports duplicate list members and a default
                // outside the resolved domain.
                let mut domain_errors = Vec::new();
                let resolved_domain = param.domain.as_ref().and_then(|written| {
                    super::policy_domain::resolve_policy_domain(
                        written,
                        param.default.as_ref(),
                        self.resolver,
                        &mut domain_errors,
                    )
                });
                for error in domain_errors {
                    self.push_semantic_error(error);
                }
                let domain = param.domain.as_ref().and_then(|written| {
                    resolved_domain.as_ref().map(|domain| {
                        let members = domain.members.clone();
                        match written {
                            radix_syntax::TypeParamDomain::Named(ident) => {
                                HirTypeParamDomain::Named {
                                    enum_name: ident.name,
                                    members,
                                }
                            }
                            radix_syntax::TypeParamDomain::Members(_) => {
                                HirTypeParamDomain::Members(members)
                            }
                        }
                    })
                });
                let def_id = self.next_def_id();
                match param.space_kind {
                    Some(radix_syntax::SpaceParamKind::Point) => {
                        self.resolver.mark_point_type_param(def_id);
                    }
                    Some(radix_syntax::SpaceParamKind::Space) => {
                        self.resolver.mark_space_witness_param(def_id);
                    }
                    None => {}
                }
                HirTypeParam {
                    def_id,
                    kind: param.kind,
                    name: param.name.name,
                    span: param.span,
                    constraint: match param.numeric_marker.map(|marker| marker.kind) {
                        Some(radix_syntax::NumericParamKind::Float) => {
                            HirTypeParamConstraint::Float
                        }
                        Some(radix_syntax::NumericParamKind::Signed) => {
                            HirTypeParamConstraint::Signed
                        }
                        Some(radix_syntax::NumericParamKind::Unsigned) => {
                            HirTypeParamConstraint::Unsigned
                        }
                        Some(radix_syntax::NumericParamKind::Bits) => HirTypeParamConstraint::Bits,
                        Some(radix_syntax::NumericParamKind::Word) => HirTypeParamConstraint::Word,
                        Some(radix_syntax::NumericParamKind::Page) => HirTypeParamConstraint::Page,
                        Some(radix_syntax::NumericParamKind::Decimal) => {
                            HirTypeParamConstraint::Decimal
                        }
                        None => HirTypeParamConstraint::Any,
                    },
                    // The parser guarantees the default variant matches the
                    // declared sort, so lowering maps the payload without
                    // re-checking the pairing.
                    default: param.default.as_ref().map(|default| match default {
                        radix_syntax::GenericParamDefault::Type(ty) => {
                            radix_types::SemanticGenericParamDefault::Type(
                                self.lower_parameter_type(ty),
                            )
                        }
                        radix_syntax::GenericParamDefault::Size { value, .. } => {
                            radix_types::SemanticGenericParamDefault::Size(*value)
                        }
                        radix_syntax::GenericParamDefault::Policy(member, _) => {
                            // Keep authored defaults literal for all scoped domains (`[...]` and
                            // named `enum`). Only unrestricted defaults canonicalize direction
                            // words, and intern builtin reduction keys so witnesses can look them up.
                            let word = self.interner.resolve(member.name).to_owned();
                            if let Some(key) = super::policy_domain::canonical_builtin_policy_word(
                                &word,
                                self.locale_pack,
                            ) {
                                self.interner.intern(key);
                            }
                            radix_types::SemanticGenericParamDefault::PolicyName(
                                if param.domain.is_some() {
                                    member.name
                                } else {
                                    super::policy_domain::canonicalize_direction_symbol(
                                        member.name,
                                        self.interner,
                                        self.locale_pack,
                                    )
                                },
                            )
                        }
                    }),
                    domain,
                }
            })
            .collect()
    }

    /// Resolve `implet` bounds after the entire matching generic row is in scope.
    ///
    /// `lowered` and `params` must have matching order and length; iteration zips them without
    /// checking that precondition. Empty bounds leave `Any`. Unknown contracts diagnose and
    /// leave that parameter's constraint unchanged rather than install a partial bound list.
    /// Typechecking subsequently validates contract identity, arguments, and conformance.
    fn lower_type_param_bounds(&mut self, lowered: &mut [HirTypeParam], params: &[TypeParam]) {
        for (hir_param, param) in lowered.iter_mut().zip(params) {
            if param.bounds.is_empty() {
                continue;
            }
            let bounds: Vec<_> = param
                .bounds
                .iter()
                .filter_map(|bound| self.lower_contract_ref(bound))
                .collect();
            if bounds.len() == param.bounds.len() {
                hir_param.constraint = HirTypeParamConstraint::Implements(bounds);
            }
        }
    }

    /// Bounds are supported on callables, where each contract can be checked
    /// against the parameter during type checking. Type-declaration bounds
    /// would need enforcement at every construction and use, so reject them
    /// rather than drop them silently.
    fn reject_type_declaration_bounds(&mut self, params: &[TypeParam]) {
        for param in params {
            if let Some(bound) = param.bounds.first() {
                self.error_with_args_at(
                    radix_diagnostics::DiagnosticId::ImplementsBoundOnTypeDeclaration,
                    Vec::new(),
                    bound.span,
                );
            }
        }
    }

    /// Resolve one `implet` name and lower its arguments in the current generic scope.
    ///
    /// Returns `None` with `unknown_interface` when lookup fails. A found symbol yields a
    /// reference even if it is not an interface; later validation checks kind and arity.
    /// Selective interface imports are translated from the local binding to the imported ID.
    /// This lookup uses the resolver, not callable local bindings; failed lookup skips argument
    /// lowering entirely, while a found name lowers every argument even if one recovers.
    fn lower_contract_ref(
        &mut self,
        contract: &radix_syntax::ContractRefExpr,
    ) -> Option<radix_types::ContractRef> {
        let Some(def_id) = self.resolver.lookup(contract.name.name) else {
            self.current_span = contract.span;
            self.error(radix_diagnostics::DiagnosticId::UnknownInterface);
            return None;
        };
        // A selectively imported contract (`importa ex "norma:order" fixum
        // Orderable`) names the imported implendum, not the local binding.
        let def_id = match self
            .resolver
            .selective_import_type(def_id)
            .map(|ty| self.types.get(ty))
        {
            Some(radix_types::Type::Interface(imported)) => *imported,
            _ => def_id,
        };
        let args = contract
            .args
            .iter()
            .map(|arg| self.lower_type(arg))
            .collect();
        Some(radix_types::ContractRef {
            contract: def_id,
            args,
        })
    }

    /// Lower one parameter with a fresh binding identity, without putting it into scope.
    ///
    /// `use_alias` selects the body binding name; interface signatures keep the declared name.
    /// `param_slot` enables authored-type capture at that slot under the new parameter ID;
    /// `None` uses presentation-free parameter-type lowering. Tuple-label metadata and
    /// integer-index-vector extent admissibility are also recorded for this ID.
    ///
    /// Axis mode wins over type-position markers; other explicit type markers win over the
    /// syntax parameter mode. Optionality means `sponte` or an authored default, not nullable
    /// type syntax. Defaults lower in the caller's current local scope, before this binding.
    /// The returned span is the whole parameter span, even when a body alias supplied its name.
    /// The binding ID is always fresh; duplicate parameter names are not checked here.
    fn lower_param(
        &mut self,
        param: &Param,
        use_alias: bool,
        param_slot: Option<HirTypeSlot>,
    ) -> HirParam {
        let def_id = self.next_def_id();
        crate::tuple_labels::record_from_type_expr(self.resolver, self.interner, def_id, &param.ty);
        self.signature_type_nesting += 1;
        let binding_name = if use_alias {
            param.alias.as_ref().unwrap_or(&param.name)
        } else {
            &param.name
        };
        let ty = match param_slot {
            Some(slot) => self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Def(def_id),
                    slot,
                },
                &param.ty,
                true,
                false,
            ),
            None => self.lower_parameter_type(&param.ty),
        };
        // A list-typed value parameter keeps the whole-shape value reading in
        // figuras; scalar value parameters do not.
        if radix_types::is_integer_index_vector(self.types, ty) {
            self.figura_extent_admissible_locals.insert(def_id);
        }
        self.signature_type_nesting -= 1;
        self.local_types.insert(def_id, ty);
        // Optional-union lowering hoists a member access marker onto the cell type.
        // Preserve that mutable access intent in the parameter mode used by MIR copy-out.
        let mode = match param.ty.mode {
            _ if param.mode == AstParamMode::Axis => HirParamMode::Axis,
            Some(type_mode) => super::type_mode_hir_param_mode(type_mode),
            None => match self.types.get(ty) {
                Type::Ref(SemanticMutability::Mutable, _)
                    if matches!(param.ty.kind, radix_syntax::TypeExprKind::Union(_)) =>
                {
                    HirParamMode::Mut
                }
                _ => lower_param_mode(param.mode),
            },
        };
        HirParam {
            def_id,
            name: binding_name.name,
            ty,
            mode,
            optional: param.sponte || param.default.is_some(),
            sponte: param.sponte,

            default: param
                .default
                .as_deref()
                .map(|default| self.lower_expr(default)),
            span: param.span,
        }
    }

    /// Synthesize the first `argumenta` binding as a required owned parameter, if present.
    /// `None` means no such modifier, not missing CLI metadata: absent command metadata instead
    /// gives the parameter an `ignotum` type. Binding it into scope remains the caller's work.
    /// This parameter lives in `HirFunction::cli_args`, outside the ordinary `params` row and
    /// its parameter-ordinal map.
    fn lower_cli_args_param(&mut self, decl: &FuncDecl) -> Option<HirParam> {
        command_argument_binding(&decl.modifiers).map(|ident| HirParam {
            def_id: self.next_def_id(),
            name: ident.name,
            ty: self.command_args_type(decl.name.name),
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,

            default: None,
            span: ident.span,
        })
    }

    /// Bind named runtime modifiers in the active local scope before lowering the body.
    /// Records presentation kinds by fresh definition ID and returns bindings in source order.
    /// The caller must have pushed a scope and materialize these bindings if a body exists.
    /// Binding still occurs for declaration-only callables, so presentation entries do not by
    /// themselves prove that a runtime-provided local statement was emitted.
    fn bind_modifier_locals(
        &mut self,
        modifiers: &[radix_syntax::FuncModifier],
    ) -> Vec<ModifierLocal> {
        modifier_bindings(modifiers)
            .into_iter()
            .map(|(kind, ident)| {
                let def_id = self.next_def_id();
                self.bind_local(ident.name, def_id);
                self.presentation.bindings.function_modifiers.push(
                    radix_hir::HirFunctionModifierBinding {
                        local: def_id,
                        kind,
                    },
                );
                (def_id, ident.name, ident.span)
            })
            .collect()
    }

    /// Materialize already-bound modifiers as mutable runtime-provided locals of `ignotum` type.
    /// Reverse insertion keeps source order at the front of the body. `init: None` is deliberate:
    /// these values come from runtime setup, not from a missing source initializer.
    fn prepend_modifier_locals(
        &mut self,
        mut body: HirBlock,
        modifier_locals: Vec<ModifierLocal>,
    ) -> HirBlock {
        for (def_id, name, span) in modifier_locals.into_iter().rev() {
            body.statements.insert(
                0,
                HirStatement {
                    id: self.next_hir_id(),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id,
                        name,
                        ty: Some(self.types.primitive(Primitive::Unknown)),
                        init: None,
                        mutable: true,
                        is_await: false,
                        runtime_provided: true,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span,
                },
            );
        }
        body
    }

    // ITEM LOWERING

    /// Lower an identifier-bound top-level variable into HIR's constant item representation.
    ///
    /// Preserve mutability, await posture, and any explicit type (`None` means no annotation).
    /// Compile-time declarations lower their initializer through the compile-time path and
    /// carry a `statica` marker; other declarations use ordinary expression lowering. This
    /// builds a `HirConst` even for mutable declarations; the item shape does not itself prove
    /// compile-time evaluation. Assignment-form await syntax is recorded separately by `DefId`
    /// for re-emission, while semantic await posture remains on the constant.
    ///
    /// # Errors
    ///
    /// A non-identifier pattern records `top_level_identifier_binding` and returns `None`.
    /// A missing initializer records `top_level_initializer` but returns `Some` with an error
    /// expression. Annotation, type, and initializer diagnostics also accumulate in the lowerer;
    /// `Some` is not a validity guarantee.
    pub fn lower_varia(&mut self, stmt: &Stmt, decl: &VarDecl) -> Option<HirItem> {
        let (name, name_span) = if let BindingPattern::Ident(ident) = &decl.binding {
            (ident.name, ident.span)
        } else {
            self.error(radix_diagnostics::DiagnosticId::TopLevelIdentifierBinding);
            return None;
        };

        let def_id = self.def_id_for(name);
        if matches!(
            decl.await_form,
            Some(radix_syntax::AwaitBindingForm::Assignment)
        ) {
            self.presentation
                .decls
                .mark(def_id, radix_hir::HirDefMarkKind::AwaitAssignment);
        }
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);
        let ty = decl.ty.as_ref().map(|ty| {
            self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Def(def_id),
                    slot: HirTypeSlot::Declared,
                },
                ty,
                false,
                false,
            )
        });
        // A top-level `=` constant is a module constant: retain its `statica`
        // marker and lower its initializer through the compile-time path.
        let is_constant = decl.compile_time;
        let value = if let Some(init) = &decl.init {
            if is_constant {
                self.lower_compile_time_initializer(init)
            } else {
                self.lower_expr(init)
            }
        } else {
            self.error(radix_diagnostics::DiagnosticId::TopLevelInitializer);
            error_expr(self, name_span)
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Constant(HirConst {
                name,
                ty,
                value,
                mutable: decl.mutability == AstMutability::Mutable,
                is_await: decl.is_await(),
                statica: is_constant.then_some(radix_hir::HirStatic {
                    authored: None,
                    size_decl: false,
                }),
            }),
            span: stmt.span,
        })
    }

    /// Lower a standalone callable, establishing signature and body scopes in declaration order.
    ///
    /// Earlier runtime parameters are bound after their own types and defaults lower, allowing
    /// later shapes and return/error contracts to reference their IDs. Body aliases determine
    /// local names. Annotation normalization precedes generic allocation; generic bounds and
    /// annotation-derived domains are then applied before parameters. CLI arguments and named
    /// modifiers receive synthetic bindings. Parameter ordinals and lexical scopes are restored
    /// after body lowering.
    ///
    /// Always returns `Some`. Missing body means a declaration-only callable; missing return or
    /// error type means no authored clause, not a typecheck failure. Kernel-head syntax is
    /// presentation data; annotation-derived role bits and posture are retained on the function.
    /// An annotated conversion also attempts enrollment in the resolver's conversion registry.
    ///
    /// # Errors
    ///
    /// Bounds, annotation constraints, signature/body lowering, posture conflicts, and conversion
    /// enrollment can record diagnostics without discarding the item. Device-role exclusivity
    /// is not established here; later MIR lowering can still reject conflicting roles.
    ///
    /// # Panics
    ///
    /// Panics if an ordinary parameter's zero-based ordinal exceeds `u32::MAX`.
    pub fn lower_functio(&mut self, stmt: &Stmt, decl: &FuncDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);

        // The authored kernel declaration head is presentation data: record
        // which surface the author wrote so re-emission preserves it (the
        // kernel annotation both heads carry stays the semantic authority).
        if decl.kernel_head {
            self.presentation
                .decls
                .mark(def_id, radix_hir::HirDefMarkKind::KernelHead);
        }

        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);
        // The ordinary row gets a separate ordinal namespace from any enclosing callable.
        // The synthesized CLI argument is not a member of this row.
        let previous_parameter_ordinals = std::mem::take(&mut self.parameter_ordinals);
        let mut type_params = self.lower_type_params(&decl.type_params);
        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );

        self.lower_type_param_bounds(&mut type_params, &decl.type_params);
        self.apply_type_param_constraints_from_annotations(&mut type_params, &annotations);
        // Earlier runtime parameters may supply extents in later parameter
        // shapes and in the return contract. Bind each one after lowering its
        // own type so dependent positions resolve by DefId, not by spelling.
        self.push_scope();
        let mut params = Vec::new();
        for (ordinal, param) in decl.params.iter().enumerate() {
            let lowered = self.lower_param(
                param,
                true,
                Some(HirTypeSlot::Parameter(crate::ordinal_u32(ordinal))),
            );
            if self.interner.resolve(lowered.name) != "?" {
                self.bind_local(lowered.name, lowered.def_id);
            }
            self.parameter_ordinals
                .insert(lowered.def_id, u32::try_from(ordinal).unwrap_or(u32::MAX));
            params.push(lowered);
        }
        let cli_args = self.lower_cli_args_param(decl);
        if let Some(param) = &cli_args {
            self.bind_local(param.name, param.def_id);
        }

        self.signature_type_nesting += 1;
        let ret_ty = decl.ret.as_ref().map(|ty| {
            self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Def(def_id),
                    slot: HirTypeSlot::Return,
                },
                ty,
                false,
                true,
            )
        });
        let err_ty = decl
            .err
            .as_ref()
            .and_then(|ty| self.lower_authored_error_type(radix_hir::HirOwnerRef::Def(def_id), ty));
        self.signature_type_nesting -= 1;
        if let Some(ret_ty) = ret_ty {
            self.destructure_callable_returns.insert(def_id, ret_ty);
        }
        let modifier_locals = self.bind_modifier_locals(&decl.modifiers);

        let body = decl.body.as_ref().map(|body| self.lower_block(body));
        self.pop_scope();
        self.pop_type_params();
        self.parameter_ordinals = previous_parameter_ordinals;
        let nucleum_entry = Self::nucleum_entry_bit(&annotations, self.interner);
        let body = body.map(|body| self.prepend_modifier_locals(body, modifier_locals));
        let posture = self.resolve_callable_posture(decl.posture, &annotations, stmt.span);
        let qualifiers = callable_qualifiers_from_modifiers(&decl.modifiers);
        self.check_readonly_params(qualifiers.is_readonly, &params, &decl.params);
        if qualifiers.is_readonly {
            self.resolver.record_readonly_callable(def_id);
        }

        if let Some(marker_span) = stmt
            .annotations
            .iter()
            .chain(decl.annotations.iter())
            .find(|annotation| matches!(annotation.kind, radix_syntax::AnnotationKind::Conversion))
            .map(|annotation| annotation.span)
        {
            self.enroll_conversion_function(
                decl,
                def_id,
                &params,
                ret_ty,
                body.as_ref(),
                marker_span,
            );
        }

        let func = HirFunction {
            name: decl.name.name,
            type_params,
            params,
            cli_args,
            ret_ty,
            err_ty,
            body,
            posture,
            is_async: posture.is_async(),
            is_generator: posture.is_stream(),
            is_kernel: nucleum_entry,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: qualifiers.is_pure,
            is_readonly: qualifiers.is_readonly,
            is_static: qualifiers.is_static,
            is_arena: decl.is_arena,
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Function(Box::new(func)),
            span: stmt.span,
        })
    }

    /// Derive a directed type pair from an annotated standalone callable and enroll it.
    ///
    /// Validation order is generic-row rejection, exactly one ordinary-row parameter plus an
    /// explicit return type, syntactic mutation rejection, self-pair rejection, orphan ownership,
    /// then registry enrollment. The separate CLI parameter is not counted; parameter mode,
    /// optionality, and error/posture flags are not checked here. A missing body skips the
    /// mutation check; this does not prove that called functions are effect-free. Any failure
    /// diagnoses and returns without adding a row. Duplicate and builtin-shadow conflicts
    /// retain both spans. Enrollment uses the resolver's current scope and does not remove or
    /// rewrite the ordinary callable, whether it succeeds or fails.
    fn enroll_conversion_function(
        &mut self,
        decl: &FuncDecl,
        fn_def_id: radix_hir::DefId,
        params: &[HirParam],
        ret_ty: Option<TypeId>,
        body: Option<&HirBlock>,
        marker_span: Span,
    ) {
        if !decl.type_params.is_empty() {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ConversionGenericRow,
                Vec::new(),
                marker_span,
            );
            return;
        }
        let (Some(source_ty), Some(destination_ty)) = (
            params.first().filter(|_| params.len() == 1).map(|p| p.ty),
            ret_ty,
        ) else {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ConversionSignature,
                Vec::new(),
                marker_span,
            );
            return;
        };
        if let Some(span) = body.and_then(check_conversion_purity) {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ConversionImpureBody,
                Vec::new(),
                span,
            );
            return;
        }
        if self.types.equals(source_ty, destination_ty) {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ConversionSelfPair,
                Vec::new(),
                marker_span,
            );
            return;
        }
        if conversion_pair_is_orphan(self.resolver, self.types, source_ty, destination_ty) {
            self.error_with_args_at(
                radix_diagnostics::DiagnosticId::ConversionBothEndsForeign,
                Vec::new(),
                marker_span,
            );
            return;
        }
        let pair = crate::scope::ConversionPair::new(source_ty, destination_ty);
        if let Err(conflict) = self
            .resolver
            .register_user_conversion(pair, fn_def_id, marker_span)
        {
            let mut error = crate::passes::typecheck::convert::conversion_registry_conflict_error(
                pair, conflict,
            );
            error.kind = crate::SemanticErrorKind::LoweringError;
            self.push_semantic_error(error);
        }
    }

    /// Lower a nominal class to a struct item with fields, methods, and declared contracts.
    ///
    /// Intern the struct type even when no expression names it, so implicit receivers have a
    /// nominal type. The class generic row encloses member and implemented-contract lowering.
    /// Field defaults use compile-time initializer lowering regardless of field modifier;
    /// member trivia and authored field types are recorded on the presentation sidecar.
    /// The `annotatio` marker lowers to its target-only record, kept so source re-emission
    /// can write it back; contract collection has already consumed it. Other class annotations
    /// lower directly, without item-level authored annotation-type capture. Empty member lists remain empty HIR collections here.
    /// Fields and methods retain source order within their separate rows, not a combined
    /// interleaving; trivia ownership uses their individual definition IDs.
    ///
    /// # Errors
    ///
    /// Always returns `Some`, including after diagnostics for unsupported type-declaration
    /// bounds, unknown contract names, or member lowering failures. Unknown contracts are
    /// omitted from `implements`; contract validity and conformance wait for typechecking.
    ///
    /// # Panics
    ///
    /// Panics if a method parameter's zero-based ordinal exceeds `u32::MAX`.
    pub fn lower_gens(&mut self, stmt: &Stmt, decl: &ClassDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        // Every class method has an implicit receiver, even when no source
        // expression constructs or names the class. Record that nominal type
        // at its declaration rather than relying on a later use to intern it.
        self.types.intern(crate::Type::Struct(def_id));

        let type_params = self.lower_type_params(&decl.type_params);
        self.reject_type_declaration_bounds(&decl.type_params);

        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );
        let mut annotations = Vec::new();
        for annotation in &stmt.annotations {
            if self.annotation_ast_family_is(annotation, radix_syntax::AnnotationFamily::Annotation)
            {
                annotations.push(self.lower_annotatio_marker(annotation));
            } else {
                annotations.push(self.lower_annotation(annotation));
            }
        }

        let mut fields = Vec::new();
        let mut methods = Vec::new();
        let mut field_ordinal = 0u32;

        for member in &decl.members {
            match &member.kind {
                ClassMemberKind::Field(field) => {
                    let annotations = self.lower_annotations(&member.annotations);
                    // A field default is a compile-time initializer tree under
                    // every modifier (`sit`, `varia`, `fixum`): the one `=`
                    // surface admits `insere` and `praefixum` here as it does
                    // for a module constant.
                    let init = field
                        .init
                        .as_ref()
                        .map(|expr| self.lower_compile_time_initializer(expr));
                    let def_id = self.next_def_id();
                    let member_trivia = Self::hir_trivia(&member.leading_trivia);
                    if !member_trivia.is_empty() {
                        self.register_attachment(
                            HirTriviaOwnerKind::Member,
                            Some(HirOwnerRef::Def(def_id)),
                            member_trivia,
                        );
                    }
                    let field_ty = self.lower_authored_type(
                        radix_hir::HirTypeSite {
                            owner: HirOwnerRef::Def(def_id),
                            slot: HirTypeSlot::Field(field_ordinal),
                        },
                        &field.ty,
                        false,
                        false,
                    );
                    fields.push(HirField {
                        def_id,
                        name: field.name.name,
                        ty: field_ty,
                        modifier: field.modifier,
                        sponte: field.sponte,
                        annotations,
                        init,
                        span: member.span,
                    });
                    field_ordinal += 1;
                }
                ClassMemberKind::ConstSize { name, init } => {
                    let annotations = self.lower_annotations(&member.annotations);
                    // A checked supply is a natural literal or a forward of one
                    // of the genus's own size parameters. Any other initializer
                    // is `E1839` and records no row, leaving the contract row
                    // unsatisfied for conformance to report. The row is keyed
                    // by the genus, so it is recorded before the member-local
                    // `def_id` below shadows the owner.
                    let supply = init.as_deref().and_then(|expr| match &expr.kind {
                        radix_syntax::ExprKind::Literal(
                            radix_syntax::Literal::Int(value)
                            | radix_syntax::Literal::IntText { value, .. },
                        ) => Some(AssocSizeSupply::Literal(*value)),
                        radix_syntax::ExprKind::Ident(ident) => decl
                            .type_params
                            .iter()
                            .any(|param| {
                                param.kind == radix_syntax::GenericParamKind::Size
                                    && param.name.name == ident.name
                            })
                            .then(|| AssocSizeSupply::ParamRef(ident.name)),
                        _ => None,
                    });
                    if let (None, Some(expr)) = (&supply, init.as_deref()) {
                        let args = vec![
                            DiagnosticArg::new("size", self.interner.resolve(name.name)),
                            DiagnosticArg::new(
                                crate::error::ARG_GENUS,
                                self.interner.resolve(decl.name.name),
                            ),
                        ];
                        self.push_error(
                            radix_diagnostics::DiagnosticId::AssocSizeSupplyInvalid,
                            crate::SemanticErrorKind::LoweringError,
                            args,
                            expr.span,
                        );
                    }
                    if let Some(supply) = supply {
                        self.resolver.record_assoc_size_supply(
                            def_id,
                            AssocSizeSupplyRow {
                                name: name.name,
                                supply,
                                span: member.span,
                            },
                        );
                    }
                    // An associated size supply lowers to a `const` field of
                    // type Int: it reuses compile-time initializer checking,
                    // static-const pickup, destructure exclusion, and gives
                    // contract conformance a name-lookup target.
                    let init = init
                        .as_ref()
                        .map(|expr| self.lower_compile_time_initializer(expr));
                    let def_id = self.next_def_id();
                    self.presentation
                        .decls
                        .mark(def_id, radix_hir::HirDefMarkKind::AssociatedSize);
                    let member_trivia = Self::hir_trivia(&member.leading_trivia);
                    if !member_trivia.is_empty() {
                        self.register_attachment(
                            HirTriviaOwnerKind::Member,
                            Some(HirOwnerRef::Def(def_id)),
                            member_trivia,
                        );
                    }
                    fields.push(HirField {
                        def_id,
                        name: name.name,
                        ty: self.types.primitive(Primitive::Int),
                        modifier: Some(radix_syntax::FieldModifier::Const),
                        sponte: false,
                        annotations,
                        init,
                        span: member.span,
                    });
                    field_ordinal += 1;
                }
                ClassMemberKind::Method(method) => {
                    methods.push(self.lower_gens_method(def_id, member, method));
                }
            }
        }

        // Contract arguments may name the genus's own parameters
        // (`genus Arca<T> implet Capsa<T>`), so lower them in that scope.
        let implements = decl
            .implements
            .iter()
            .filter_map(|contract| self.lower_contract_ref(contract))
            .collect();

        self.pop_type_params();

        let struct_item = HirStruct {
            name: decl.name.name,
            type_params,
            fields,
            methods,
            implements,
        };

        self.destructure_struct_shapes.insert(
            def_id,
            super::DestructureStructShape {
                fields: struct_item
                    .fields
                    .iter()
                    .filter(|field| !field.is_static())
                    .map(|field| (field.name, field.ty))
                    .collect(),
                type_params: struct_item
                    .type_params
                    .iter()
                    .map(|param| (param.name, param.kind))
                    .collect(),
            },
        );

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Struct(struct_item),
            span: stmt.span,
        })
    }

    /// Lower one method while the enclosing class's generic scope remains active.
    ///
    /// Method generics enclose signature/body lowering. Unlike standalone functions, all
    /// parameter types lower before a fresh body scope binds their names; return/error clauses
    /// lower after that body scope is popped. `ego` names the enclosing struct only during body
    /// lowering, then the previous context is restored. The receiver field is initialized to
    /// `HirReceiver::None`; this helper does not derive a receiver mode from the body.
    ///
    /// A fresh method ID owns merged member/function trivia and any kernel-head witness.
    /// Modifier locals are materialized only when a body exists; no CLI parameter is generated.
    /// This helper neither populates a method-specific parameter-ordinal map nor injects shader
    /// locals, even if normalized annotations set shader-stage flags on the resulting function.
    /// Return/error types use signature lowering without authored-type presentation capture.
    fn lower_gens_method(
        &mut self,
        struct_def_id: DefId,
        member: &ClassMember,
        method: &FuncDecl,
    ) -> HirMethod {
        let annotations = self.lower_annotations(&member.annotations);
        let mut method_type_params = self.lower_type_params(&method.type_params);
        self.push_type_params(
            method_type_params
                .iter()
                .map(|param| (param.def_id, param.name, param.kind)),
        );
        self.lower_type_param_bounds(&mut method_type_params, &method.type_params);
        self.apply_type_param_constraints_from_annotations(&mut method_type_params, &annotations);

        let mut params = Vec::new();
        for (ordinal, param) in method.params.iter().enumerate() {
            params.push(self.lower_param(
                param,
                true,
                Some(HirTypeSlot::Parameter(crate::ordinal_u32(ordinal))),
            ));
        }

        // Keep the enclosing class's generic row active across the method signature, but limit
        // `ego` and parameter name bindings to its body. Free functions use a different scope
        // order so earlier parameters can appear in later dependent signature positions.
        self.push_scope();
        for param in &params {
            if self.interner.resolve(param.name) != "?" {
                self.bind_local(param.name, param.def_id);
            }
        }
        let prev_ego = self.current_ego_struct;
        self.current_ego_struct = Some(struct_def_id);
        let modifier_locals = self.bind_modifier_locals(&method.modifiers);
        let body = method.body.as_ref().map(|block| self.lower_block(block));
        self.pop_scope();
        self.current_ego_struct = prev_ego;
        let body = body.map(|body| self.prepend_modifier_locals(body, modifier_locals));

        let ret_ty = method.ret.as_ref().map(|ty| self.lower_signature_type(ty));
        let err_ty = method.err.as_ref().map(|ty| self.lower_signature_type(ty));
        let err_ty = self.types.inhabited_error_channel(err_ty);
        self.pop_type_params();

        let posture = self.resolve_callable_posture(method.posture, &annotations, member.span);
        let qualifiers = callable_qualifiers_from_modifiers(&method.modifiers);
        self.check_readonly_params(qualifiers.is_readonly, &params, &method.params);
        let nucleum_entry = Self::nucleum_entry_bit(&annotations, self.interner);

        let func = HirFunction {
            name: method.name.name,
            type_params: method_type_params,
            params,
            cli_args: None,
            ret_ty,
            err_ty,
            body,
            posture,
            is_async: posture.is_async(),
            is_generator: posture.is_stream(),
            is_kernel: nucleum_entry,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: qualifiers.is_pure,
            is_readonly: qualifiers.is_readonly,
            is_static: qualifiers.is_static,
            is_arena: method.is_arena,
        };

        let method_def_id = self.next_def_id();
        if qualifiers.is_readonly {
            self.resolver.record_readonly_callable(method_def_id);
        }
        // The authored kernel declaration head is presentation data; methods
        // carry it the same way free functions do.
        if method.kernel_head {
            self.presentation
                .decls
                .mark(method_def_id, radix_hir::HirDefMarkKind::KernelHead);
        }
        // `ClassMember` and the nested `FuncDecl` each own trivia; merge in
        // source order so no claimed comment is dropped.
        let mut member_trivia = Self::hir_trivia(&member.leading_trivia);
        member_trivia.extend(Self::hir_trivia(&method.leading_trivia));
        if !member_trivia.is_empty() {
            self.register_attachment(
                HirTriviaOwnerKind::Member,
                Some(HirOwnerRef::Def(method_def_id)),
                member_trivia,
            );
        }

        HirMethod {
            annotations,
            def_id: method_def_id,
            func,
            receiver: HirReceiver::None,
            span: member.span,
        }
    }

    /// Lower a plain enumeration to enum-shaped HIR with payload-free variants in source order.
    ///
    /// Discriminants and the authored enumeration form live in `presentation.ordo_enums`, not
    /// in semantic variant fields. Variant IDs prefer the resolver's parent-qualified entries;
    /// variant trivia is attached by those IDs. The generic and shared-field rows are empty.
    /// Semantic variants carry no discriminant here: consumers reconstructing the authored
    /// enumeration form need the matching presentation sidecar, not just `HirEnum`.
    ///
    /// # Errors
    ///
    /// Always returns `Some`; annotation diagnostics accumulate without discarding the item.
    /// This construction does not itself check discriminant validity or uniqueness.
    pub fn lower_ordo(&mut self, stmt: &Stmt, decl: &EnumDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        // Surface fidelity: authored `ordo` members carry discriminants the
        // union-shaped HIR drops; keep them on the presentation sidecar so
        // emission restores the authored enumeration vocabulary and values.
        let members = decl
            .members
            .iter()
            .map(|member| radix_hir::HirEnumMemberPresentation {
                def_id: self.variant_def_for(def_id, member.name.name),
                value: member.value.as_ref().map(|value| match value {
                    EnumValue::Integer(int) => radix_hir::HirEnumValuePresentation::Integer(*int),
                    EnumValue::String(text) => radix_hir::HirEnumValuePresentation::String(*text),
                }),
            })
            .collect();
        self.presentation
            .decls
            .ordo_enums
            .push(radix_hir::HirEnumPresentation { def_id, members });

        let variants = decl
            .members
            .iter()
            .map(|member| {
                let def_id = self.variant_def_for(def_id, member.name.name);
                let trivia = Self::hir_trivia(&member.leading_trivia);
                if !trivia.is_empty() {
                    self.register_attachment(
                        HirTriviaOwnerKind::Member,
                        Some(HirOwnerRef::Def(def_id)),
                        trivia,
                    );
                }
                HirVariant {
                    def_id,
                    name: member.name.name,
                    fields: Vec::new(),
                    span: member.span,
                }
            })
            .collect();

        let enum_item = HirEnum {
            name: decl.name.name,
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants,
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Enum(enum_item),
            span: stmt.span,
        })
    }

    /// Variants are parent-qualified (`parent::variant`) rather than bare scope entries.
    /// Prefer `variant_child` so the HIR identity agrees with resolution. A missing parent-map
    /// entry falls back to bare lookup through `def_id_for`, then to a synthetic ID.
    fn variant_def_for(&mut self, parent_def_id: DefId, name: Symbol) -> DefId {
        self.resolver
            .variant_child(parent_def_id, name)
            .unwrap_or_else(|| self.def_id_for(name))
    }

    /// Lower one union payload row in the enclosing enum's active generic scope.
    /// Fields retain source order and spans; the resolver's variant identity owns member trivia.
    /// An empty payload row is an ordinary nullary variant, not an error sentinel.
    fn lower_variant(&mut self, enum_def_id: DefId, variant: &Variant) -> HirVariant {
        let fields = variant
            .fields
            .iter()
            .map(|field| HirVariantField {
                name: field.name.name,
                ty: self.lower_type(&field.ty),
                span: field.span,
            })
            .collect();

        let def_id = self.variant_def_for(enum_def_id, variant.name.name);
        let trivia = Self::hir_trivia(&variant.leading_trivia);
        if !trivia.is_empty() {
            self.register_attachment(
                HirTriviaOwnerKind::Member,
                Some(HirOwnerRef::Def(def_id)),
                trivia,
            );
        }
        HirVariant {
            def_id,
            name: variant.name.name,
            fields,
            span: variant.span,
        }
    }

    /// Lower a payload-bearing union and register its shared fields for later semantic lookup.
    ///
    /// The generic row encloses both shared-field and variant type lowering. Shared fields are
    /// cloned into the resolver under the union ID and retained separately from variant payloads
    /// in HIR; neither row is expanded into the other. Source order is preserved in each row,
    /// and member trivia survives. Shared-field lookup is registered before variant types
    /// lower. This declaration contributes shape only, not conversion registry entries.
    ///
    /// # Errors
    ///
    /// Always returns `Some`; type-declaration bounds diagnose and are not installed, while
    /// annotation and field-type diagnostics accumulate with recovery types.
    pub fn lower_discretio(&mut self, stmt: &Stmt, decl: &UnionDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        let type_params = self.lower_type_params(&decl.type_params);
        self.reject_type_declaration_bounds(&decl.type_params);

        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );

        let commune = self.lower_commune_fields(def_id, decl);
        self.resolver
            .register_commune_fields(def_id, commune.clone());

        let variants = decl
            .variants
            .iter()
            .map(|variant| self.lower_variant(def_id, variant))
            .collect();

        self.pop_type_params();

        // Union declarations lower only their shape; conversion rows enroll
        // from annotated standalone functions.
        let enum_item = HirEnum {
            name: decl.name.name,
            type_params,
            commune_fields: commune
                .into_iter()
                .map(|field| HirVariantField {
                    name: field.name,
                    ty: field.ty,
                    span: field.span,
                })
                .collect(),
            variants,
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Enum(enum_item),
            span: stmt.span,
        })
    }

    /// Adapt union lowering to the dispatcher's multi-item result shape.
    /// Currently produces exactly the single union item; no companion items are synthesized.
    pub(super) fn lower_discretio_items(&mut self, stmt: &Stmt, decl: &UnionDecl) -> Vec<HirItem> {
        self.lower_discretio(stmt, decl).into_iter().collect()
    }

    /// Lower shared union fields without copying them into each variant payload.
    /// Trivia uses the union ID plus source ordinal because shared fields lack individual IDs.
    /// An ordinal outside `u32` drops only that trivia attachment, not the semantic field.
    fn lower_commune_fields(&mut self, def_id: DefId, decl: &UnionDecl) -> Vec<CommuneField> {
        decl.shared_fields
            .iter()
            .enumerate()
            .map(|(ordinal, shared)| {
                let trivia = Self::hir_trivia(&shared.leading_trivia);
                if !trivia.is_empty()
                    && let Ok(ordinal) = u32::try_from(ordinal)
                {
                    // The portable presentation schema uses a u32 ordinal;
                    // do not panic lowering when a source exceeds that range.
                    self.register_attachment(
                        HirTriviaOwnerKind::UnionSharedField { ordinal },
                        Some(HirOwnerRef::Def(def_id)),
                        trivia,
                    );
                }
                CommuneField {
                    name: shared.field.name.name,
                    ty: self.lower_type(&shared.field.ty),
                    span: shared.field.name.span,
                }
            })
            .collect()
    }

    /// Build a bodyless contract method signature with its own synthetic identity.
    /// Keep declared parameter names rather than body aliases; no parameter-local scope is
    /// pushed here. Only availability and resolved posture survive from method annotations.
    /// Missing return/error clauses stay `None`; conformance checking is not performed here.
    fn lower_interface_method(&mut self, method: &InterfaceMethod) -> HirInterfaceMethod {
        let annotations = self.lower_annotations(&method.annotations);
        let posture = self.resolve_callable_posture(method.posture, &annotations, method.span);
        let qualifiers = callable_qualifiers_from_modifiers(&method.modifiers);
        let def_id = self.next_def_id();
        let availability = self.lower_availability_from_annotations(&annotations);
        let params: Vec<_> = method
            .params
            .iter()
            .enumerate()
            .map(|(ordinal, param)| {
                self.lower_param(
                    param,
                    false,
                    Some(HirTypeSlot::Parameter(crate::ordinal_u32(ordinal))),
                )
            })
            .collect();
        self.check_readonly_params(qualifiers.is_readonly, &params, &method.params);
        self.signature_type_nesting += 1;
        let ret_ty = method.ret.as_ref().map(|ty| {
            self.lower_authored_type(
                radix_hir::HirTypeSite {
                    owner: HirOwnerRef::Def(def_id),
                    slot: HirTypeSlot::Return,
                },
                ty,
                false,
                true,
            )
        });
        let err_ty = method
            .err
            .as_ref()
            .and_then(|ty| self.lower_authored_error_type(HirOwnerRef::Def(def_id), ty));
        self.signature_type_nesting -= 1;
        HirInterfaceMethod {
            def_id,
            availability,
            name: method.name.name,
            // Interface signatures keep the declared name; aliases are binding-only.
            params,
            ret_ty,
            err_ty,
            posture,
            is_capturing: false,
            is_pure: qualifiers.is_pure,
            is_readonly: qualifiers.is_readonly,
            is_static: qualifiers.is_static,
            span: method.span,
        }
    }

    /// Lower an interface's ordered method signatures under its generic parameter scope.
    ///
    /// Methods receive fresh IDs even without bodies, allowing member trivia to refer to them.
    /// Empty generic/method rows are retained. Associated size declarations lower in source
    /// order as bodyless name rows; nothing resolves or substitutes them yet. This constructs
    /// the contract shape only; implementation conformance is checked later against analyzed
    /// types. Item annotations remain on the interface, while method annotations are projected
    /// into availability and callable posture rather than retained as full records.
    ///
    /// # Errors
    ///
    /// Always returns `Some`. Unsupported type-declaration bounds, annotation/posture conflicts,
    /// and signature-type errors record diagnostics without discarding the interface.
    ///
    /// # Panics
    ///
    /// Panics if a method parameter's zero-based ordinal exceeds `u32::MAX`.
    pub fn lower_implendum(&mut self, stmt: &Stmt, decl: &InterfaceDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        let type_params = self.lower_type_params(&decl.type_params);
        self.reject_type_declaration_bounds(&decl.type_params);

        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );

        let methods = decl
            .methods
            .iter()
            .map(|method| {
                let hir_method = self.lower_interface_method(method);
                // Interface signatures retain a definition id, even though
                // they have no body node; use it as the trivia back-reference.
                let method_trivia = Self::hir_trivia(&method.leading_trivia);
                if !method_trivia.is_empty() {
                    self.register_attachment(
                        HirTriviaOwnerKind::Member,
                        Some(HirOwnerRef::Def(hir_method.def_id)),
                        method_trivia,
                    );
                }
                hir_method
            })
            .collect();

        let sizes = decl
            .sizes
            .iter()
            .map(|size| {
                let def_id = self.next_def_id();
                let annotations = self.lower_item_annotations(def_id, &size.annotations);
                let trivia = Self::hir_trivia(&size.leading_trivia);
                if !trivia.is_empty() {
                    self.register_attachment(
                        HirTriviaOwnerKind::Member,
                        Some(HirOwnerRef::Def(def_id)),
                        trivia,
                    );
                }
                HirInterfaceSize {
                    def_id,
                    annotations,
                    name: size.name.name,
                    span: size.span,
                }
            })
            .collect();

        self.pop_type_params();

        let interface = HirInterface {
            name: decl.name.name,
            type_params,
            sizes,
            methods,
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Interface(interface),
            span: stmt.span,
        })
    }

    /// Lower an alias body with its own generic row in scope and capture its authored type form.
    /// The item retains both the alias name and semantic target type; it is not expanded into
    /// a nominal struct or enum declaration. An empty row means a non-generic alias. The target
    /// is lowered in ordinary type position, so return-slot hole restrictions are not enabled
    /// merely because this alias may later be used as a callable return type.
    ///
    /// # Errors
    ///
    /// Always returns `Some`. Type-declaration bounds diagnose rather than constrain the row;
    /// annotation and alias-body errors accumulate, with type recovery delegated to `lower_type`.
    pub fn lower_typus(&mut self, stmt: &Stmt, decl: &TypeAliasDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);
        let type_params = self.lower_type_params(&decl.type_params);
        self.reject_type_declaration_bounds(&decl.type_params);
        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );
        let ty = self.lower_authored_type(
            radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Def(def_id),
                slot: HirTypeSlot::AliasBody,
            },
            &decl.ty,
            false,
            false,
        );
        self.pop_type_params();

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name: decl.name.name,
                type_params,
                ty,
            }),
            span: stmt.span,
        })
    }

    /// Lower a relational schema heading to ordered column metadata, not runtime code.
    ///
    /// Each column retains its public name, source mapping (defaulting to that name), semantic
    /// type, nullability, and zero-based source ordinal. Nullability is true only when the
    /// lowered type is directly `Type::Option`; no additional alias expansion occurs here.
    /// Authored types are captured under the schema ID and field ordinal. Empty input yields
    /// an empty heading; schema/backend admission belongs to later consumers.
    ///
    /// # Errors
    ///
    /// Always returns `Some` unless it panics. Annotation and column-type diagnostics accumulate
    /// without discarding columns; this helper does not validate source mappings or duplicates.
    ///
    /// # Panics
    ///
    /// Panics if a column's zero-based ordinal exceeds `u32::MAX`.
    pub fn lower_schema(&mut self, stmt: &Stmt, decl: &SchemaDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        let columns = decl
            .columns
            .iter()
            .enumerate()
            .map(|(order, column)| {
                let name = column.name.name;
                let source = column
                    .source_alias
                    .as_ref()
                    .map_or(name, |ident| ident.name);
                let ordinal = crate::ordinal_u32(order);
                let ty = self.lower_authored_type(
                    radix_hir::HirTypeSite {
                        owner: radix_hir::HirOwnerRef::Def(def_id),
                        slot: HirTypeSlot::Field(ordinal),
                    },
                    &column.ty,
                    false,
                    false,
                );
                let nullable = matches!(self.types.get(ty), Type::Option(_));
                HirSchemaColumn {
                    name,
                    source,
                    ty,
                    nullable,
                    order: ordinal,
                }
            })
            .collect();

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Schema(HirSchema {
                name: decl.name.name,
                columns,
            }),
            span: stmt.span,
        })
    }

    /// Lower one `spatium` declaration while retaining space, axis, and method `DefId`s,
    /// preserving axis declaration order separately from lookup maps, and keeping domain
    /// algebra operands unexpanded.
    pub fn lower_space(&mut self, stmt: &Stmt, decl: &SpaceDecl) -> Option<HirItem> {
        let def_id = self.def_id_for(decl.name.name);
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        let type_params = self.lower_type_params(&decl.type_params);
        self.reject_type_declaration_bounds(&decl.type_params);

        self.push_type_params_with_space_kinds(
            type_params
                .iter()
                .zip(&decl.type_params)
                .map(|(param, raw)| (param.def_id, param.name, param.kind, raw.space_kind)),
        );

        self.push_scope();
        let mut value_params = Vec::with_capacity(decl.value_params.len());
        for (ordinal, param) in decl.value_params.iter().enumerate() {
            let lowered = self.lower_param(
                param,
                false,
                Some(HirTypeSlot::Parameter(crate::ordinal_u32(ordinal))),
            );
            self.bind_local(lowered.name, lowered.def_id);
            value_params.push(lowered);
        }

        let mut axes = Vec::with_capacity(decl.axes.len());
        let mut axis_lookup = handroll::FxHashMap::default();
        let mut seen_axes = handroll::FxHashSet::default();
        for (order, axis) in decl.axes.iter().enumerate() {
            let is_new_axis = seen_axes.insert(axis.name.name);
            let axis_def_id = if is_new_axis {
                self.resolver
                    .space_axis_def_id(def_id, axis.name.name)
                    .unwrap_or_else(|| self.next_def_id())
            } else {
                self.next_def_id()
            };
            let ty = self.lower_authored_type(
                HirTypeSite {
                    owner: HirOwnerRef::Def(axis_def_id),
                    slot: HirTypeSlot::Field(crate::ordinal_u32(order)),
                },
                &axis.ty,
                false,
                false,
            );
            let domain = super::expr::lower_expr(self, &axis.domain);
            let axis_annotations = self.lower_annotations(&axis.annotations);
            axis_lookup.entry(axis.name.name).or_insert(axis_def_id);
            axes.push(HirSpaceAxis {
                def_id: axis_def_id,
                name: axis.name.name,
                ty,
                domain,
                annotations: axis_annotations,
                order: crate::ordinal_u32(order),
                span: axis.span,
            });
            // Bind strictly earlier axes after lowering each axis domain so later
            // domains see earlier coordinates by DefId without shadowing outer names.
            if is_new_axis {
                self.bind_local(axis.name.name, axis_def_id);
            }
        }

        let derived = decl
            .derived
            .as_ref()
            .map(|expr| self.lower_space_expr(expr));

        let mut axis_name_set = handroll::FxHashSet::default();
        for (axis_def_id, axis_name) in self.resolver.space_axes_for_def_id(def_id) {
            axis_name_set.insert(axis_name);
            self.bind_local(axis_name, axis_def_id);
        }
        if let Some(methods) = self
            .resolver
            .space_metadata(def_id)
            .map(|meta| meta.methods.clone())
        {
            for (method_def_id, method_name) in methods {
                if !axis_name_set.contains(&method_name) {
                    self.bind_local(method_name, method_def_id);
                }
            }
        }

        let constraints = decl
            .constraints
            .iter()
            .map(|constraint| HirSpaceConstraint {
                polarity: constraint.polarity,
                annotations: self.lower_annotations(&constraint.annotations),
                predicate: super::expr::lower_expr(self, &constraint.predicate),
                span: constraint.span,
            })
            .collect();

        let mut methods = Vec::with_capacity(decl.methods.len());
        let mut method_lookup = handroll::FxHashMap::default();
        let mut seen_methods = handroll::FxHashSet::default();
        for method in &decl.methods {
            let method_def_id = if seen_methods.insert(method.name.name) {
                self.resolver
                    .space_method_def_id(def_id, method.name.name)
                    .unwrap_or_else(|| self.next_def_id())
            } else {
                self.next_def_id()
            };
            let ret_ty = self.lower_authored_type(
                HirTypeSite {
                    owner: HirOwnerRef::Def(method_def_id),
                    slot: HirTypeSlot::Return,
                },
                &method.ret,
                false,
                false,
            );
            let body = super::expr::lower_expr(self, &method.body);
            let method_annotations = self.lower_annotations(&method.annotations);
            method_lookup
                .entry(method.name.name)
                .or_insert(method_def_id);
            methods.push(HirSpaceMethod {
                def_id: method_def_id,
                name: method.name.name,
                ret_ty,
                body,
                annotations: method_annotations,
                span: method.span,
                axis_deps: Vec::new(),
            });
        }

        self.pop_scope();
        self.pop_type_params();

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Space(HirSpaceDecl {
                name: decl.name.name,
                type_params,
                witness_kinds: decl
                    .type_params
                    .iter()
                    .map(|param| param.space_kind)
                    .collect(),
                value_params,
                derived,
                axes,
                axis_lookup,
                constraints,
                methods,
                method_lookup,
            }),
            span: stmt.span,
        })
    }

    /// Lower a syntactic [`SpaceExpr`] into [`HirSpaceExpr`], preserving operator structure
    /// without expanding combinations and binding base axes inside inline refinements.
    pub(super) fn lower_space_expr(&mut self, expr: &radix_syntax::SpaceExpr) -> HirSpaceExpr {
        self.lower_space_expr_inner(expr, true)
    }

    /// Lower a syntactic [`SpaceExpr`] for `PointConstruct`, reusing validation already
    /// performed when lowering the point's `target` type.
    pub(super) fn lower_space_expr_for_point(
        &mut self,
        expr: &radix_syntax::SpaceExpr,
    ) -> HirSpaceExpr {
        self.lower_space_expr_inner(expr, false)
    }

    fn lower_space_expr_inner(
        &mut self,
        expr: &radix_syntax::SpaceExpr,
        validate_args: bool,
    ) -> HirSpaceExpr {
        let id = self.next_hir_id();
        let kind = match &expr.kind {
            radix_syntax::SpaceExprKind::Relation { left, right } => {
                self.interner.intern("left");
                self.interner.intern("right");
                HirSpaceExprKind::Relation {
                    left: Box::new(self.lower_space_expr_inner(left, validate_args)),
                    right: Box::new(self.lower_space_expr_inner(right, validate_args)),
                }
            }
            radix_syntax::SpaceExprKind::Mapping { domain, codomain } => {
                HirSpaceExprKind::Mapping {
                    domain: Box::new(self.lower_space_expr_inner(domain, validate_args)),
                    codomain: Box::new(self.lower_space_expr_inner(codomain, validate_args)),
                }
            }
            radix_syntax::SpaceExprKind::Named(path) => HirSpaceExprKind::Named {
                def_id: self.resolver.resolve_space_path_def_id(path).or_else(|| {
                    if let [ident] = path.as_slice()
                        && self.lexical_space_param_kind(ident.name)
                            == Some(radix_syntax::SpaceParamKind::Space)
                    {
                        self.lexical_type_param(ident.name).map(|(id, _)| id)
                    } else {
                        None
                    }
                }),
                path: path.iter().map(|segment| segment.name).collect(),
            },
            radix_syntax::SpaceExprKind::Paren(inner) => {
                HirSpaceExprKind::Paren(Box::new(self.lower_space_expr_inner(inner, validate_args)))
            }
            radix_syntax::SpaceExprKind::Apply { base, args } => HirSpaceExprKind::Apply {
                base: Box::new(self.lower_space_expr_inner(base, validate_args)),
                args: args
                    .0
                    .iter()
                    .map(|arg| super::expr::lower_expr(self, arg))
                    .collect(),
            },
            radix_syntax::SpaceExprKind::Binder {
                op,
                binder,
                domain,
                body,
            } => {
                let lowered_domain = Box::new(self.lower_space_expr_inner(domain, validate_args));
                self.push_scope();
                let binder_def_id = self.next_def_id();
                self.bind_local(binder.name, binder_def_id);
                let lowered_body = Box::new(self.lower_space_expr_inner(body, validate_args));
                self.pop_scope();
                HirSpaceExprKind::Binder {
                    op: *op,
                    binder_def_id,
                    binder: binder.name,
                    binder_span: binder.span,
                    domain: lowered_domain,
                    body: lowered_body,
                }
            }
            radix_syntax::SpaceExprKind::Specialize { base, args } => {
                let lowered_base = self.lower_space_expr_inner(base, validate_args);
                let mut lowered_args = match (&lowered_base.kind, validate_args) {
                    (
                        HirSpaceExprKind::Named {
                            def_id: Some(base_def),
                            ..
                        },
                        true,
                    ) => self
                        .lower_declared_applied_args(*base_def, args)
                        .unwrap_or_else(|| {
                            args.iter().map(|arg| self.lower_applied_arg(arg)).collect()
                        }),
                    _ => args.iter().map(|arg| self.lower_applied_arg(arg)).collect(),
                };
                let base_def_opt = match &lowered_base.kind {
                    HirSpaceExprKind::Named {
                        def_id: Some(base_def),
                        ..
                    } => Some(*base_def),
                    _ => None,
                };
                self.retain_space_witness_args(
                    base_def_opt,
                    args,
                    &mut lowered_args,
                    validate_args,
                );
                HirSpaceExprKind::Specialize {
                    base: Box::new(lowered_base),
                    args: lowered_args,
                }
            }
            radix_syntax::SpaceExprKind::Refine { base, refinement } => {
                let lowered_base = self.lower_space_expr_inner(base, validate_args);
                let axes = self.resolver.space_expr_axes(base);
                self.push_scope();
                for (axis_def_id, axis_name) in axes {
                    self.bind_local(axis_name, axis_def_id);
                }
                let constraints = refinement
                    .0
                    .constraints
                    .iter()
                    .map(|constraint| HirSpaceConstraint {
                        polarity: constraint.polarity,
                        annotations: self.lower_annotations(&constraint.annotations),
                        predicate: super::expr::lower_expr(self, &constraint.predicate),
                        span: constraint.span,
                    })
                    .collect();
                self.pop_scope();
                HirSpaceExprKind::Refine {
                    base: Box::new(lowered_base),
                    constraints,
                }
            }
            radix_syntax::SpaceExprKind::Binary { left, op, right } => HirSpaceExprKind::Binary {
                left: Box::new(self.lower_space_expr_inner(left, validate_args)),
                op: *op,
                right: Box::new(self.lower_space_expr_inner(right, validate_args)),
            },
        };
        HirSpaceExpr {
            id,
            kind,
            span: expr.span,
        }
    }

    // IMPORTS

    /// Preserve import metadata and the bindings collection/resolution already made visible.
    ///
    /// The import item itself gets a fresh ID; imported bindings reuse visible IDs when found
    /// and otherwise receive synthetic fallbacks. Selective members retain source order,
    /// exported names, and optional local aliases (`None` means the exported name binds locally).
    /// Kernel-glob imports instead expand a named alias into manifest namespaces and never set
    /// the selective flag. Path, visibility, and optional target spelling are carried verbatim;
    /// no package/provider loading, filesystem access, or target qualification occurs here.
    /// The caller normally uses `lower_program`, whose kernel-glob pre-scan establishes stable
    /// `(alias, module)` IDs before imports and qualified uses lower. Calling this helper alone
    /// without that setup can synthesize bindings without establishing those lookup entries.
    ///
    /// # Errors
    ///
    /// Always returns `Some`. A wildcard kernel glob diagnoses and keeps one recovery binding;
    /// a selective kernel glob diagnoses and keeps an empty item list because it cannot supply
    /// ordinary value bindings. Annotation diagnostics also accumulate in the lowerer.
    pub fn lower_importa(&mut self, stmt: &Stmt, decl: &ImportDecl) -> Option<HirItem> {
        let def_id = self.next_def_id();
        let annotations = self.lower_item_annotations(def_id, &stmt.annotations);

        // WHY: retired binding tails stay accepted for one migration window so
        // `faber format` can rewrite them; the warning names the authored form.
        // Target-native imports keep their tails: their canonical shape is a
        // separate, still-pending decision, so they never take this warning.
        if decl.target.is_none()
            && let Some(form) = retired_import_clause_form(&decl.kind, decl.clause)
        {
            self.push_error(
                radix_diagnostics::DiagnosticId::ImportBindingRetired,
                crate::SemanticErrorKind::Warning(crate::WarningKind::ImportBindingRetired),
                vec![DiagnosticArg::new("form", form)],
                retired_import_clause_span(decl),
            );
        }

        let selective = matches!(&decl.kind, ImportKind::Selective { .. })
            && self.interner.resolve(decl.path) != crate::kernel::KERNEL_GLOB_IMPORT;
        let path = self.interner.resolve(decl.path);
        let items = if path == crate::kernel::KERNEL_GLOB_IMPORT {
            match &decl.kind {
                ImportKind::Named { name, alias, .. } => {
                    let alias = alias.as_ref().map_or(name.name, |ident| ident.name);
                    crate::kernel::kernel_manifest_entries()
                        .iter()
                        .map(|entry| {
                            let module = self.interner.intern(entry.module.name());
                            let def_id = self
                                .kernel_glob_imports
                                .get(&(alias, module))
                                .copied()
                                .unwrap_or_else(|| self.next_def_id());
                            HirImportItem {
                                def_id,
                                name: module,
                                alias: Some(alias),
                            }
                        })
                        .collect()
                }
                ImportKind::Wildcard { alias } => {
                    self.error(radix_diagnostics::DiagnosticId::SemanticKernelGlobNamedAlias008);
                    vec![HirImportItem {
                        def_id: self.next_def_id(),
                        name: alias.name,
                        alias: Some(alias.name),
                    }]
                }
                // Kernel glob imports expose namespaces rather than individual
                // members. Selective imports fail closed until resolved members
                // can lower as ordinary value locals.
                ImportKind::Selective { .. } => {
                    self.error(
                        radix_diagnostics::DiagnosticId::SelectiveImportKernelGlobUnsupported,
                    );
                    vec![]
                }
            }
        } else {
            match &decl.kind {
                ImportKind::Named { name, alias, .. } => {
                    let bound_name = alias.as_ref().map_or(name.name, |ident| ident.name);
                    let item_def_id = self
                        .lookup_name(bound_name)
                        .unwrap_or_else(|| self.next_def_id());
                    vec![HirImportItem {
                        def_id: item_def_id,
                        name: name.name,
                        alias: alias.as_ref().map(|ident| ident.name),
                    }]
                }
                ImportKind::Wildcard { alias } => {
                    let item_def_id = self
                        .lookup_name(alias.name)
                        .unwrap_or_else(|| self.next_def_id());
                    vec![HirImportItem {
                        def_id: item_def_id,
                        name: alias.name,
                        alias: Some(alias.name),
                    }]
                }
                // Selective members lower as ordered value bindings. `name`
                // is the exported spelling, `alias` the caller-owned local
                // when one was spelled, and the binding identity is the
                // collect-defined local DefId.
                ImportKind::Selective { members } => members
                    .iter()
                    .map(|member| {
                        let local = member.alias.as_ref().unwrap_or(&member.name);
                        let item_def_id = self
                            .lookup_name(local.name)
                            .unwrap_or_else(|| self.next_def_id());
                        HirImportItem {
                            def_id: item_def_id,
                            name: member.name.name,
                            alias: member.alias.as_ref().map(|ident| ident.name),
                        }
                    })
                    .collect(),
            }
        };

        Some(HirItem {
            annotations,
            id: self.next_hir_id(),
            def_id,
            kind: HirItemKind::Import(HirImport {
                path: decl.path,
                visibility: decl.visibility,
                items,
                selective,
                target: decl.target.as_ref().map(|word| word.name),
            }),
            span: stmt.span,
        })
    }

    /// Recognize AST families needed before or alongside normalized annotation construction.
    /// Statement/braced names compare canonical interned spelling; the dedicated nucleus
    /// variant matches `nucleum`. Every other dedicated variant deliberately returns false.
    fn annotation_ast_family_is(
        &self,
        annotation: &radix_syntax::Annotation,
        family: radix_syntax::AnnotationFamily,
    ) -> bool {
        match &annotation.kind {
            radix_syntax::AnnotationKind::Statement(stmt) => stmt.family == Some(family),
            radix_syntax::AnnotationKind::Braced(braced) => braced.family == Some(family),
            radix_syntax::AnnotationKind::Kernel(_) => {
                family == radix_syntax::AnnotationFamily::Kernel
            }
            _ => false,
        }
    }
}

/// The retired authored import tail of an untargeted import, if it used one.
///
/// The returned `form` names the authored shape for the retirement warning's
/// `form` argument; the `sit` marker, the omitted default binding, and the
/// braced record form are canonical and return `None`.
fn retired_import_clause_form(kind: &ImportKind, clause: ImportClause) -> Option<&'static str> {
    match (clause, kind) {
        (ImportClause::Bare, ImportKind::Named { alias: Some(_), .. }) => Some("name as alias"),
        (ImportClause::Bare, ImportKind::Named { .. }) => Some("name"),
        (ImportClause::Wildcard, ImportKind::Wildcard { .. }) => Some("* as alias"),
        (ImportClause::Const, ImportKind::Selective { .. }) => Some("const"),
        _ => None,
    }
}

/// Source span of the retired binding clause itself, not the whole import.
///
/// EDGE: a `fixum` member list reports its first through last member so the
/// warning points at the selector's bindings rather than the import head.
fn retired_import_clause_span(decl: &ImportDecl) -> Span {
    match &decl.kind {
        ImportKind::Named {
            name,
            alias: Some(alias),
            ..
        } => name.span.merge(alias.span),
        ImportKind::Named { name, .. } => name.span,
        ImportKind::Wildcard { alias } => alias.span,
        ImportKind::Selective { members } => match (members.first(), members.last()) {
            (Some(first), Some(last)) => first.span.merge(last.span),
            _ => decl.span,
        },
    }
}

/// Collect named errata, options, and exit-status runtime bindings in modifier order.
/// Literal exit statuses and argument modifiers do not create modifier-local declarations.
fn modifier_bindings(
    modifiers: &[radix_syntax::FuncModifier],
) -> Vec<(radix_hir::HirFunctionModifierKind, &radix_syntax::Ident)> {
    use radix_hir::HirFunctionModifierKind as Kind;
    let mut out = Vec::new();
    for modifier in modifiers {
        match modifier {
            radix_syntax::FuncModifier::Errors(ident) => out.push((Kind::Errors, ident)),
            radix_syntax::FuncModifier::Options(ident) => out.push((Kind::Options, ident)),
            radix_syntax::FuncModifier::Exit(radix_syntax::ExitValue::Name(ident)) => {
                out.push((Kind::Exit, ident));
            }
            _ => {}
        }
    }
    out
}

/// Borrow the first command-argument modifier's binding, or `None` when absent.
/// Duplicate modifier validation is not performed here; later occurrences are ignored.
fn command_argument_binding(
    modifiers: &[radix_syntax::FuncModifier],
) -> Option<&radix_syntax::Ident> {
    modifiers.iter().find_map(|modifier| match modifier {
        radix_syntax::FuncModifier::Arguments(ident) => Some(ident),
        _ => None,
    })
}

/// Test whether both conversion endpoints are directly imported nominal definitions.
///
/// `source` and `destination` must index `types` from the same analysis as `resolver`.
/// Returns true only for direct enum/struct/interface types whose IDs the resolver marks
/// foreign. All other carriers, including aliases and applied types, count as non-foreign
/// here without recursively inspecting their contents. This is an ownership admission check,
/// not pair selection or equality; it does not mutate the registry or emit diagnostics.
///
/// # Panics
///
/// Panics if an inspected type ID is outside `types`; the destination is inspected only when
/// the source is foreign. In-range IDs from a different type table are not detected and can
/// silently classify the wrong nominal definition.
pub fn conversion_pair_is_orphan(
    resolver: &crate::Resolver,
    types: &crate::TypeTable,
    source: TypeId,
    destination: TypeId,
) -> bool {
    let foreign = |ty: TypeId| match types.get(ty) {
        Type::Enum(def_id) | Type::Struct(def_id) | Type::Interface(def_id) => {
            resolver.type_def_is_foreign(*def_id)
        }
        _ => false,
    };
    foreign(source) && foreign(destination)
}

/// Find the first syntactic mutation rejected in a conversion body, in HIR traversal order.
///
/// Mutable local declarations, increment/decrement statements, ordinary assignments, and
/// conversion-directed assignments fail wherever the shared visitor reaches them. `None`
/// means none of those shapes was found, not proof of effect-free calls or runtime purity.
/// The tree is read-only and no diagnostics are emitted until the enrollment caller reports it.
fn check_conversion_purity(block: &HirBlock) -> Option<Span> {
    let mut gate = ConversionPurityGate { impure: None };
    gate.visit_block(block);
    gate.impure
}

/// Reuse shared HIR walkers so nested control flow and expression children get the same check.
/// Retaining only the first span makes the reported failure independent of later mutations.
struct ConversionPurityGate {
    /// First rejected node; `None` until traversal encounters a syntactic mutation.
    impure: Option<Span>,
}

impl HirVisitor for ConversionPurityGate {
    /// Stop after the first rejection; otherwise inspect statement-only mutation shapes before
    /// delegating to the shared walker for initializers and nested expression children.
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if self.impure.is_some() {
            return;
        }
        match &stmt.kind {
            HirStatementKind::Local(local) if local.mutable => self.impure = Some(stmt.span),
            HirStatementKind::Local(local) => {
                // WHY: An immutable `let T x ↤ source [⊥ recovery]` (or `↞`) initializes
                // a fresh read-only local rather than mutating an existing binding; check
                // only its source and recovery expressions for purity.
                if let Some(init) = &local.init {
                    match &init.kind {
                        HirExpressionKind::ConversionAssign {
                            target,
                            source,
                            recovery,
                            ..
                        } if matches!(
                            target.kind,
                            HirExpressionKind::Path(def_id) if def_id == local.def_id
                        ) =>
                        {
                            self.visit_expr(source);
                            if let Some(recovery) = recovery {
                                self.visit_expr(recovery);
                            }
                        }
                        HirExpressionKind::ShapedConversionAssign(assign)
                            if matches!(
                                assign.target.kind,
                                HirExpressionKind::Path(def_id) if def_id == local.def_id
                            ) =>
                        {
                            self.visit_expr(&assign.source);
                            if let Some(recovery) = &assign.recovery {
                                self.visit_expr(recovery);
                            }
                        }
                        _ => self.visit_expr(init),
                    }
                }
            }
            HirStatementKind::IncDec(_) => self.impure = Some(stmt.span),
            _ => walk_stmt(self, stmt),
        }
    }

    /// Reject assignment expressions before descent, preserving their outer diagnostic span.
    /// Other expressions, including calls, are traversed but not classified by their effects.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.impure.is_some() {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Assign(..)
            | HirExpressionKind::ConversionAssign { .. }
            | HirExpressionKind::ShapedConversionAssign(_) => {
                self.impure = Some(expr.span);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Extract authored callable qualifiers from parsed function modifiers.
#[doc(hidden)]
pub fn callable_qualifiers_from_modifiers(
    modifiers: &[radix_syntax::FuncModifier],
) -> crate::scope::CallableQualifiers {
    let mut qualifiers = crate::scope::CallableQualifiers::default();
    for modifier in modifiers {
        match modifier {
            radix_syntax::FuncModifier::Pure => qualifiers.is_pure = true,
            radix_syntax::FuncModifier::Unchanged => qualifiers.is_readonly = true,
            radix_syntax::FuncModifier::Static => qualifiers.is_static = true,
            _ => {}
        }
    }
    qualifiers
}
