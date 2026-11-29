//! Resource scopes: recording resource locals and temps, releasing scopes on exit and
//! in handlers, and which types bear resources.

use super::{
    DefId, FunctionBuilder, FxHashSet, HandlerContext, MirGenericBindings, MirIntrinsic, MirOperand, MirPlace,
    MirTempId, MirType, Primitive, ResourceScope, Span, Symbol, Type, TypeId, instantiate_existing_generic_type,
};

impl FunctionBuilder<'_> {
    /// Open the lexical resource scope of one HIR block.
    pub(super) fn begin_resource_scope(&mut self) {
        self.resource_scopes.push(ResourceScope::default());
    }

    /// Current lexical resource-scope depth. Handler and loop-control edges rebalance to the depth
    /// they captured on entry.
    pub(super) fn resource_scope_depth(&self) -> usize {
        self.resource_scopes.len()
    }

    /// Record owned-resource locals in the innermost lexical scope and active handler, avoiding
    /// duplicate release records.
    pub(super) fn record_resource_local(&mut self, def_id: DefId) {
        let Some((ty, local)) = self
            .bindings
            .get(&def_id)
            .map(|binding| (binding.ty, binding.local))
        else {
            return;
        };
        if !self.mir_type_bears_resource(ty) {
            return;
        }
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.locals.contains(&local)
        {
            scope.locals.push(local);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_locals.contains(&local)
        {
            handler.resource_locals.push(local);
        }
    }

    /// Record resource-bearing temps with lexical and error cleanup owners at allocation time.
    pub(super) fn record_resource_temp(&mut self, temp: MirTempId, ty: MirType) {
        if !self.mir_type_bears_resource(ty) {
            return;
        }
        if let Some(scope) = self.resource_scopes.last_mut()
            && !scope.temps.contains(&temp)
        {
            scope.temps.push(temp);
        }
        if let Some(handler) = self.handlers.last_mut()
            && !handler.resource_temps.contains(&temp)
        {
            handler.resource_temps.push(temp);
        }
    }

    /// Release exited scopes deeper than `depth`, innermost first, for nonlocal control edges.
    pub(super) fn release_inner_resource_scopes(&mut self, depth: usize, span: Span) {
        while self.resource_scopes.len() > depth {
            let Some(scope) = self.resource_scopes.pop() else {
                break;
            };
            self.emit_scope_release(&scope, span);
        }
    }

    /// Emit releases for scopes exited by an alternate edge while preserving the builder's normal
    /// path stack. Trap error blocks are separate CFG paths, so they must not pop lexical state.
    pub(super) fn emit_inner_resource_scope_releases(&mut self, depth: usize, span: Span) {
        let scopes = self
            .resource_scopes
            .get(depth..)
            .unwrap_or_default()
            .to_vec();
        for scope in scopes.iter().rev() {
            self.emit_scope_release(scope, span);
        }
    }

    /// Rebalance the scope stack to `depth` without emitting releases: the handler's own records
    /// already cover these resources on the catch edge.
    pub(super) fn drop_inner_resource_scopes(&mut self, depth: usize) {
        while self.resource_scopes.len() > depth {
            self.resource_scopes.pop();
        }
    }

    /// Emit releases only on an open frontier: temps first, then locals, reversing allocation order
    /// within each group. Sealed exits use their own cleanup or frame teardown.
    pub(super) fn emit_scope_release(&mut self, scope: &ResourceScope, span: Span) {
        if !self.current_is_open() {
            return;
        }
        let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
        for temp in scope.temps.iter().rev() {
            self.runtime_call_to_place(
                None,
                MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                vec![MirOperand::Temp(*temp)],
                vacuum,
                span,
            );
        }
        for local in scope.locals.iter().rev() {
            self.runtime_call_to_place(
                None,
                MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                vec![MirOperand::Place(MirPlace::local(*local))],
                vacuum,
                span,
            );
        }
    }

    /// Release handler temps/locals before catch reads the error, then discard scope records
    /// without a second release.
    pub(super) fn release_handler_resources(&mut self, handler: &HandlerContext, resource_depth: usize, span: Span) {
        if self.current_is_open() {
            let vacuum = MirType::semantic(self.types.primitive(Primitive::Vacuum));
            for temp in handler.resource_temps.iter().rev() {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                    vec![MirOperand::Temp(*temp)],
                    vacuum,
                    span,
                );
            }
            for local in handler.resource_locals.iter().rev() {
                self.runtime_call_to_place(
                    None,
                    MirIntrinsic::Sermo(radix_mir::MirSermoOp::ReleaseStorage),
                    vec![MirOperand::Place(MirPlace::local(*local))],
                    vacuum,
                    span,
                );
            }
        }
        self.drop_inner_resource_scopes(resource_depth);
    }

    /// Whether a storage type may contain a resource needing lexical cleanup. Per-body memoization
    /// reuses classifications for repeated locals/temps and shared type subgraphs; the separate DFS
    /// set terminates recursive nominal walks.
    pub(super) fn mir_type_bears_resource(&mut self, ty: MirType) -> bool {
        let mut visiting = std::mem::take(&mut self.resource_type_visiting);
        let bears = self.type_id_bears_resource(ty.semantic_id(), &mut visiting);
        visiting.clear();
        self.resource_type_visiting = visiting;
        bears
    }

    /// Recursively classify owned fields/containers and applied nominal fields. A cycle or
    /// unresolved generic field fails open: an unnecessary release is a runtime no-op, while
    /// returning false could leak a resource hidden behind incomplete metadata.
    pub(super) fn type_id_bears_resource(&mut self, ty: TypeId, visiting: &mut FxHashSet<TypeId>) -> bool {
        if let Some(bears) = self.resource_type_cache.get(&ty) {
            return *bears;
        }
        // Recursive nominal cycles are conservatively resource-bearing. This also makes the answer
        // independent of which member of a recursive component was queried first.
        if !visiting.insert(ty) {
            return true;
        }

        let kind = self.types.get(ty).clone();
        let bears = match kind {
            Type::Alias(_, target) => self.type_id_bears_resource(target, visiting),
            Type::Struct(def) => {
                if self.is_native_resource_def(def) {
                    true
                } else if let Some(fields) = self.context.struct_field_types.get(&def) {
                    let fields = fields.values().copied().collect();
                    self.resource_fields_bear_resource(fields, None, &[], visiting)
                } else {
                    true
                }
            }
            Type::Enum(def) => match self.context.enum_variants.get(&def).cloned() {
                Some(variants) => match self.enum_storage_field_types(&variants) {
                    Some(fields) => self.resource_fields_bear_resource(fields, None, &[], visiting),
                    None => true,
                },
                None => true,
            },
            Type::Applied(base, args) => {
                let nominal = match self.normalized_type(base).clone() {
                    Type::Struct(def) if self.is_native_resource_def(def) => true,
                    Type::Struct(def) => {
                        let fields = self
                            .context
                            .struct_field_types
                            .get(&def)
                            .map(|fields| fields.values().copied().collect());
                        match fields {
                            Some(fields) => self.resource_fields_bear_resource(
                                fields,
                                self.context.struct_type_params.get(&def).cloned(),
                                &args,
                                visiting,
                            ),
                            None => true,
                        }
                    }
                    Type::Enum(def) => {
                        let variants = self.context.enum_variants.get(&def).cloned();
                        match variants {
                            Some(variants) => match self.enum_storage_field_types(&variants) {
                                Some(fields) => self.resource_fields_bear_resource(
                                    fields,
                                    self.context.enum_type_params.get(&def).cloned(),
                                    &args,
                                    visiting,
                                ),
                                None => true,
                            },
                            None => true,
                        }
                    }
                    Type::Interface(_) => true,
                    _ => false,
                };
                nominal
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(arg) => self.type_id_bears_resource(*arg, visiting),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Via(_) => false,
                    })
            }
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. }
            | Type::Set(element)
            | Type::Option(element)
            | Type::Cursor(element)
            | Type::Promissum(element)
            | Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparsa(element, _) => self.type_id_bears_resource(element, visiting),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.type_id_bears_resource(key, visiting) || self.type_id_bears_resource(value, visiting)
            }
            Type::PromissumFailable(value, alternate) | Type::AsyncCursor(value, alternate) => {
                self.type_id_bears_resource(value, visiting) || self.type_id_bears_resource(alternate, visiting)
            }
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => members
                .into_iter()
                .any(|member| self.type_id_bears_resource(member, visiting)),
            Type::Record(fields) => fields
                .into_values()
                .any(|field| self.type_id_bears_resource(field, visiting)),
            // Numeric-constrained generic parameters (`float F`, `signed I`, `unsigned U`) are
            // always scalar primitives, never resource-bearing aggregates.
            Type::Param(sym) if self.numeric_params.contains_key(&sym) => false,
            // Generic parameters, opaque interfaces, and unresolved recovery types may carry a
            // resource at runtime; prefer a harmless extra release to a hidden resource leak.
            Type::Param(_)
            | Type::Interface(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => true,
            _ => false,
        };

        visiting.remove(&ty);
        self.resource_type_cache.insert(ty, bears);
        bears
    }

    /// Collect all enum payload types, failing open if a declared field lacks its type metadata.
    pub(super) fn enum_storage_field_types(&self, variants: &[DefId]) -> Option<Vec<MirType>> {
        let mut fields = Vec::new();
        for variant in variants {
            let names = self.context.variant_fields.get(variant)?;
            for name in names {
                fields.push(*self.context.variant_field_tys.get(variant)?.get(name)?);
            }
        }
        Some(fields)
    }

    /// Classify field storage after applying a nominal's type arguments. Missing bindings or
    /// failed substitution are conservative rather than silently classifying a generic field false.
    pub(super) fn resource_fields_bear_resource(
        &mut self,
        fields: Vec<MirType>,
        params: Option<Vec<Symbol>>,
        args: &[radix_types::AppliedArg],
        visiting: &mut FxHashSet<TypeId>,
    ) -> bool {
        let bindings = match params {
            Some(params) if params.len() == args.len() => {
                let mut bindings = MirGenericBindings::default();
                for (param, arg) in params.into_iter().zip(args) {
                    if let radix_types::AppliedArg::Type(arg) = arg {
                        bindings.insert(param, MirType::semantic(*arg));
                    }
                }
                Some(bindings)
            }
            None if args.is_empty() => Some(MirGenericBindings::default()),
            _ => None,
        };

        fields.into_iter().any(|field| {
            let Some(bindings) = bindings.as_ref() else {
                return true;
            };
            let Ok(instantiated) = instantiate_existing_generic_type(self.types, field, bindings, Span::default())
            else {
                return true;
            };
            self.type_id_bears_resource(instantiated.semantic_id(), visiting)
        })
    }

    /// Recognize the analyzed native conversation/ownership definitions, never their spellings.
    /// Missing definitions match nothing.
    pub(super) fn is_native_resource_def(&self, def: DefId) -> bool {
        Some(def) == self.context.sermo_def || Some(def) == self.context.meus_def || Some(def) == self.context.tuus_def
    }
}
