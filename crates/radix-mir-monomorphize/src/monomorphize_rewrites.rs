use super::*;

impl<'a, 'lowerer, 'unit> MonomorphizationState<'a, 'lowerer, 'unit> {
    /// Patch positional call records after inference releases function borrows.
    /// Missing locations or changed statement kinds are silently ignored. This
    /// also leaves cursor-stream intrinsics unchanged: their generator remains
    /// definition-addressed even though discovery has created its instance.
    pub(super) fn apply_rewrites(&mut self, mut rewrites: Vec<Rewrite>) {
        rewrites.sort_by_key(|r| {
            (
                r.function.0,
                r.block_index,
                match r.location {
                    CallLocation::Statement(i) => i,
                    CallLocation::Terminator => usize::MAX,
                },
            )
        });
        for rewrite in rewrites.into_iter().rev() {
            let int_ty = MirType::semantic(self.lowerer.types.primitive(Primitive::Int));
            let Some(function) = self
                .function_index
                .function_mut(&mut self.lowerer.functions, rewrite.function)
            else {
                continue;
            };
            let mut prefix = Vec::new();
            let mut operands = Vec::new();
            for carrier in rewrite.shape_carriers {
                match carrier {
                    CarrierOperand::Direct(operand) => operands.push(operand),
                    CarrierOperand::Axis { tensor, axis } => {
                        let next = function
                            .temps
                            .iter()
                            .map(|t| t.id.0)
                            .max()
                            .map_or(0, |n| n + 1);
                        let integer = MirTempId(next);
                        function.temps.push(MirTemp {
                            id: integer,
                            ty: int_ty,
                            span: rewrite.span,
                        });
                        prefix.push(MirStatement {
                            span: rewrite.span,
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::temp(integer)),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TensorShapeSize(
                                        MirShapeExpr::TensorAxis { argument: 0, axis },
                                    ),
                                    args: vec![tensor],
                                    return_ty: int_ty,
                                },
                            },
                        });
                        operands.push(MirOperand::Temp(integer));
                    }
                }
            }
            let Some(block) = function.blocks.get_mut(rewrite.block_index) else {
                continue;
            };
            let insertion = match rewrite.location {
                CallLocation::Statement(index) => {
                    if let Some(MirStatement {
                        kind: MirStatementKind::Call { callee, args, .. },
                        ..
                    }) = block.statements.get_mut(index)
                    {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(operands);
                    }
                    index
                }
                CallLocation::Terminator => {
                    if let MirTerminatorKind::TryCall { callee, args, .. } =
                        &mut block.terminator.kind
                    {
                        *callee = MirCallee::Function(rewrite.target);
                        args.extend(operands);
                    }
                    block.statements.len()
                }
            };
            block.statements.splice(insertion..insertion, prefix);
        }
    }

    /// Retain only templates transitively named by kept definition calls.
    /// All non-template functions survive. This compacts the function vector,
    /// so the positional function index must not be used afterward.
    pub(super) fn remove_templates(&mut self) {
        let mut template_ids = self
            .templates
            .templates
            .values()
            .map(|function| function.id)
            .collect::<FxHashSet<_>>();
        template_ids.extend(self.templates.prelaunch_templates.keys().copied());
        // A call site whose caller is param-polymorphic keeps the template's
        // source `DefId` (see `seed_worklist`), and the runner resolves a
        // `Definition` callee through that index. Dropping a still-referenced
        // template would leave the call with no function to run, so those are
        // retained. A concrete instance of the same source is appended after
        // its template, so the `DefId` index still prefers the concrete one.
        let retained_sources = self.referenced_template_sources(&template_ids);
        let retained_prelaunch_ids: FxHashSet<MirFunctionId> = retained_sources
            .iter()
            .filter_map(|source| self.templates.templates.get(source))
            .filter_map(|template| self.lowerer.device_function_metadata.get(&template.id))
            .filter_map(|metadata| metadata.prelaunch)
            .collect();
        self.lowerer.functions.retain(|function| {
            !template_ids.contains(&function.id)
                || function
                    .source
                    .is_some_and(|source| retained_sources.contains(&source))
                || retained_prelaunch_ids.contains(&function.id)
        });
    }

    /// Source defs of templates that a kept function still names. Non-template
    /// functions seed the set and a retained template contributes its own
    /// callees, so a helper-to-helper chain survives as a chain.
    pub(super) fn referenced_template_sources(
        &self,
        template_ids: &FxHashSet<MirFunctionId>,
    ) -> FxHashSet<DefId> {
        let mut retained_sources = FxHashSet::default();
        let mut pending: Vec<&MirFunction> = self
            .lowerer
            .functions
            .iter()
            .filter(|function| !template_ids.contains(&function.id))
            .collect();
        let mut scanned = 0;
        while let Some(function) = pending.get(scanned) {
            let sources = definition_callee_sources(function);
            scanned += 1;
            for source in sources {
                if !self.templates.templates.contains_key(&source)
                    || !retained_sources.insert(source)
                {
                    continue;
                }
                if let Some(function) = self
                    .lowerer
                    .functions
                    .iter()
                    .find(|candidate| candidate.source == Some(source))
                {
                    pending.push(function);
                }
            }
        }
        retained_sources
    }

    /// Recover a call operand's witness type from the captured scope or constant
    /// representation. Unknown storage/value/function IDs append an error and
    /// return `None`; place projections can also be unsupported here.
    pub(super) fn operand_ty(
        &mut self,
        operand: &MirOperand,
        scope: &FunctionTypeScope,
        span: Span,
    ) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_ty(place, scope, span),
            MirOperand::Temp(id) => scope.temps.get(id).copied().or_else(|| {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("undefined temp t{}", id.0),
                ));
                None
            }),
            MirOperand::Value(id) => scope.values.get(id).copied().or_else(|| {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("undefined value v{}", id.0),
                ));
                None
            }),
            MirOperand::Constant(constant) => self.constant_ty(constant, span),
        }
    }

    /// Follow projections from a declared local/temp type. `None` always follows
    /// a missing-base or projection diagnostic; this lookup does not infer a
    /// replacement type from a call's expected signature.
    pub(super) fn place_ty(
        &mut self,
        place: &MirPlace,
        scope: &FunctionTypeScope,
        span: Span,
    ) -> Option<MirType> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => scope.locals.get(&id).copied().or_else(|| {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("undefined local l{}", id.0),
                ));
                None
            }),
            MirPlaceBase::Temp(id) => scope.temps.get(&id).copied().or_else(|| {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    format!("undefined temp t{}", id.0),
                ));
                None
            }),
        }?;
        for projection in &place.projections {
            ty = self.projection_ty(ty, projection, span)?;
        }
        Some(ty)
    }

    /// Compute the supported projection's result type for witness inference.
    /// Shared cells keep the base type; tuple index projections resolve via
    /// `tuple_index_projection`, and non-tuple index operations use the common
    /// MIR type helper. Variant/capture/vector/matrix projections fail with
    /// explicit diagnostics rather than approximating an element or field type.
    pub(super) fn projection_ty(
        &mut self,
        base_ty: MirType,
        projection: &MirProjection,
        span: Span,
    ) -> Option<MirType> {
        match projection {
            MirProjection::Field(field) => self.field_projection_ty(base_ty, *field, span),
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                let result =
                    match radix_mir::ty::tuple_index_projection(operand, base_ty, self.types()) {
                        Ok(Some((_, ty))) => Ok(ty),
                        Ok(None) => index_projection_result_ty(base_ty, self.types()),
                        Err(err) => Err(err),
                    };
                result
                    .map_err(|err| {
                        self.lowerer
                            .errors
                            .push(MirError::validation(span, err.to_string()));
                    })
                    .ok()
            }
            MirProjection::VariantField { .. } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through variant-field projections is unsupported",
                ));
                None
            }
            MirProjection::ClosureCapture {
                environment,
                source,
            } => self
                .lowerer
                .closure_environments
                .iter()
                .find(|descriptor| descriptor.id == *environment)
                .and_then(|descriptor| {
                    descriptor
                        .captures
                        .iter()
                        .find(|capture| capture.source == *source)
                })
                .map(|capture| capture.ty)
                .or_else(|| {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization closure capture is missing its environment type",
                    ));
                    None
                }),
            MirProjection::SharedCell => Some(base_ty),
            MirProjection::VectorLane(_) => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through vector-lane projections is unsupported",
                ));
                None
            }
            MirProjection::MatrixCell { .. } => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization through matrix-cell projections is unsupported",
                ));
                None
            }
            MirProjection::ComplexPart(_) => self
                .types()
                .complex_component(base_ty.semantic_id())
                .map(MirType::semantic),
        }
    }

    /// Read retained struct-field metadata, following aliases and substituting
    /// applied type and size arguments. Unknown fields and non-struct bases are
    /// diagnosed; references are not implicitly normalized by this lookup.
    ///
    /// WHY: structural records are a deliberate non-goal in this witness
    /// lookup. Validation accepts record field projection, so record reads in
    /// ordinary code lower and run; only generic-call witness inference refuses
    /// them. No source in the tree projects a record field at a generic-call
    /// witness — the simulations' tensor-bearing aggregates are nominal
    /// classes — so a `Type::Record` arm needs a reproducing source first
    /// (pinned by `record_field_at_generic_call_witness_fails_closed`).
    pub(super) fn field_projection_ty(
        &mut self,
        base_ty: MirType,
        field: Symbol,
        span: Span,
    ) -> Option<MirType> {
        match self.types().get(base_ty.semantic_id()) {
            Type::Struct(def_id) => self
                .field_types
                .struct_fields
                .get(def_id)
                .and_then(|fields| fields.get(&field))
                .copied()
                .or_else(|| {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        format!("unknown struct field symbol #{}", field.0),
                    ));
                    None
                }),
            Type::Applied(base, args) => {
                let Type::Struct(def_id) = self.types().get(*base) else {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field base is not a struct",
                    ));
                    return None;
                };
                let Some(params) = self.lowerer.struct_type_params.get(def_id) else {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field is missing parameters",
                    ));
                    return None;
                };
                if params.len() != args.len() {
                    self.lowerer.errors.push(MirError::validation(
                        span,
                        "generic monomorphization applied field argument count mismatch",
                    ));
                    return None;
                }
                let mut type_bindings = MirGenericBindings::default();
                let mut shape_bindings = MirShapeBindings::default();
                for (param, arg) in params.iter().zip(args) {
                    match arg {
                        radix_types::AppliedArg::Type(ty) => {
                            type_bindings.insert(*param, MirType::semantic(*ty));
                        }
                        radix_types::AppliedArg::Size(index) => {
                            shape_bindings.insert(*param, *index);
                        }
                        radix_types::AppliedArg::Policy(_) => {}
                    }
                }
                let raw_ty = self.field_projection_ty(MirType::semantic(*base), field, span)?;
                instantiate_existing_generic_type_with_index(
                    self.types(),
                    raw_ty,
                    &type_bindings,
                    &shape_bindings,
                    span,
                    &self.field_types.type_index,
                )
                .map_err(|error| {
                    self.lowerer
                        .errors
                        .push(MirError::validation(error.span, error.message));
                })
                .ok()
            }
            Type::Alias(_, target) => {
                self.field_projection_ty(MirType::semantic(*target), field, span)
            }
            _ => {
                self.lowerer.errors.push(MirError::validation(
                    span,
                    "generic monomorphization field projection base is not a struct",
                ));
                None
            }
        }
    }

    /// Recover the witness convention used for untyped constants. Unsigned and
    /// unbounded integers prefer existing analyzed widths, falling back to
    /// `numerus`; shape-size constants use `fractus`. Function constants currently
    /// contribute the target's return type, not a reconstructed function type.
    /// An unknown function ID appends an error and returns `None`.
    pub(super) fn constant_ty(&mut self, constant: &MirConstant, span: Span) -> Option<MirType> {
        let primitive = match constant {
            MirConstant::Int(_) => Primitive::Int,
            MirConstant::UInt(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Int, radix_semantic_core::NumericWidth::U64)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Int)),
                ));
            }
            // An exact bignum constant is the unbounded integer.
            MirConstant::Magnus(_) => {
                return Some(MirType::semantic(
                    self.lowerer
                        .unit
                        .types
                        .find_sized_numeric(Primitive::Int, radix_semantic_core::NumericWidth::Inf)
                        .unwrap_or_else(|| self.lowerer.types.primitive(Primitive::Int)),
                ));
            }
            MirConstant::Rational { .. } => {
                return self
                    .lowerer
                    .unit
                    .types
                    .find_interned(&radix_types::Type::Rational)
                    .map(MirType::semantic);
            }
            MirConstant::Decimal { bits, scale, .. } => {
                let width = radix_semantic_core::NumericWidth::decimal_bits(*bits, *scale)?;
                return self
                    .lowerer
                    .unit
                    .types
                    .find_sized_numeric(Primitive::Int, width)
                    .or_else(|| {
                        (width == radix_semantic_core::NumericWidth::D64)
                            .then(|| {
                                self.lowerer.unit.types.find_interned(
                                    &radix_types::Type::Primitive(Primitive::Decimal),
                                )
                            })
                            .flatten()
                    })
                    .map(MirType::semantic);
            }
            MirConstant::Bool(_) => Primitive::Bool,
            MirConstant::Unit => Primitive::Void,
            MirConstant::String(_) => Primitive::String,
            MirConstant::Ascii(_) => Primitive::Ascii,
            MirConstant::Nil => Primitive::None,
            MirConstant::Bytes(_) => Primitive::Bytes,
            MirConstant::Regex { .. } => Primitive::Regex,
            MirConstant::Function(id) => {
                return self
                    .function_index
                    .function(&self.lowerer.functions, *id)
                    .map(|function| function.return_ty)
                    .or_else(|| {
                        self.lowerer.errors.push(MirError::validation(
                            span,
                            format!("unknown function f{}", id.0),
                        ));
                        None
                    });
            }
            // A shape-size scalar is a float-sized compile-time value.
            MirConstant::Float(_) | MirConstant::ShapeSize { .. } => Primitive::Float,
        };
        Some(MirType::semantic(self.lowerer.types.primitive(primitive)))
    }

    /// Test original-template identity, not source identity: clones retain the
    /// same source definition but must still be eligible for worklist scanning.
    pub(super) fn is_template_function(&self, function: &MirFunction) -> bool {
        self.templates
            .templates
            .values()
            .any(|template| template.id == function.id)
    }

    /// Borrow the lowering arena read-only throughout discovery; new semantic
    /// types are reserved for the later mutable finalization pass.
    pub(super) fn types(&self) -> &TypeTable {
        self.lowerer.types
    }

    /// Render an inference diagnostic using the matching resolver and interner;
    /// definitions without symbols receive a numeric `def` fallback name.
    pub(super) fn format_ty(&self, ty: MirType) -> String {
        radix_semantic_core::format_faber_type(
            ty.semantic_id(),
            self.types(),
            self.lowerer.interner,
            &|def_id| {
                self.lowerer.unit.resolver.get_symbol(def_id).map_or_else(
                    || format!("def{}", def_id.0),
                    |symbol| self.lowerer.interner.resolve(symbol.name).to_owned(),
                )
            },
        )
    }
}
