//! Call-local inverse inference for associated tensor extents.
use super::*;
use crate::IndexId;

pub(super) struct ProjectionEvidence {
    base: Symbol,
    member: Symbol,
    argument: usize,
    axis: usize,
    observed: Option<IndexId>,
    hole: IndexId,
}

impl TypeChecker<'_> {
    // Only compare closed types: symbolic sizes and unresolved types are not evidence.
    fn projection_rigid_type(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Primitive(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::PolicyFloat(_, _)
            | Type::SizedInstant(_) => true,
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Option(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner) => self.projection_rigid_type(*inner),
            Type::Tensor(inner, shape)
            | Type::Vector(inner, shape)
            | Type::Matrix(inner, shape)
            | Type::Sparse(inner, shape)
            | Type::Range(inner, shape) => {
                self.projection_rigid_type(*inner) && self.projection_rigid_index(*shape)
            }
            Type::Map(key, value)
            | Type::Ledger(key, value)
            | Type::PromiseFailable(key, value)
            | Type::AsyncCursor(key, value) => {
                self.projection_rigid_type(*key) && self.projection_rigid_type(*value)
            }
            Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
                items.iter().all(|item| self.projection_rigid_type(*item))
            }
            Type::Applied(base, args) => {
                self.projection_rigid_type(*base)
                    && args.iter().all(|arg| match arg {
                        radix_types::AppliedArg::Type(ty) => self.projection_rigid_type(*ty),
                        radix_types::AppliedArg::Size(index) => self.projection_rigid_index(*index),
                        radix_types::AppliedArg::Policy(_) => false,
                    })
            }
            _ => false,
        }
    }

    fn projection_rigid_index(&self, index: IndexId) -> bool {
        match self.types.get_index(index) {
            IndexExpr::Literal(_) => true,
            IndexExpr::Tuple(items) => items.iter().all(|item| self.projection_rigid_index(*item)),
            _ => false,
        }
    }

    pub(super) fn prepare_projection_inference(
        &mut self,
        sig: &mut FuncSig,
        declared: &[TypeId],
        vars: &FxHashMap<Symbol, TypeId>,
    ) -> Vec<ProjectionEvidence> {
        let mut evidence = Vec::new();
        for (argument, (param, original)) in sig.params.iter_mut().zip(declared).enumerate() {
            let original = self
                .types
                .peel_access_marker(self.resolve_inferred_type(*original))
                .1;
            let (marker, current) = self
                .types
                .peel_access_marker(self.resolve_inferred_type(param.ty));
            let original = self.normalize_applied_alias(original);
            let current = self.normalize_applied_alias(current);
            let original = self.peel_nominal_aliases(original);
            let current = self.peel_nominal_aliases(current);
            let (Type::Tensor(_, old_shape), Type::Tensor(element, shape)) = (
                self.types.get(original).clone(),
                self.types.get(current).clone(),
            ) else {
                continue;
            };
            let (IndexExpr::Tuple(old_dims), IndexExpr::Tuple(mut dims)) = (
                self.types.get_index(old_shape).clone(),
                self.types.get_index(shape).clone(),
            ) else {
                continue;
            };
            if old_dims.len() != dims.len() {
                continue;
            }
            let mut changed = false;
            for (axis, (old, dim)) in old_dims.into_iter().zip(&mut dims).enumerate() {
                let IndexExpr::Param(symbol) = *self.types.get_index(old) else {
                    continue;
                };
                let Some(interner) = self.interner else {
                    continue;
                };
                let Some((base, member)) = radix_types::parse_assoc_size(interner.resolve(symbol))
                else {
                    continue;
                };
                let (Some(base), Some(member)) = (interner.lookup(base), interner.lookup(member))
                else {
                    continue;
                };
                let Some(var) = vars.get(&base) else { continue };
                if !self.is_infer(self.resolve_inferred_type(*var)) {
                    continue;
                }
                let eligible = sig.type_params.iter().any(|p| {
                    if p.name != base {
                        return false;
                    }
                    let radix_types::TypeParamConstraint::Implements(bounds) = &p.constraint else {
                        return false;
                    };
                    bounds.iter().any(|bound| {
                        self.contracts
                            .interface_sizes
                            .get(&bound.contract)
                            .map(Vec::as_slice)
                            .or_else(|| self.resolver.imported_contract_sizes(bound.contract))
                            .is_some_and(|sizes| sizes.contains(&member))
                    })
                });
                if !eligible {
                    continue;
                }
                let hole = self.fresh_index_hole();
                *dim = hole;
                evidence.push(ProjectionEvidence {
                    base,
                    member,
                    argument,
                    axis,
                    observed: None,
                    hole,
                });
                changed = true;
            }
            if changed {
                let shape = self.types.intern_index(IndexExpr::Tuple(dims));
                let tensor = self.types.intern(Type::Tensor(element, shape));
                param.ty = marker.map_or(tensor, |marker| self.types.access_marker(marker, tensor));
            }
        }
        evidence
    }

    pub(super) fn capture_projection_evidence(
        &mut self,
        rows: &mut [ProjectionEvidence],
        argument: usize,
        ty: TypeId,
    ) {
        let ty = self.resolve_inferred_type(ty);
        let ty = self.types.peel_access_marker(ty).1;
        let ty = self.normalize_applied_alias(ty);
        let ty = self.peel_nominal_aliases(ty);
        let Type::Tensor(_, shape) = *self.types.get(ty) else {
            return;
        };
        let shape = self.resolve_index(shape);
        let IndexExpr::Tuple(dims) = self.types.get_index(shape).clone() else {
            return;
        };
        for row in rows.iter_mut().filter(|row| row.argument == argument) {
            if let Some(dim) = dims.get(row.axis) {
                row.observed = Some(*dim);
            }
        }
    }

    pub(super) fn finish_projection_inference(
        &mut self,
        sig: &FuncSig,
        vars: &FxHashMap<Symbol, TypeId>,
        evidence: &[ProjectionEvidence],
        span: radix_lexer::Span,
        argument_error: bool,
    ) -> bool {
        let mut rejected = false;
        for param in &sig.type_params {
            let rows: Vec<_> = evidence.iter().filter(|e| e.base == param.name).collect();
            if rows.is_empty() {
                continue;
            }
            let Some(&var) = vars.get(&param.name) else {
                continue;
            };
            let current = self.resolve_inferred_type(var);
            let radix_types::TypeParamConstraint::Implements(bounds) = &param.constraint else {
                continue;
            };
            let mut observations = Vec::new();
            for row in &rows {
                let Some(observed) = row.observed else {
                    continue;
                };
                let value = self.resolve_index(observed);
                let Some(value) = radix_types::evaluate_index_dimension(value, self.types)
                    .ok()
                    .flatten()
                else {
                    continue;
                };
                observations.push((row.member, value));
            }
            if !self.is_infer(current) {
                rejected |= self.validate_projection_evidence(current, &rows, span);
                continue;
            }
            if observations.is_empty()
                && argument_error
                && rows.iter().all(|row| row.observed.is_none())
            {
                continue;
            }
            let required: Vec<_> = bounds
                .iter()
                .map(|bound| {
                    let mut substitutions = vars.clone();
                    for witness in substitutions.values_mut() {
                        *witness = self.resolve_inferred_type(*witness);
                    }
                    radix_types::ContractRef {
                        contract: bound.contract,
                        args: bound
                            .args
                            .iter()
                            .map(|arg| {
                                let substituted =
                                    self.substitute_type_params(*arg, &mut substitutions, None);
                                self.resolve_inferred_type(substituted)
                            })
                            .collect(),
                    }
                })
                .collect();
            let owners: Vec<_> = self
                .contracts
                .implemented_contracts
                .keys()
                .copied()
                .collect();
            let mut candidates = Vec::new();
            let mut incomplete = false;
            for owner in owners {
                let ty = self.types.intern(Type::Struct(owner));
                // Before reconstructing the witness, an argument such as M in
                // `M implements C<M>` is still an inference variable. Check
                // nominal identity now and defer that argument until M is known.
                // Composite arguments of size-generic owners may also depend on
                // their size parameters; only rule out mismatches known to be rigid.
                if !required.iter().all(|bound| {
                    self.contracts
                        .implemented_contracts
                        .get(&owner)
                        .is_some_and(|declared| {
                            declared.iter().any(|have| {
                                have.contract == bound.contract
                                    && have.args.len() == bound.args.len()
                                    && have.args.iter().zip(&bound.args).all(|(have, want)| {
                                        self.type_has_param_or_infer(*have)
                                            || self.verte_type_has_inference_hole(*want)
                                            || self
                                                .resolver
                                                .generic_param_descriptors(owner)
                                                .is_some_and(|params| {
                                                    params
                                                        .iter()
                                                        .any(|p| p.sort != GenericParamSort::Type)
                                                        && !matches!(
                                                            self.types.get(
                                                                self.resolve_inferred_type(*have)
                                                            ),
                                                            Type::Primitive(_)
                                                                | Type::Struct(_)
                                                                | Type::Enum(_)
                                                                | Type::Interface(_)
                                                                | Type::SizedNumeric(_, _)
                                                                | Type::Bits(_)
                                                                | Type::ModularWord(_)
                                                                | Type::SaturatingWord(_)
                                                                | Type::PolicyFloat(_, _)
                                                                | Type::SizedInstant(_)
                                                        )
                                                })
                                            || self.types.equals(
                                                self.resolve_inferred_type(*have),
                                                self.resolve_inferred_type(*want),
                                            )
                                    })
                            })
                        })
                }) {
                    continue;
                }
                let Some(descriptors) = self
                    .resolver
                    .generic_param_descriptors(owner)
                    .map(<[_]>::to_vec)
                else {
                    incomplete = true;
                    continue;
                };
                let Some(supplies) = self.resolver.assoc_size_supplies(owner).map(<[_]>::to_vec)
                else {
                    incomplete = true;
                    continue;
                };
                let mut arguments = Vec::new();
                let mut reconstructed_sizes = FxHashMap::default();
                let mut unresolved = false;
                for descriptor in &descriptors {
                    let value = observations.iter().find_map(|(member, value)| {
                        supplies
                            .iter()
                            .find(|row| row.name == *member)
                            .and_then(|row| match row.supply {
                                crate::scope::AssocSizeSupply::ParamRef(name)
                                    if name == descriptor.name =>
                                {
                                    Some(*value)
                                }
                                _ => None,
                            })
                    });
                    if descriptor.sort == GenericParamSort::Size {
                        if let Some(value) = value {
                            let index = self.types.intern_index(IndexExpr::Literal(value));
                            arguments.push(radix_types::AppliedArg::Size(index));
                            reconstructed_sizes.insert(descriptor.name, index);
                        } else {
                            unresolved = true;
                        }
                    } else {
                        unresolved = true;
                    }
                }
                let contradictory_forward = descriptors.iter().any(|descriptor| {
                    let mut values = observations.iter().filter_map(|(member, value)| {
                        supplies
                            .iter()
                            .find(|row| row.name == *member)
                            .and_then(|row| match row.supply {
                                crate::scope::AssocSizeSupply::ParamRef(name)
                                    if name == descriptor.name =>
                                {
                                    Some(*value)
                                }
                                _ => None,
                            })
                    });
                    values
                        .next()
                        .is_some_and(|first| values.any(|other| other != first))
                });
                if contradictory_forward {
                    continue;
                }
                if unresolved {
                    // An incompatible known literal rules this supplier out even if
                    // other generic arguments could not be reconstructed.
                    let contradicts = observations.iter().any(|(member, value)| supplies.iter().any(|row| row.name == *member && matches!(row.supply, crate::scope::AssocSizeSupply::Literal(v) if v != *value)));
                    let declared = self
                        .contracts
                        .implemented_contracts
                        .get(&owner)
                        .cloned()
                        .unwrap_or_default();
                    let rigid_bound_mismatch = required.iter().any(|bound| {
                        let matching: Vec<_> = declared
                            .iter()
                            .filter(|have| {
                                have.contract == bound.contract
                                    && have.args.len() == bound.args.len()
                            })
                            .collect();
                        !matching.is_empty()
                            && matching.iter().all(|have| {
                                have.args.iter().zip(&bound.args).any(|(have, want)| {
                                    let have = self.substitute_type_params(
                                        *have,
                                        &mut FxHashMap::default(),
                                        Some(&mut reconstructed_sizes),
                                    );
                                    let want = self.resolve_inferred_type(*want);
                                    self.projection_rigid_type(have)
                                        && self.projection_rigid_type(want)
                                        && !self.types.equals(have, want)
                                })
                            })
                    });
                    if !contradicts && !rigid_bound_mismatch {
                        incomplete = true;
                    }
                    continue;
                }
                let ty = if arguments.is_empty() {
                    ty
                } else {
                    self.types.intern(Type::Applied(ty, arguments))
                };
                let mut candidate_vars = vars.clone();
                for witness in candidate_vars.values_mut() {
                    *witness = self.resolve_inferred_type(*witness);
                }
                candidate_vars.insert(param.name, ty);
                let mut unknown_bound = false;
                let mut violates_bound = false;
                for bound in bounds {
                    let required = radix_types::ContractRef {
                        contract: bound.contract,
                        args: bound
                            .args
                            .iter()
                            .map(|arg| {
                                let arg =
                                    self.substitute_type_params(*arg, &mut candidate_vars, None);
                                self.resolve_inferred_type(arg)
                            })
                            .collect(),
                    };
                    if required
                        .args
                        .iter()
                        .any(|arg| self.verte_type_has_inference_hole(*arg))
                    {
                        unknown_bound = true;
                    } else if !self.witness_declares_instantiated(ty, &required) {
                        violates_bound = true;
                    }
                }
                if violates_bound {
                    continue;
                }
                let mut matches = !observations.is_empty();
                let mut missing_supply = false;
                for row in &rows {
                    if self
                        .resolver
                        .resolve_assoc_size(ty, row.member, self.types)
                        .is_none()
                    {
                        missing_supply = true;
                        matches = false;
                    }
                }
                let mut contradicted = false;
                for (member, value) in &observations {
                    let Some(supply) = self.resolver.resolve_assoc_size(ty, *member, self.types)
                    else {
                        missing_supply = true;
                        matches = false;
                        continue;
                    };
                    if radix_types::evaluate_index_dimension(supply, self.types)
                        .ok()
                        .flatten()
                        != Some(*value)
                    {
                        matches = false;
                        contradicted = true;
                    }
                }
                if (missing_supply || unknown_bound) && !contradicted {
                    incomplete = true;
                }
                if matches && !unknown_bound {
                    candidates.push(ty);
                }
            }
            if !incomplete && candidates.len() == 1 {
                self.unify_invariant_issue(
                    var,
                    candidates[0],
                    span,
                    radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                );
                rejected |= self.validate_projection_evidence(candidates[0], &rows, span);
            } else {
                let name = self
                    .interner
                    .map_or_else(|| "type".to_owned(), |i| i.resolve(param.name).to_owned());
                self.errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::CannotInferSizeParam,
                        SemanticErrorKind::TypeAnnotationAbsent,
                        span,
                    )
                    .with_arg("param", name),
                );
                rejected = true;
            }
        }
        rejected
    }
    fn validate_projection_evidence(
        &mut self,
        witness: TypeId,
        rows: &[&ProjectionEvidence],
        span: radix_lexer::Span,
    ) -> bool {
        let errors_before = self.errors.len();
        for row in rows {
            let (Some(actual), Some(expected)) = (
                row.observed,
                self.resolver
                    .resolve_assoc_size(witness, row.member, self.types),
            ) else {
                continue;
            };
            let actual = self.resolve_index(actual);
            let expected = self.resolve_index(expected);
            if self.index_contains_unresolved_hole(actual) {
                self.constrain_index_equal(row.hole, expected, span);
                continue;
            }
            if let (Some(a), Some(b)) = (
                radix_types::evaluate_index_dimension(actual, self.types)
                    .ok()
                    .flatten(),
                radix_types::evaluate_index_dimension(expected, self.types)
                    .ok()
                    .flatten(),
            ) {
                if a != b {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
                        span,
                    );
                }
            } else if !self.index_has_runtime_extent(actual)
                && self.types.index_equals(actual, expected)
            {
                continue;
            } else {
                // Keep the original axis position when retaining a runtime relation.
                let one = self.types.intern_index(IndexExpr::Literal(1));
                let mut actual_dims = vec![one; row.axis];
                let mut expected_dims = actual_dims.clone();
                actual_dims.push(row.hole);
                expected_dims.push(expected);
                let actual_shape = self.types.intern_index(IndexExpr::Tuple(actual_dims));
                let expected_shape = self.types.intern_index(IndexExpr::Tuple(expected_dims));
                self.with_shape_argument(crate::ordinal_u32(row.argument), |tc| {
                    tc.unify_shape_at_boundary(actual_shape, expected_shape, span);
                });
            }
        }
        self.errors.len() != errors_before
    }
}
