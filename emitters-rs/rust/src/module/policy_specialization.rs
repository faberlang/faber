use super::*;

pub(crate) fn is_policy_specialized(function: &radix_hir::HirFunction) -> bool {
    function.body.is_some() && has_finite_policies(&function.type_params)
}

pub(crate) fn has_finite_policies(params: &[radix_hir::HirTypeParam]) -> bool {
    use radix_syntax::GenericParamKind as Kind;
    params.iter().any(|param| param.kind == Kind::Policy)
        && params.iter().all(|param| match param.kind {
            Kind::Type | Kind::Size => true,
            Kind::Policy => param.domain.is_some(),
        })
}

pub(crate) fn policy_instances(
    params: &[radix_hir::HirTypeParam],
) -> Result<Vec<Vec<(Symbol, Symbol)>>, radix_codegen_shared::CodegenError> {
    use radix_codegen_shared::CodegenError;
    let mut instances = vec![Vec::new()];
    for param in params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Policy)
    {
        let members = match &param.domain {
            Some(
                radix_hir::HirTypeParamDomain::Named { members, .. }
                | radix_hir::HirTypeParamDomain::Members(members),
            ) if !members.is_empty() => members,
            _ => {
                return Err(CodegenError::not_yet(
                    "Rust policy specialization requires a finite domain",
                    vec![],
                ));
            }
        };
        if instances.len().saturating_mul(members.len()) > 256 {
            return Err(CodegenError::not_yet(
                "Rust policy specialization exceeds 256 instances",
                vec![],
            ));
        }
        instances = instances
            .into_iter()
            .flat_map(|bindings| {
                members.iter().map(move |&member| {
                    let mut next = bindings.clone();
                    next.push((param.name, member));
                    next
                })
            })
            .collect();
    }
    Ok(instances)
}

impl RustCodegen<'_> {
    pub(crate) fn replace_policy_bindings(
        &self,
        bindings: Vec<(Symbol, Symbol)>,
    ) -> Vec<(Symbol, Symbol)> {
        self.current_policy_bindings.replace(bindings)
    }

    pub(crate) fn policy_binding(&self, name: Symbol) -> Option<Symbol> {
        self.current_policy_bindings
            .borrow()
            .iter()
            .find(|(parameter, _)| *parameter == name)
            .map(|(_, member)| *member)
    }

    /// Encode each member independently so distinct policy vectors cannot collide.
    pub(crate) fn policy_suffix(&self, members: &[Symbol]) -> String {
        let mut suffix = String::from("__faber_policy_");
        for (index, &member) in members.iter().enumerate() {
            if index != 0 {
                suffix.push('_');
            }
            for byte in self.resolve_symbol(member).as_bytes() {
                suffix.push_str(&format!("{byte:02x}"));
            }
        }
        suffix
    }

    pub(crate) fn applied_policy_suffix(&self, args: &[radix_types::AppliedArg]) -> String {
        use radix_types::{AppliedArg, GenericPolicyArg};
        let mut members = Vec::new();
        for arg in args {
            match arg {
                AppliedArg::Policy(GenericPolicyArg::Policy(member)) => members.push(*member),
                AppliedArg::Policy(GenericPolicyArg::Param(name)) => {
                    let Some(member) = self.policy_binding(*name) else {
                        self.record_deferred_error(radix_codegen_shared::CodegenError::not_yet(
                            format!(
                                "nominal policy parameter `{}` has no concrete binding",
                                self.resolve_symbol(*name)
                            ),
                            vec![],
                        ));
                        return String::new();
                    };
                    members.push(member);
                }
                AppliedArg::Policy(GenericPolicyArg::Infer(_)) => {
                    self.record_deferred_error(radix_codegen_shared::CodegenError::not_yet(
                        "nominal policy argument is unresolved",
                        vec![],
                    ));
                    return String::new();
                }
                _ => {}
            }
        }
        if members.is_empty() {
            self.record_deferred_error(radix_codegen_shared::CodegenError::not_yet(
                "specialized nominal has no policy arguments",
                vec![],
            ));
            String::new()
        } else {
            self.policy_suffix(&members)
        }
    }

    pub(crate) fn specialized_nominal(&self, def: DefId) -> bool {
        self.imported_specialized_nominals.contains(&def)
            || self
                .heritage()
                .struct_item(def)
                .is_some_and(|strukt| has_finite_policies(&strukt.type_params))
    }

    pub(crate) fn nominal_policy_suffix(
        &self,
        def: DefId,
        ty: Option<TypeId>,
        types: &TypeTable,
    ) -> Result<String, radix_codegen_shared::CodegenError> {
        if !self.specialized_nominal(def) {
            return Ok(String::new());
        }
        let suffix_for = |ty| match types.get(ty) {
            radix_types::Type::Applied(base, args) if matches!(types.get(*base), radix_types::Type::Struct(id) if *id == def) => {
                Some(self.applied_policy_suffix(args))
            }
            _ => None,
        };
        if ty.is_some_and(|ty| matches!(types.get(ty), radix_types::Type::Struct(id) if *id == def))
        {
            let strukt = self.heritage().struct_item(def).ok_or_else(|| {
                radix_codegen_shared::CodegenError::not_yet(
                    "bare imported nominal has no policy declaration",
                    vec![],
                )
            })?;
            return self.bound_nominal_policy_suffix(&strukt.type_params);
        }
        ty.and_then(suffix_for).ok_or_else(|| {
            radix_codegen_shared::CodegenError::not_yet(
                format!(
                    "specialized nominal `{}` has no resolved policy arguments",
                    self.resolve_def(def)
                ),
                vec![],
            )
        })
    }

    pub(crate) fn bound_nominal_policy_suffix(
        &self,
        params: &[radix_hir::HirTypeParam],
    ) -> Result<String, radix_codegen_shared::CodegenError> {
        use radix_syntax::GenericParamKind;
        let mut members = Vec::new();
        for param in params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Policy)
        {
            let member = self.policy_binding(param.name).ok_or_else(|| {
                radix_codegen_shared::CodegenError::not_yet(
                    format!(
                        "nominal policy parameter `{}` has no concrete binding",
                        self.resolve_symbol(param.name)
                    ),
                    vec![],
                )
            })?;
            members.push(member);
        }
        if members.is_empty() {
            return Err(radix_codegen_shared::CodegenError::not_yet(
                "specialized nominal has no policy parameters",
                vec![],
            ));
        }
        Ok(self.policy_suffix(&members))
    }

    pub(crate) fn call_policy_suffix(
        &self,
        call: radix_hir::HirId,
        types: &TypeTable,
        name: &str,
    ) -> Result<String, radix_codegen_shared::CodegenError> {
        use radix_types::{GenericPolicyArg, GenericWitness};
        let Some(row) =
            radix_types::find_resolved_generic_call(&types.resolved_generic_calls, None, call)
        else {
            return Err(radix_codegen_shared::CodegenError::not_yet(
                format!("specialized function `{name}` has no resolved policy call"),
                vec![],
            ));
        };
        let mut members = Vec::new();
        for binding in &row.bindings {
            let member = match binding.witness {
                GenericWitness::Policy(GenericPolicyArg::Policy(member)) => member,
                GenericWitness::Policy(GenericPolicyArg::Param(name)) => {
                    self.policy_binding(name).ok_or_else(|| {
                        radix_codegen_shared::CodegenError::not_yet(
                            "forwarded policy has no concrete Rust specialization",
                            vec![],
                        )
                    })?
                }
                GenericWitness::Policy(GenericPolicyArg::Infer(_)) => {
                    return Err(radix_codegen_shared::CodegenError::not_yet(
                        "unresolved policy in Rust call",
                        vec![],
                    ));
                }
                _ => continue,
            };
            members.push(member);
        }
        if members.is_empty() {
            return Err(radix_codegen_shared::CodegenError::not_yet(
                format!("specialized function `{name}` has no policy witness"),
                vec![],
            ));
        }
        Ok(self.policy_suffix(&members))
    }
}

#[cfg(test)]
#[path = "policy_specialization_test.rs"]
mod tests;
