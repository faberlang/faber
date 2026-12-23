use super::*;

pub(crate) fn is_policy_specialized(function: &radix_hir::HirFunction) -> bool {
    function.body.is_some()
        && !function.type_params.is_empty()
        && function.type_params.iter().all(|param| {
            param.kind == radix_syntax::GenericParamKind::Policy && param.domain.is_some()
        })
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
