//! Owned validation metadata in schema 4.
use handroll::FxHashMap as Map;
type Set<T> = Vec<T>;
use radix_lexer::Symbol;
use radix_types::{DefId, TypeId};
use serde::{Deserialize, Serialize};

// Variant positions and grid-reduction summaries are derived when validation
// assembles the token; omitting the caches keeps re-encoding deterministic.
#[derive(Serialize, Deserialize)]
pub(super) struct Metadata {
    functions: Map<DefId, crate::MirFunctionSignature>,
    method_defs: Set<DefId>,
    contract_method_defs: Set<DefId>,
    external_function_identities: Map<DefId, crate::MirExternalFunctionIdentity>,
    package_product: Option<String>,
    struct_fields: Map<DefId, Map<Symbol, crate::MirType>>,
    struct_field_order: Map<DefId, Vec<Symbol>>,
    variant_field_order: Map<DefId, Vec<Symbol>>,
    display_names: Map<DefId, String>,
    struct_type_params: Map<DefId, Vec<Symbol>>,
    struct_contracts: Map<DefId, Set<DefId>>,
    enum_type_params: Map<DefId, Vec<Symbol>>,
    optional_struct_fields: Map<DefId, Set<Symbol>>,
    nullable_struct_fields: Map<DefId, Set<Symbol>>,
    mutable_struct_fields: Map<DefId, Set<Symbol>>,
    opaque_structs: Set<DefId>,
    #[serde(default)]
    conversion_faults: Set<DefId>,
    sermo_def: Option<DefId>,
    meus_def: Option<DefId>,
    tuus_def: Option<DefId>,
    json_struct_field_keys: Map<DefId, Map<Symbol, String>>,
    variant_parents: Map<DefId, DefId>,
    enum_variants: Map<DefId, Vec<DefId>>,
    variant_fields: Map<DefId, Map<Symbol, crate::MirType>>,
    scalar_value_domains: Map<TypeId, crate::MirScalarValueDomain>,
    closure_environments: Map<crate::MirClosureEnvironmentId, crate::MirClosureEnvironment>,
    ad_routes: Map<String, DefId>,
    display_tokens: Vec<(String, String, String, String)>,
    display_by_function: Map<crate::MirFunctionId, u32>,
    type_variant_parent: Map<DefId, DefId>,
    resolved_generic_calls: Vec<radix_types::ResolvedGenericCall>,
    ordering_contract: Option<DefId>,
    ordering_contract_bindings: Set<DefId>,
    closing_contract: Option<DefId>,
    sinking_contract: Option<DefId>,
    sinking_contract_bindings: Set<DefId>,
    field_walk_instance_names: Map<DefId, String>,
    field_walk_instance_templates: Map<DefId, DefId>,
    conversion_policy_verdicts: Map<u32, u16>,
}
impl Metadata {
    pub(super) fn capture(c: &crate::MirValidationContext<'_>) -> Self {
        Self {
            functions: c.functions.clone(),
            method_defs: sorted(c.method_defs.iter().copied(), |x| x.0),
            contract_method_defs: sorted(c.contract_method_defs.iter().copied(), |x| x.0),
            external_function_identities: c.external_function_identities.clone(),
            package_product: c.package_product.clone(),
            struct_fields: c.struct_fields.clone(),
            struct_field_order: c.struct_field_order.clone(),
            variant_field_order: c.variant_field_order.clone(),
            display_names: c.display_names.clone(),
            struct_type_params: c.struct_type_params.clone(),
            struct_contracts: c
                .struct_contracts
                .iter()
                .map(|(k, v)| (*k, sorted(v.iter().copied(), |x| x.0)))
                .collect(),
            enum_type_params: c.enum_type_params.clone(),
            optional_struct_fields: c
                .optional_struct_fields
                .iter()
                .map(|(k, v)| (*k, sorted(v.iter().copied(), |x| x.0)))
                .collect(),
            nullable_struct_fields: c
                .nullable_struct_fields
                .iter()
                .map(|(k, v)| (*k, sorted(v.iter().copied(), |x| x.0)))
                .collect(),
            mutable_struct_fields: c
                .mutable_struct_fields
                .iter()
                .map(|(k, v)| (*k, sorted(v.iter().copied(), |x| x.0)))
                .collect(),
            opaque_structs: sorted(c.opaque_structs.iter().copied(), |x| x.0),
            conversion_faults: sorted(c.conversion_faults.iter().copied(), |x| x.0),
            sermo_def: c.sermo_def.clone(),
            meus_def: c.meus_def.clone(),
            tuus_def: c.tuus_def.clone(),
            json_struct_field_keys: c.json_struct_field_keys.clone(),
            variant_parents: c.variant_parents.clone(),
            enum_variants: c.enum_variants.clone(),
            variant_fields: c.variant_fields.clone(),
            scalar_value_domains: c.scalar_value_domains.clone(),
            closure_environments: c.closure_environments.clone(),
            ad_routes: c.ad_routes.clone(),
            display_tokens: c
                .display_tokens
                .tokens
                .iter()
                .map(|t| {
                    (
                        t.true_.clone(),
                        t.false_.clone(),
                        t.none.clone(),
                        t.tuple.clone(),
                    )
                })
                .collect(),
            display_by_function: c
                .display_tokens
                .by_function
                .iter()
                .map(|(k, v)| (*k, v.0))
                .collect(),
            type_variant_parent: c.types.variant_parent.clone(),
            resolved_generic_calls: c.types.resolved_generic_calls.clone(),
            ordering_contract: c.types.ordering_contract,
            ordering_contract_bindings: sorted(
                c.types.ordering_contract_bindings.iter().copied(),
                |x| x.0,
            ),
            closing_contract: c.types.closing_contract,
            sinking_contract: c.types.sinking_contract,
            sinking_contract_bindings: sorted(
                c.types.sinking_contract_bindings.iter().copied(),
                |x| x.0,
            ),
            field_walk_instance_names: c.types.field_walk_instance_names.clone(),
            field_walk_instance_templates: c.types.field_walk_instance_templates.clone(),
            conversion_policy_verdicts: c.types.conversion_policy_verdicts.clone(),
        }
    }
    pub(super) fn canonicalize_sets(&mut self) {
        self.method_defs.sort_by_key(|x| x.0);
        self.contract_method_defs.sort_by_key(|x| x.0);
        self.opaque_structs.sort_by_key(|x| x.0);
        self.conversion_faults.sort_by_key(|x| x.0);
        self.ordering_contract_bindings.sort_by_key(|x| x.0);
        self.sinking_contract_bindings.sort_by_key(|x| x.0);
        for values in self.struct_contracts.values_mut() {
            values.sort_by_key(|x| x.0);
        }
        for values in self
            .optional_struct_fields
            .values_mut()
            .chain(self.nullable_struct_fields.values_mut())
            .chain(self.mutable_struct_fields.values_mut())
        {
            values.sort_by_key(|x| x.0);
        }
    }
    pub(super) fn validate(&self) -> Result<(), super::CodecError> {
        fn unique<T: Eq + std::hash::Hash>(values: &[T]) -> bool {
            let mut seen = std::collections::HashSet::new();
            values.iter().all(|value| seen.insert(value))
        }
        if !unique(&self.method_defs)
            || !unique(&self.contract_method_defs)
            || !unique(&self.opaque_structs)
            || !unique(&self.conversion_faults)
            || !unique(&self.ordering_contract_bindings)
            || !unique(&self.sinking_contract_bindings)
            || self.struct_contracts.values().any(|v| !unique(v))
            || self.optional_struct_fields.values().any(|v| !unique(v))
            || self.nullable_struct_fields.values().any(|v| !unique(v))
            || self.mutable_struct_fields.values().any(|v| !unique(v))
        {
            return Err(super::CodecError {
                message: "duplicate metadata set member".into(),
            });
        }
        let mut variants = std::collections::HashSet::new();
        for (parent, entries) in &self.enum_variants {
            for variant in entries {
                if !variants.insert(*variant) || self.variant_parents.get(variant) != Some(parent) {
                    return Err(super::CodecError {
                        message: "incoherent enum variant metadata".into(),
                    });
                }
            }
        }
        if self
            .display_by_function
            .values()
            .any(|id| *id as usize >= self.display_tokens.len())
        {
            return Err(super::CodecError {
                message: "invalid display token reference".into(),
            });
        }
        Ok(())
    }
    pub(super) fn restore_types(&self, t: &mut radix_types::TypeTable) {
        t.variant_parent = self.type_variant_parent.clone();
        t.resolved_generic_calls = self.resolved_generic_calls.clone();
        t.ordering_contract = self.ordering_contract;
        t.ordering_contract_bindings = self.ordering_contract_bindings.iter().copied().collect();
        t.closing_contract = self.closing_contract;
        t.sinking_contract = self.sinking_contract;
        t.sinking_contract_bindings = self.sinking_contract_bindings.iter().copied().collect();
        t.field_walk_instance_names = self.field_walk_instance_names.clone();
        t.field_walk_instance_templates = self.field_walk_instance_templates.clone();
        t.conversion_policy_verdicts = self.conversion_policy_verdicts.clone();
    }
    pub(super) fn apply(self, c: &mut crate::MirValidationContext<'_>) {
        c.functions = self.functions;
        c.method_defs = self.method_defs.into_iter().collect();
        c.contract_method_defs = self.contract_method_defs.into_iter().collect();
        c.external_function_identities = self.external_function_identities;
        c.package_product = self.package_product;
        c.struct_fields = self.struct_fields;
        c.struct_field_order = self.struct_field_order;
        c.variant_field_order = self.variant_field_order;
        c.display_names = self.display_names;
        c.struct_type_params = self.struct_type_params;
        c.struct_contracts = self
            .struct_contracts
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        c.enum_type_params = self.enum_type_params;
        c.optional_struct_fields = self
            .optional_struct_fields
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        c.nullable_struct_fields = self
            .nullable_struct_fields
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        c.mutable_struct_fields = self
            .mutable_struct_fields
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        c.opaque_structs = self.opaque_structs.into_iter().collect();
        c.conversion_faults = self.conversion_faults.into_iter().collect();
        c.sermo_def = self.sermo_def;
        c.meus_def = self.meus_def;
        c.tuus_def = self.tuus_def;
        c.json_struct_field_keys = self.json_struct_field_keys;
        c.variant_parents = self.variant_parents;
        c.enum_variants = self.enum_variants;
        c.variant_fields = self.variant_fields;
        c.scalar_value_domains = self.scalar_value_domains;
        c.closure_environments = self.closure_environments;
        c.ad_routes = self.ad_routes;
        c.display_tokens.tokens = self
            .display_tokens
            .into_iter()
            .map(|(true_, false_, none, tuple)| {
                radix_runtime_contract::display_tokens::DisplayTokens {
                    true_,
                    false_,
                    none,
                    tuple,
                }
            })
            .collect();
        c.display_tokens.by_function = self
            .display_by_function
            .into_iter()
            .map(|(k, v)| (k, crate::display_tokens::DisplayTokensId(v)))
            .collect();
    }
}

fn sorted<T>(items: impl Iterator<Item = T>, key: impl FnMut(&T) -> u32) -> Vec<T> {
    let mut values: Vec<_> = items.collect();
    values.sort_by_key(key);
    values
}
