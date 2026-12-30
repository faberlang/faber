use super::*;

// Remapped validation supplements: collect linked-unit validation facts into the entry's
// namespaces, merge compatible field-order views, and apply the supplement to a validation
// context before revalidation. Definition-discovery scans below feed the remap completion
// used by package linking and linked-metadata validation.

/// Validation facts imported into the entry's definition, type, and symbol namespaces.
///
/// This is a supplement, not a complete validation context or a proof token. It retains facts
/// for linked bodies whose private nominals need not appear in the entry's imported interface.
/// Populate it with the same maps used for the program, then apply it before revalidation.
/// Empty maps mean that no supplementary facts were collected for that category. Keys alone
/// carry no source-path qualification: never merge supplements before remapping their definitions
/// and symbols. `merge` keeps existing scalar entries, whereas `apply` replaces some context
/// entries; neither operation checks that conflicting facts describe the same declaration.
#[derive(Clone, Default)]
pub(in crate::mir) struct RemappedValidation {
    /// Per-struct named field types; a present empty field map describes no named fields.
    pub(super) struct_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Struct field declaration order for consumers that cannot use hash-map order.
    pub(super) struct_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Variant payload declaration order in the destination symbol namespace.
    pub(super) variant_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Owned diagnostic/display spellings keyed by remapped nominal or variant definitions.
    pub(super) display_names: HashMap<DefId, String>,
    pub(super) norma_symbols: HashMap<DefId, String>,
    /// Compiler-owned conversation carrier definitions in the destination nominal namespace.
    pub(super) sermo_def: Option<DefId>,
    pub(super) meus_def: Option<DefId>,
    pub(super) tuus_def: Option<DefId>,
    /// Generic struct parameter symbols in binding order; empty means no parameters.
    pub(super) struct_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Checked rows; `None` means conflicting facts for the same merged owner.
    pub(super) assoc_size_supplies: HashMap<
        DefId,
        Option<Vec<radix_module::semantic::file_interface::InterfaceAssocSizeSupplyRow>>,
    >,
    /// Runtime source binding names; `None` refuses colliding local identities.
    pub(super) size_binding_names: HashMap<DefId, Option<Symbol>>,
    /// Generic union parameter symbols in binding order; empty means no parameters.
    pub(super) enum_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Struct → the contracts its `implet` clause names, both sides in the
    /// destination's `DefId` space.
    pub(super) struct_contracts: HashMap<DefId, HashSet<DefId>>,
    /// Struct fields that may be omitted at construction, keyed by owner definition.
    pub(super) optional_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Struct fields whose values may be null, distinct from omission at construction.
    pub(super) nullable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Struct fields declared `mut`/`varia`.
    pub(super) mutable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Variant definition to its owning enum definition; both are destination identities.
    pub(super) variant_parents: HashMap<DefId, DefId>,
    /// Enum definition to its variants in semantic declaration order.
    pub(super) enum_variants: HashMap<DefId, Vec<DefId>>,
    /// Built-in fault identities in the destination namespace.
    pub(super) conversion_faults: HashSet<DefId>,
    /// Variant definition to named payload field types; empty payloads remain meaningful.
    pub(super) variant_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Definition-keyed callable signatures with all semantic types imported into the entry.
    pub(super) functions: HashMap<DefId, MirFunctionSignature>,
    /// Functions lowered from genus methods (first parameter is the receiver).
    pub(super) method_defs: HashSet<DefId>,
    /// Linked `@ ad` route spellings to remapped handler definitions.
    pub(super) ad_routes: HashMap<String, DefId>,
    pub(super) wasm_route_aliases: HashMap<String, String>,
}

impl RemappedValidation {
    /// Borrow the struct field types and generic parameter names used by specialization.
    ///
    /// Both maps must already use the merged namespaces. This does not include entry-owned facts
    /// unless the receiver was produced by `joined_with_context`; the borrowed view lives no longer
    /// than this supplement.
    pub(super) fn struct_metadata(&self) -> radix_mir_lower::lower::PackageStructMetadata<'_> {
        radix_mir_lower::lower::PackageStructMetadata {
            struct_fields: &self.struct_fields,
            struct_type_params: &self.struct_type_params,
            assoc_size_supplies: &self.assoc_size_supplies,
            size_binding_names: &self.size_binding_names,
        }
    }

    /// Build a specialization-only supplement containing entry and imported struct facts.
    ///
    /// Struct fields, parameter names, checked size supplies and runtime binding names are retained;
    /// all other tables remain empty. Context entries win field/name conflicts, and imported fields fill gaps. This
    /// lets projected arguments on entry-owned and linked generic structs use the same lookup.
    pub(super) fn joined_with_context(
        &self,
        context: &radix_mir::MirValidationContext<'_>,
    ) -> Self {
        let mut joined = Self::default();
        joined.assoc_size_supplies = self.assoc_size_supplies.clone();
        joined.size_binding_names = self.size_binding_names.clone();
        for (def, fields) in &context.struct_fields {
            joined
                .struct_fields
                .insert(*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect());
        }
        for (def, params) in &context.struct_type_params {
            joined.struct_type_params.insert(*def, params.clone());
        }
        union_field_maps(&mut joined.struct_fields, &self.struct_fields);
        for (def, params) in &self.struct_type_params {
            joined
                .struct_type_params
                .entry(*def)
                .or_insert_with(|| params.clone());
        }
        joined
    }

    /// Union another already-remapped supplement into this one without detecting conflicts.
    ///
    /// Existing entries win duplicate keys, except that a compatible longer struct field order
    /// supplies its field types. Contract and field-flag sets are extended. Callers must establish
    /// identity coherence first.
    pub(super) fn merge(&mut self, other: &Self) {
        let promoted_orders: Vec<_> = other
            .struct_field_order
            .iter()
            .filter_map(|(def, incoming)| {
                self.struct_field_order
                    .get(def)
                    .filter(|current| {
                        current.len() < incoming.len()
                            && field_order_is_subsequence(current, incoming)
                    })
                    .map(|_| *def)
            })
            .collect();
        union_field_maps(&mut self.struct_fields, &other.struct_fields);
        for def in promoted_orders {
            if let Some(fields) = other.struct_fields.get(&def) {
                self.struct_fields
                    .entry(def)
                    .or_default()
                    .extend(fields.iter().map(|(name, ty)| (*name, *ty)));
            }
        }
        for (def, rows) in &other.assoc_size_supplies {
            self.assoc_size_supplies
                .entry(*def)
                .and_modify(|existing| {
                    if existing != rows {
                        *existing = None;
                    }
                })
                .or_insert_with(|| rows.clone());
        }
        for (def, name) in &other.size_binding_names {
            self.size_binding_names
                .entry(*def)
                .and_modify(|existing| {
                    if existing != name {
                        *existing = None;
                    }
                })
                .or_insert(*name);
        }
        for (def, order) in &other.struct_field_order {
            self.struct_field_order
                .entry(*def)
                .and_modify(|current| {
                    if current.len() < order.len() && field_order_is_subsequence(current, order) {
                        *current = order.clone();
                    }
                })
                .or_insert_with(|| order.clone());
        }
        for (def, order) in &other.variant_field_order {
            self.variant_field_order
                .entry(*def)
                .or_insert_with(|| order.clone());
        }
        for (def, name) in &other.display_names {
            self.display_names
                .entry(*def)
                .or_insert_with(|| name.clone());
        }
        self.sermo_def = self.sermo_def.or(other.sermo_def);
        self.meus_def = self.meus_def.or(other.meus_def);
        self.tuus_def = self.tuus_def.or(other.tuus_def);
        for (def, params) in &other.struct_type_params {
            self.struct_type_params
                .entry(*def)
                .or_insert_with(|| params.clone());
        }
        for (def, params) in &other.enum_type_params {
            self.enum_type_params
                .entry(*def)
                .or_insert_with(|| params.clone());
        }
        for (def, contracts) in &other.struct_contracts {
            self.struct_contracts
                .entry(*def)
                .or_default()
                .extend(contracts.iter().copied());
        }
        union_symbol_sets(
            &mut self.optional_struct_fields,
            &other.optional_struct_fields,
        );
        union_symbol_sets(
            &mut self.nullable_struct_fields,
            &other.nullable_struct_fields,
        );
        union_symbol_sets(
            &mut self.mutable_struct_fields,
            &other.mutable_struct_fields,
        );
        for (variant, parent) in &other.variant_parents {
            self.variant_parents.entry(*variant).or_insert(*parent);
        }
        self.conversion_faults
            .extend(other.conversion_faults.iter().copied());
        for (enum_def, variants) in &other.enum_variants {
            self.enum_variants
                .entry(*enum_def)
                .or_insert_with(|| variants.clone());
        }
        union_field_maps(&mut self.variant_fields, &other.variant_fields);
        for (def, sig) in &other.functions {
            self.functions.entry(*def).or_insert_with(|| sig.clone());
        }
        self.method_defs.extend(other.method_defs.iter().copied());
        for (route, def) in &other.ad_routes {
            self.ad_routes.entry(route.clone()).or_insert(*def);
        }
        self.wasm_route_aliases
            .extend(other.wasm_route_aliases.clone());
    }

    /// Install the supplement into a context already using the destination arenas.
    ///
    /// Struct field maps and orders preserve compatible fuller views; display names and variant
    /// parents replace matching entries.
    /// Other signature/variant-field entries fill gaps, while contract and field-flag sets union.
    /// This is not collision validation; the caller must rebuild `ValidatedMir` after applying it.
    pub(super) fn apply(&self, context: &mut radix_mir::MirValidationContext<'_>) {
        context.norma_symbols.extend(self.norma_symbols.clone());
        for (def, fields) in &self.struct_fields {
            let orders = context
                .struct_field_order
                .get(def)
                .zip(self.struct_field_order.get(def));
            let keep_existing = orders.is_some_and(|(current, incoming)| {
                current.len() > incoming.len() && field_order_is_subsequence(incoming, current)
            });
            let compatible = orders.is_some_and(|(current, incoming)| {
                field_order_is_subsequence(current, incoming)
                    || field_order_is_subsequence(incoming, current)
            });
            if keep_existing {
                let existing = context.struct_fields.entry(*def).or_default();
                for (name, ty) in fields {
                    existing.entry(*name).or_insert(*ty);
                }
            } else if compatible {
                context
                    .struct_fields
                    .entry(*def)
                    .or_default()
                    .extend(fields.iter().map(|(name, ty)| (*name, *ty)));
            } else {
                context
                    .struct_fields
                    .insert(*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect());
            }
        }
        for (def, order) in &self.struct_field_order {
            let keep_existing = context.struct_field_order.get(def).is_some_and(|current| {
                current.len() > order.len() && field_order_is_subsequence(order, current)
            });
            if !keep_existing {
                context.struct_field_order.insert(*def, order.clone());
            }
        }
        for (def, order) in &self.variant_field_order {
            context.variant_field_order.insert(*def, order.clone());
        }
        for (def, name) in &self.display_names {
            context.display_names.insert(*def, name.clone());
        }
        context.sermo_def = context.sermo_def.or(self.sermo_def);
        context.meus_def = context.meus_def.or(self.meus_def);
        context.tuus_def = context.tuus_def.or(self.tuus_def);
        for (def, params) in &self.struct_type_params {
            context
                .struct_type_params
                .entry(*def)
                .or_insert_with(|| params.clone());
        }
        for (def, params) in &self.enum_type_params {
            context
                .enum_type_params
                .entry(*def)
                .or_insert_with(|| params.clone());
        }
        for (def, contracts) in &self.struct_contracts {
            context
                .struct_contracts
                .entry(*def)
                .or_default()
                .extend(contracts.iter().copied());
        }
        for (def, fields) in &self.optional_struct_fields {
            context
                .optional_struct_fields
                .entry(*def)
                .or_default()
                .extend(fields.iter().copied());
        }
        for (def, fields) in &self.nullable_struct_fields {
            context
                .nullable_struct_fields
                .entry(*def)
                .or_default()
                .extend(fields.iter().copied());
        }
        for (def, fields) in &self.mutable_struct_fields {
            context
                .mutable_struct_fields
                .entry(*def)
                .or_default()
                .extend(fields.iter().copied());
        }
        for (variant, parent) in &self.variant_parents {
            context.variant_parents.insert(*variant, *parent);
        }
        context
            .conversion_faults
            .extend(self.conversion_faults.iter().copied());
        for (enum_def, variants) in &self.enum_variants {
            context
                .enum_variants
                .entry(*enum_def)
                .or_insert_with(|| variants.clone());
        }
        for (def, fields) in &self.variant_fields {
            let slot = context.variant_fields.entry(*def).or_default();
            for (name, ty) in fields {
                slot.entry(*name).or_insert(*ty);
            }
        }
        for (def, sig) in &self.functions {
            context.functions.entry(*def).or_insert_with(|| sig.clone());
        }
        context.method_defs.extend(self.method_defs.iter().copied());
        for (route, def) in &self.ad_routes {
            context.ad_routes.entry(route.clone()).or_insert(*def);
        }
        context
            .wasm_route_aliases
            .extend(self.wasm_route_aliases.clone());
    }
}

/// Test whether a partial imported field view preserves a complete declaration's order.
pub(super) fn field_order_is_subsequence(partial: &[Symbol], complete: &[Symbol]) -> bool {
    let mut fields = complete.iter();
    partial
        .iter()
        .all(|field| fields.any(|candidate| candidate == field))
}

/// Fill missing owner/field entries without replacing destination types.
///
/// Both inputs must use one identity space; equal numeric keys are treated as the same field.
fn union_field_maps(
    dest: &mut HashMap<DefId, HashMap<Symbol, MirType>>,
    src: &HashMap<DefId, HashMap<Symbol, MirType>>,
) {
    for (def, fields) in src {
        let slot = dest.entry(*def).or_default();
        for (name, ty) in fields {
            slot.entry(*name).or_insert(*ty);
        }
    }
}

/// Union per-definition field flags; absent owners acquire a new set.
fn union_symbol_sets(
    dest: &mut HashMap<DefId, HashSet<Symbol>>,
    src: &HashMap<DefId, HashSet<Symbol>>,
) {
    for (def, fields) in src {
        dest.entry(*def).or_default().extend(fields.iter().copied());
    }
}

/// Allocate synthetic destinations for definitions not already mapped.
///
/// Preserve established canonical identities (name-unified remaps already in `remap`). The caller
/// owns the unused synthetic-ID range and must ensure that incrementing `next_synthetic` cannot
/// overflow; allocation is not checked here. Encounter order determines newly allocated
/// identities, so callers needing reproducible IDs must provide a reproducible definition order.
///
/// Compiler-owned builtin ids are included: different units register different builtin subsets
/// (fault families vs frame `status` variants, for example), so equal numbers from different
/// inputs are not one definition and must not keep a source-local identity in the merged
/// package. A builtin already unified into `remap` by name keeps that destination.
///
/// # Panics
///
/// Panics on counter overflow in overflow-checking builds; otherwise an exhausted counter wraps.
pub(super) fn complete_def_remap(
    remap: &mut HashMap<DefId, DefId>,
    source_defs: impl IntoIterator<Item = DefId>,
    next_synthetic: &mut u32,
) {
    for def in source_defs {
        remap.entry(def).or_insert_with(|| {
            let id = DefId(*next_synthetic);
            *next_synthetic += 1;
            id
        });
    }
}

/// Collect sorted, deduplicated nominal IDs from validation metadata and the type arena.
///
/// Private or otherwise unexported nominals still need destinations when their bodies are merged.
pub(super) fn source_nominal_defs(source: &radix_mir::MirValidationContext<'_>) -> Vec<DefId> {
    let mut defs: Vec<DefId> = source.struct_fields.keys().copied().collect();
    defs.extend(source.enum_variants.keys().copied());
    defs.extend(source.variant_parents.values().copied());
    defs.extend(program_nominal_defs_from_types(source.types.as_table()));
    defs.extend(source.types.space_domains().map(|(def, _)| def));
    defs.sort_by_key(|def| def.0);
    defs.dedup();
    defs
}

/// Collect user nominal definitions directly interned in a type table.
///
/// Compiler-owned builtin nominals (`def_id.is_builtin()`) without declaration metadata (such as
/// uninjected `forma` omitted from a portable HIR resolver snapshot) must retain their builtin
/// identity rather than receiving a non-builtin synthetic ID, matching `arena_nominal_defs`.
/// Injected builtins with schemas are still collected via `source.struct_fields` /
/// `source.enum_variants` / `source.variant_parents`.
fn program_nominal_defs_from_types(types: &TypeTable) -> Vec<DefId> {
    (0..types.type_count())
        .filter_map(
            |index| match types.get(TypeId(u32::try_from(index).unwrap_or(u32::MAX))) {
                Type::Struct(def_id)
                | Type::Enum(def_id)
                | Type::Interface(def_id)
                | Type::Space(def_id)
                    if !def_id.is_builtin() =>
                {
                    Some(*def_id)
                }
                _ => None,
            },
        )
        .collect()
}

/// Collect struct constructors and variant uses from program bodies, retaining duplicates.
///
/// The pair is `(structs, variants)` in encounter order. This supplements type/metadata scans
/// with definition references carried directly by aggregate kinds and selected projections.
pub(super) fn program_aggregate_defs(program: &MirProgram) -> (Vec<DefId>, Vec<DefId>) {
    let mut structs = Vec::new();
    let mut variants = Vec::new();
    for function in &program.functions {
        collect_function_aggregate_defs(function, &mut structs, &mut variants);
    }
    (structs, variants)
}

/// Extend the executable-body aggregate scan with extracted generic template bodies.
///
/// Templates live outside `program.functions` but require the same definition remapping.
pub(super) fn lowered_aggregate_defs(lowered: &LoweredMirUnit<'_>) -> (Vec<DefId>, Vec<DefId>) {
    let (mut structs, mut variants) = program_aggregate_defs(lowered.validated.program());
    for function in &lowered.generic_templates {
        collect_function_aggregate_defs(function, &mut structs, &mut variants);
    }
    (structs, variants)
}

/// Collect definition callables named directly by executable bodies.
///
/// This is an identity-discovery scan for link validation, not a complete MIR visitor: it reads
/// statement `Call`, terminator `TryCall`, and optional-chain `Call` callees. Function-valued
/// operands and closure bodies carry their own identities and are not definition callees here.
pub(super) fn program_call_defs(program: &MirProgram) -> Vec<DefId> {
    let mut defs = Vec::new();
    for function in &program.functions {
        collect_function_call_defs(function, &mut defs);
    }
    defs
}

/// Accumulate direct definition callables in one function body.
pub(super) fn collect_function_call_defs(function: &MirFunction, defs: &mut Vec<DefId>) {
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Assign { value, .. } => collect_value_call_defs(value, defs),
                MirStatementKind::Call { callee, .. } => collect_callee_def(callee, defs),
                MirStatementKind::RuntimeCall { .. } | MirStatementKind::Construct { .. } => {}
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind {
            collect_callee_def(callee, defs);
        }
    }
}

/// Collect a definition callee from an optional-chain call value.
fn collect_value_call_defs(value: &MirValue, defs: &mut Vec<DefId>) {
    if let MirValueKind::Option(MirOptionOp::Chain {
        link: MirOptionChainLink::Call { callee, .. },
        ..
    }) = &value.kind
    {
        collect_callee_def(callee, defs);
    }
}

/// Record a definition callee when the call names one.
fn collect_callee_def(callee: &MirCallee, defs: &mut Vec<DefId>) {
    if let MirCallee::Definition { source, .. } = callee {
        defs.push(*source);
    }
}

/// Accumulate body-level constructor and variant references, including terminator operands.
fn collect_function_aggregate_defs(
    function: &MirFunction,
    structs: &mut Vec<DefId>,
    variants: &mut Vec<DefId>,
) {
    for block in &function.blocks {
        for statement in &block.statements {
            collect_statement_aggregate_defs(statement, structs, variants);
        }
        collect_terminator_aggregate_defs(&block.terminator, variants);
    }
}

/// Inspect constructors, destinations, and value/argument projections for definition IDs.
///
/// This is an identity-discovery scan, not a complete MIR visitor: callee payloads are not walked.
fn collect_statement_aggregate_defs(
    statement: &MirStatement,
    structs: &mut Vec<DefId>,
    variants: &mut Vec<DefId>,
) {
    match &statement.kind {
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            collect_place_variant_defs(destination, variants);
            match aggregate.kind {
                MirAggregateKind::Struct(def_id) => structs.push(def_id),
                MirAggregateKind::EnumVariant(def_id) => variants.push(def_id),
                _ => {}
            }
            collect_aggregate_operand_variant_defs(aggregate, variants);
        }
        MirStatementKind::Assign { place, value } => {
            collect_place_variant_defs(place, variants);
            collect_value_variant_defs(value, variants);
        }
        MirStatementKind::Call {
            destination, args, ..
        } => {
            if let Some(destination) = destination {
                collect_place_variant_defs(destination, variants);
            }
            for arg in args {
                collect_operand_variant_defs(arg, variants);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                collect_place_variant_defs(destination, variants);
            }
            for arg in &call.args {
                collect_operand_variant_defs(arg, variants);
            }
        }
    }
}

/// Find variant projections in terminator operands and try-call destinations.
///
/// Control-flow targets and call identities do not contribute aggregate definitions.
fn collect_terminator_aggregate_defs(terminator: &MirTerminator, variants: &mut Vec<DefId>) {
    match &terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            collect_operand_variant_defs(operand, variants);
        }
        MirTerminatorKind::TryCall {
            destination,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                collect_place_variant_defs(destination, variants);
            }
            for arg in args {
                collect_operand_variant_defs(arg, variants);
            }
            collect_place_variant_defs(error_place, variants);
        }
        MirTerminatorKind::Branch { condition, .. } => {
            collect_operand_variant_defs(condition, variants);
        }
        MirTerminatorKind::Switch { value, .. } => collect_operand_variant_defs(value, variants),
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Accumulate variant references in computation operands and optional-chain links.
///
/// Optional-chain calls inspect arguments, not the callee payload.
fn collect_value_variant_defs(value: &MirValue, variants: &mut Vec<DefId>) {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            collect_operand_variant_defs(operand, variants);
        }
        MirValueKind::Closure(closure) => {
            collect_operand_variant_defs(&closure.environment, variants);
        }
        MirValueKind::TensorExtent { tensor, .. } => collect_operand_variant_defs(tensor, variants),
        MirValueKind::Binary { lhs, rhs, .. } => {
            collect_operand_variant_defs(lhs, variants);
            collect_operand_variant_defs(rhs, variants);
        }
        MirValueKind::Option(op) => match op {
            MirOptionOp::None => {}
            MirOptionOp::Some(operand)
            | MirOptionOp::IsNil(operand)
            | MirOptionOp::IsNotNil(operand) => collect_operand_variant_defs(operand, variants),
            MirOptionOp::Unwrap { value, .. } => collect_operand_variant_defs(value, variants),
            MirOptionOp::Coalesce { value, fallback } => {
                collect_operand_variant_defs(value, variants);
                collect_operand_variant_defs(fallback, variants);
            }
            MirOptionOp::Chain { base, link } => {
                collect_operand_variant_defs(base, variants);
                match link {
                    MirOptionChainLink::VariantField { variant, .. } => variants.push(*variant),
                    MirOptionChainLink::Index(operand) => {
                        collect_operand_variant_defs(operand, variants);
                    }
                    MirOptionChainLink::Call { args, .. } => {
                        for arg in args {
                            collect_operand_variant_defs(arg, variants);
                        }
                    }
                    MirOptionChainLink::Field(_) => {}
                }
            }
        },
    }
}

/// Inspect ordered, named, and keyed constructor inputs for nested variant projections.
fn collect_aggregate_operand_variant_defs(aggregate: &MirAggregate, variants: &mut Vec<DefId>) {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        collect_operand_variant_defs(operand, variants);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                collect_operand_variant_defs(&item.value, variants);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                collect_operand_variant_defs(&item.key, variants);
                collect_operand_variant_defs(&item.value, variants);
            }
        }
    }
}

/// Collect variant definitions only from addressable operands; constants carry none here.
fn collect_operand_variant_defs(operand: &MirOperand, variants: &mut Vec<DefId>) {
    if let MirOperand::Place(place) = operand {
        collect_place_variant_defs(place, variants);
    }
}

/// Collect variant-field owners, recursing into index operands that may themselves be places.
fn collect_place_variant_defs(place: &MirPlace, variants: &mut Vec<DefId>) {
    for projection in &place.projections {
        match projection {
            MirProjection::VariantField { variant, .. } => variants.push(*variant),
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                collect_operand_variant_defs(operand, variants);
            }
            MirProjection::Field(_)
            | MirProjection::ClosureCapture { .. }
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_)
            | MirProjection::SharedCell => {}
        }
    }
}

/// Collect sorted, deduplicated variant IDs from parent and payload metadata keys.
pub(super) fn source_variant_defs(source: &radix_mir::MirValidationContext<'_>) -> Vec<DefId> {
    let mut defs: Vec<DefId> = source.variant_parents.keys().copied().collect();
    defs.extend(source.variant_fields.keys().copied());
    defs.sort_by_key(|def| def.0);
    defs.dedup();
    defs
}

/// Select the identity domain of a validation-metadata consumer.
///
/// Nominals and enum variants can share a source number without sharing a destination.
#[derive(Clone, Copy)]
enum MetadataDefKind {
    /// Structs, enums, and interfaces use the nominal remap.
    Nominal,
    /// Enum variants use the variant remap, even when their source `DefId`
    /// also appears in the nominal remap.
    Variant,
}

/// Remap metadata in its consumer's identity domain.
///
/// A source analysis can expose one `DefId` for both a nominal and a variant:
/// variant lowering falls back to the ordinary name lookup when the
/// parent-qualified variant entry is unavailable, so a variant whose spelling
/// matches a struct can reuse that struct's id. The remap tables are already
/// separate `(DefId, kind)` domains; preserve that distinction at each
/// metadata consumer instead of collapsing them with precedence.
///
/// Returns an unmapped definition as an error. Builtin ids are not exempt:
/// conditional builtin registration makes equal numbers from different units
/// mean different definitions, so every companion entry must already have a
/// destination in the corresponding remap table (name-unified or package-
/// synthetic from [`complete_def_remap`]). A missed remap fails once at the
/// collector instead of retaining a foreign identity that can overwrite the
/// entry's own builtin metadata.
fn remap_metadata_def(
    def: DefId,
    kind: MetadataDefKind,
    struct_remap: &HashMap<DefId, DefId>,
    variant_remap: &HashMap<DefId, DefId>,
    nominal_map: &HashMap<DefId, TypeId>,
    entry_types: &TypeTable,
) -> Result<DefId, DefId> {
    let remap = match kind {
        MetadataDefKind::Nominal => struct_remap,
        MetadataDefKind::Variant => variant_remap,
    };
    if let Some(mapped) = remap.get(&def) {
        return Ok(*mapped);
    }
    if matches!(kind, MetadataDefKind::Nominal)
        && let Some(ty) = nominal_map.get(&def)
    {
        match entry_types.get(*ty) {
            Type::Struct(mapped)
            | Type::Enum(mapped)
            | Type::Interface(mapped)
            | Type::Space(mapped) => {
                return Ok(*mapped);
            }
            _ => {}
        }
    }
    Err(def)
}

/// Intern a metadata name's source spelling in the destination table.
///
/// Requires a genuine source-interner symbol, just like the program-text `remap_symbol` helper.
/// Neither helper accepts generated identity tokens as names.
pub(super) fn remap_metadata_symbol(
    symbol: Symbol,
    source: &Interner,
    target: &mut Interner,
) -> Symbol {
    target.intern(source.resolve(symbol))
}

/// Apply the first matching semantic type rewrite, clearing layout identity when rewritten.
fn remap_metadata_type(ty: MirType, type_rewrites: &[(TypeId, TypeId)]) -> MirType {
    let mut remapped = ty;
    rewrite_type_id(&mut remapped, type_rewrites);
    remapped
}

pub(super) fn size_binding_names(
    hir: &radix_module::hir::HirModule,
    interner: &Interner,
) -> HashMap<DefId, String> {
    use radix_module::hir::visit::HirVisitor;
    #[derive(Default)]
    struct Bindings {
        names: HashMap<DefId, Symbol>,
    }
    impl HirVisitor for Bindings {
        fn visit_param(&mut self, param: &radix_module::hir::HirParam) {
            self.names.insert(param.def_id, param.name);
        }
        fn visit_local(&mut self, local: &radix_module::hir::HirLocal) {
            self.names.insert(local.def_id, local.name);
            radix_module::hir::visit::walk_local(self, local);
        }
    }
    let mut bindings = Bindings::default();
    bindings.visit_program(hir);
    bindings
        .names
        .into_iter()
        .map(|(id, name)| (id, interner.resolve(name).to_owned()))
        .collect()
}

pub(super) fn collect_assoc_size_facts(
    out: &mut RemappedValidation,
    resolver: &radix_module::semantic::scope::Resolver,
    source: &radix_mir::MirValidationContext<'_>,
    source_interner: &Interner,
    entry_interner: &mut Interner,
    nominal_remap: &HashMap<DefId, DefId>,
    binding_names: &HashMap<DefId, String>,
) {
    for owner in source_nominal_defs(source) {
        let Some(rows) = resolver.snapshot_assoc_size_supplies(owner, source_interner) else {
            continue;
        };
        if rows.is_empty() {
            continue;
        }
        if let Some(&mapped) = nominal_remap.get(&owner) {
            out.assoc_size_supplies
                .entry(mapped)
                .and_modify(|existing| {
                    if existing.as_ref() != Some(&rows) {
                        *existing = None;
                    }
                })
                .or_insert(Some(rows));
        }
    }
    let types = source.types.as_table();
    for ordinal in 0..types.index_count() {
        let Ok(index) = u32::try_from(ordinal) else {
            continue;
        };
        if let radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
            types.get_index(radix_types::IndexId(index))
            && let Some(source_name) = binding_names.get(binding)
        {
            let name = entry_interner.intern(source_name);
            out.size_binding_names
                .entry(*binding)
                .and_modify(|existing| {
                    if *existing != Some(name) {
                        *existing = None;
                    }
                })
                .or_insert(Some(name));
        }
    }
}

/// Copy linked-unit facts into the entry's namespaces without modifying the source context.
///
/// Type, nominal, variant, and source maps must describe the same lowering as `source_interner`.
/// Function identities prefer the path-qualified source rewrite, then the nominal mapping, then
/// their own destination identity (a value the linker already allocated for another source key).
/// Any other non-builtin function, method, or route identity is foreign and refused, so stale
/// signatures cannot vouch for calls that retained the same unmapped definition. Calls resolved
/// only by a linked body source keep that body as their identity; they need no collected
/// signature. Every non-builtin struct and variant companion entry must likewise have a
/// destination, so a missed remap is refused here instead of retaining a foreign identity.
///
/// # Errors
/// Returns the first unmapped definition and its source table.
pub(super) fn collect_remapped_validation(
    source: &radix_mir::MirValidationContext<'_>,
    source_interner: &Interner,
    entry_interner: &mut Interner,
    type_rewrites: &[(TypeId, TypeId)],
    struct_remap: &HashMap<DefId, DefId>,
    variant_remap: &HashMap<DefId, DefId>,
    nominal_map: &HashMap<DefId, TypeId>,
    entry_types: &TypeTable,
    source_rewrites: &SourceRewrites,
    unit_path: &Path,
) -> Result<RemappedValidation, (DefId, &'static str)> {
    let remap_nominal_def = |def: DefId| {
        remap_metadata_def(
            def,
            MetadataDefKind::Nominal,
            struct_remap,
            variant_remap,
            nominal_map,
            entry_types,
        )
    };
    let remap_variant_def = |def: DefId| {
        remap_metadata_def(
            def,
            MetadataDefKind::Variant,
            struct_remap,
            variant_remap,
            nominal_map,
            entry_types,
        )
    };
    // Destination identities are the synthetic definitions the linker already allocated for other
    // source keys, plus provider externs minted in the package-MIR band. They are valid here by
    // identity, while an unmapped source-local definition (including a companion-flagged source
    // id) is foreign: keeping it would let its stale signature validate a call that never left
    // the unit.
    // An entry-local ordering sentinel is not a globally allocated destination: another
    // unit may use the same raw number for an unrelated source definition. Only the
    // path-qualified rewrite above may authorize that identity.
    let destination_defs: HashSet<DefId> = source_rewrites
        .values()
        .copied()
        .filter(|def| Some(*def) != entry_types.ordering_contract || def.is_package_mir_synthetic())
        .collect();
    let remap_function_def = |def: DefId| -> Result<DefId, DefId> {
        if let Some(mapped) = source_rewrites.get(&(unit_path.to_path_buf(), def)) {
            return Ok(*mapped);
        }
        if let Ok(mapped) = remap_nominal_def(def) {
            return Ok(mapped);
        }
        let in_destination_space = destination_defs.contains(&def)
            || (def.is_package_mir_synthetic() && !def.is_companion());
        if in_destination_space {
            Ok(def)
        } else {
            Err(def)
        }
    };
    let mut out = RemappedValidation::default();
    remap_struct_and_variant_defs(
        source,
        source_interner,
        entry_interner,
        type_rewrites,
        remap_nominal_def,
        remap_variant_def,
        &mut out,
    )?;
    out.sermo_def = source
        .sermo_def
        .map(remap_nominal_def)
        .transpose()
        .map_err(|def| (def, "sermo_def"))?;
    out.meus_def = source
        .meus_def
        .map(remap_nominal_def)
        .transpose()
        .map_err(|def| (def, "meus_def"))?;
    out.tuus_def = source
        .tuus_def
        .map(remap_nominal_def)
        .transpose()
        .map_err(|def| (def, "tuus_def"))?;
    for (def, sig) in &source.functions {
        let mut sig = sig.clone();
        rewrite_type_id(&mut sig.return_ty, type_rewrites);
        if let Some(error_ty) = &mut sig.error_ty {
            rewrite_type_id(error_ty, type_rewrites);
        }
        for param in &mut sig.params {
            rewrite_type_id(&mut param.ty, type_rewrites);
        }
        let dest = remap_function_def(*def).map_err(|def| (def, "functions"))?;
        out.functions.entry(dest).or_insert(sig);
    }
    for def in &source.method_defs {
        let dest = remap_function_def(*def).map_err(|def| (def, "method_defs"))?;
        out.method_defs.insert(dest);
    }
    for (route, def) in &source.ad_routes {
        let dest = remap_function_def(*def).map_err(|def| (def, "ad_routes"))?;
        out.ad_routes.entry(route.clone()).or_insert(dest);
    }
    out.wasm_route_aliases
        .extend(source.wasm_route_aliases.clone());
    Ok(out)
}

/// Copy aggregate metadata using distinct nominal-owner and variant-payload remappers.
///
/// Field names and parameter names are re-interned; field types use the supplied type rewrites.
/// Declaration order and omission/nullability flags travel with the owning definitions.
///
/// # Errors
/// Returns the first unmapped definition and its source table.
fn remap_struct_and_variant_defs(
    source: &radix_mir::MirValidationContext<'_>,
    source_interner: &Interner,
    entry_interner: &mut Interner,
    type_rewrites: &[(TypeId, TypeId)],
    remap_nominal_def: impl Fn(DefId) -> Result<DefId, DefId> + Copy,
    remap_variant_def: impl Fn(DefId) -> Result<DefId, DefId> + Copy,
    out: &mut RemappedValidation,
) -> Result<(), (DefId, &'static str)> {
    for (def, fields) in &source.struct_fields {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "struct_fields"))?;
        let slot = out.struct_fields.entry(dest).or_default();
        for (name, ty) in fields {
            slot.insert(
                remap_metadata_symbol(*name, source_interner, entry_interner),
                remap_metadata_type(*ty, type_rewrites),
            );
        }
    }
    for (def, order) in &source.struct_field_order {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "struct_field_order"))?;
        out.struct_field_order.insert(
            dest,
            order
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner))
                .collect(),
        );
    }
    for (def, order) in &source.variant_field_order {
        let dest = remap_variant_def(*def).map_err(|def| (def, "variant_field_order"))?;
        out.variant_field_order.insert(
            dest,
            order
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner))
                .collect(),
        );
    }
    for (def, name) in &source.display_names {
        let dest = if source.variant_parents.contains_key(def) {
            remap_variant_def(*def)
        } else {
            remap_nominal_def(*def)
        }
        .map_err(|def| (def, "display_names"))?;
        out.display_names.insert(dest, name.clone());
    }
    // Generic struct params must ride the same remap: field projections
    // through an `Applied` sibling/library struct (namespace-forwarded
    // `ns.load<…>(…)` results) instantiate against these bindings.
    for (def, params) in &source.struct_type_params {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "struct_type_params"))?;
        out.struct_type_params.entry(dest).or_insert_with(|| {
            params
                .iter()
                .map(|param| remap_metadata_symbol(*param, source_interner, entry_interner))
                .collect()
        });
    }
    // Generic union params drive variant payload instantiation in the
    // destination's validation context, exactly as struct params do.
    for (def, params) in &source.enum_type_params {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "enum_type_params"))?;
        out.enum_type_params.entry(dest).or_insert_with(|| {
            params
                .iter()
                .map(|param| remap_metadata_symbol(*param, source_interner, entry_interner))
                .collect()
        });
    }
    // A contract is a nominal like the struct that names it: both sides ride
    // the nominal remap so the conformance survives into the entry's space.
    for (def, contracts) in &source.struct_contracts {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "struct_contracts"))?;
        let slot = out.struct_contracts.entry(dest).or_default();
        for contract in contracts {
            slot.insert(remap_nominal_def(*contract).map_err(|def| (def, "struct_contracts"))?);
        }
    }
    for (def, fields) in &source.optional_struct_fields {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "optional_struct_fields"))?;
        out.optional_struct_fields.entry(dest).or_default().extend(
            fields
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner)),
        );
    }
    for (def, fields) in &source.nullable_struct_fields {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "nullable_struct_fields"))?;
        out.nullable_struct_fields.entry(dest).or_default().extend(
            fields
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner)),
        );
    }
    for (def, fields) in &source.mutable_struct_fields {
        let dest = remap_nominal_def(*def).map_err(|def| (def, "mutable_struct_fields"))?;
        out.mutable_struct_fields.entry(dest).or_default().extend(
            fields
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner)),
        );
    }
    for (variant, parent) in &source.variant_parents {
        let variant = remap_variant_def(*variant).map_err(|def| (def, "variant_parents"))?;
        let parent = remap_nominal_def(*parent).map_err(|def| (def, "variant_parents"))?;
        out.variant_parents.entry(variant).or_insert(parent);
    }
    for def in &source.conversion_faults {
        out.conversion_faults
            .insert(remap_nominal_def(*def).map_err(|def| (def, "conversion_faults"))?);
    }
    for (enum_def, variants) in &source.enum_variants {
        let dest = remap_nominal_def(*enum_def).map_err(|def| (def, "enum_variants"))?;
        let mut mapped = Vec::with_capacity(variants.len());
        for variant in variants {
            mapped.push(remap_variant_def(*variant).map_err(|def| (def, "enum_variants"))?);
        }
        out.enum_variants.entry(dest).or_insert(mapped);
    }
    for (def, fields) in &source.variant_fields {
        let dest = remap_variant_def(*def).map_err(|def| (def, "variant_fields"))?;
        let slot = out.variant_fields.entry(dest).or_default();
        for (name, ty) in fields {
            slot.insert(
                remap_metadata_symbol(*name, source_interner, entry_interner),
                remap_metadata_type(*ty, type_rewrites),
            );
        }
    }
    Ok(())
}
