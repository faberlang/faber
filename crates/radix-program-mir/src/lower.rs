//! Package-level HIR-to-MIR orchestration and identity-preserving MIR merging.
//!
//! `driver.rs` supplies a qualified, error-free `AnalyzedProgram`, an entry or test remapping
//! anchor, CLI plans, and `PackageMirLinks` from `link.rs`. Package-unit namespace calls must
//! already have been rewritten to linked synthetic definitions; cached libraries are rewritten
//! here. Individual function/control-flow lowering belongs to
//! `radix_mir_lower::lower::lower_analyzed_unit`, not this module. `cli_plan.rs` owns canonical
//! nominal lookup and recursive semantic-type import; `sources.rs` rewrites source definitions,
//! and `remap.rs` translates program text between interners.
//!
//! Each source analysis has its own `DefId`, `TypeId`, shape-index, and symbol namespaces. Siblings
//! and libraries lower before the entry so their types and text can be imported into the entry's
//! arenas. Nominal and variant maps remain distinct even when their source numbers coincide.
//! Program functions, generic templates, and device-metadata rows share a function-ID space;
//! closure-environment IDs are shifted with functions, while block/local/temp IDs remain
//! function-local and value IDs remain block-local. Low-level shifts require sums to fit `u32`;
//! violations panic with overflow checks enabled and wrap otherwise. Append callers preflight
//! declared IDs and rely on references staying in those checked ranges.
//!
//! The result is a `LoweredMirUnit` carrying the merged `ValidatedMir` token and its companion
//! closure, generic, tensor-edge-policy, device, and display metadata. The token covers executable
//! MIR and its validation context, not arbitrary future uses of extracted templates or every
//! companion table. Specialization validates newly executable bodies at the merge boundary.
//! Libraries are lowered before reachability pruning; pruning is not a way to avoid
//! unsupported-source diagnostics. Carrier rewrites consume the old token and validate the
//! replacement program/context together. The named struct/variant follow-up steps are no-ops:
//! those identities move with the type table.
//!
//! Failures return diagnostics with the relevant source path; unsupported transplanted expressions,
//! missing identity information, checked MIR-ID overflow, and invalid rewritten MIR do not produce
//! a successful result. Analysis mutation is not transactional: sibling nodes are removed from
//! `package.nodes`, constants/defaults are transplanted, and cached library analyses are rewritten.
//! Cache misses may load and analyze library source through `library.rs`; diagnostic conversion in
//! `diag.rs` may also read source for span context. Type-table replacement and specialization leak
//! boxed snapshots to keep validation references alive. This module does not write artifacts,
//! launch processes, or execute the program. Arena and interner lookups assume coherent handles;
//! violating helper preconditions can panic rather than produce source diagnostics.
//!
//! After merging, `driver.rs` canonicalizes eligible direct definition calls, performs its final
//! validation, and lends the result to a consumer. `image.rs` owns portable-image assembly; runner
//! and native-emission consumers retain their own capability checks.

use radix_module::driver::AnalyzedModule;

use super::{
    AnalyzedProgram, AnalyzedProgramNode, BTreeMap, CliEntryRecords, CliPackagePlan,
    CliRecordTypeRewrite, DataMemberLink, DefId, Diagnostic, HashMap, HashSet, HirConst,
    HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirLiteral, HirObjectField,
    IndexExpr, InterfaceNominalKind, Interner, LibraryInterfaceCache, LibraryResolver,
    LoweredMirUnit, MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock,
    MirBlockId, MirCallee, MirClosureCallee, MirClosureEnvironment, MirClosureEnvironmentId,
    MirClosureValue, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirOperand,
    MirOptionChainLink, MirOptionOp, MirPlace, MirProgram, MirProjection, MirRuntimeCall,
    MirStatement, MirStatementKind, MirSwitchCase, MirTensorEdgePolicyMetadata,
    MirTensorEdgePolicySelector, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueKind,
    ModuleId, NominalImportContext, PackageMirLinks, Path, PathBuf, Primitive, Resolver,
    SourceRewrites, Symbol, Type, TypeId, TypeTable, VariantRemaps, air_backward,
    build_nominal_remap, build_variant_remap, declared_nominal_defs, exported_nominal_names,
    extend_unmapped_library_sources, import_semantic_type_with_nominal, intern_param_symbols,
    intern_record_field_symbols, library_cached_analysis, library_cached_file_interface,
    lower_analyzed_unit, mir_diag, mir_error_diag, mir_issue_diag, mir_lowering_diag,
    mir_validation_diag, push_type_rewrite, record_shared_nominals, record_shared_variants,
    remap_function_text_symbols, remap_optional_symbol, remap_program_text_symbols,
    rewrite_analysis_namespace_calls, rewrite_closure_environment_sources,
    rewrite_generic_param_sources, rewrite_program_sources, rewrite_templates_sources,
    source_nominal_names, with_library_cached_analysis_mut,
};
use radix_mir::MirFunctionSignature;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_module::file_interface::FileInterface;
use radix_types::KernelLowering;

#[path = "lower_library_prune.rs"]
mod library_prune;
#[path = "lower_package.rs"]
mod package;

pub(crate) use library_prune::collect_package_synthetic_references;
use library_prune::{
    LibraryMirParts, collect_sink_method_references,
    collect_tensor_edge_policy_callback_references, prune_unreachable_library_functions,
    scan_mir_function_body_references,
};
#[cfg(test)]
pub(crate) use package::build_local_unit_host_mir_key_inputs_for_test;
use package::remap_symbol;
pub use package::take_local_host_mir_cache_hits;
pub use package::take_local_host_mir_lowering_calls;
pub use package::take_mir_section_cache_hits;
pub use package::{
    ExternalMirLink, ExternalMirNominal, ExternalMirPackage, ExternalMirProvider, ExternalMirUnit,
};
pub(super) use package::{
    PackageUnitOutput, lower_package_units, lower_package_units_with_host_mir_cache,
    lower_package_units_with_mode,
};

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
pub(super) struct RemappedValidation {
    /// Per-struct named field types; a present empty field map describes no named fields.
    struct_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Struct field declaration order for consumers that cannot use hash-map order.
    struct_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Variant payload declaration order in the destination symbol namespace.
    variant_field_order: HashMap<DefId, Vec<Symbol>>,
    /// Owned diagnostic/display spellings keyed by remapped nominal or variant definitions.
    display_names: HashMap<DefId, String>,
    norma_symbols: HashMap<DefId, String>,
    /// Compiler-owned conversation carrier definitions in the destination nominal namespace.
    sermo_def: Option<DefId>,
    meus_def: Option<DefId>,
    tuus_def: Option<DefId>,
    /// Generic struct parameter symbols in binding order; empty means no parameters.
    struct_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Checked rows; `None` means conflicting facts for the same merged owner.
    assoc_size_supplies: HashMap<
        DefId,
        Option<Vec<radix_module::semantic::file_interface::InterfaceAssocSizeSupplyRow>>,
    >,
    /// Runtime source binding names; `None` refuses colliding local identities.
    size_binding_names: HashMap<DefId, Option<Symbol>>,
    /// Generic union parameter symbols in binding order; empty means no parameters.
    enum_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Struct → the contracts its `implet` clause names, both sides in the
    /// destination's `DefId` space.
    struct_contracts: HashMap<DefId, HashSet<DefId>>,
    /// Struct fields that may be omitted at construction, keyed by owner definition.
    optional_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Struct fields whose values may be null, distinct from omission at construction.
    nullable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Struct fields declared `mut`/`varia`.
    mutable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Variant definition to its owning enum definition; both are destination identities.
    variant_parents: HashMap<DefId, DefId>,
    /// Enum definition to its variants in semantic declaration order.
    enum_variants: HashMap<DefId, Vec<DefId>>,
    /// Built-in fault identities in the destination namespace.
    conversion_faults: HashSet<DefId>,
    /// Variant definition to named payload field types; empty payloads remain meaningful.
    variant_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Definition-keyed callable signatures with all semantic types imported into the entry.
    functions: HashMap<DefId, MirFunctionSignature>,
    /// Functions lowered from genus methods (first parameter is the receiver).
    method_defs: HashSet<DefId>,
    /// Linked `@ ad` route spellings to remapped handler definitions.
    ad_routes: HashMap<String, DefId>,
    wasm_route_aliases: HashMap<String, String>,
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
    fn merge(&mut self, other: &Self) {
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
    fn apply(&self, context: &mut radix_mir::MirValidationContext<'_>) {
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
fn field_order_is_subsequence(partial: &[Symbol], complete: &[Symbol]) -> bool {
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
fn complete_def_remap(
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
fn source_nominal_defs(source: &radix_mir::MirValidationContext<'_>) -> Vec<DefId> {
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
/// identity rather than receiving a non-builtin synthetic ID, matching [`arena_nominal_defs`].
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
fn program_aggregate_defs(program: &MirProgram) -> (Vec<DefId>, Vec<DefId>) {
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
fn lowered_aggregate_defs(lowered: &LoweredMirUnit<'_>) -> (Vec<DefId>, Vec<DefId>) {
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
fn program_call_defs(program: &MirProgram) -> Vec<DefId> {
    let mut defs = Vec::new();
    for function in &program.functions {
        collect_function_call_defs(function, &mut defs);
    }
    defs
}

/// Accumulate direct definition callables in one function body.
fn collect_function_call_defs(function: &MirFunction, defs: &mut Vec<DefId>) {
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
fn source_variant_defs(source: &radix_mir::MirValidationContext<'_>) -> Vec<DefId> {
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
fn remap_metadata_symbol(symbol: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    target.intern(source.resolve(symbol))
}

/// Apply the first matching semantic type rewrite, clearing layout identity when rewritten.
fn remap_metadata_type(ty: MirType, type_rewrites: &[(TypeId, TypeId)]) -> MirType {
    let mut remapped = ty;
    rewrite_type_id(&mut remapped, type_rewrites);
    remapped
}

fn size_binding_names(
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

fn collect_assoc_size_facts(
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
fn collect_remapped_validation(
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

#[cfg(test)]
#[path = "lower_test.rs"]
mod tests;
#[cfg(test)]
use tests::{closure_callee, fn_const};
#[cfg(test)]
#[path = "metadata_merge_test.rs"]
mod metadata_merge_tests;

/// Find the first named function matching this unit's selected CLI command spelling.
///
/// `dispatch_interner` owns the plan's command symbol; `program_interner` owns candidate names.
/// The lookup compares resolved text rather than foreign symbol numbers. Returns `None` when
/// there is no dispatch plan, it selects another unit, or no named function matches. This does
/// not check signature compatibility or diagnose multiple matching names.
///
/// # Panics
///
/// Panics if a resolved command or candidate name is outside its supplied interner.
pub(super) fn selected_cli_dispatch_function(
    cli_plan: &CliPackagePlan,
    unit_path: &Path,
    program: &MirProgram,
    dispatch_interner: &Interner,
    program_interner: &Interner,
) -> Option<MirFunctionId> {
    let dispatch = cli_plan.dispatch.as_ref()?;
    if dispatch.unit_path != unit_path {
        return None;
    }
    // Compare by resolved text: the mounted-command symbol is interned in the
    // command unit's analysis, while lowered program names are re-interned
    // into the entry interner during package symbol remapping.
    let name_text = dispatch_interner.resolve(dispatch.function);
    program
        .functions
        .iter()
        .find(|candidate| {
            candidate
                .name
                .is_some_and(|name| program_interner.resolve(name) == name_text)
        })
        .map(|candidate| candidate.id)
}

/// Import every source semantic type and return its source-to-target identity pairs.
///
/// The tables must be internally coherent; use `nominal` when source nominals need canonical
/// package identities. `None` means no nominal context is supplied. Equal-ID substitutions are
/// omitted by `push_type_rewrite`; an empty result means every imported ID retained its number,
/// not necessarily that the source table was empty. Target interning is the only mutation here;
/// no MIR validation is performed. Rewrites are emitted in source-slot order, with at most one
/// destination per source; the recursive import cache belongs only to this source/target pair.
///
/// # Panics
///
/// Invalid type/index handles or incoherent nominal-import maps can panic in arena lookups.
pub(super) fn import_lowered_semantic_types(
    source: &TypeTable,
    target: &mut TypeTable,
    nominal: Option<&NominalImportContext<'_>>,
) -> Vec<(TypeId, TypeId)> {
    let mut imported = HashMap::new();
    let mut rewrites = Vec::new();
    for index in 0..source.type_count() {
        let source_ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let target_ty =
            import_semantic_type_with_nominal(source, target, source_ty, &mut imported, nominal);
        push_type_rewrite(&mut rewrites, source_ty, target_ty);
    }
    rewrites
}

/// Translate CLI record substitutions through a source-to-entry type import map.
///
/// A missing imported source pair leaves that source ID unchanged. Identity substitutions are
/// omitted, so an empty result means no further substitution is required. Callers must supply
/// rewrites whose destinations already belong to the entry table.
pub(super) fn imported_dispatch_type_rewrites(
    rewrite: &CliRecordTypeRewrite,
    imported: &[(TypeId, TypeId)],
) -> Vec<(TypeId, TypeId)> {
    rewrite
        .types
        .iter()
        .filter_map(|(from, to)| {
            let imported_from = imported
                .iter()
                .find_map(|(source, target)| (*source == *from).then_some(*target))
                .unwrap_or(*from);
            (imported_from != *to).then_some((imported_from, *to))
        })
        .collect()
}

/// Attach the requested source path to validation failures, preserving their structured facts.
fn validation_diagnostics(
    diagnostic_path: &Path,
    errors: Vec<radix_mir::MirValidationError>,
) -> Vec<Diagnostic> {
    errors
        .into_iter()
        .map(|error| mir_validation_diag(diagnostic_path, error))
        .collect()
}

/// Rewrite signatures, aggregate fields, capture types, and scalar-domain keys in place.
///
/// The destination type table must already be installed; this neither updates MIR bodies nor
/// validates collisions produced by re-keying scalar domains.
fn rewrite_validation_type_ids(
    context: &mut radix_mir::MirValidationContext<'_>,
    rewrites: &[(TypeId, TypeId)],
) {
    for signature in context.functions.values_mut() {
        for param in &mut signature.params {
            rewrite_type_id(&mut param.ty, rewrites);
        }
        rewrite_type_id(&mut signature.return_ty, rewrites);
        if let Some(error_ty) = &mut signature.error_ty {
            rewrite_type_id(error_ty, rewrites);
        }
    }
    for fields in context.struct_fields.values_mut() {
        for ty in fields.values_mut() {
            rewrite_type_id(ty, rewrites);
        }
    }
    for fields in context.variant_fields.values_mut() {
        for ty in fields.values_mut() {
            rewrite_type_id(ty, rewrites);
        }
    }
    for environment in context.closure_environments.values_mut() {
        rewrite_type_id(&mut environment.value_ty, rewrites);
        for capture in &mut environment.captures {
            rewrite_type_id(&mut capture.ty, rewrites);
        }
    }
    // An extracted step's carried state type crosses the package boundary with its unit.
    for range in &mut context.carried_ranges {
        if let Some(step) = range.step.as_mut() {
            rewrite_type_id(&mut step.state_ty, rewrites);
        }
    }
    context.scalar_value_domains = std::mem::take(&mut context.scalar_value_domains)
        .into_iter()
        .map(|(mut ty, domain)| {
            if let Some((_, rewritten)) = rewrites.iter().find(|(source, _)| *source == ty) {
                ty = *rewritten;
            }
            (ty, domain)
        })
        .collect();
}

#[path = "validation_remap.rs"]
mod validation_remap;
use validation_remap::rewrite_validation_def_ids;

/// Re-key the validation context's closure-environment registry onto the
/// unit's current environment vec. Every rewrite pass rebuilds `ValidatedMir`
/// from the rewritten program plus these live environments, so the stale
/// pre-rewrite registry carried in through `into_parts` must be replaced
/// before re-validation.
fn sync_context_closure_environments(
    context: &mut radix_mir::MirValidationContext<'_>,
    environments: &[MirClosureEnvironment],
) {
    context.closure_environments = environments
        .iter()
        .map(|environment| (environment.id, environment.clone()))
        .collect();
}

/// Move a lowered program, templates, captures, and validation facts onto a target type table.
///
/// Apply struct/variant identity maps in the same transition as semantic type rewrites; callers
/// must supply complete, mutually consistent maps and already-remapped validation extras.
/// Unlisted type IDs retain their numbers. Rewritten `MirType`s lose their old layout IDs.
/// The target table is snapshotted and leaked for the replacement context's borrowed lifetime;
/// the input target table itself is not mutated. The old proof token is consumed. Template bodies
/// are rewritten but remain outside the executable program checked by the replacement token.
///
/// # Errors
///
/// Returns diagnostics if the target snapshot cannot be reconstructed or the rewritten program
/// fails validation. No replacement carrier is returned on failure.
///
/// # Panics
///
/// Invalid arena handles in the input, rewrite destinations, or supplementary facts can panic
/// during validation; these are caller coherence obligations.
pub(super) fn rewrite_lowered_type_ids<'a>(
    mut lowered: LoweredMirUnit<'a>,
    rewrites: &[(TypeId, TypeId)],
    target_types: &TypeTable,
    variant_remap: &HashMap<DefId, DefId>,
    struct_remap: &HashMap<DefId, DefId>,
    remapped: &RemappedValidation,
    diagnostic_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let (mut program, context) = lowered.validated.into_parts();
    for function in &mut program.functions {
        rewrite_function_type_ids(function, rewrites);
        rewrite_function_variant_defs(function, variant_remap);
        rewrite_function_struct_defs(function, struct_remap);
    }
    for function in &mut lowered.generic_templates {
        rewrite_function_type_ids(function, rewrites);
        rewrite_function_variant_defs(function, variant_remap);
        rewrite_function_struct_defs(function, struct_remap);
    }
    for environment in &mut lowered.closure_environments {
        rewrite_type_id(&mut environment.value_ty, rewrites);
        for capture in &mut environment.captures {
            rewrite_type_id(&mut capture.ty, rewrites);
        }
    }
    for mono in &mut lowered.monomorphizations {
        for ty in &mut mono.key.type_args {
            rewrite_type_id(ty, rewrites);
        }
    }
    let mut target_snapshot = TypeTable::from_snapshot(target_types.snapshot())
        .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
    target_snapshot.copy_space_metadata_from(target_types);
    let target_snapshot: &'static TypeTable = Box::leak(Box::new(target_snapshot));
    let mut context = context.with_types(target_snapshot);
    rewrite_validation_type_ids(&mut context, rewrites);
    rewrite_validation_def_ids(&mut context, variant_remap, struct_remap);
    remapped.apply(&mut context);
    sync_context_closure_environments(&mut context, &lowered.closure_environments);
    lowered.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(lowered)
}

/// Rehome compiler-owned shape-size indices when a sibling or library MIR
/// unit is merged into the entry type table. Unlike a tensor type, a
/// `MirConstant::ShapeSize` stores an `IndexId` directly, so the ordinary
/// `TypeId` rewrite cannot move it across the package boundary. Re-intern the
/// full index expression and its parameter symbols in the entry namespace.
///
/// Both executable/template constants and generic runtime witnesses use the source index arena.
/// Extend `target_types`, snapshot it into a leaked table for the replacement validation context,
/// and apply the already-remapped aggregate facts before validating the new program.
///
/// # Errors
///
/// Returns snapshot or MIR-validation diagnostics. Destination arena growth is not rolled back
/// if validation fails; no replacement carrier is returned.
fn rewrite_lowered_shape_size_indices<'a>(
    mut lowered: LoweredMirUnit<'a>,
    source_types: &TypeTable,
    target_types: &mut TypeTable,
    param_symbols: &HashMap<Symbol, Symbol>,
    record_field_symbols: &HashMap<Symbol, Symbol>,
    remapped: &RemappedValidation,
    diagnostic_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let (mut program, context) = lowered.validated.into_parts();
    let mut rewrite_function = |function: &mut MirFunction| {
        let completed = radix_mir::generic::rewrite_function_constants(function, &mut |constant| {
            let MirConstant::ShapeSize { shape, .. } = constant else {
                return true;
            };
            *shape = import_shape_size_index(
                source_types,
                target_types,
                *shape,
                param_symbols,
                record_field_symbols,
            );
            true
        });
        // The callback never aborts the walk.
        debug_assert!(completed);
    };
    for function in &mut program.functions {
        rewrite_function(function);
    }
    for function in &mut lowered.generic_templates {
        rewrite_function(function);
    }
    for (_, params) in &mut lowered.generic_params {
        for param in params {
            if let Some(witness) = param.runtime_witness.as_mut() {
                *witness = import_shape_size_index(
                    source_types,
                    target_types,
                    *witness,
                    param_symbols,
                    record_field_symbols,
                );
            }
        }
    }
    for mono in &mut lowered.monomorphizations {
        for shape in &mut mono.key.shape_args {
            let remapped = import_shape_size_index(
                source_types,
                target_types,
                *shape,
                param_symbols,
                record_field_symbols,
            );
            *shape = radix_mir::generic::canonical_index(target_types, remapped);
        }
    }
    let mut target_snapshot = TypeTable::from_snapshot(target_types.snapshot())
        .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
    target_snapshot.copy_space_metadata_from(target_types);
    let target_snapshot: &'static TypeTable = Box::leak(Box::new(target_snapshot));
    let mut context = context.with_types(target_snapshot);
    remapped.apply(&mut context);
    lowered.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(lowered)
}

/// Recursively intern a shape-size expression in the destination index arena.
///
/// Parameter and runtime field-path symbols use the supplied maps, retaining unmapped symbols.
/// Other runtime-extent identities are copied, not rewritten as function/source identities.
fn import_shape_size_index(
    source_types: &TypeTable,
    target_types: &mut TypeTable,
    index: radix_module::semantic::IndexId,
    param_symbols: &HashMap<Symbol, Symbol>,
    record_field_symbols: &HashMap<Symbol, Symbol>,
) -> radix_module::semantic::IndexId {
    match source_types.get_index(index).clone() {
        IndexExpr::Tuple(items) => {
            let items = items
                .into_iter()
                .map(|item| {
                    import_shape_size_index(
                        source_types,
                        target_types,
                        item,
                        param_symbols,
                        record_field_symbols,
                    )
                })
                .collect();
            target_types.intern_index(IndexExpr::Tuple(items))
        }
        IndexExpr::Affine { base, offset } => {
            let base = import_shape_size_index(
                source_types,
                target_types,
                base,
                param_symbols,
                record_field_symbols,
            );
            target_types.intern_index(IndexExpr::Affine { base, offset })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = import_shape_size_index(
                source_types,
                target_types,
                lhs,
                param_symbols,
                record_field_symbols,
            );
            let rhs = import_shape_size_index(
                source_types,
                target_types,
                rhs,
                param_symbols,
                record_field_symbols,
            );
            target_types.intern_index(IndexExpr::Add { lhs, rhs })
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = import_shape_size_index(
                source_types,
                target_types,
                lhs,
                param_symbols,
                record_field_symbols,
            );
            let rhs = import_shape_size_index(
                source_types,
                target_types,
                rhs,
                param_symbols,
                record_field_symbols,
            );
            target_types.intern_index(IndexExpr::Subtract { lhs, rhs })
        }
        IndexExpr::Scale { base, factor } => {
            let base = import_shape_size_index(
                source_types,
                target_types,
                base,
                param_symbols,
                record_field_symbols,
            );
            target_types.intern_index(IndexExpr::Scale { base, factor })
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numerator = import_shape_size_index(
                source_types,
                target_types,
                numerator,
                param_symbols,
                record_field_symbols,
            );
            target_types.intern_index(IndexExpr::Divide { numerator, divisor })
        }
        IndexExpr::Param(symbol) => target_types.intern_index(IndexExpr::Param(
            param_symbols.get(&symbol).copied().unwrap_or(symbol),
        )),
        IndexExpr::Runtime(mut source) => {
            use radix_types::RuntimeExtentId;
            let fields = match &mut source {
                RuntimeExtentId::TensorFieldAxis { fields, .. }
                | RuntimeExtentId::ExpressionFieldAxis { fields, .. }
                | RuntimeExtentId::CallArgumentFieldAxis { fields, .. }
                | RuntimeExtentId::FunctionParameterFieldAxis { fields, .. } => Some(fields),
                _ => None,
            };
            if let Some(fields) = fields {
                for field in fields {
                    *field = record_field_symbols.get(field).copied().unwrap_or(*field);
                }
            }
            target_types.intern_index(IndexExpr::Runtime(source))
        }
        other => target_types.intern_index(other),
    }
}

/// Allocate distinct target keys for a sibling's source-span-indexed refinements.
fn rehome_space_refinement_spans(
    source: &TypeTable,
    target: &TypeTable,
) -> HashMap<(u32, u32), (u32, u32)> {
    fn collect_ref(space: &radix_types::SpaceRef, spans: &mut HashSet<(u32, u32)>) {
        use radix_types::SpaceRef;
        match space {
            SpaceRef::Named(_) => {}
            SpaceRef::Specialize { base, .. } => collect_ref(base, spans),
            SpaceRef::Apply { base, span } | SpaceRef::Refine { base, span } => {
                spans.insert(*span);
                collect_ref(base, spans);
            }
            SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | SpaceRef::Binder {
                domain: left,
                body: right,
                ..
            }
            | SpaceRef::Binary { left, right, .. }
            | SpaceRef::Relation { left, right } => {
                collect_ref(left, spans);
                collect_ref(right, spans);
            }
        }
    }
    fn collect(table: &TypeTable) -> HashSet<(u32, u32)> {
        let mut spans: HashSet<_> = table
            .space_refinements()
            .map(|(span, _)| span)
            .chain(table.space_applications().map(|(span, _)| span))
            .collect();
        for index in 0..table.type_count() {
            if let Type::Point(space) | Type::Field { domain: space, .. } =
                table.get(TypeId(u32::try_from(index).unwrap_or(u32::MAX)))
            {
                collect_ref(space, &mut spans);
            }
        }
        spans
    }
    let mut used = collect(target);
    let mut source_spans: Vec<_> = collect(source).into_iter().collect();
    source_spans.sort_unstable();
    let mut next = u32::MAX;
    let mut map = HashMap::new();
    for span in source_spans {
        let destination = if !used.contains(&span) {
            span
        } else {
            loop {
                let candidate = (next, next);
                if !used.contains(&candidate) {
                    break candidate;
                }
                let Some(prev) = next.checked_sub(1) else {
                    break candidate;
                };
                next = prev;
            }
        };
        used.insert(destination);
        map.insert(span, destination);
    }
    map
}

/// Transfer a sibling's checked space facts into the destination arenas.
/// Definition and symbol identities are source-local; arena handles must be imported.
#[allow(clippy::too_many_arguments)]
fn rehome_space_metadata(
    source: &TypeTable,
    target: &mut TypeTable,
    source_interner: &Interner,
    target_interner: &mut Interner,
    types: &[(TypeId, TypeId)],
    definitions: &HashMap<DefId, DefId>,
    variants: &HashMap<DefId, DefId>,
    params: &HashMap<Symbol, Symbol>,
    fields: &HashMap<Symbol, Symbol>,
    spans: &HashMap<(u32, u32), (u32, u32)>,
    next: &mut u32,
) -> Result<(), String> {
    use radix_types::{
        SpaceAxisDomain, SpaceAxisValue, SpacePredicateExpr, SpacePredicateProjectionStep,
    };

    fn value(
        value: &mut SpaceAxisValue,
        source: &TypeTable,
        target: &mut TypeTable,
        source_interner: &Interner,
        target_interner: &mut Interner,
        variants: &HashMap<DefId, DefId>,
        params: &HashMap<Symbol, Symbol>,
        fields: &HashMap<Symbol, Symbol>,
    ) -> Result<(), String> {
        match value {
            SpaceAxisValue::Text(symbol) => {
                *symbol = remap_symbol(*symbol, source_interner, target_interner)
            }
            SpaceAxisValue::SizeExpr(index) => {
                *index = import_shape_size_index(source, target, *index, params, fields)
            }
            SpaceAxisValue::EnumVariant(def) => {
                *def = variants
                    .get(def)
                    .copied()
                    .or_else(|| def.is_builtin().then_some(*def))
                    .ok_or_else(|| {
                        "space coordinate variant has no destination identity".to_owned()
                    })?;
            }
            SpaceAxisValue::Int(_)
            | SpaceAxisValue::FloatBits(_)
            | SpaceAxisValue::Bool(_)
            | SpaceAxisValue::Nil => {}
            SpaceAxisValue::Point(_) => {
                return Err(
                    "structured point coordinate value lowering is not yet supported".to_owned(),
                );
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn predicate(
        expr: &mut SpacePredicateExpr,
        source: &TypeTable,
        target: &mut TypeTable,
        source_interner: &Interner,
        target_interner: &mut Interner,
        type_map: &[(TypeId, TypeId)],
        variants: &HashMap<DefId, DefId>,
        params: &HashMap<Symbol, Symbol>,
        fields: &HashMap<Symbol, Symbol>,
    ) -> Result<(), String> {
        match expr {
            SpacePredicateExpr::Value(v) => value(
                v,
                source,
                target,
                source_interner,
                target_interner,
                variants,
                params,
                fields,
            ),
            SpacePredicateExpr::Axis(_) => Ok(()),
            SpacePredicateExpr::Projection { steps, ty, .. } => {
                for step in steps {
                    match step {
                        SpacePredicateProjectionStep::Axis { name, .. }
                        | SpacePredicateProjectionStep::Method { name, .. } => {
                            *name = remap_symbol(*name, source_interner, target_interner);
                        }
                    }
                }
                *ty = type_map
                    .iter()
                    .find_map(|(from, to)| (*from == *ty).then_some(*to))
                    .unwrap_or(*ty);
                Ok(())
            }
            SpacePredicateExpr::Unary { operand, .. } => predicate(
                operand,
                source,
                target,
                source_interner,
                target_interner,
                type_map,
                variants,
                params,
                fields,
            ),
            SpacePredicateExpr::Binary { lhs, rhs, .. } => {
                predicate(
                    lhs,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )?;
                predicate(
                    rhs,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )
            }
            SpacePredicateExpr::InRange {
                value, start, end, ..
            } => {
                predicate(
                    value,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )?;
                predicate(
                    start,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )?;
                predicate(
                    end,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )
            }
            SpacePredicateExpr::InList {
                value, elements, ..
            } => {
                predicate(
                    value,
                    source,
                    target,
                    source_interner,
                    target_interner,
                    type_map,
                    variants,
                    params,
                    fields,
                )?;
                for element in elements {
                    predicate(
                        element,
                        source,
                        target,
                        source_interner,
                        target_interner,
                        type_map,
                        variants,
                        params,
                        fields,
                    )?;
                }
                Ok(())
            }
        }
    }

    let mut domains: Vec<_> = source
        .space_domains()
        .map(|(_, domain)| domain.clone())
        .collect();
    domains.sort_by_key(|domain| domain.space_def_id.0);
    // WHY per-destination keys: a derived domain (`space Patches = Patch<size 16>`)
    // shares its base domain's axis/method `DefId`s in the source arena, while a
    // canonical destination domain reconstructed from an imported interface may
    // carry distinct per-domain member identities (equal `origin`, different
    // `DefId`). Keying by source member alone would reject that legitimate pair
    // as conflicting identities; keying by (destination domain, source member)
    // keeps each domain's remap consistent with its own canonical axes.
    let mut members: HashMap<(DefId, DefId), DefId> = HashMap::new();
    for domain in &domains {
        let destination = definitions
            .get(&domain.space_def_id)
            .copied()
            .ok_or_else(|| "space declaration has no destination identity".to_owned())?;
        if let Some(existing) = target.space_domain(destination) {
            for axis in &domain.axes {
                let name = source_interner.resolve(axis.name);
                let target_axis = existing
                    .axes
                    .iter()
                    .find(|candidate| {
                        target_interner.resolve(candidate.name) == name
                            && candidate.order == axis.order
                    })
                    .ok_or_else(|| "canonical space axis does not match its source".to_owned())?;
                if axis.origin.is_some()
                    && target_axis.origin.is_some()
                    && axis.origin != target_axis.origin
                {
                    return Err("canonical space axis origin mismatch".to_owned());
                }
                if members
                    .insert((destination, axis.def_id), target_axis.def_id)
                    .is_some_and(|old| old != target_axis.def_id)
                {
                    return Err("space axis has conflicting destination identities".to_owned());
                }
            }
            for method in &domain.methods {
                let name = source_interner.resolve(method.name);
                let target_method = existing
                    .methods
                    .iter()
                    .find(|candidate| {
                        target_interner.resolve(candidate.name) == name
                            && candidate.order == method.order
                    })
                    .ok_or_else(|| "canonical space method does not match its source".to_owned())?;
                if method.origin.is_some()
                    && target_method.origin.is_some()
                    && method.origin != target_method.origin
                {
                    return Err("canonical space method origin mismatch".to_owned());
                }
                if members
                    .insert((destination, method.def_id), target_method.def_id)
                    .is_some_and(|old| old != target_method.def_id)
                {
                    return Err("space method has conflicting destination identities".to_owned());
                }
            }
        }
    }
    for domain in &domains {
        let destination = definitions[&domain.space_def_id];
        for member in domain
            .axes
            .iter()
            .map(|axis| axis.def_id)
            .chain(domain.methods.iter().map(|method| method.def_id))
        {
            if let std::collections::hash_map::Entry::Vacant(slot) =
                members.entry((destination, member))
            {
                let id = DefId(*next);
                *next = next
                    .checked_add(1)
                    .ok_or_else(|| "space member identity exhaustion".to_owned())?;
                slot.insert(id);
            }
        }
    }
    for mut domain in domains {
        let destination = definitions[&domain.space_def_id];
        if target.space_domain(destination).is_some() {
            continue;
        }
        domain.space_def_id = destination;
        for name in &mut domain.type_param_names {
            *name = remap_symbol(*name, source_interner, target_interner);
        }
        for axis in &mut domain.axes {
            axis.def_id = members[&(destination, axis.def_id)];
            axis.name = remap_symbol(axis.name, source_interner, target_interner);
            axis.ty = types
                .iter()
                .find_map(|(from, to)| (*from == axis.ty).then_some(*to))
                .unwrap_or(axis.ty);
            axis.extent = import_shape_size_index(source, target, axis.extent, params, fields);
            match &mut axis.domain {
                SpaceAxisDomain::Values(values) => {
                    for v in values {
                        value(
                            v,
                            source,
                            target,
                            source_interner,
                            target_interner,
                            variants,
                            params,
                            fields,
                        )?;
                    }
                }
                SpaceAxisDomain::IntRange { start, end, .. } => {
                    value(
                        start,
                        source,
                        target,
                        source_interner,
                        target_interner,
                        variants,
                        params,
                        fields,
                    )?;
                    value(
                        end,
                        source,
                        target,
                        source_interner,
                        target_interner,
                        variants,
                        params,
                        fields,
                    )?;
                }
                SpaceAxisDomain::Space(space_ref) => match space_ref {
                    radix_types::SpaceRef::Named(def_id) => {
                        *def_id = *definitions.get(def_id).ok_or_else(|| {
                            "nested space axis domain has no destination identity".to_owned()
                        })?;
                    }
                    _ => {
                        return Err(
                            "nested non-named space axis domain lowering is not yet supported"
                                .to_owned(),
                        );
                    }
                },
            }
        }
        for method in &mut domain.methods {
            method.def_id = members[&(destination, method.def_id)];
            method.name = remap_symbol(method.name, source_interner, target_interner);
            method.return_ty = types
                .iter()
                .find_map(|(from, to)| (*from == method.return_ty).then_some(*to))
                .unwrap_or(method.return_ty);
            for dependency in &mut method.axis_deps {
                *dependency = *members
                    .get(&(destination, *dependency))
                    .ok_or_else(|| "space method axis has no destination identity".to_owned())?;
            }
            for (name, index) in &mut method.size_bindings {
                *name = remap_symbol(*name, source_interner, target_interner);
                *index = import_shape_size_index(source, target, *index, params, fields);
            }
        }
        predicate(
            &mut domain.predicate,
            source,
            target,
            source_interner,
            target_interner,
            types,
            variants,
            params,
            fields,
        )?;
        target.register_space_domain(destination, domain);
    }
    for (span, source_predicate) in source.space_refinements() {
        let mut remapped = source_predicate.clone();
        predicate(
            &mut remapped,
            source,
            target,
            source_interner,
            target_interner,
            types,
            variants,
            params,
            fields,
        )?;
        let destination = spans
            .get(&span)
            .copied()
            .ok_or_else(|| "space refinement has no destination key".to_owned())?;
        target.register_space_refinement(destination, remapped);
    }
    for (span, witness) in source.space_applications() {
        let Some(destination) = spans.get(&span).copied() else {
            continue;
        };
        if target.space_application(destination).is_some() {
            continue;
        }
        let root_def_id = definitions
            .get(&witness.root_def_id)
            .copied()
            .unwrap_or(witness.root_def_id);
        let generic_args = witness
            .generic_args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(ty) => radix_types::AppliedArg::Type(
                    types
                        .iter()
                        .find_map(|(from, to)| (*from == *ty).then_some(*to))
                        .unwrap_or(*ty),
                ),
                radix_types::AppliedArg::Size(index) => radix_types::AppliedArg::Size(
                    import_shape_size_index(source, target, *index, params, fields),
                ),
                radix_types::AppliedArg::Policy(policy) => {
                    radix_types::AppliedArg::Policy(match policy {
                        radix_types::GenericPolicyArg::Policy(name) => {
                            radix_types::GenericPolicyArg::Policy(
                                params.get(name).copied().unwrap_or(*name),
                            )
                        }
                        radix_types::GenericPolicyArg::Param(name) => {
                            radix_types::GenericPolicyArg::Param(
                                params.get(name).copied().unwrap_or(*name),
                            )
                        }
                        other => *other,
                    })
                }
            })
            .collect();
        let value_args = witness
            .value_args
            .iter()
            .map(|arg| radix_types::SpaceWitnessArg {
                def_id: definitions.get(&arg.def_id).copied().unwrap_or(arg.def_id),
                ty: types
                    .iter()
                    .find_map(|(from, to)| (*from == arg.ty).then_some(*to))
                    .unwrap_or(arg.ty),
            })
            .collect();
        target.register_space_application(
            destination,
            radix_types::SpaceApplicationWitness {
                root_def_id,
                generic_args,
                value_args,
                dependent_value_args: witness.dependent_value_args.clone(),
                constant_domain: None,
            },
        );
    }
    Ok(())
}

/// Re-intern executable and validation/capture text into the entry interner, then revalidate.
///
/// Use the post-lowering source interner: runtime text may not exist in the analyzed interner.
/// Record-field and type/index-parameter symbols live in the semantic type arena, so they are
/// remapped in a slot-preserving snapshot before validation. The context receives an owned
/// destination-interner clone; `lowered.interner` remains the source for the later template pass.
/// This is an intermediate carrier state: use the validation context's interner for rewritten
/// executable text, not the still-source `lowered.interner`. Apply the template pass once with
/// that source interner.
///
/// # Errors
///
/// Returns diagnostics for a malformed type snapshot or invalid rewritten MIR. Target interning
/// is not rolled back on failure.
fn remap_lowered_program_text_symbols<'a>(
    mut lowered: LoweredMirUnit<'a>,
    source: &Interner,
    target: &mut Interner,
    diagnostic_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let (mut program, mut context) = lowered.validated.into_parts();
    remap_program_text_symbols(&mut program, source, target);
    remap_closure_environment_symbols(&mut lowered.closure_environments, source, target);
    for fields in context.struct_fields.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|(name, ty)| (remap_metadata_symbol(name, source, target), ty))
            .collect();
    }
    for order in context.struct_field_order.values_mut() {
        for name in order {
            *name = remap_metadata_symbol(*name, source, target);
        }
    }
    for order in context.variant_field_order.values_mut() {
        for name in order {
            *name = remap_metadata_symbol(*name, source, target);
        }
    }
    for params in context.struct_type_params.values_mut() {
        for param in params {
            *param = remap_metadata_symbol(*param, source, target);
        }
    }
    for params in context.enum_type_params.values_mut() {
        for param in params {
            *param = remap_metadata_symbol(*param, source, target);
        }
    }
    for fields in context.optional_struct_fields.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|name| remap_metadata_symbol(name, source, target))
            .collect();
    }
    for fields in context.nullable_struct_fields.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|name| remap_metadata_symbol(name, source, target))
            .collect();
    }
    for fields in context.mutable_struct_fields.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|name| remap_metadata_symbol(name, source, target))
            .collect();
    }
    for fields in context.json_struct_field_keys.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|(name, key)| (remap_metadata_symbol(name, source, target), key))
            .collect();
    }
    for fields in context.variant_fields.values_mut() {
        *fields = std::mem::take(fields)
            .into_iter()
            .map(|(name, ty)| (remap_metadata_symbol(name, source, target), ty))
            .collect();
    }
    // Rehome symbols embedded in both record and parameter types. The field and generic-parameter
    // side tables above are already re-interned; leaving the semantic `Type::Param` / `IndexExpr::Param`
    // symbols source-local while switching the context interner below makes generic validation
    // bind against unrelated destination symbols. The snapshot rewrite preserves every arena slot.
    let has_embedded_symbols = (0..context.types.type_count()).any(|index| {
        matches!(
            context
                .types
                .get(TypeId(u32::try_from(index).unwrap_or(u32::MAX))),
            Type::Record(_) | Type::Param(_)
        )
    }) || (0..context.types.index_count()).any(|index| {
        matches!(
            context.types.get_index(radix_module::semantic::IndexId(
                u32::try_from(index).unwrap_or(u32::MAX),
            )),
            IndexExpr::Param(_)
        )
    });
    if has_embedded_symbols || context.types.has_space_metadata() {
        let mut snapshot = context.types.snapshot();
        snapshot.remap_record_field_symbols(|symbol| remap_symbol(symbol, source, target));
        snapshot.remap_param_symbols(|symbol| remap_symbol(symbol, source, target));
        let mut remapped_types = TypeTable::from_snapshot(snapshot)
            .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
        remapped_types.copy_space_metadata_from(&context.types);
        remapped_types.remap_space_metadata_symbols(|symbol| remap_symbol(symbol, source, target));
        context = context.with_owned_types(remapped_types);
    }
    for row in lowered.device_function_metadata.values_mut() {
        if let Some(field) = row.lane_domain_field.as_mut() {
            *field = remap_metadata_symbol(*field, source, target);
        }
        if let Some(suffix) = row.symbol_suffix.as_mut() {
            *suffix = remap_metadata_symbol(*suffix, source, target);
        }
    }
    context.interner = radix_mir::MirInterner::Owned(std::sync::Arc::new(target.clone()));
    sync_context_closure_environments(&mut context, &lowered.closure_environments);
    lowered.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(lowered)
}

/// Consumer-local identities of imported sibling struct methods, each paired
/// with the linked definition the call rewrite resolves the same
/// `(struct, method)` to.
///
/// A method call through a contract-typed value lowers one dispatch arm per
/// implementor, against the identity the importing analysis allocated for the
/// method. The HIR call rewrite never sees those arms (the receiver is a
/// contract, not a struct), so the link names the linked definition here and
/// the unit's source rewrite applies it to the lowered program.
fn imported_method_source_rewrites(
    analysis: &radix_module::driver::AnalyzedModule,
    unit_path: &Path,
    method_targets: &HashMap<PathBuf, HashMap<(DefId, String), DefId>>,
) -> Vec<((PathBuf, DefId), DefId)> {
    let Some(targets) = method_targets.get(unit_path) else {
        return Vec::new();
    };
    analysis
        .resolver
        .imported_file_method_identities()
        .into_iter()
        .filter_map(|(method_def, owner_def, _, _, name)| {
            let linked = targets.get(&(owner_def, analysis.interner.resolve(name).to_owned()))?;
            Some(((unit_path.to_path_buf(), method_def), *linked))
        })
        .collect()
}

/// Apply path-qualified source-definition rewrites to executable MIR and capture metadata.
///
/// Signature, method, and external-identity keys follow the same mapping. Absent entries retain
/// their IDs. Templates and generic policy metadata are handled by `rewrite_generic_identity`.
///
/// # Errors
///
/// Consumes the old token and returns diagnostics if the rewritten program fails validation.
fn rewrite_lowered_program_sources<'a>(
    mut lowered: LoweredMirUnit<'a>,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
    diagnostic_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let (mut program, mut context) = lowered.validated.into_parts();
    rewrite_program_sources(&mut program, unit_path, source_rewrites);
    rewrite_closure_environment_sources(
        &mut lowered.closure_environments,
        unit_path,
        source_rewrites,
    );
    let rewrite = |def: DefId| {
        source_rewrites
            .get(&(unit_path.to_path_buf(), def))
            .copied()
            .unwrap_or(def)
    };
    context.functions = std::mem::take(&mut context.functions)
        .into_iter()
        .map(|(def, signature)| (rewrite(def), signature))
        .collect();
    context.method_defs = std::mem::take(&mut context.method_defs)
        .into_iter()
        .map(rewrite)
        .collect();
    context.external_function_identities =
        std::mem::take(&mut context.external_function_identities)
            .into_iter()
            .map(|(def, identity)| (rewrite(def), identity))
            .collect();
    sync_context_closure_environments(&mut context, &lowered.closure_environments);
    lowered.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(lowered)
}

/// Re-intern extracted template text and generic parameter names in the merged interner.
///
/// The carrier's interner still owns the source symbols. This supplements the executable-body
/// symbol pass and does not independently validate templates or replace the carrier interner.
fn remap_templates_text_symbols<'a>(
    mut lowered: LoweredMirUnit<'a>,
    target: &mut Interner,
) -> LoweredMirUnit<'a> {
    let source = lowered.interner.clone();
    for template in &mut lowered.generic_templates {
        remap_function_text_symbols(template, &source, target);
    }
    // Generic param names must land in the merged interner too: template
    // shape params re-intern by name on type import, so shape-binding keys
    // (param names) and template shape symbols have to agree on one table.
    for (_, params) in &mut lowered.generic_params {
        for param in params {
            param.name = remap_symbol(param.name, &source, target);
        }
    }
    for provider in &mut lowered.tensor_edge_policy_metadata.providers {
        if let Some(name) = &mut provider.policy_name {
            *name = remap_symbol(*name, &source, target);
        }
    }
    for mono in &mut lowered.monomorphizations {
        for policy in &mut mono.key.policy_args {
            *policy = remap_symbol(*policy, &source, target);
        }
    }
    lowered
}

/// Rewrite template/parameter sources and portable tensor-edge-policy identities together.
///
/// Source rewrites are path-qualified; nominal rewrites move policy/type identities. Callback
/// lookup prefers the provided method targets, then source rewrites, then the unchanged ID.
/// `None` means no method-target lookup is available. No executable MIR or proof token changes.
/// All maps must describe this unit; callback method lookup uses the policy's nominal identity
/// after applying `nominal_rewrites`, not its original source-local number.
fn rewrite_generic_identity<'a>(
    mut lowered: LoweredMirUnit<'a>,
    unit_path: &Path,
    source_rewrites: &SourceRewrites,
    nominal_rewrites: &HashMap<DefId, DefId>,
    method_targets: Option<&HashMap<(DefId, String), DefId>>,
) -> LoweredMirUnit<'a> {
    rewrite_templates_sources(&mut lowered.generic_templates, unit_path, source_rewrites);
    rewrite_generic_param_sources(&mut lowered.generic_params, unit_path, source_rewrites);
    let rewrite_def = |source: DefId| {
        source_rewrites
            .get(&(unit_path.to_path_buf(), source))
            .copied()
            .unwrap_or(source)
    };
    for site in &mut lowered.tensor_edge_policy_metadata.generic_limes {
        site.source = rewrite_def(site.source);
    }
    for site in &mut lowered.tensor_edge_policy_metadata.generic_sorts {
        site.source = rewrite_def(site.source);
    }
    for site in &mut lowered.tensor_edge_policy_metadata.generic_tensor_policies {
        site.source = rewrite_def(site.source);
    }
    for mono in &mut lowered.monomorphizations {
        mono.key.source = rewrite_def(mono.key.source);
    }
    for provider in &mut lowered.tensor_edge_policy_metadata.providers {
        if let MirTensorEdgePolicySelector::Custom {
            policy_def,
            remap,
            transform,
        } = &mut provider.selector
        {
            *policy_def = nominal_rewrites
                .get(policy_def)
                .copied()
                .unwrap_or(*policy_def);
            let rewrite_callback = |method: &str, callback: DefId| {
                method_targets
                    .and_then(|targets| targets.get(&(*policy_def, method.to_owned())).copied())
                    .or_else(|| {
                        source_rewrites
                            .get(&(unit_path.to_path_buf(), callback))
                            .copied()
                    })
                    .unwrap_or(callback)
            };
            *remap = rewrite_callback("remap", *remap);
            *transform = transform.map(|callback| rewrite_callback("transform", callback));
        }
        if let Some(policy_type) = &mut provider.policy_type {
            rewrite_tensor_edge_type_identity(policy_type, nominal_rewrites);
        }
        if let Some(element_type) = &mut provider.element_type {
            rewrite_tensor_edge_type_identity(element_type, nominal_rewrites);
        }
    }
    lowered
}

/// Remap nominal definitions recursively through portable tensor-edge type identities.
///
/// Only type arguments recurse; shape arguments, field names, and primitive/policy leaves retain
/// their values because this pass changes definition identity, not symbols or dimensions.
fn rewrite_tensor_edge_type_identity(
    identity: &mut radix_mir_lower::lower::MirTensorEdgeTypeIdentity,
    rewrites: &HashMap<DefId, DefId>,
) {
    use radix_mir_lower::lower::{MirTensorEdgeAppliedArg, MirTensorEdgeTypeIdentity};

    match identity {
        MirTensorEdgeTypeIdentity::Struct(definition)
        | MirTensorEdgeTypeIdentity::Enum(definition)
        | MirTensorEdgeTypeIdentity::Interface(definition) => {
            *definition = rewrites.get(definition).copied().unwrap_or(*definition);
        }
        MirTensorEdgeTypeIdentity::Applied(base, args) => {
            rewrite_tensor_edge_type_identity(base, rewrites);
            for argument in args {
                if let MirTensorEdgeAppliedArg::Type(ty) = argument {
                    rewrite_tensor_edge_type_identity(ty, rewrites);
                }
            }
        }
        MirTensorEdgeTypeIdentity::Array(inner)
        | MirTensorEdgeTypeIdentity::Option(inner)
        | MirTensorEdgeTypeIdentity::Ref(_, inner)
        | MirTensorEdgeTypeIdentity::Tensor(inner, _)
        | MirTensorEdgeTypeIdentity::Vector(inner, _)
        | MirTensorEdgeTypeIdentity::Matrix(inner, _)
        | MirTensorEdgeTypeIdentity::Sparse(inner, _) => {
            rewrite_tensor_edge_type_identity(inner, rewrites);
        }
        MirTensorEdgeTypeIdentity::Tuple(items)
        | MirTensorEdgeTypeIdentity::Union(items)
        | MirTensorEdgeTypeIdentity::Intersection(items) => {
            for item in items {
                rewrite_tensor_edge_type_identity(item, rewrites);
            }
        }
        MirTensorEdgeTypeIdentity::Record(fields) => {
            for (_, field_ty) in fields {
                rewrite_tensor_edge_type_identity(field_ty, rewrites);
            }
        }
        MirTensorEdgeTypeIdentity::Primitive(_)
        | MirTensorEdgeTypeIdentity::BuiltinPolicy(_)
        | MirTensorEdgeTypeIdentity::SizedNumeric(_, _)
        | MirTensorEdgeTypeIdentity::ModularWord(_)
        | MirTensorEdgeTypeIdentity::SaturatingWord(_)
        | MirTensorEdgeTypeIdentity::PolicyFloat(_, _)
        | MirTensorEdgeTypeIdentity::SizedInstant(_) => {}
    }
}

/// Collect a unit's device roles and public kernel-entry definitions in merged source space.
///
/// Private helpers contribute roles as well as annotated entries. Siblings supply source rewrites;
/// `None` keeps the entry unit's own IDs unchanged. Conflicting role keys overwrite existing
/// values here; source-identity coherence must be established separately before composition.
fn collect_consumer_device_facts(
    analysis: &radix_module::driver::AnalyzedModule,
    unit_path: &Path,
    source_rewrites: Option<&SourceRewrites>,
    device_roles: &mut HashMap<DefId, radix_mir::MirDeviceRole>,
    launch_entries: &mut HashSet<DefId>,
) {
    let remap = |def: DefId| -> DefId {
        source_rewrites
            .and_then(|rewrites| rewrites.get(&(unit_path.to_path_buf(), def)).copied())
            .unwrap_or(def)
    };
    for (def, role) in radix_mir::device_roles_from_hir(&analysis.hir) {
        device_roles.insert(remap(def), role);
    }
    for (def, role) in radix_mir::device_entry_roles_from_hir(&analysis.hir, &analysis.interner) {
        if role == radix_mir::MirDeviceRole::Kernel {
            launch_entries.insert(remap(def));
        }
    }
}

/// Join import-item-keyed device routes to the linker's synthetic template sources.
///
/// Match the caller path, import definition, and route name against `links.calls`. An unmatched
/// route contributes nothing; an empty result does not prove that the unit has no device imports.
/// The source route map is borrowed and remains unchanged.
fn joined_imported_device_routes<'routes>(
    unit_routes: impl IntoIterator<
        Item = (
            &'routes DefId,
            &'routes Vec<radix_mir_lower::lower::ImportedDeviceRoute>,
        ),
    >,
    links: &PackageMirLinks,
    caller_path: &Path,
) -> Vec<(DefId, radix_mir_lower::lower::ImportedDeviceRoute)> {
    let mut joined = Vec::new();
    for (import_def_id, routes) in unit_routes {
        for route in routes {
            let Some(synthetic) = links.calls.get(&(
                caller_path.to_path_buf(),
                *import_def_id,
                route.identity.name.clone(),
            )) else {
                continue;
            };
            joined.push((*synthetic, route.clone()));
        }
    }
    joined
}

/// Append monomorphization records whose `(function, key)` pair is not yet recorded.
fn merge_monomorphizations(
    target: &mut Vec<radix_mir::MirMonomorphization>,
    incoming: Vec<radix_mir::MirMonomorphization>,
) {
    for mono in incoming {
        if target
            .iter()
            .any(|existing| existing.function == mono.function && existing.key == mono.key)
        {
            continue;
        }
        target.push(mono);
    }
}

/// Append registrations whose specialization key has not already been registered.
///
/// Existing entries win key conflicts, even if the incoming registration's other fields differ.
fn merge_imported_device_registrations(
    target: &mut Vec<radix_mir_lower::lower::ImportedDeviceRegistration>,
    incoming: Vec<radix_mir_lower::lower::ImportedDeviceRegistration>,
) {
    for registration in incoming {
        if target
            .iter()
            .any(|existing| existing.key == registration.key)
        {
            continue;
        }
        target.push(registration);
    }
}

/// Union complete provider/site rows while preserving the existing vector order.
///
/// Equality of whole rows suppresses duplicates; differing rows are not reconciled by key here.
/// Helper policy rows join here too; an appended unit must shift their function identities first.
fn merge_tensor_edge_policy_sites_without_helpers(
    target: &mut MirTensorEdgePolicyMetadata,
    incoming: &MirTensorEdgePolicyMetadata,
) {
    let mut catalog = incoming.clone();
    catalog.generic_tensor_policy_helpers.clear();
    merge_tensor_edge_policy_metadata(target, &catalog);
}

/// Shift helper policy-site function identities by an appended unit's offset.
///
/// # Errors
/// Returns the shared function-id overflow diagnostic when a shifted helper id does not fit.
fn shift_tensor_policy_helper_sites(
    metadata: &mut MirTensorEdgePolicyMetadata,
    offset: u32,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    if offset == 0 {
        return Ok(());
    }
    for site in &mut metadata.generic_tensor_policy_helpers {
        site.helper = checked_shifted_function_id(site.helper, offset, path)?;
    }
    Ok(())
}

fn merge_tensor_edge_policy_metadata(
    target: &mut MirTensorEdgePolicyMetadata,
    incoming: &MirTensorEdgePolicyMetadata,
) {
    for provider in &incoming.providers {
        if !target.providers.contains(provider) {
            target.providers.push(provider.clone());
        }
    }
    for site in &incoming.generic_limes {
        if !target.generic_limes.contains(site) {
            target.generic_limes.push(*site);
        }
    }
    for site in &incoming.generic_sorts {
        if !target.generic_sorts.contains(site) {
            target.generic_sorts.push(site.clone());
        }
    }
    for site in &incoming.generic_tensor_policies {
        if !target.generic_tensor_policies.contains(site) {
            target.generic_tensor_policies.push(site.clone());
        }
    }
    for site in &incoming.generic_tensor_policy_helpers {
        if !target.generic_tensor_policy_helpers.contains(site) {
            target.generic_tensor_policy_helpers.push(site.clone());
        }
    }
}

/// Shift template IDs and embedded function/environment references by a checked append offset.
///
/// The caller must preflight all relevant IDs; this helper uses unchecked arithmetic and does
/// not shift source definitions or function-local IDs.
fn shift_templates(templates: &mut [MirFunction], offset: u32) {
    if offset == 0 {
        return;
    }
    for template in templates {
        shift_function_id(&mut template.id, offset);
        for block in &mut template.blocks {
            for statement in &mut block.statements {
                shift_statement_ids(statement, offset);
            }
            shift_terminator_ids(&mut block.terminator, offset);
        }
    }
}

/// Resolve remaining cross-unit generic calls after all executable parts have been appended.
///
/// Templates/parameter metadata must already use merged symbols, source definitions, and types.
/// The imported-device index and consumer role/entry facts feed the same specialization call;
/// extra validation facts, when present, are joined with entry-owned struct metadata. Empty
/// templates only replace the stored template/parameter vectors and return the carrier unchanged.
/// Otherwise a cloned, extended type table is leaked and a new validated context is built.
/// Unlike append-time specialization, this final call requires tensor-edge policy providers and
/// linked callbacks instead of deferring new instances that lack them. This is not a general
/// unresolved-definition check and does not certify unrelated backend capabilities.
///
/// # Errors
///
/// Returns snapshot, specialization/device-composition, or MIR-validation diagnostics. Named
/// lowering issues are preserved; no partially specialized carrier is returned.
#[allow(clippy::type_complexity)]
fn instantiate_package_generics<'a>(
    mut merged: LoweredMirUnit<'a>,
    templates: Vec<MirFunction>,
    generic_params: Vec<(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)>,
    diagnostic_path: &Path,
    extra_validation: Option<&RemappedValidation>,
    imported_devices: &radix_mir_lower::lower::ImportedDeviceIndex,
    consumer_device_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &HashSet<DefId>,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    if templates.is_empty() {
        merged.generic_templates = templates;
        merged.generic_params = generic_params;
        return Ok(merged);
    }
    let mut types =
        radix_types::TypeTable::from_snapshot(merged.validated.validation().types.snapshot())
            .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
    // The portable snapshot omits checked space facts; this is an in-memory clone of the
    // same arena and identity space, so validation still needs those facts.
    types.copy_space_metadata_from(&merged.validated.validation().types);
    types
        .absence_aware_predicates
        .clone_from(&merged.validated.validation().types.absence_aware_predicates);
    // Specialization needs the joined imported-device index to register concrete instances
    // and reject signature-only routes. Consumer-local roles and launch entries join the
    // same composition call, so there is no second, competing source of device facts.
    let (mut program, prior_context) = merged.validated.into_parts();
    let joined_validation =
        extra_validation.map(|validation| validation.joined_with_context(&prior_context));
    let (extra, registrations) =
        radix_mir_lower::lower::instantiate_merged_generic_calls_with_closure_environments(
            &mut program,
            &templates,
            &generic_params,
            &mut types,
            &merged.interner,
            joined_validation
                .as_ref()
                .map(|validation| validation.struct_metadata())
                .as_ref(),
            &mut merged.device_function_metadata,
            imported_devices,
            consumer_device_roles,
            consumer_launch_entries,
            &merged.tensor_edge_policy_metadata,
            true,
            &merged.monomorphizations,
            &mut merged.closure_environments,
        )
        .map_err(|errors| {
            errors
                .into_iter()
                // Preserve named issues such as `imported_device_body_missing`: consumers
                // distinguish unsupported device composition without matching localized prose.
                .map(|error| mir_error_diag(diagnostic_path, error))
                .collect::<Vec<_>>()
        })?;
    merge_monomorphizations(&mut merged.monomorphizations, extra);
    merge_imported_device_registrations(&mut merged.imported_device_registrations, registrations);
    merged.generic_templates = templates;
    merged.generic_params = generic_params;
    let types: &'static radix_types::TypeTable = Box::leak(Box::new(types));
    let mut context = prior_context.with_types(types);
    sync_context_closure_environments(&mut context, &merged.closure_environments);
    context.layouts = radix_mir::MirLayoutTable::from_types(types);
    if let Some(extra) = extra_validation {
        extra.apply(&mut context);
    }
    merged.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(merged)
}

/// Rewrite signature/storage/value types and explicit definition-call type arguments.
///
/// Try-call terminators need their own argument rewrite because ordinary statement traversal
/// does not visit them. Function-local identity and control-flow structure remain unchanged.
fn rewrite_function_type_ids(function: &mut MirFunction, rewrites: &[(TypeId, TypeId)]) {
    rewrite_type_id(&mut function.return_ty, rewrites);
    if let Some(error_ty) = &mut function.error_ty {
        rewrite_type_id(error_ty, rewrites);
    }
    for param in &mut function.params {
        rewrite_type_id(&mut param.ty, rewrites);
    }
    for local in &mut function.locals {
        rewrite_type_id(&mut local.ty, rewrites);
    }
    for temp in &mut function.temps {
        rewrite_type_id(&mut temp.ty, rewrites);
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            rewrite_statement_type_id(statement, rewrites);
        }
        // Failable generic callees carry the same imported-unit type
        // args as direct calls; rewrite them on the try edge too.
        if let MirTerminatorKind::TryCall { callee, .. } = &mut block.terminator.kind
            && let MirCallee::Definition { type_args, .. } = callee
        {
            for type_arg in type_args {
                rewrite_type_id(type_arg, rewrites);
            }
        }
    }
}

/// Apply the first matching semantic type substitution and discard the old layout ID.
///
/// An absent match leaves the entire `MirType` unchanged. The destination semantic ID must be
/// valid in the table the caller will install; this helper does not validate it. Substitution is
/// simultaneous, not transitive: a replacement is not looked up again in the same rewrite list.
pub(super) fn rewrite_type_id(ty: &mut radix_mir::MirType, rewrites: &[(TypeId, TypeId)]) {
    if let Some((_, to)) = rewrites.iter().find(|(from, _)| ty.semantic_id() == *from) {
        *ty = radix_mir::MirType::semantic(*to);
    }
}

/// Rewrite statement-owned value, aggregate, runtime, and direct-definition argument types.
///
/// Conversion source/target types and runtime type-check types are independent of return types
/// and must move too. This does not recurse into operand payloads or change storage IDs.
pub(super) fn rewrite_statement_type_id(
    statement: &mut MirStatement,
    rewrites: &[(TypeId, TypeId)],
) {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => rewrite_type_id(&mut value.ty, rewrites),
        MirStatementKind::Call { callee, .. } => {
            // A generic callee's explicit type args are semantic types from
            // the imported unit's table; unrewritten ids alias unrelated
            // entry types after the merge (size literals become arbitrary
            // shapes and monomorphization rejects the kind).
            if let MirCallee::Definition { type_args, .. } = callee {
                for type_arg in type_args {
                    rewrite_type_id(type_arg, rewrites);
                }
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            rewrite_type_id(&mut call.return_ty, rewrites);
            match &mut call.intrinsic {
                MirIntrinsic::Convert(conversion) => {
                    // A conversion carries both source and target types outside
                    // the ordinary call return type. Imported units get their
                    // semantic type ids rewritten into the merged entry table;
                    // leaving either side behind makes the validator compare a
                    // remapped operand against a source-local conversion type.
                    rewrite_type_id(&mut conversion.source_ty, rewrites);
                    rewrite_type_id(&mut conversion.target_ty, rewrites);
                }
                MirIntrinsic::TypeCheck(check) => {
                    // The checked type is separate from the bool return type.
                    // A source-local id can name a different carrier after linking.
                    rewrite_type_id(&mut check.ty, rewrites);
                }
                MirIntrinsic::RoutedContraction(contract) => {
                    for ty in [
                        &mut contract.bank,
                        &mut contract.ids,
                        &mut contract.gates,
                        &mut contract.x,
                        &mut contract.result,
                    ] {
                        let mut carried = radix_mir::MirType::semantic(*ty);
                        rewrite_type_id(&mut carried, rewrites);
                        *ty = carried.semantic_id();
                    }
                }
                MirIntrinsic::ScaledContraction(contract) => {
                    for ty in [
                        &mut contract.peer,
                        &mut contract.operand.weights,
                        &mut contract.operand.scales,
                        &mut contract.element,
                    ]
                    .into_iter()
                    .chain(contract.operand.biases.as_mut())
                    {
                        let mut carried = radix_mir::MirType::semantic(*ty);
                        rewrite_type_id(&mut carried, rewrites);
                        *ty = carried.semantic_id();
                    }
                }
                MirIntrinsic::ShapedCompare(compare) => {
                    rewrite_type_id(&mut compare.element, rewrites);
                }
                MirIntrinsic::ThreadReduce(reduction) => {
                    // A reduction declares its term, grouped result element and
                    // key types beside the call, and carries its term body inline.
                    // A kernel in an imported module that kept source-local ids
                    // here failed validation after the merge ("filum group key
                    // helper result is not integer": the id named an entry struct).
                    rewrite_type_id(&mut reduction.term_ty, rewrites);
                    for statement in &mut reduction.term_body {
                        rewrite_statement_type_id(statement, rewrites);
                    }
                    if let Some(group) = &mut reduction.group {
                        rewrite_type_id(&mut group.result_element_ty, rewrites);
                        for key in &mut group.keys {
                            rewrite_type_id(&mut key.key_ty, rewrites);
                        }
                    }
                }
                MirIntrinsic::Scan(scan) => {
                    // The same declared types on a scan.
                    rewrite_type_id(&mut scan.term_ty, rewrites);
                    rewrite_type_id(&mut scan.result_element_ty, rewrites);
                    if let Some(group) = &mut scan.group {
                        for axis in &mut group.axes {
                            rewrite_type_id(&mut axis.key_ty, rewrites);
                        }
                    }
                }
                _ => {}
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            rewrite_type_id(&mut aggregate.ty, rewrites);
        }
    }
}

/// Preserve the carrier after the atomic type/variant identity transition.
///
/// This is currently a no-op: `rewrite_lowered_type_ids` has already moved executable/template
/// variant references and validation keys together. The map and diagnostic path are unused;
/// calling this alone does not rewrite variants or validate anything.
pub(super) fn rewrite_lowered_variant_defs<'a>(
    lowered: LoweredMirUnit<'a>,
    _variant_remap: &HashMap<DefId, DefId>,
    _diagnostic_path: &Path,
) -> LoweredMirUnit<'a> {
    // Program and proof-context variant identities move atomically with the
    // preceding type-table transition. Keep this named owned step so callers
    // cannot reintroduce a mutable carrier endpoint.
    lowered
}

/// Visit each statement and terminator's handled variant-reference positions.
///
/// This pass changes explicit definition references, not semantic types or metadata keys.
fn rewrite_function_variant_defs(
    function: &mut MirFunction,
    variant_remap: &HashMap<DefId, DefId>,
) {
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            rewrite_statement_variant_defs(statement, variant_remap);
        }
        rewrite_terminator_variant_defs(&mut block.terminator, variant_remap);
    }
}

/// Extract definition-to-definition pairs from canonical nominal type destinations.
///
/// Only struct, enum, and interface destinations contribute. Other type shapes are ignored;
/// callers allocate synthetic IDs separately for private nominals missing from this map.
fn build_nominal_def_remap(
    nominal_map: &HashMap<DefId, TypeId>,
    entry_types: &TypeTable,
) -> HashMap<DefId, DefId> {
    nominal_map
        .iter()
        .filter_map(|(source_def, entry_ty)| match entry_types.get(*entry_ty) {
            Type::Struct(entry_def)
            | Type::Enum(entry_def)
            | Type::Interface(entry_def)
            | Type::Space(entry_def) => Some((*source_def, *entry_def)),
            _ => None,
        })
        .collect()
}

/// Preserve the carrier after the atomic type/struct identity transition.
///
/// This is currently a no-op; struct construction identities move in `rewrite_lowered_type_ids`.
/// The map/path parameters are unused, and this step does not independently validate the carrier.
fn rewrite_lowered_struct_defs<'a>(
    lowered: LoweredMirUnit<'a>,
    _struct_remap: &HashMap<DefId, DefId>,
    _diagnostic_path: &Path,
) -> LoweredMirUnit<'a> {
    // Struct identities are likewise part of the atomic type-table rewrite.
    lowered
}

/// Rewrite struct-constructor, custom tensor-edge-policy, and receive/cursor frame nominal IDs.
///
/// Function/source IDs and semantic types are separate identities and are not changed here.
fn rewrite_function_struct_defs(function: &mut MirFunction, struct_remap: &HashMap<DefId, DefId>) {
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            match &mut statement.kind {
                MirStatementKind::Construct { aggregate, .. } => {
                    if let MirAggregateKind::Struct(def_id) = &mut aggregate.kind
                        && let Some(rewritten) = struct_remap.get(def_id)
                    {
                        aggregate.kind = MirAggregateKind::Struct(*rewritten);
                    }
                }
                MirStatementKind::RuntimeCall { call, .. } => match &mut call.intrinsic {
                    MirIntrinsic::TensorEdgePolicy(radix_mir::MirEdgePolicy::Custom {
                        policy_def,
                        ..
                    }) => {
                        if let Some(rewritten) = struct_remap.get(policy_def) {
                            *policy_def = *rewritten;
                        }
                    }
                    MirIntrinsic::Channel(
                        radix_mir::MirSermoOp::Receive { frame }
                        | radix_mir::MirSermoOp::Cursor { frame },
                    ) => {
                        if let Some(rewritten) = struct_remap.get(frame) {
                            *frame = *rewritten;
                        }
                    }
                    _ => {}
                },
                MirStatementKind::Assign { .. } | MirStatementKind::Call { .. } => {}
            }
        }
    }
}

/// Rewrite variant uses in assigned values, call arguments, and constructed aggregates.
///
/// Destinations and callee payloads are not traversed by this helper.
fn rewrite_statement_variant_defs(
    statement: &mut MirStatement,
    variant_remap: &HashMap<DefId, DefId>,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => {
            rewrite_value_variant_defs(value, variant_remap);
        }
        MirStatementKind::Call {
            callee: _, args, ..
        } => {
            for arg in args {
                rewrite_operand_variant_defs(arg, variant_remap);
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            for arg in &mut call.args {
                rewrite_operand_variant_defs(arg, variant_remap);
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            if let MirAggregateKind::EnumVariant(def_id) = &mut aggregate.kind
                && let Some(rewritten) = variant_remap.get(def_id)
            {
                aggregate.kind = MirAggregateKind::EnumVariant(*rewritten);
            }
            rewrite_aggregate_variant_defs(aggregate, variant_remap);
        }
    }
}

/// Rewrite variant uses in returned values, call arguments, and branch/switch operands.
///
/// Try-call destinations/callee payloads and switch-case constants are not traversed here.
fn rewrite_terminator_variant_defs(
    terminator: &mut MirTerminator,
    variant_remap: &HashMap<DefId, DefId>,
) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            rewrite_operand_variant_defs(operand, variant_remap);
        }
        MirTerminatorKind::TryCall {
            callee: _, args, ..
        } => {
            for arg in args {
                rewrite_operand_variant_defs(arg, variant_remap);
            }
        }
        MirTerminatorKind::Branch { condition, .. } => {
            rewrite_operand_variant_defs(condition, variant_remap);
        }
        MirTerminatorKind::Switch { value, .. } => {
            rewrite_operand_variant_defs(value, variant_remap);
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Rewrite variant projections in value operands, including closure-environment operands.
fn rewrite_value_variant_defs(value: &mut MirValue, variant_remap: &HashMap<DefId, DefId>) {
    match &mut value.kind {
        MirValueKind::Operand(operand) => rewrite_operand_variant_defs(operand, variant_remap),
        MirValueKind::Closure(closure) => {
            rewrite_operand_variant_defs(&mut closure.environment, variant_remap);
        }
        MirValueKind::Unary { operand, .. } => {
            rewrite_operand_variant_defs(operand, variant_remap);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            rewrite_operand_variant_defs(lhs, variant_remap);
            rewrite_operand_variant_defs(rhs, variant_remap);
        }
        MirValueKind::Option(op) => rewrite_option_variant_defs(op, variant_remap),
        MirValueKind::TensorExtent { tensor, .. } => {
            rewrite_operand_variant_defs(tensor, variant_remap);
        }
    }
}

/// Rewrite addressable variant projections; non-place operands are unchanged.
fn rewrite_operand_variant_defs(operand: &mut MirOperand, variant_remap: &HashMap<DefId, DefId>) {
    if let MirOperand::Place(place) = operand {
        rewrite_place_variant_defs(place, variant_remap);
    }
}

/// Rewrite variant-field owners and recursively inspect index-expression operands.
fn rewrite_place_variant_defs(place: &mut MirPlace, variant_remap: &HashMap<DefId, DefId>) {
    for projection in &mut place.projections {
        match projection {
            MirProjection::VariantField { variant, .. } => {
                if let Some(rewritten) = variant_remap.get(variant) {
                    *variant = *rewritten;
                }
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                rewrite_operand_variant_defs(operand, variant_remap);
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

/// Rewrite variant projections in constructor inputs, not the aggregate kind or destination.
fn rewrite_aggregate_variant_defs(
    aggregate: &mut MirAggregate,
    variant_remap: &HashMap<DefId, DefId>,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        rewrite_operand_variant_defs(operand, variant_remap);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                rewrite_operand_variant_defs(&mut item.value, variant_remap);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                rewrite_operand_variant_defs(&mut item.key, variant_remap);
                rewrite_operand_variant_defs(&mut item.value, variant_remap);
            }
        }
    }
}

/// Rewrite variant uses through option operands, including both coalesce alternatives.
fn rewrite_option_variant_defs(op: &mut MirOptionOp, variant_remap: &HashMap<DefId, DefId>) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => {
            rewrite_operand_variant_defs(operand, variant_remap);
        }
        MirOptionOp::Coalesce { value, fallback } => {
            rewrite_operand_variant_defs(value, variant_remap);
            rewrite_operand_variant_defs(fallback, variant_remap);
        }
        MirOptionOp::Chain { base, link } => {
            rewrite_operand_variant_defs(base, variant_remap);
            rewrite_option_chain_variant_defs(link, variant_remap);
        }
        MirOptionOp::None => {}
    }
}

/// Rewrite a variant-field link or its index/call arguments; callee payloads are untouched.
fn rewrite_option_chain_variant_defs(
    link: &mut MirOptionChainLink,
    variant_remap: &HashMap<DefId, DefId>,
) {
    match link {
        MirOptionChainLink::VariantField { variant, .. } => {
            if let Some(rewritten) = variant_remap.get(variant) {
                *variant = *rewritten;
            }
        }
        MirOptionChainLink::Index(operand) => {
            rewrite_operand_variant_defs(operand, variant_remap);
        }
        MirOptionChainLink::Call { callee: _, args } => {
            for arg in args {
                rewrite_operand_variant_defs(arg, variant_remap);
            }
        }
        MirOptionChainLink::Field(_) => {}
    }
}

/// Replace an unreferenced synthetic vacuum entry body with a zero-argument command call.
///
/// The CLI plan must have produced a command callable with no arguments and no retained result.
/// The first function satisfying `is_explicit_entry_function` and absent from referenced function
/// IDs is selected; its source span and signature survive while locals, temps, and blocks are
/// replaced. `patch_program` consumes the old token and validates the replacement.
///
/// # Errors
///
/// Returns diagnostics if no root entry can be selected or the patched program fails validation,
/// including an incompatible or missing `command`. No artifacts are written or processes launched.
pub(super) fn install_cli_dispatch_entry<'a>(
    lowered: LoweredMirUnit<'a>,
    command: MirFunctionId,
    entry_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let types = lowered.validated.validation().types.clone();
    lowered
        .patch_program(|program| {
            let referenced = radix_mir::names::referenced_functions(program);
            let Some(entry_index) = program.functions.iter().position(|function| {
                is_explicit_entry_function(function, &types) && !referenced.contains(&function.id)
            }) else {
                return Err(vec![mir_diag(
                    entry_path,
                    "package MIR could not find root CLI entry function",
                )]);
            };
            let span = program.functions[entry_index].span;
            program.functions[entry_index].locals.clear();
            program.functions[entry_index].temps.clear();
            program.functions[entry_index].blocks = vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(command),
                        args: Vec::new(),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }];
            Ok(())
        })
        .map_err(|error| {
            error.fold(
                |diagnostics| diagnostics,
                |errors| validation_diagnostics(entry_path, errors),
            )
        })
}

/// Replace the root entry of a native subcommand program with a runtime dispatcher.
///
/// The entry asks the dispatch process provider for the selected route index, then switches to a
/// block calling that command's function. Every command function is therefore referenced, so
/// lowering cannot drop it; the runtime exits on a missing or unknown command before the switch.
pub(super) fn install_native_cli_dispatch_entry<'a>(
    lowered: LoweredMirUnit<'a>,
    provider: Symbol,
    route: Symbol,
    commands: &[String],
    entry_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let types = lowered.validated.validation().types.as_table().clone();
    let int = types.primitive(Primitive::Int);
    let targets = commands
        .iter()
        .map(|function_name| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|name| lowered.interner.resolve(name) == function_name)
                })
                .map(|function| function.id)
        })
        .collect::<Option<Vec<_>>>();
    let Some(targets) = targets else {
        return Err(vec![mir_diag(
            entry_path,
            "package MIR could not find a native CLI command function",
        )]);
    };
    lowered
        .patch_program(|program| {
            let referenced = radix_mir::names::referenced_functions(program);
            let Some(entry) = program.functions.iter_mut().find(|function| {
                is_explicit_entry_function(function, &types) && !referenced.contains(&function.id)
            }) else {
                return Err(vec![mir_diag(
                    entry_path,
                    "package MIR could not find root CLI entry function",
                )]);
            };
            let span = entry.span;
            entry.locals.clear();
            entry.temps = vec![radix_mir::MirTemp {
                id: radix_mir::MirTempId(0),
                ty: MirType::semantic(int),
                span,
            }];
            let default_block = u32::try_from(targets.len() + 1).map_err(|_| {
                vec![mir_diag(
                    entry_path,
                    "too many native CLI commands for dispatch switch",
                )]
            })?;
            let cases = (0..targets.len())
                .map(|index| {
                    let value = i64::try_from(index).map_err(|_| {
                        vec![mir_diag(
                            entry_path,
                            "too many native CLI commands for dispatch switch",
                        )]
                    })?;
                    let target = u32::try_from(index + 1).map_err(|_| {
                        vec![mir_diag(
                            entry_path,
                            "too many native CLI commands for dispatch switch",
                        )]
                    })?;
                    Ok(MirSwitchCase {
                        value: MirConstant::Int(value),
                        target: MirBlockId(target),
                    })
                })
                .collect::<Result<Vec<_>, Vec<Diagnostic>>>()?;
            let mut blocks = vec![MirBlock {
                id: MirBlockId(0),
                span,
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(radix_mir::MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Provider(radix_mir::MirProvider {
                                kind: radix_mir::MirProviderKind::Kernel(
                                    radix_mir::KernelModule::Process,
                                ),
                                module: Vec::new(),
                                name: provider,
                            }),
                            args: vec![MirOperand::Constant(MirConstant::String(route))],
                            return_ty: MirType::semantic(int),
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::temp(radix_mir::MirTempId(0))),
                        cases,
                        default: MirBlockId(default_block),
                    },
                    span,
                },
            }];
            for (index, target) in targets.into_iter().enumerate() {
                let block_id = u32::try_from(index + 1).map_err(|_| {
                    vec![mir_diag(
                        entry_path,
                        "too many native CLI commands for dispatch switch",
                    )]
                })?;
                blocks.push(MirBlock {
                    id: MirBlockId(block_id),
                    span,
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Call {
                            destination: None,
                            callee: MirCallee::Function(target),
                            args: Vec::new(),
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span,
                    },
                });
            }
            blocks.push(MirBlock {
                id: MirBlockId(default_block),
                span,
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
            });
            entry.blocks = blocks;
            Ok(())
        })
        .map_err(|error| {
            error.fold(
                |diagnostics| diagnostics,
                |errors| validation_diagnostics(entry_path, errors),
            )
        })
}

/// Recognize the synthetic-entry shape used by CLI dispatch selection.
///
/// Require no source definition, name, or parameters and a vacuum return type in `types`.
/// This is only a shape predicate: it does not establish uniqueness, unreferencedness, or a
/// particular device/error/async role. The type table must resolve the function's return ID.
///
/// # Panics
///
/// Panics if the return type is looked up and its semantic ID is outside `types`.
pub(super) fn is_explicit_entry_function(
    function: &MirFunction,
    types: &radix_module::semantic::TypeTable,
) -> bool {
    function.source.is_none()
        && function.name.is_none()
        && function.params.is_empty()
        && matches!(
            types.get(function.return_ty.semantic_id()),
            Type::Primitive(Primitive::Void)
        )
}

/// Lower one analyzed package node with CLI/default metadata and backward-bundle application.
///
/// The driver must supply qualified, error-free analysis. CLI record fields are looked up by
/// unit path only when a CLI program is present; a missing record entry supplies no fields.
/// Imported parameter defaults must already belong to this unit's arenas. `kernel_lowering`
/// selects host/device posture; `infer_kernel_helpers` forwards eligible-helper inference and
/// `no_fuse` is forwarded only to backward-bundle application. Helper inference may retain
/// non-fatal refusal records in the result; it does not establish target executability.
/// The preparation step can mutate analysis, and the result retains the node borrow's lifetime.
///
/// # Errors
///
/// Converts preparation/application messages and structured single-module lowering errors into
/// diagnostics at the unit path; failures do not return partial MIR.
pub(super) fn lower_unit<'a>(
    unit: &'a mut AnalyzedProgramNode,
    cli_entry_records: &CliEntryRecords,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    imported_function_params: &std::sync::Arc<
        HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>,
    >,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    lower_unit_with_air_imports(
        unit,
        cli_entry_records,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        imported_function_params,
        &std::sync::Arc::default(),
        &[],
        &Default::default(),
        None,
        &HashMap::new(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_unit_with_air_imports<'a>(
    unit: &'a mut AnalyzedProgramNode,
    cli_entry_records: &CliEntryRecords,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    imported_function_params: &std::sync::Arc<
        HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>,
    >,
    imported_space_methods: &std::sync::Arc<
        HashMap<DefId, radix_mir_lower::lower::ImportedSpaceMethod>,
    >,
    imported_air: &[super::air_backward::ImportedAirFunction],
    air_forward_roots: &handroll::FxHashSet<DefId>,
    native_cli_record: Option<(TypeId, Symbol, Symbol)>,
    native_cli_records: &HashMap<Symbol, (TypeId, Symbol, Symbol)>,
    neutral_cli: bool,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let bundle = super::air_backward::prepare_with_roots(
        &mut unit.analysis,
        imported_air,
        air_forward_roots,
    )
    .map_err(|message| vec![mir_lowering_diag(&unit.path, message)])?;
    lower_unit_with_prepared_bundle(
        unit,
        cli_entry_records,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        imported_function_params,
        imported_space_methods,
        bundle,
        native_cli_record,
        native_cli_records,
        neutral_cli,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_unit_with_prepared_bundle<'a>(
    unit: &'a mut AnalyzedProgramNode,
    cli_entry_records: &CliEntryRecords,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
    imported_function_params: &std::sync::Arc<
        HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>,
    >,
    imported_space_methods: &std::sync::Arc<
        HashMap<DefId, radix_mir_lower::lower::ImportedSpaceMethod>,
    >,
    bundle: Option<super::air_backward::AirBundle>,
    native_cli_record: Option<(TypeId, Symbol, Symbol)>,
    native_cli_records: &HashMap<Symbol, (TypeId, Symbol, Symbol)>,
    neutral_cli: bool,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let mut options = radix_mir_lower::lower::MirLoweringOptions {
        kernel_lowering,
        infer_kernel_helpers,
        native_cli_record,
        native_cli_records: std::sync::Arc::new(
            native_cli_records
                .iter()
                .map(|(function, record)| (*function, *record))
                .collect(),
        ),
        air_forward_bodies: super::air_backward::forward_bodies(bundle.as_ref()),
        imported_function_params: std::sync::Arc::new(
            imported_function_params
                .iter()
                .map(|(def, params)| (*def, params.clone()))
                .collect(),
        ),
        imported_space_methods: std::sync::Arc::new(
            imported_space_methods
                .iter()
                .map(|(def, method)| (*def, method.clone()))
                .collect(),
        ),
        reduction_labeled_coordinates: std::sync::Arc::new(
            unit.analysis.presentation.loops.labeled_coordinates.clone(),
        ),
        reduction_group_key_candidates: std::sync::Arc::new(
            unit.analysis
                .presentation
                .loops
                .group_key_candidates
                .clone(),
        ),
        ..Default::default()
    };
    if unit.analysis.cli_program.is_some() && !neutral_cli {
        let fields = cli_entry_records
            .get(&unit.path)
            .cloned()
            .unwrap_or_default();
        options.cli_parsed_record_fields_by_type =
            std::sync::Arc::new(fields.into_iter().collect());
    }
    let result = lower_analyzed_unit(unit.analysis.application_view(), options);
    let mut lowered = result.map_err(|errors| {
        errors
            .into_iter()
            .map(|error| mir_error_diag(&unit.path, error))
            .collect::<Vec<Diagnostic>>()
    })?;

    if let Some(bundle) = bundle {
        lowered = super::air_backward::apply(lowered, bundle, &unit.analysis, no_fuse)
            .map_err(|message| vec![mir_lowering_diag(&unit.path, message)])?;
    }

    Ok(lowered)
}

/// Merge one appended unit's synthetic-kernel metadata into the merged map,
/// shifting keys and parent identities by the unit's ID offset.
///
/// A row whose key or parent id would overflow the merged id space fails
/// closed with the shared function-id overflow diagnostic — a shifted row
/// that cannot be represented never silently joins the merged program.
///
/// # Errors
///
/// Returns the function-id overflow diagnostic when a shifted key or parent
/// id exceeds `u32::MAX`. Rows inserted before a later overflowing row are not rolled back;
/// callers here discard the consumed merge on failure.
fn merge_shifted_device_function_metadata(
    merged: &mut MirDeviceFunctionMetadataMap,
    incoming: &MirDeviceFunctionMetadataMap,
    offset: u32,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    if offset == 0 {
        merged.extend(incoming.iter().map(|(key, row)| (*key, *row)));
        return Ok(());
    }
    let shift = |id: MirFunctionId| -> Result<MirFunctionId, Vec<Diagnostic>> {
        checked_shifted_function_id(id, offset, path)
    };
    for (key, row) in incoming {
        let key = shift(*key)?;
        let mut row = *row;
        row.identity.parent = shift(row.identity.parent)?;
        if let Some(prelaunch) = row.prelaunch.as_mut() {
            *prelaunch = shift(*prelaunch)?;
        }
        merged.insert(key, row);
    }
    Ok(())
}

/// Convert an incoming lowered unit into the owned parts accepted by the library append path.
///
/// Both inputs must already share semantic/symbol namespaces. Delegate shifting, metadata joins,
/// partial specialization, and proof rebuilding to `append_shifted_library_parts`, returning
/// `(merged, incoming_parts, offset)`. The returned incoming templates still need the caller's
/// `shift_templates` step; program and environment vectors have been drained. Other auxiliary
/// fields of `incoming` are not propagated by this adapter.
///
/// # Errors
///
/// Returns the shared append path's overflow, snapshot, specialization, or validation diagnostics.
/// Neither consumed carrier is recoverable on failure.
fn append_shifted_program<'merged>(
    merged: LoweredMirUnit<'merged>,
    incoming: LoweredMirUnit<'_>,
    diagnostic_path: &Path,
    extra: &RemappedValidation,
    prior_templates: &[MirFunction],
    offset_templates: &[MirFunction],
    prior_generic_params: &[(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)],
    imported_devices: &radix_mir_lower::lower::ImportedDeviceIndex,
    consumer_device_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &HashSet<DefId>,
) -> Result<(LoweredMirUnit<'merged>, LibraryMirParts, u32), Vec<Diagnostic>> {
    let (program, mut incoming_context) = incoming.validated.into_parts();
    let parts = LibraryMirParts {
        program,
        carried_ranges: std::mem::take(&mut incoming_context.carried_ranges),
        proven_int_ranges: std::mem::take(&mut incoming_context.proven_int_ranges),
        environments: incoming.closure_environments,
        templates: incoming.generic_templates,
        generic_params: incoming.generic_params,
        tensor_edge_policy_metadata: incoming.tensor_edge_policy_metadata,
        device_function_metadata: incoming.device_function_metadata,
        display_tokens: incoming_context.display_tokens,
        monomorphizations: incoming.monomorphizations,
    };
    let (merged, parts, offset) = append_shifted_library_parts(
        merged,
        parts,
        diagnostic_path,
        extra,
        prior_templates,
        offset_templates,
        prior_generic_params,
        imported_devices,
        consumer_device_roles,
        consumer_launch_entries,
    )?;
    Ok((merged, parts, offset))
}

/// Append owned library parts, specialize available calls, and validate the merged program.
///
/// `extra` must already use merged semantic identities. `offset_templates` reserves IDs of
/// actual accumulated templates; `prior_templates` may additionally offer future templates for
/// specialization. This distinction prevents speculative template IDs from defining the append
/// offset. Incoming program/environment vectors are drained and shifted, while returned template
/// and metadata vectors keep their local IDs for the caller's later offset step. The returned
/// triple is `(merged, remaining_library_parts, offset)`.
///
/// Display tokens and device rows follow the function shift; tensor-edge policy rows are joined
/// before specialization. Partial generic instantiation permits calls whose bodies arrive in a
/// later append. A cloned type table is leaked when specialization extends it.
///
/// # Errors
///
/// Returns overflow, snapshot, specialization/device-composition, or validation diagnostics.
/// The consumed carriers are not returned on failure.
fn append_shifted_library_parts<'a>(
    mut merged: LoweredMirUnit<'a>,
    mut library: LibraryMirParts,
    diagnostic_path: &Path,
    extra: &RemappedValidation,
    prior_templates: &[MirFunction],
    offset_templates: &[MirFunction],
    prior_generic_params: &[(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)],
    imported_devices: &radix_mir_lower::lower::ImportedDeviceIndex,
    consumer_device_roles: &HashMap<DefId, radix_mir::MirDeviceRole>,
    consumer_launch_entries: &HashSet<DefId>,
) -> Result<(LoweredMirUnit<'a>, LibraryMirParts, u32), Vec<Diagnostic>> {
    let (mut merged_program, mut context) = merged.validated.into_parts();
    let reserved_ids =
        template_metadata_function_ids(offset_templates.iter(), &merged.device_function_metadata);
    let incoming_ids =
        template_metadata_function_ids(library.templates.iter(), &library.device_function_metadata);
    let offset = append_shifted_parts(
        &mut merged_program,
        &mut merged.closure_environments,
        &mut library.program,
        &mut library.environments,
        &reserved_ids,
        &incoming_ids,
        diagnostic_path,
    )?;
    // The incoming unit's carried markers join the merged context in the shifted ID space.
    for range in &mut library.carried_ranges {
        range.entry = checked_shifted_function_id(range.entry, offset, diagnostic_path)?;
        if let Some(step) = range.step.as_mut() {
            step.entry = checked_shifted_function_id(step.entry, offset, diagnostic_path)?;
            step.function = checked_shifted_function_id(step.function, offset, diagnostic_path)?;
        }
    }
    context.carried_ranges.append(&mut library.carried_ranges);
    for (function, ranges) in std::mem::take(&mut library.proven_int_ranges) {
        let shifted = checked_shifted_function_id(function, offset, diagnostic_path)?;
        context.proven_int_ranges.insert(shifted, ranges);
    }
    merge_shifted_device_function_metadata(
        &mut merged.device_function_metadata,
        &library.device_function_metadata,
        offset,
        diagnostic_path,
    )?;
    context
        .display_tokens
        .absorb(&library.display_tokens, |id| MirFunctionId(id.0 + offset));
    let mut library_policy_metadata = library.tensor_edge_policy_metadata.clone();
    shift_tensor_policy_helper_sites(&mut library_policy_metadata, offset, diagnostic_path)?;
    merge_tensor_edge_policy_metadata(
        &mut merged.tensor_edge_policy_metadata,
        &library_policy_metadata,
    );
    let mut shifted_monomorphizations = std::mem::take(&mut library.monomorphizations);
    for mono in &mut shifted_monomorphizations {
        mono.function = checked_shifted_function_id(mono.function, offset, diagnostic_path)?;
    }
    merge_monomorphizations(&mut merged.monomorphizations, shifted_monomorphizations);
    if !prior_templates.is_empty() || !library.templates.is_empty() {
        let mut current_templates = library.templates.clone();
        shift_templates(&mut current_templates, offset);
        let mut templates = prior_templates.to_vec();
        templates.extend(current_templates);
        let mut generic_params = prior_generic_params.to_vec();
        generic_params.extend(library.generic_params.clone());
        let mut types = TypeTable::from_snapshot(context.types.snapshot())
            .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
        types.copy_space_metadata_from(&context.types);
        types
            .absence_aware_predicates
            .clone_from(&context.types.absence_aware_predicates);
        let (monomorphizations, registrations) =
            radix_mir_lower::lower::instantiate_merged_generic_calls_with_closure_environments(
                &mut merged_program,
                &templates,
                &generic_params,
                &mut types,
                &merged.interner,
                Some(extra.joined_with_context(&context).struct_metadata()).as_ref(),
                &mut merged.device_function_metadata,
                imported_devices,
                consumer_device_roles,
                consumer_launch_entries,
                &merged.tensor_edge_policy_metadata,
                false,
                &merged.monomorphizations,
                &mut merged.closure_environments,
            )
            .map_err(|errors| {
                errors
                    .into_iter()
                    .map(|error| mir_error_diag(diagnostic_path, error))
                    .collect::<Vec<_>>()
            })?;
        merge_monomorphizations(&mut merged.monomorphizations, monomorphizations);
        merge_imported_device_registrations(
            &mut merged.imported_device_registrations,
            registrations,
        );
        let types: &'static TypeTable = Box::leak(Box::new(types));
        context = context.with_types(types);
    }
    sync_context_closure_environments(&mut context, &merged.closure_environments);
    extra.apply(&mut context);
    merged.validated = radix_mir::ValidatedMir::new(merged_program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok((merged, library, offset))
}

/// Collect IDs reserved outside the executable function vector.
///
/// Include template IDs and both keys and parent IDs of device rows. Duplicates are intentional;
/// append-offset selection needs only the maximum, not a deduplicated registry.
fn template_metadata_function_ids<'a>(
    templates: impl Iterator<Item = &'a MirFunction>,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Vec<MirFunctionId> {
    let mut ids = templates.map(|template| template.id).collect::<Vec<_>>();
    ids.extend(metadata.keys().copied());
    ids.extend(metadata.values().map(|row| row.identity.parent));
    ids.extend(metadata.values().filter_map(|row| row.prelaunch));
    ids
}

/// Shift reserved function IDs with checked addition, preserving input order and duplicates.
///
/// Returns the package function-ID overflow diagnostic if any result cannot fit in `u32`.
fn shift_package_function_ids(
    ids: &[MirFunctionId],
    offset: u32,
    path: &Path,
) -> Result<Vec<MirFunctionId>, Vec<Diagnostic>> {
    ids.iter()
        .map(|id| {
            id.0.checked_add(offset).map(MirFunctionId).ok_or_else(|| {
                vec![function_id_overflow_diag(
                    path,
                    "package MIR append would overflow an id",
                )]
            })
        })
        .collect()
}

/// Choose an append offset above every executable and reserved function ID.
///
/// Templates need not occur in `program.functions` but share the device/instantiation ID space.
/// Sparse IDs are supported: the offset is maximum plus one, not vector length. An empty
/// program with no reserved IDs yields zero; exhaustion returns an overflow diagnostic.
fn append_function_id_offset(
    merged_program: &MirProgram,
    reserved_ids: &[MirFunctionId],
    diagnostic_path: &Path,
) -> Result<u32, Vec<Diagnostic>> {
    let maximum = merged_program
        .functions
        .iter()
        .map(|function| function.id.0)
        .chain(reserved_ids.iter().map(|id| id.0))
        .max();
    maximum.map_or(Ok(0), |maximum| {
        maximum.checked_add(1).ok_or_else(|| {
            vec![function_id_overflow_diag(
                diagnostic_path,
                "package MIR function id space is exhausted",
            )]
        })
    })
}

/// Drain incoming functions and closure environments into a merged prefix with an ID shift.
///
/// Both programs must already share semantic types, nominal/source identities, and text symbols.
/// `reserved_function_ids` protects template/device IDs of the prefix; `incoming_function_ids`
/// adds incoming template/device IDs to the overflow preflight. Empty slices reserve none.
/// The result is the numeric offset applied to incoming function and environment references;
/// block/local/temp/value IDs retain their function-local meaning.
///
/// The caller must keep all references within the preflighted ranges and ensure shifted closure
/// environment IDs cannot collide with the prefix. This does not merge other metadata or create
/// a proof token; the drained program/environment vectors are empty on success. In particular,
/// the offset is based on prefix function IDs, not prefix environment IDs: environment
/// noncollision is a separate precondition, not a result of the arithmetic preflight.
///
/// # Errors
///
/// Returns an overflow diagnostic before shifting or draining if a declared/reserved ID cannot
/// fit. Malformed out-of-range embedded references are not checked by this helper.
pub(super) fn append_shifted_parts(
    merged_program: &mut MirProgram,
    merged_closure_environments: &mut Vec<MirClosureEnvironment>,
    program: &mut MirProgram,
    closure_environments: &mut Vec<MirClosureEnvironment>,
    reserved_function_ids: &[MirFunctionId],
    incoming_function_ids: &[MirFunctionId],
    diagnostic_path: &Path,
) -> Result<u32, Vec<Diagnostic>> {
    let offset = append_function_id_offset(merged_program, reserved_function_ids, diagnostic_path)?;
    ensure_shift_fits(
        program,
        closure_environments,
        incoming_function_ids,
        offset,
        diagnostic_path,
    )?;
    shift_program_ids(program, closure_environments, offset);
    let existing_envs: std::collections::BTreeSet<_> = merged_closure_environments
        .iter()
        .map(|environment| environment.id.0)
        .collect();
    if let Some(duplicate) = closure_environments
        .iter()
        .find(|environment| existing_envs.contains(&environment.id.0))
    {
        return Err(vec![
            mir_issue_diag(
                diagnostic_path,
                "package_mir_duplicate_closure_environment",
                format!(
                    "package MIR append found colliding closure environment id#{}",
                    duplicate.id.0
                ),
            )
            .with_arg("environment_id", duplicate.id.0.to_string()),
        ]);
    }
    // Closure environments are collected on the Vec and folded into a fresh
    // ValidatedMir token after all merges complete (rebuild_merged_validated).
    merged_closure_environments.append(closure_environments);
    merged_program.functions.append(&mut program.functions);
    Ok(offset)
}

/// Closure-environment capture names are lowering-interner symbols like
/// function/param/local names (`remap_program_text_symbols`); the merged
/// program resolves names through the entry interner, so the environment
/// metadata must ride the same remap or the construct-vs-metadata match
/// compares symbols from unrelated interners.
fn remap_closure_environment_symbols(
    environments: &mut [MirClosureEnvironment],
    source: &Interner,
    target: &mut Interner,
) {
    for environment in environments {
        for capture in &mut environment.captures {
            capture.name = remap_symbol(capture.name, source, target);
            super::remap::remap_place_text_symbols(&mut capture.source_place, source, target);
        }
    }
}

/// Check declared function/environment maxima plus extra template/device IDs before appending.
///
/// This is an arithmetic preflight, not a complete reference walk or duplicate-ID check. Valid
/// input must keep embedded references within the checked ranges.
fn ensure_shift_fits(
    program: &MirProgram,
    closure_environments: &[MirClosureEnvironment],
    additional_function_ids: &[MirFunctionId],
    offset: u32,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let max_function_id = program
        .functions
        .iter()
        .map(|function| function.id.0)
        .chain(additional_function_ids.iter().map(|id| id.0))
        .max();
    let max_environment_id = closure_environments
        .iter()
        .map(|environment| environment.id.0)
        .max();
    if max_function_id.is_some_and(|id| id.checked_add(offset).is_none())
        || max_environment_id.is_some_and(|id| id.checked_add(offset).is_none())
    {
        return Err(vec![function_id_overflow_diag(
            path,
            "package MIR append would overflow an id",
        )]);
    }
    Ok(())
}

/// Add an append offset to a tracked CLI-dispatch function ID without wrapping.
///
/// Zero preserves `id`; otherwise the result belongs to the appended unit's merged function space.
/// This performs arithmetic only and does not check that the corresponding function exists.
///
/// # Errors
///
/// Returns the package function-ID overflow diagnostic at `path` when addition exceeds `u32`.
pub(super) fn checked_shifted_function_id(
    id: MirFunctionId,
    offset: u32,
    path: &Path,
) -> Result<MirFunctionId, Vec<Diagnostic>> {
    id.0.checked_add(offset).map(MirFunctionId).ok_or_else(|| {
        vec![function_id_overflow_diag(
            path,
            "package MIR CLI dispatch function id would overflow",
        )]
    })
}

/// Construct the shared package function-ID exhaustion issue at the requested source path.
fn function_id_overflow_diag(path: &Path, message: &str) -> Diagnostic {
    mir_issue_diag(path, "package_mir_function_id_overflow", message)
}

/// Remember a defining file's display tokens under each printing template's source definition.
///
/// Only direct print/format sites recognized by `holds_print_site` participate. Templates without
/// a source definition add nothing; duplicate definitions keep the first recorded tokens. Using
/// the remapped source definition rather than a MIR function ID survives later shifts/compaction.
fn record_template_display_tokens(
    template_tokens: &mut HashMap<
        DefId,
        radix_module::runtime_contract::display_tokens::DisplayTokens,
    >,
    templates: &[MirFunction],
    tokens: &radix_module::runtime_contract::display_tokens::DisplayTokens,
) {
    for template in templates
        .iter()
        .filter(|template| radix_mir_lower::lower::holds_print_site(template))
    {
        if let Some(source) = template.source {
            template_tokens
                .entry(source)
                .or_insert_with(|| tokens.clone());
        }
    }
}

/// Give every monomorphization clone that has no tokens yet the tokens of the
/// file defining its template. A clone already in the table (a same-file
/// clone recorded at lowering) keeps its own entry; a clone whose template
/// has no recorded tokens gets no display-token assignment. This never changes the clone's
/// function ID; `table.assign` interns the display words and records their token-set ID.
fn assign_clone_display_tokens(
    table: &mut radix_mir::MirDisplayTokens,
    monomorphizations: &[radix_mir::MirMonomorphization],
    template_tokens: &HashMap<DefId, radix_module::runtime_contract::display_tokens::DisplayTokens>,
) {
    for clone in monomorphizations {
        if table.by_function.contains_key(&clone.function) {
            continue;
        }
        if let Some(tokens) = template_tokens.get(&clone.key.source) {
            table.assign(clone.function, tokens);
        }
    }
}

/// Rebuild the proof token after final package ID and companion-metadata merging.
///
/// Assign missing generic-clone display tokens from their defining templates, replace the context
/// capture registry from live environments, and apply `extra` when present. `None` adds no
/// supplementary validation facts; missing template-token entries leave clone tokens unassigned.
///
/// # Errors
///
/// Consumes the previous token and returns diagnostics if the merged program fails validation;
/// no replacement carrier is returned on failure.
pub(super) fn rebuild_merged_validated<'a>(
    mut merged: LoweredMirUnit<'a>,
    diagnostic_path: &Path,
    extra: Option<&RemappedValidation>,
    template_tokens: &HashMap<DefId, radix_module::runtime_contract::display_tokens::DisplayTokens>,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    let (mut program, mut context) = merged.validated.into_parts();
    super::air_backward::disambiguate_merged_companion_names(&mut program, &mut merged.interner);
    assign_clone_display_tokens(
        &mut context.display_tokens,
        &merged.monomorphizations,
        template_tokens,
    );
    sync_context_closure_environments(&mut context, &merged.closure_environments);
    if let Some(extra) = extra {
        extra.apply(&mut context);
    }
    validate_linked_metadata(
        &program,
        &merged.generic_templates,
        &context,
        diagnostic_path,
    )?;
    merged.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(merged)
}

/// Report one linked definition whose companion metadata is missing or inconsistent.
fn link_metadata_diag(path: &Path, def: DefId, table: &'static str) -> Diagnostic {
    mir_lowering_diag(
        path,
        format!(
            "package MIR link: def#{} missing or inconsistent {} metadata",
            def.0, table
        ),
    )
    .with_arg("def_id", def.0.to_string())
    .with_arg("table", table)
}

fn validate_linked_metadata(
    program: &MirProgram,
    templates: &[MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let (structs, variants) = program_aggregate_defs(program);
    let (arena_structs, arena_enums) = arena_nominal_defs(context.types.as_table());
    // Variant payload types also use Type::Struct. Their schemas live in the
    // variant tables, not the struct tables.
    let arena_variants: Vec<_> = arena_structs
        .iter()
        .copied()
        .filter(|def| context.variant_parents.contains_key(def))
        .collect();
    let arena_structs = arena_structs.into_iter().filter(|def| {
        !context.variant_parents.contains_key(def) || context.struct_fields.contains_key(def)
    });
    radix_mir::validate::validate_link_metadata(
        context,
        structs
            .into_iter()
            .filter(|def| !def.is_builtin())
            .chain(arena_structs),
        arena_enums,
        variants
            .iter()
            .copied()
            .filter(|def| !def.is_builtin())
            .chain(arena_variants),
    )
    .map_err(|error| vec![link_metadata_diag(path, error.def, error.table)])?;
    let mut call_defs = program_call_defs(program);
    for template in templates {
        collect_function_call_defs(template, &mut call_defs);
    }
    let body_sources = program
        .functions
        .iter()
        .filter_map(|function| function.source)
        .chain(templates.iter().filter_map(|function| function.source));
    radix_mir::validate::validate_link_function_metadata(context, call_defs, body_sources)
        .map_err(|error| vec![link_metadata_diag(path, error.def, error.table)])
}

/// Classify nominal definitions interned in a linked type arena as structs or enums.
///
/// Interface definitions carry no aggregate companion table and are not returned. Compiler-owned
/// builtin nominals are skipped because they carry no user declaration schema. Applied and
/// container types are not recursively inspected because their components have arena entries.
fn arena_nominal_defs(types: &TypeTable) -> (Vec<DefId>, Vec<DefId>) {
    let mut structs = Vec::new();
    let mut enums = Vec::new();
    for index in 0..types.type_count() {
        match types.get(TypeId(u32::try_from(index).unwrap_or(u32::MAX))) {
            Type::Struct(def) if !def.is_builtin() => structs.push(*def),
            Type::Enum(def) if !def.is_builtin() => enums.push(*def),
            _ => {}
        }
    }
    (structs, enums)
}

/// Reject conflicting declaration identities sharing one source definition in a program.
///
/// Monomorphizations may share a source `DefId`, so compare `(name, span)` rather than MIR IDs.
/// Synthetic functions with `source == None` are ignored. This does not check duplicate function
/// IDs or distinguish declarations whose name and span happen to be identical.
///
/// # Errors
///
/// Returns `package_mir_duplicate_function_source` at the first differing identity for a source.
pub(super) fn ensure_unique_definition_sources(
    program: &MirProgram,
    path: &Path,
) -> Result<(), Vec<Diagnostic>> {
    let mut seen = HashMap::new();
    for function in &program.functions {
        let Some(source) = function.source else {
            continue;
        };
        let identity = (function.name, function.span);
        if let Some(existing) = seen.insert(source, identity)
            && existing != identity
        {
            return Err(vec![
                mir_issue_diag(
                    path,
                    "package_mir_duplicate_function_source",
                    format!(
                        "package MIR link found duplicate function source def#{}",
                        source.0
                    ),
                )
                .with_arg("def_id", source.0.to_string()),
            ]);
        }
    }
    Ok(())
}

/// Resolve statement definition callees that carry no type arguments.
///
/// A definition with no type arguments becomes `MirCallee::Function` only when exactly one
/// function in the program has that source definition. Calls with type arguments, ambiguous
/// sources, or missing definitions stay unchanged, as do try-call terminators and nested callee
/// positions. This wrapper delegates to the shared package canonicalizer; it is not a general
/// call-resolution pass or an assertion that a later backend accepts every remaining call shape.
///
/// The input proof token is consumed. Capture metadata is synchronized and the rewritten program
/// is revalidated before returning the carrier; no source files or external tools are involved.
/// Other lowering sidecars are preserved. `diagnostic_path` labels failures and need not name an
/// existing source file; it is not read by this canonicalization wrapper or its delegate.
///
/// # Errors
///
/// Returns MIR-phase diagnostics at `diagnostic_path` if the rewritten program fails validation,
/// preserving available issue names and spans. The consumed carrier is not returned on error.
///
/// # Panics
///
/// Malformed type/index/symbol handles in the supplied carrier can panic during revalidation;
/// callers must preserve the input token's arena coherence and synchronize its sidecars.
pub fn canonicalize_direct_definition_callees<'a>(
    lowered: LoweredMirUnit<'a>,
    diagnostic_path: &Path,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    crate::mir_canonicalize::canonicalize_direct_definition_callees(lowered, diagnostic_path)
}

/// Shift program function declarations and embedded function/environment references in place.
///
/// The caller must preflight all additions and merge companion metadata with the same offset.
/// Zero is a no-op. Source definitions, types, symbols, and function-local IDs remain unchanged;
/// this mutates bare MIR and does not preserve a prior validation token. Keep this uniform-shift
/// walk distinct from pruning compaction: the latter uses an old-to-new function map, leaves
/// environment IDs unchanged, and traverses a narrower set of embedded references.
pub(super) fn shift_program_ids(
    program: &mut MirProgram,
    closure_environments: &mut [MirClosureEnvironment],
    offset: u32,
) {
    if offset == 0 {
        return;
    }
    for function in &mut program.functions {
        shift_function_id(&mut function.id, offset);
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                shift_statement_ids(statement, offset);
            }
            shift_terminator_ids(&mut block.terminator, offset);
        }
    }
    for environment in closure_environments {
        shift_environment_id(&mut environment.id, offset);
        shift_function_id(&mut environment.function, offset);
        for capture in &mut environment.captures {
            shift_place_ids(&mut capture.source_place, offset);
        }
    }
}

/// Shift function/environment references in statement inputs, destinations, and intrinsic data.
///
/// All additions must fit `u32`; statement-local storage/value IDs are not renumbered.
pub(super) fn shift_statement_ids(statement: &mut MirStatement, offset: u32) {
    match &mut statement.kind {
        MirStatementKind::Assign { place, value } => {
            shift_place_ids(place, offset);
            shift_value_ids(value, offset);
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(destination) = destination {
                shift_place_ids(destination, offset);
            }
            shift_callee_ids(callee, offset);
            for arg in args {
                shift_operand_ids(arg, offset);
            }
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(destination) = destination {
                shift_place_ids(destination, offset);
            }
            shift_runtime_call_ids(call, offset);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            shift_place_ids(destination, offset);
            shift_aggregate_ids(aggregate, offset);
        }
    }
}

/// Shift function/environment references carried by terminator operands, not CFG successors.
///
/// Try-call destinations and switch-case function constants participate. Additions must fit `u32`.
pub(super) fn shift_terminator_ids(terminator: &mut MirTerminator, offset: u32) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            shift_operand_ids(operand, offset);
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if let Some(destination) = destination {
                shift_place_ids(destination, offset);
            }
            shift_callee_ids(callee, offset);
            for arg in args {
                shift_operand_ids(arg, offset);
            }
            shift_place_ids(error_place, offset);
        }
        MirTerminatorKind::Branch { condition, .. } => shift_operand_ids(condition, offset),
        MirTerminatorKind::Switch { value, cases, .. } => {
            shift_operand_ids(value, offset);
            for case in cases {
                shift_switch_case_ids(case, offset);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Shift embedded function/environment references without changing the value's own ID or type.
///
/// The offset must fit every affected function/environment ID.
pub(super) fn shift_value_ids(value: &mut MirValue, offset: u32) {
    match &mut value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            shift_operand_ids(operand, offset);
        }
        MirValueKind::Closure(closure) => shift_closure_value_ids(closure, offset),
        MirValueKind::Binary { lhs, rhs, .. } => {
            shift_operand_ids(lhs, offset);
            shift_operand_ids(rhs, offset);
        }
        MirValueKind::Option(op) => shift_option_ids(op, offset),
        MirValueKind::TensorExtent { tensor, .. } => shift_operand_ids(tensor, offset),
    }
}

/// Shift place projections or function constants, leaving temp/value IDs function-local.
///
/// All affected additions must fit `u32`; this does not change semantic types.
pub(super) fn shift_operand_ids(operand: &mut MirOperand, offset: u32) {
    match operand {
        MirOperand::Place(place) => shift_place_ids(place, offset),
        MirOperand::Constant(constant) => shift_constant_ids(constant, offset),
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Shift closure-capture environment IDs and references inside index projections.
///
/// The place base and nominal field identities are unchanged. All additions must fit `u32`.
pub(super) fn shift_place_ids(place: &mut MirPlace, offset: u32) {
    for projection in &mut place.projections {
        match projection {
            MirProjection::ClosureCapture { environment, .. } => {
                shift_environment_id(environment, offset);
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                shift_operand_ids(operand, offset);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_)
            | MirProjection::SharedCell => {}
        }
    }
}

/// Shift only a function constant's target; other constant payloads stay unchanged.
///
/// The caller must ensure addition fits `u32`.
pub(super) fn shift_constant_ids(constant: &mut MirConstant, offset: u32) {
    if let MirConstant::Function(id) = constant {
        shift_function_id(id, offset);
    }
}

/// Shift direct/closure/value call targets, retaining definition-based source identities.
///
/// All additions must fit `u32`; generic type arguments are not function IDs.
pub(super) fn shift_callee_ids(callee: &mut MirCallee, offset: u32) {
    match callee {
        MirCallee::Function(id) => shift_function_id(id, offset),
        MirCallee::Closure(closure) => shift_closure_callee_ids(closure, offset),
        MirCallee::Value(operand) => shift_operand_ids(operand, offset),
        MirCallee::Definition { .. } => {}
    }
}

/// Shift runtime operands and custom tensor-edge callback function IDs.
///
/// The optional transform is shifted only when present; nominal policy IDs are unchanged.
/// The caller must ensure all additions fit `u32`.
pub(super) fn shift_runtime_call_ids(call: &mut MirRuntimeCall, offset: u32) {
    for arg in &mut call.args {
        shift_operand_ids(arg, offset);
    }
    if let MirIntrinsic::HostLaneLaunch(launch) = &mut call.intrinsic {
        shift_function_id(&mut launch.body, offset);
    }
    if let MirIntrinsic::TensorEdgePolicy(radix_mir::MirEdgePolicy::Custom {
        remap,
        transform,
        ..
    }) = &mut call.intrinsic
    {
        shift_function_id(remap, offset);
        if let Some(transform) = transform {
            shift_function_id(transform, offset);
        }
    }
    // Conversion-owned fallbacks live outside `args`; they must follow the merge offset like
    // every other embedded function reference in the shifted unit.
    if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
        if let Some(recovery) = &mut conversion.recovery {
            shift_operand_ids(recovery, offset);
        }
        for defaults in &mut conversion.struct_defaults {
            for field in &mut defaults.fields {
                shift_operand_ids(&mut field.value, offset);
            }
        }
    }
}

/// Shift closure-environment constructor IDs and references inside every field representation.
///
/// Nominal struct/variant IDs follow separate maps, never the append offset. Additions must fit
/// `u32`; constructor storage identity and semantic type are unchanged.
pub(super) fn shift_aggregate_ids(aggregate: &mut MirAggregate, offset: u32) {
    match &mut aggregate.kind {
        // The merged environment registry is re-keyed by the same offset
        // (`shift_program_ids`); a shifted unit's `construct closure_env`
        // kind id must follow it or the construct names a pre-merge key.
        MirAggregateKind::ClosureEnvironment(id) => shift_environment_id(id, offset),
        // Struct/variant DefIds are nominal identities riding the nominal
        // remap, never the function/env merge offset.
        MirAggregateKind::Struct(_)
        | MirAggregateKind::EnumVariant(_)
        | MirAggregateKind::Tuple
        | MirAggregateKind::Array
        | MirAggregateKind::Record
        | MirAggregateKind::Map
        | MirAggregateKind::Set
        | MirAggregateKind::Tensor
        | MirAggregateKind::SparseTensor
        | MirAggregateKind::Interval { .. }
        | MirAggregateKind::Vector
        | MirAggregateKind::Matrix
        | MirAggregateKind::SharedCell
        | MirAggregateKind::Pages
        | MirAggregateKind::Complex
        | MirAggregateKind::Point => {}
    }
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        shift_operand_ids(operand, offset);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                shift_operand_ids(&mut item.value, offset);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                shift_operand_ids(&mut item.key, offset);
                shift_operand_ids(&mut item.value, offset);
            }
        }
    }
}

/// Shift a function constant used as a switch case, leaving its CFG target unchanged.
///
/// The caller must ensure addition fits `u32`.
pub(super) fn shift_switch_case_ids(case: &mut MirSwitchCase, offset: u32) {
    shift_constant_ids(&mut case.value, offset);
}

/// Shift function/environment references through every option operand and chain link.
///
/// An empty option has no references; all affected additions must fit `u32`.
pub(super) fn shift_option_ids(op: &mut MirOptionOp, offset: u32) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => shift_operand_ids(operand, offset),
        MirOptionOp::Coalesce { value, fallback } => {
            shift_operand_ids(value, offset);
            shift_operand_ids(fallback, offset);
        }
        MirOptionOp::Chain { base, link } => {
            shift_operand_ids(base, offset);
            shift_option_chain_link_ids(link, offset);
        }
        MirOptionOp::None => {}
    }
}

/// Shift references in index/call links, leaving nominal field links unchanged.
///
/// The caller must ensure addition fits every affected function/environment ID.
pub(super) fn shift_option_chain_link_ids(link: &mut MirOptionChainLink, offset: u32) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(operand) => shift_operand_ids(operand, offset),
        MirOptionChainLink::Call { callee, args } => {
            shift_callee_ids(callee, offset);
            for arg in args {
                shift_operand_ids(arg, offset);
            }
        }
    }
}

/// Shift a closure's body function, environment ID, and environment operand together.
///
/// All additions must fit `u32`; capture layout/type metadata is handled separately.
pub(super) fn shift_closure_value_ids(closure: &mut MirClosureValue, offset: u32) {
    shift_function_id(&mut closure.function, offset);
    shift_environment_id(&mut closure.environment_id, offset);
    shift_operand_ids(&mut closure.environment, offset);
}

/// Shift a closure call's function, environment ID, and environment operand together.
///
/// All additions must fit `u32`; argument/local identities do not change.
pub(super) fn shift_closure_callee_ids(closure: &mut MirClosureCallee, offset: u32) {
    shift_function_id(&mut closure.function, offset);
    shift_environment_id(&mut closure.environment_id, offset);
    shift_operand_ids(&mut closure.environment, offset);
}

/// Add an already-preflighted offset to a function ID without checking overflow here.
///
/// # Panics
///
/// In overflow-checking builds, panics if the caller violates the fit-in-`u32` precondition.
pub(super) fn shift_function_id(id: &mut MirFunctionId, offset: u32) {
    id.0 += offset;
}

/// Add an already-preflighted offset to a closure-environment ID without checking overflow here.
///
/// # Panics
///
/// In overflow-checking builds, panics if the caller violates the fit-in-`u32` precondition.
pub(super) fn shift_environment_id(id: &mut MirClosureEnvironmentId, offset: u32) {
    id.0 += offset;
}
