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
    SourceRewrites, Symbol, Type, TypeId, TypeTable, build_nominal_remap, build_variant_remap,
    declared_nominal_defs, exported_nominal_names, extend_unmapped_library_sources,
    import_semantic_type_with_nominal, library_cached_analysis, library_cached_file_interface,
    lower_analyzed_unit, mir_diag, mir_error_diag, mir_issue_diag, mir_lowering_diag,
    mir_validation_diag, push_type_rewrite, record_shared_nominals, remap_function_text_symbols,
    remap_optional_symbol, remap_program_text_symbols, rewrite_analysis_namespace_calls,
    rewrite_closure_environment_sources, rewrite_generic_param_sources, rewrite_program_sources,
    rewrite_templates_sources, source_nominal_names, with_library_cached_analysis_mut,
};
use radix_mir::MirFunctionSignature;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_module::file_interface::FileInterface;
use radix_types::KernelLowering;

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
    /// Compiler-owned conversation carrier definitions in the destination nominal namespace.
    sermo_def: Option<DefId>,
    meus_def: Option<DefId>,
    tuus_def: Option<DefId>,
    /// Generic struct parameter symbols in binding order; empty means no parameters.
    struct_type_params: HashMap<DefId, Vec<Symbol>>,
    /// Struct → the contracts its `implet` clause names, both sides in the
    /// destination's `DefId` space.
    struct_contracts: HashMap<DefId, HashSet<DefId>>,
    /// Struct fields that may be omitted at construction, keyed by owner definition.
    optional_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Struct fields whose values may be null, distinct from omission at construction.
    nullable_struct_fields: HashMap<DefId, HashSet<Symbol>>,
    /// Variant definition to its owning enum definition; both are destination identities.
    variant_parents: HashMap<DefId, DefId>,
    /// Enum definition to its variants in semantic declaration order.
    enum_variants: HashMap<DefId, Vec<DefId>>,
    /// Variant definition to named payload field types; empty payloads remain meaningful.
    variant_fields: HashMap<DefId, HashMap<Symbol, MirType>>,
    /// Definition-keyed callable signatures with all semantic types imported into the entry.
    functions: HashMap<DefId, MirFunctionSignature>,
    /// Functions lowered from genus methods (first parameter is the receiver).
    method_defs: HashSet<DefId>,
    /// Linked `@ ad` route spellings to remapped handler definitions.
    ad_routes: HashMap<String, DefId>,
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
        }
    }

    /// Build a specialization-only supplement containing entry and imported struct facts.
    ///
    /// Only `struct_fields` and `struct_type_params` are populated in the result; all other tables
    /// remain empty. Context entries win field/name conflicts, and imported fields fill gaps. This
    /// lets projected arguments on entry-owned and linked generic structs use the same lookup.
    pub(super) fn joined_with_context(
        &self,
        context: &radix_mir::MirValidationContext<'_>,
    ) -> Self {
        let mut joined = Self::default();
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
    /// Existing field types, orders, signatures, names, parents, and routes win duplicate keys;
    /// contract and field-flag sets are extended. Callers must establish identity coherence first.
    fn merge(&mut self, other: &Self) {
        union_field_maps(&mut self.struct_fields, &other.struct_fields);
        for (def, order) in &other.struct_field_order {
            self.struct_field_order
                .entry(*def)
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
        for (variant, parent) in &other.variant_parents {
            self.variant_parents.entry(*variant).or_insert(*parent);
        }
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
    }

    /// Install the supplement into a context already using the destination arenas.
    ///
    /// Struct field maps, orders, display names, and variant parents replace matching entries.
    /// Other signature/variant-field entries fill gaps, while contract and field-flag sets union.
    /// This is not collision validation; the caller must rebuild `ValidatedMir` after applying it.
    fn apply(&self, context: &mut radix_mir::MirValidationContext<'_>) {
        for (def, fields) in &self.struct_fields {
            context
                .struct_fields
                .insert(*def, fields.iter().map(|(name, ty)| (*name, *ty)).collect());
        }
        for (def, order) in &self.struct_field_order {
            context.struct_field_order.insert(*def, order.clone());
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
        for (variant, parent) in &self.variant_parents {
            context.variant_parents.insert(*variant, *parent);
        }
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
    }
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
/// Preserve established canonical identities. The caller owns the unused synthetic-ID range and
/// must ensure that incrementing `next_synthetic` cannot overflow; allocation is not checked here.
/// Encounter order determines newly allocated identities, so callers needing reproducible IDs
/// must provide a reproducible definition order.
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
    defs.sort_by_key(|def| def.0);
    defs.dedup();
    defs
}

/// Collect struct, enum, and interface definitions directly interned in a type table.
///
/// The list can contain duplicates and is not an export list; applied/container types are not
/// recursively inspected because their component types have their own arena entries.
fn program_nominal_defs_from_types(types: &TypeTable) -> Vec<DefId> {
    (0..types.type_count())
        .filter_map(
            |index| match types.get(TypeId(u32::try_from(index).unwrap_or(u32::MAX))) {
                Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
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
        | MirTerminatorKind::ReturnThread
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
/// Returns an unmapped definition unchanged. That fallback is useful for identities already in
/// destination space; it is not evidence that a foreign definition is safe to retain.
fn remap_metadata_def(
    def: DefId,
    kind: MetadataDefKind,
    struct_remap: &HashMap<DefId, DefId>,
    variant_remap: &HashMap<DefId, DefId>,
    nominal_map: &HashMap<DefId, TypeId>,
    entry_types: &TypeTable,
) -> DefId {
    let remap = match kind {
        MetadataDefKind::Nominal => struct_remap,
        MetadataDefKind::Variant => variant_remap,
    };
    if let Some(mapped) = remap.get(&def) {
        return *mapped;
    }
    if matches!(kind, MetadataDefKind::Nominal)
        && let Some(ty) = nominal_map.get(&def)
    {
        match entry_types.get(*ty) {
            Type::Struct(mapped) | Type::Enum(mapped) | Type::Interface(mapped) => {
                return *mapped;
            }
            _ => {}
        }
    }
    def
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

/// Copy linked-unit facts into the entry's namespaces without modifying the source context.
///
/// Type, nominal, variant, and source maps must describe the same lowering as `source_interner`.
/// Function identities prefer the path-qualified source rewrite; unmapped IDs fall back to the
/// nominal mapping. Missing mappings otherwise retain source numbers, so completeness is the
/// caller's responsibility rather than a guarantee made by this collector.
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
) -> RemappedValidation {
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
    let remap_function_def = |def: DefId| {
        source_rewrites
            .get(&(unit_path.to_path_buf(), def))
            .copied()
            .unwrap_or_else(|| remap_nominal_def(def))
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
    );
    out.sermo_def = source.sermo_def.map(remap_nominal_def);
    out.meus_def = source.meus_def.map(remap_nominal_def);
    out.tuus_def = source.tuus_def.map(remap_nominal_def);
    for (def, sig) in &source.functions {
        let mut sig = sig.clone();
        rewrite_type_id(&mut sig.return_ty, type_rewrites);
        if let Some(error_ty) = &mut sig.error_ty {
            rewrite_type_id(error_ty, type_rewrites);
        }
        for param in &mut sig.params {
            rewrite_type_id(&mut param.ty, type_rewrites);
        }
        out.functions.entry(remap_function_def(*def)).or_insert(sig);
    }
    for def in &source.method_defs {
        out.method_defs.insert(remap_function_def(*def));
    }
    for (route, def) in &source.ad_routes {
        out.ad_routes
            .entry(route.clone())
            .or_insert_with(|| remap_function_def(*def));
    }
    out
}

/// Copy aggregate metadata using distinct nominal-owner and variant-payload remappers.
///
/// Field names and parameter names are re-interned; field types use the supplied type rewrites.
/// Declaration order and omission/nullability flags travel with the owning definitions.
fn remap_struct_and_variant_defs(
    source: &radix_mir::MirValidationContext<'_>,
    source_interner: &Interner,
    entry_interner: &mut Interner,
    type_rewrites: &[(TypeId, TypeId)],
    remap_nominal_def: impl Fn(DefId) -> DefId + Copy,
    remap_variant_def: impl Fn(DefId) -> DefId + Copy,
    out: &mut RemappedValidation,
) {
    for (def, fields) in &source.struct_fields {
        let dest = remap_nominal_def(*def);
        let slot = out.struct_fields.entry(dest).or_default();
        for (name, ty) in fields {
            slot.insert(
                remap_metadata_symbol(*name, source_interner, entry_interner),
                remap_metadata_type(*ty, type_rewrites),
            );
        }
    }
    for (def, order) in &source.struct_field_order {
        out.struct_field_order.insert(
            remap_nominal_def(*def),
            order
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner))
                .collect(),
        );
    }
    for (def, order) in &source.variant_field_order {
        out.variant_field_order.insert(
            remap_variant_def(*def),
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
        };
        out.display_names.insert(dest, name.clone());
    }
    // Generic struct params must ride the same remap: field projections
    // through an `Applied` sibling/library struct (namespace-forwarded
    // `ns.load<…>(…)` results) instantiate against these bindings.
    for (def, params) in &source.struct_type_params {
        out.struct_type_params
            .entry(remap_nominal_def(*def))
            .or_insert_with(|| {
                params
                    .iter()
                    .map(|param| remap_metadata_symbol(*param, source_interner, entry_interner))
                    .collect()
            });
    }
    // A contract is a nominal like the struct that names it: both sides ride
    // the nominal remap so the conformance survives into the entry's space.
    for (def, contracts) in &source.struct_contracts {
        out.struct_contracts
            .entry(remap_nominal_def(*def))
            .or_default()
            .extend(
                contracts
                    .iter()
                    .map(|contract| remap_nominal_def(*contract)),
            );
    }
    for (def, fields) in &source.optional_struct_fields {
        let dest = remap_nominal_def(*def);
        out.optional_struct_fields.entry(dest).or_default().extend(
            fields
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner)),
        );
    }
    for (def, fields) in &source.nullable_struct_fields {
        let dest = remap_nominal_def(*def);
        out.nullable_struct_fields.entry(dest).or_default().extend(
            fields
                .iter()
                .map(|name| remap_metadata_symbol(*name, source_interner, entry_interner)),
        );
    }
    for (variant, parent) in &source.variant_parents {
        out.variant_parents
            .entry(remap_variant_def(*variant))
            .or_insert(remap_nominal_def(*parent));
    }
    for (enum_def, variants) in &source.enum_variants {
        out.enum_variants
            .entry(remap_nominal_def(*enum_def))
            .or_insert_with(|| variants.iter().copied().map(remap_variant_def).collect());
    }
    for (def, fields) in &source.variant_fields {
        let dest = remap_variant_def(*def);
        let slot = out.variant_fields.entry(dest).or_default();
        for (name, ty) in fields {
            slot.insert(
                remap_metadata_symbol(*name, source_interner, entry_interner),
                remap_metadata_type(*ty, type_rewrites),
            );
        }
    }
}

#[cfg(test)]
#[path = "lower_test.rs"]
mod tests;

/// Lower and merge a linked, qualified package using the selected entry's arenas.
///
/// `entry_id` must identify a retained node. The driver must reject analysis errors and rewrite
/// package-unit namespace uses before calling; `links` and `cli_plan` must come from that same
/// package. Cached library analyses are rewritten here. CLI record/default metadata and
/// `kernel_lowering` are forwarded to single-module lowering; `infer_kernel_helpers` enables its
/// eligible-helper inference rather than selecting a device backend. `no_fuse` controls
/// backward-bundle application, not reachability pruning.
///
/// Siblings and libraries contribute imported semantic types, symbols, and validation facts
/// before the entry lowers. Linked libraries are then pruned by a cross-library reachability
/// fixpoint. Function IDs are shifted past executable, template, and device-metadata IDs;
/// package generics are instantiated incrementally and once more after all appends. Success
/// returns revalidated MIR with the merged companion metadata, optionally replacing the root
/// CLI entry with the selected zero-argument command call. Package siblings are retained in full;
/// the reachability pruning here applies only to linked libraries.
///
/// The order is significant: transplant bindings/defaults while analyses are borrowable, lower
/// and rehome non-entry units while the entry arenas can grow, prune libraries, then lower the
/// entry against those extended arenas. Appending and specialization operate on owned MIR parts,
/// not on independently mutable validated programs.
///
/// This consumes sibling nodes from `package.nodes` and mutates entry/cache analyses and arenas.
/// It does not restore those inputs on error or support retrying the same mutated analysis as
/// though it were fresh. The returned lifetime is tied to the mutable package borrow.
///
/// # Errors
///
/// Returns source-associated diagnostics for missing entry/link identities, unsupported constant
/// or default transplantation, library loading/analysis, single-module lowering, type snapshots,
/// ID overflow, generic/device composition, CLI dispatch selection, or rewritten-MIR validation.
/// No partially merged carrier is returned on failure.
///
/// # Panics
///
/// Coherent arena handles and a nonexhausted synthetic-definition range are required. Invalid
/// type/index/symbol handles can panic during lookup or validation; synthetic allocation uses
/// ordinary addition and can panic on overflow when overflow checks are enabled.
pub(super) fn lower_package_units<'a>(
    package: &'a mut AnalyzedProgram,
    entry_id: &ModuleId,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    cli_plan: &CliPackagePlan,
    no_fuse: bool,
    kernel_lowering: KernelLowering,
    infer_kernel_helpers: bool,
) -> Result<LoweredMirUnit<'a>, Vec<Diagnostic>> {
    /// Sibling MIR staged until the entry has finished allocating its merged arenas.
    struct PendingUnit<'a> {
        /// Rehomed semantic identities with still-unit-local MIR function IDs.
        lowered: LoweredMirUnit<'a>,
        /// Selected CLI command in local MIR IDs, or no command in this sibling.
        dispatch_function: Option<MirFunctionId>,
    }

    // The package's rewritten unit HIR references
    // linked library functions through package-MIR synthetic def ids
    // (`Path(synthetic)` namespace-call targets and const data-member
    // references). That set seeds the library-function reachability closure
    // below. Libraries still lower in full; only reachable MIR bodies are retained for merge.
    let mut reachable_seed = collect_package_synthetic_references(package);
    collect_tensor_edge_policy_callback_references(
        package,
        &links.method_targets,
        &mut reachable_seed,
    );

    let other_ids = package
        .nodes
        .keys()
        .filter(|id| *id != entry_id)
        .cloned()
        .collect::<Vec<_>>();
    let mut others = BTreeMap::new();
    for id in other_ids {
        if let Some(node) = package.nodes.remove(&id) {
            others.insert(id, node);
        }
    }
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: entry id selected from program nodes",
        )]);
    };
    // Linked const data members (sibling units + libraries) are transplanted
    // into the entry analysis before the entry lowers: the entry's rewritten
    // `Path(synthetic_def)` member references then materialize through the
    // entry's existing top-level-const seam.
    inject_package_data_members(
        &entry.path,
        &mut entry.analysis,
        others.values(),
        links,
        library_resolver,
        library_cache,
    )?;
    let entry_imported_function_params = imported_function_params_for_caller(
        &entry.path,
        &mut entry.analysis,
        others.values(),
        links,
        library_resolver,
        library_cache,
    )?;
    let entry_path = entry.path.clone();
    // The same rewrite also fires inside SIBLING units: a reader unit's
    // function body referencing another unit's exported const
    // (`k between keys.KEYS`) was rewritten to `Path(synthetic)`, but the
    // synthetic const item only exists in the entry analysis — the reader
    // then lowers "path that does not resolve to a local value". Transplant
    // the linked members into every sibling reader before it lowers, so the
    // rewritten path materializes through that unit's own top-level-const
    // seam (same data-member ABI as the entry).
    let data_member_reader_paths: HashSet<&PathBuf> = links
        .data_member_targets
        .keys()
        .map(|(caller_path, _, _)| caller_path)
        .filter(|caller_path| **caller_path != entry_path)
        .collect();
    let sibling_reader_ids: Vec<ModuleId> = others
        .iter()
        .filter(|(_, unit)| data_member_reader_paths.contains(&unit.path))
        .map(|(id, _)| id.clone())
        .collect();
    for id in sibling_reader_ids {
        let Some((_, mut reader)) = others.remove_entry(&id) else {
            return Err(vec![crate::package_diagnostic_error(
                "internal invariant: reader id from map",
            )]);
        };
        let injection = inject_package_data_members(
            &reader.path,
            &mut reader.analysis,
            others.values(),
            links,
            library_resolver,
            library_cache,
        );
        others.insert(id, reader);
        injection?;
    }
    // Cached library analyses sit outside `others`, but their namespace
    // const reads use the same synthetic paths. Inject while package source
    // analyses are still borrowable; pending sibling MIR retains their borrows.
    for library in &links.libraries {
        if !data_member_reader_paths.contains(&library.path) {
            continue;
        }
        let mut diagnostics = Vec::new();
        with_library_cached_analysis_mut(
            &library.import,
            library_resolver,
            library_cache,
            |analysis, cache| {
                if let Err(errors) = inject_package_data_members(
                    &library.path,
                    analysis,
                    std::iter::once(&*entry).chain(others.values()),
                    links,
                    library_resolver,
                    cache,
                ) {
                    diagnostics.extend(errors);
                }
                Ok(())
            },
        )
        .map_err(|diagnostic| vec![diagnostic])?;
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
    }
    // Transplant defaults into each sibling caller before lowering begins.
    // The lowered units retain borrows into their map nodes until package
    // merging, so keep those owners in `others` while doing this id-driven
    // remove/inspect/reinsert pass.
    let sibling_ids: Vec<ModuleId> = others.keys().cloned().collect();
    let mut sibling_imported_function_params = HashMap::new();
    for id in sibling_ids {
        let Some((_, mut unit)) = others.remove_entry(&id) else {
            continue;
        };
        let unit_path = unit.path.clone();
        let imported_function_params = imported_function_params_for_caller(
            &unit_path,
            &mut unit.analysis,
            std::iter::once(&*entry).chain(others.values()),
            links,
            library_resolver,
            library_cache,
        )?;
        others.insert(id, unit);
        sibling_imported_function_params.insert(unit_path, imported_function_params);
    }

    let mut pending = Vec::new();
    let mut extra_validation = RemappedValidation::default();
    let mut shared_nominals: HashMap<(InterfaceNominalKind, String), TypeId> = HashMap::new();
    // Imported-device routes join synthetic template sources:
    // seeded from the linker's library join, extended by each lowered unit's
    // module-owned route map.
    let mut imported_device_routes = links.imported_device_routes.clone();
    // The consumer units' own device roles (full role map, private
    // helpers included) and public Kernel launch-entry sources, keyed by the
    // merged program's source DefIds. Collected at each unit's `lower_unit`
    // site while its analysis is freely borrowable; consumed by the
    // package-seam composition as the leaf-tail union with the routes.
    let mut consumer_device_roles: HashMap<DefId, radix_mir::MirDeviceRole> = HashMap::default();
    let mut consumer_launch_entries: HashSet<DefId> = HashSet::default();
    // Mutable copy of the link sources: the library-lowering pass extends it
    // with synthetic ids for auto-generated sub-companion sources.
    let mut source_rewrites = links.sources.clone();
    let mut next_synthetic = links.next_synthetic;

    for unit in others.values_mut() {
        let unit_path = unit.path.clone();
        let imported_function_params = sibling_imported_function_params
            .get(&unit_path)
            .cloned()
            .unwrap_or_else(|| std::sync::Arc::new(HashMap::new()));
        let source_exports = exported_nominal_names(&unit.file_interface);
        let source_declared = declared_nominal_defs(&unit.analysis.hir);
        // Build the canonical nominal remap while the
        // source analysis is freely borrowable (lowering mutates it below).
        let nominal_map = match build_nominal_remap(
            &unit.analysis.types,
            &unit.analysis.interner,
            &unit.analysis.resolver,
            unit.file_interface.identity.as_ref(),
            &source_exports,
            &source_declared,
            &entry.analysis,
            &shared_nominals,
        ) {
            Ok(map) => map,
            Err(message) => {
                return Err(vec![mir_issue_diag(
                    &unit_path,
                    "package_mir_nominal_identity_unknown",
                    message,
                )]);
            }
        };
        // Variants need their own canonical destinations alongside nominal types.
        let (variant_remap, enum_def_remap) = match build_variant_remap(
            &unit.analysis.interner,
            &unit.analysis.resolver,
            unit.file_interface.identity.as_ref(),
            &source_exports,
            &entry.analysis,
            &shared_nominals,
        ) {
            Ok(remaps) => remaps,
            Err(message) => {
                return Err(vec![mir_issue_diag(
                    &unit_path,
                    "package_mir_variant_identity_unknown",
                    message,
                )]);
            }
        };
        let source_names = source_nominal_names(
            &unit.analysis.types,
            &unit.analysis.interner,
            &unit.analysis.resolver,
            &source_declared,
            &source_exports,
        );
        // Collect this sibling unit's own device facts before
        // lowering takes the mutable analysis borrow. Keys remap through the
        // same `source_rewrites` map `rewrite_program_sources` applies to
        // this unit's lowered program, so they join the merged program's
        // synthetic template sources.
        if kernel_lowering == KernelLowering::Device {
            collect_consumer_device_facts(
                &unit.analysis,
                &unit_path,
                Some(&source_rewrites),
                &mut consumer_device_roles,
                &mut consumer_launch_entries,
            );
        }
        source_rewrites.extend(imported_method_source_rewrites(
            &unit.analysis,
            &unit_path,
            &links.method_targets,
        ));
        let mut lowered = lower_unit(
            unit,
            &cli_plan.entry_records,
            no_fuse,
            kernel_lowering,
            infer_kernel_helpers,
            &imported_function_params,
        )?;
        // Use the post-lowering interner: synthesized runtime/diagnostic text, such as format
        // templates and length-mismatch messages, need not exist in the analyzed interner.
        let source_interner = lowered.interner.clone();
        let lowered_source_types = TypeTable::from_snapshot(
            lowered.validated.validation().types.snapshot(),
        )
        .map_err(|message| {
            vec![mir_issue_diag(
                &unit_path,
                "package_mir_source_types_snapshot",
                message,
            )]
        })?;
        // This unit's module-owned route map was transferred
        // into the lowered unit instead of being dropped; join it to the
        // linker's synthetic template sources for this caller now, while the
        // unit path is in hand.
        imported_device_routes.extend(joined_imported_device_routes(
            &lowered.imported_device_routes,
            links,
            &unit_path,
        ));
        lowered.imported_device_routes.clear();
        // Sibling struct/union literals constructed in the source analysis
        // carry the source `DefId` in aggregate kinds and interned types; the
        // merged program's metadata is keyed by the entry's canonical nominal
        // def, so leftover unions ride the same (kind, name) remap instead of
        // intern-colliding on source-local DefIds.
        let mut nominal_def_remap = build_nominal_def_remap(&nominal_map, &entry.analysis.types);
        for (source_enum, entry_enum) in &enum_def_remap {
            nominal_def_remap.entry(*source_enum).or_insert(*entry_enum);
        }
        let (program_structs, program_variants) = lowered_aggregate_defs(&lowered);
        complete_def_remap(
            &mut nominal_def_remap,
            source_nominal_defs(lowered.validated.validation())
                .into_iter()
                .chain(program_structs),
            &mut next_synthetic,
        );
        let mut variant_remap = variant_remap;
        complete_def_remap(
            &mut variant_remap,
            source_variant_defs(lowered.validated.validation())
                .into_iter()
                .chain(program_variants),
            &mut next_synthetic,
        );
        let mut def_remap = nominal_def_remap.clone();
        def_remap.extend(variant_remap.iter().map(|(key, dest)| (*key, *dest)));
        let param_symbols = super::intern_param_symbols(
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
            &mut entry.analysis.interner,
        );
        let record_field_symbols = super::intern_record_field_symbols(
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
            &mut entry.analysis.interner,
        );
        let source_to_entry_types = {
            let nominal = NominalImportContext {
                nominal_map: &nominal_map,
                def_remap: &def_remap,
                source_names: &source_names,
                shared_nominals: &shared_nominals,
                param_symbols: &param_symbols,
                record_field_symbols: &record_field_symbols,
            };
            import_lowered_semantic_types(
                lowered.validated.validation().types.as_table(),
                &mut entry.analysis.types,
                Some(&nominal),
            )
        };
        record_shared_nominals(
            &source_names,
            lowered.validated.validation().types.as_table(),
            &source_to_entry_types,
            &mut shared_nominals,
        );
        // Capture validation facts while their keys still mean source-local definitions and
        // symbols. The following passes change those domains separately; collecting afterward
        // would interpret already-rehomed handles through the source maps a second time.
        let validation = collect_remapped_validation(
            lowered.validated.validation(),
            &source_interner,
            &mut entry.analysis.interner,
            &source_to_entry_types,
            &nominal_def_remap,
            &variant_remap,
            &nominal_map,
            &entry.analysis.types,
            &source_rewrites,
            &unit_path,
        );
        lowered = remap_lowered_program_text_symbols(
            lowered,
            &source_interner,
            &mut entry.analysis.interner,
            &unit_path,
        )?;
        lowered = remap_templates_text_symbols(lowered, &mut entry.analysis.interner);
        lowered = rewrite_lowered_type_ids(
            lowered,
            &source_to_entry_types,
            &entry.analysis.types,
            &variant_remap,
            &nominal_def_remap,
            &validation,
            &unit_path,
        )?;
        if let Some(rewrite) = cli_plan
            .dispatch
            .as_ref()
            .filter(|dispatch| dispatch.unit_path == unit_path)
            .and_then(|dispatch| dispatch.record_type_rewrite.as_ref())
        {
            let dispatch_rewrites =
                imported_dispatch_type_rewrites(rewrite, &source_to_entry_types);
            lowered = rewrite_lowered_type_ids(
                lowered,
                &dispatch_rewrites,
                &entry.analysis.types,
                &variant_remap,
                &nominal_def_remap,
                &validation,
                &unit_path,
            )?;
        }
        lowered = rewrite_lowered_shape_size_indices(
            lowered,
            &lowered_source_types,
            &mut entry.analysis.types,
            &param_symbols,
            &record_field_symbols,
            &validation,
            &unit_path,
        )?;
        lowered = rewrite_lowered_variant_defs(lowered, &variant_remap, &unit_path);
        lowered = rewrite_lowered_struct_defs(lowered, &nominal_def_remap, &unit_path);
        lowered =
            rewrite_lowered_program_sources(lowered, &unit_path, &source_rewrites, &unit_path)?;
        lowered = rewrite_generic_identity(
            lowered,
            &unit_path,
            &source_rewrites,
            &nominal_def_remap,
            links.method_targets.get(&unit_path),
        );
        ensure_unique_definition_sources(lowered.validated.program(), &unit_path)?;
        extra_validation.merge(&validation);
        let dispatch_function = selected_cli_dispatch_function(
            cli_plan,
            &unit_path,
            lowered.validated.program(),
            &source_interner,
            &entry.analysis.interner,
        );
        pending.push(PendingUnit {
            lowered,
            dispatch_function,
        });
    }

    // Lower linked library modules before the entry lowers, so their symbols
    // and types can be remapped into the entry's tables without aliasing the
    // merged program. The lowered library programs are owned (functions +
    // closure environments); the validation token is rebuilt on the merged
    // program below.
    let mut library_parts: Vec<LibraryMirParts> = Vec::new();
    // Display tokens of the file that defines each generic template, keyed by
    // the template's source DefId (stable across id shifts and pruning).
    let mut template_tokens: HashMap<
        DefId,
        radix_module::runtime_contract::display_tokens::DisplayTokens,
    > = HashMap::new();
    for library in &links.libraries {
        let mut diagnostics = Vec::new();
        // Read the library's own file interface before its cache entry is
        // lent out below: while the entry is lent, a lookup of this very key
        // misses and would re-analyze the whole library.
        let cached_interface =
            library_cached_file_interface(&library.import, library_resolver, library_cache).ok();
        with_library_cached_analysis_mut(
            &library.import,
            library_resolver,
            library_cache,
            |analysis, cache| {
                if let Err(errors) = rewrite_analysis_namespace_calls(
                    &library.path,
                    analysis,
                    &links.calls,
                    &links.data_member_targets,
                    &links.namespaces,
                    &links.method_targets,
                ) {
                    diagnostics.extend(errors);
                    return Ok(());
                }
                // Build the canonical nominal remap
                // while the library analysis is freely borrowable (the entry
                // registered the library's file interface under the same
                // module identity during analysis).
                let source_identity = cached_interface
                    .as_ref()
                    .and_then(|interface| interface.identity.clone());
                let source_exports = cached_interface
                    .as_ref()
                    .map(exported_nominal_names)
                    .unwrap_or_default();
                let nominal_map = match build_nominal_remap(
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    source_identity.as_ref(),
                    &source_exports,
                    &declared_nominal_defs(&analysis.hir),
                    &entry.analysis,
                    &shared_nominals,
                ) {
                    Ok(map) => map,
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            &library.path,
                            "package_mir_nominal_identity_unknown",
                            message,
                        ));
                        return Ok(());
                    }
                };
                // Variants need their own canonical destinations alongside nominal types.
                let (variant_remap, enum_def_remap) = match build_variant_remap(
                    &analysis.interner,
                    &analysis.resolver,
                    source_identity.as_ref(),
                    &source_exports,
                    &entry.analysis,
                    &shared_nominals,
                ) {
                    Ok(remaps) => remaps,
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            &library.path,
                            "package_mir_variant_identity_unknown",
                            message,
                        ));
                        return Ok(());
                    }
                };
                let source_names = source_nominal_names(
                    &analysis.types,
                    &analysis.interner,
                    &analysis.resolver,
                    &declared_nominal_defs(&analysis.hir),
                    &source_exports,
                );
                let bundle = match super::air_backward::prepare(analysis) {
                    Ok(bundle) => bundle,
                    Err(message) => {
                        diagnostics.push(mir_lowering_diag(&library.path, message));
                        return Ok(());
                    }
                };
                let imported_function_params = match imported_function_params_for_caller(
                    &library.path,
                    analysis,
                    std::iter::empty::<&AnalyzedProgramNode>(),
                    links,
                    library_resolver,
                    cache,
                ) {
                    Ok(parameters) => parameters,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                let mut lowered = match lower_analyzed_unit(
                    analysis.application_view(),
                    radix_mir_lower::lower::MirLoweringOptions {
                        kernel_lowering,
                        infer_kernel_helpers,
                        imported_function_params: std::sync::Arc::new(
                            imported_function_params
                                .iter()
                                .map(|(def, params)| (*def, params.clone()))
                                .collect(),
                        ),
                        ..Default::default()
                    },
                ) {
                    Ok(lowered) => lowered,
                    Err(errors) => {
                        diagnostics.extend(
                            errors
                                .into_iter()
                                .map(|error| mir_error_diag(&library.path, error)),
                        );
                        return Ok(());
                    }
                };
                let lowered_source_types =
                    match TypeTable::from_snapshot(lowered.validated.validation().types.snapshot())
                    {
                        Ok(types) => types,
                        Err(message) => {
                            diagnostics.push(mir_lowering_diag(&library.path, message));
                            return Ok(());
                        }
                    };
                if let Some(bundle) = bundle {
                    lowered = match super::air_backward::apply(lowered, bundle, analysis, no_fuse) {
                        Ok(lowered) => lowered,
                        Err(message) => {
                            diagnostics.push(mir_lowering_diag(&library.path, message));
                            return Ok(());
                        }
                    };
                }
                let source_interner = lowered.interner.clone();
                let mut nominal_def_remap =
                    build_nominal_def_remap(&nominal_map, &entry.analysis.types);
                for (source_enum, entry_enum) in &enum_def_remap {
                    nominal_def_remap.entry(*source_enum).or_insert(*entry_enum);
                }
                let (program_structs, program_variants) = lowered_aggregate_defs(&lowered);
                complete_def_remap(
                    &mut nominal_def_remap,
                    source_nominal_defs(lowered.validated.validation())
                        .into_iter()
                        .chain(program_structs),
                    &mut next_synthetic,
                );
                let mut variant_remap = variant_remap;
                complete_def_remap(
                    &mut variant_remap,
                    source_variant_defs(lowered.validated.validation())
                        .into_iter()
                        .chain(program_variants),
                    &mut next_synthetic,
                );
                let mut def_remap = nominal_def_remap.clone();
                def_remap.extend(variant_remap.iter().map(|(key, dest)| (*key, *dest)));
                let param_symbols = super::intern_param_symbols(
                    lowered.validated.validation().types.as_table(),
                    &lowered.interner,
                    &mut entry.analysis.interner,
                );
                let record_field_symbols = super::intern_record_field_symbols(
                    lowered.validated.validation().types.as_table(),
                    &lowered.interner,
                    &mut entry.analysis.interner,
                );
                let source_to_entry_types = {
                    let nominal = NominalImportContext {
                        nominal_map: &nominal_map,
                        def_remap: &def_remap,
                        source_names: &source_names,
                        shared_nominals: &shared_nominals,
                        param_symbols: &param_symbols,
                        record_field_symbols: &record_field_symbols,
                    };
                    import_lowered_semantic_types(
                        lowered.validated.validation().types.as_table(),
                        &mut entry.analysis.types,
                        Some(&nominal),
                    )
                };
                record_shared_nominals(
                    &source_names,
                    lowered.validated.validation().types.as_table(),
                    &source_to_entry_types,
                    &mut shared_nominals,
                );
                extend_unmapped_library_sources(
                    lowered.validated.program(),
                    &library.path,
                    &mut source_rewrites,
                    &mut next_synthetic,
                );
                let validation = collect_remapped_validation(
                    lowered.validated.validation(),
                    &source_interner,
                    &mut entry.analysis.interner,
                    &source_to_entry_types,
                    &nominal_def_remap,
                    &variant_remap,
                    &nominal_map,
                    &entry.analysis.types,
                    &source_rewrites,
                    &library.path,
                );
                lowered = match remap_lowered_program_text_symbols(
                    lowered,
                    &source_interner,
                    &mut entry.analysis.interner,
                    &library.path,
                ) {
                    Ok(lowered) => lowered,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                lowered = remap_templates_text_symbols(lowered, &mut entry.analysis.interner);
                lowered = match rewrite_lowered_type_ids(
                    lowered,
                    &source_to_entry_types,
                    &entry.analysis.types,
                    &variant_remap,
                    &nominal_def_remap,
                    &validation,
                    &library.path,
                ) {
                    Ok(lowered) => lowered,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                lowered = match rewrite_lowered_shape_size_indices(
                    lowered,
                    &lowered_source_types,
                    &mut entry.analysis.types,
                    &param_symbols,
                    &record_field_symbols,
                    &validation,
                    &library.path,
                ) {
                    Ok(lowered) => lowered,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                lowered = rewrite_lowered_variant_defs(lowered, &variant_remap, &library.path);
                lowered = rewrite_lowered_struct_defs(lowered, &nominal_def_remap, &library.path);
                lowered = match rewrite_lowered_program_sources(
                    lowered,
                    &library.path,
                    &source_rewrites,
                    &library.path,
                ) {
                    Ok(lowered) => lowered,
                    Err(errors) => {
                        diagnostics.extend(errors);
                        return Ok(());
                    }
                };
                lowered = rewrite_generic_identity(
                    lowered,
                    &library.path,
                    &source_rewrites,
                    &nominal_def_remap,
                    links.method_targets.get(&library.path),
                );
                if let Err(errors) =
                    ensure_unique_definition_sources(lowered.validated.program(), &library.path)
                {
                    diagnostics.extend(errors);
                    return Ok(());
                }
                extra_validation.merge(&validation);
                let (library_program, library_context) = lowered.validated.into_parts();
                record_template_display_tokens(
                    &mut template_tokens,
                    &lowered.generic_templates,
                    &lowered.display_tokens,
                );
                library_parts.push(LibraryMirParts {
                    program: library_program,
                    display_tokens: library_context.display_tokens.clone(),
                    environments: lowered.closure_environments,
                    templates: lowered.generic_templates,
                    generic_params: lowered.generic_params,
                    tensor_edge_policy_metadata: lowered.tensor_edge_policy_metadata,
                    device_function_metadata: lowered.device_function_metadata,
                });
                Ok(())
            },
        )
        .map_err(|diag| vec![diag])?;
        if !diagnostics.is_empty() {
            return Err(diagnostics);
        }
    }

    // Drop linked library MIR bodies unreachable from the package's synthetic references
    // before appending them; this happens after each library has lowered successfully.
    // A custom limes provider is a static dispatch edge rather than an
    // ordinary MIR call in the generic template. Keep its checked callback
    // bodies alive until package specialization replaces the template's
    // placeholder with concrete callback MIDs.
    for library in &library_parts {
        for provider in &library.tensor_edge_policy_metadata.providers {
            if let MirTensorEdgePolicySelector::Custom {
                remap, transform, ..
            } = provider.selector
            {
                reachable_seed.insert(remap);
                reachable_seed.extend(transform);
            }
        }
    }
    prune_unreachable_library_functions(&mut library_parts, &mut reachable_seed);
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        return Err(vec![crate::package_diagnostic_error(
            "internal invariant: entry id selected from program nodes",
        )]);
    };

    // The entry unit's own device facts join the consumer-local
    // collection the same way (identity-keyed: the merged program never
    // source-rewrites the entry's own definitions).
    if kernel_lowering == KernelLowering::Device {
        collect_consumer_device_facts(
            &entry.analysis,
            &entry_path,
            None,
            &mut consumer_device_roles,
            &mut consumer_launch_entries,
        );
    }
    // The entry's own definitions are never source-rewritten, but a contract
    // dispatch arm calls an imported method by its consumer-local identity.
    let entry_method_rewrites: SourceRewrites =
        imported_method_source_rewrites(&entry.analysis, &entry_path, &links.method_targets)
            .into_iter()
            .collect();
    let mut merged = lower_unit(
        entry,
        &cli_plan.entry_records,
        no_fuse,
        kernel_lowering,
        infer_kernel_helpers,
        &entry_imported_function_params,
    )?;
    if !entry_method_rewrites.is_empty() {
        merged = rewrite_lowered_program_sources(
            merged,
            &entry_path,
            &entry_method_rewrites,
            &entry_path,
        )?;
    }
    ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    // Generic limes templates from future library units are already offered
    // to the incremental linker below. Make their portable policy sites
    // visible at the same time, so a template cannot be specialized with its
    // default Clamp placeholder before the defining library is appended.
    for library in &library_parts {
        merge_tensor_edge_policy_metadata(
            &mut merged.tensor_edge_policy_metadata,
            &library.tensor_edge_policy_metadata,
        );
    }
    for unit in &pending {
        merge_tensor_edge_policy_metadata(
            &mut merged.tensor_edge_policy_metadata,
            &unit.lowered.tensor_edge_policy_metadata,
        );
    }
    // The entry's module-owned route map joins the same way as
    // the siblings'; the transferred map is consumed exactly once.
    imported_device_routes.extend(joined_imported_device_routes(
        &merged.imported_device_routes,
        links,
        &entry_path,
    ));
    merged.imported_device_routes.clear();
    let mut dispatch_function = selected_cli_dispatch_function(
        cli_plan,
        &entry_path,
        merged.validated.program(),
        &merged.interner,
        &merged.interner,
    );

    let mut generic_templates = std::mem::take(&mut merged.generic_templates);
    let mut generic_params = std::mem::take(&mut merged.generic_params);
    record_template_display_tokens(
        &mut template_tokens,
        &generic_templates,
        &merged.display_tokens,
    );
    // Host kernel lowering has no device routes: imported kernels are plain
    // functions, so the composition inputs stay empty.
    let imported_device_index = match kernel_lowering {
        KernelLowering::Device => {
            radix_mir_lower::lower::ImportedDeviceIndex::from_routes(imported_device_routes.clone())
        }
        KernelLowering::Host => radix_mir_lower::lower::ImportedDeviceIndex::default(),
    };
    // Future templates need provisional IDs outside their simulated predecessors before their
    // executable bodies arrive. Simulate bare-part appends on clones; actual appends reserve
    // accumulated templates/device rows, not every speculative template offered to specialization.
    // Speculative IDs must not force the real prefix's next append offset.
    let mut planning_program = merged.validated.program().clone();
    let mut planning_environments = merged.closure_environments.clone();
    let mut planning_reserved_ids =
        template_metadata_function_ids(generic_templates.iter(), &merged.device_function_metadata);
    let mut future_library_templates = Vec::new();
    let mut future_library_generic_params = Vec::new();
    for unit in &pending {
        let mut program = unit.lowered.validated.program().clone();
        let mut environments = unit.lowered.closure_environments.clone();
        let incoming_ids = template_metadata_function_ids(
            unit.lowered.generic_templates.iter(),
            &unit.lowered.device_function_metadata,
        );
        let offset = append_shifted_parts(
            &mut planning_program,
            &mut planning_environments,
            &mut program,
            &mut environments,
            &planning_reserved_ids,
            &incoming_ids,
            &entry_path,
        )?;
        planning_reserved_ids.extend(shift_package_function_ids(
            &incoming_ids,
            offset,
            &entry_path,
        )?);
    }
    for library in &library_parts {
        let mut program = library.program.clone();
        let mut environments = library.environments.clone();
        let incoming_ids = template_metadata_function_ids(
            library.templates.iter(),
            &library.device_function_metadata,
        );
        let offset = append_shifted_parts(
            &mut planning_program,
            &mut planning_environments,
            &mut program,
            &mut environments,
            &planning_reserved_ids,
            &incoming_ids,
            &entry_path,
        )?;
        planning_reserved_ids.extend(shift_package_function_ids(
            &incoming_ids,
            offset,
            &entry_path,
        )?);
        let mut templates = library.templates.clone();
        shift_templates(&mut templates, offset);
        // A template body that names a function of its own library (a
        // synthetic failure-conversion helper behind `⇥`) cannot be
        // instantiated before that library is appended: the instance would
        // call a function id the merged program does not hold yet, and the
        // merge validation rejects it. Such templates instantiate when their
        // library is appended, which sees the whole merged program including
        // the entry and sibling call sites.
        templates.retain(|template| {
            scan_mir_function_body_references(template)
                .functions
                .is_empty()
        });
        future_library_templates.extend(templates);
        future_library_generic_params.extend(library.generic_params.clone());
    }
    for unit in pending {
        let PendingUnit {
            lowered,
            dispatch_function: unit_dispatch,
        } = unit;
        record_template_display_tokens(
            &mut template_tokens,
            &lowered.generic_templates,
            &lowered.display_tokens,
        );
        let mut available_templates = generic_templates.clone();
        available_templates.extend(future_library_templates.iter().cloned());
        let mut available_generic_params = generic_params.clone();
        available_generic_params.extend(future_library_generic_params.iter().cloned());
        let (next, mut incoming, offset) = append_shifted_program(
            merged,
            lowered,
            &entry_path,
            &extra_validation,
            &available_templates,
            &generic_templates,
            &available_generic_params,
            &imported_device_index,
            &consumer_device_roles,
            &consumer_launch_entries,
        )?;
        merged = next;
        shift_templates(&mut incoming.templates, offset);
        generic_templates.append(&mut incoming.templates);
        generic_params.append(&mut incoming.generic_params);
        if let Some(local_id) = unit_dispatch {
            dispatch_function = Some(checked_shifted_function_id(local_id, offset, &entry_path)?);
        }
        ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    }
    for library in library_parts {
        let (next, mut library, offset) = append_shifted_library_parts(
            merged,
            library,
            &entry_path,
            &extra_validation,
            &generic_templates,
            &generic_templates,
            &generic_params,
            &imported_device_index,
            &consumer_device_roles,
            &consumer_launch_entries,
        )?;
        merged = next;
        shift_templates(&mut library.templates, offset);
        generic_templates.append(&mut library.templates);
        generic_params.append(&mut library.generic_params);
        ensure_unique_definition_sources(merged.validated.program(), &entry_path)?;
    }
    merged = instantiate_package_generics(
        merged,
        generic_templates,
        generic_params,
        &entry_path,
        Some(&extra_validation),
        &imported_device_index,
        &consumer_device_roles,
        &consumer_launch_entries,
    )?;
    merged = rebuild_merged_validated(
        merged,
        &entry_path,
        Some(&extra_validation),
        &template_tokens,
    )?;

    if cli_plan.dispatch.is_some() {
        let Some(function) = dispatch_function else {
            return Err(vec![mir_diag(
                &entry_path,
                "package MIR could not find selected CLI command function",
            )]);
        };
        merged = install_cli_dispatch_entry(merged, function, &entry_path)?;
    }

    Ok(merged)
}

/// Inject linked constant bindings into a reader analysis before single-module lowering.
///
/// Every linked member from another source is considered, not just members read by this unit.
/// Initializer paths may reference only linked constants. Text and types are imported, and a
/// synthetic constant item gives the ordinary top-level-constant lowerer a binding to find.
/// Source analyses come from `others` or the library cache; same-source members are skipped.
///
/// # Errors
///
/// Accumulates missing-source, nominal-identity, and unsupported-expression diagnostics at the
/// reader path. Successful injections and arena additions are not rolled back when another
/// member fails; cache lookups can load/analyze source.
fn inject_package_data_members<'a>(
    target_path: &Path,
    target: &mut AnalyzedModule,
    others: impl IntoIterator<Item = &'a AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<(), Vec<Diagnostic>> {
    let others = others.into_iter().collect::<Vec<_>>();
    let mut diagnostics = Vec::new();
    // Const-to-const references inside linked initializers (`ELEMENTS ← N *
    // K`) rewrite through the linked-const entries of `links.sources`. The
    // map keeps only synthetic ids that belong to a transplanted const data
    // member — `links.sources` also rewrites linked functions, and a const
    // initializer must not silently reference one of those.
    let const_members: HashSet<DefId> = links
        .data_members
        .iter()
        .map(|member| member.synthetic)
        .collect();
    let mut const_path_rewrites: HashMap<&PathBuf, HashMap<DefId, DefId>> = HashMap::new();
    for ((source_path, def_id), synthetic) in &links.sources {
        if const_members.contains(synthetic) {
            const_path_rewrites
                .entry(source_path)
                .or_default()
                .insert(*def_id, *synthetic);
        }
    }
    let no_rewrites = HashMap::new();
    for member in &links.data_members {
        if member.source_path == target_path {
            // Same-unit reads already use the target's original const
            // definitions rather than rewritten namespace member paths.
            continue;
        }
        // The source analysis is borrowed from the sibling nodes (disjoint
        // from `target`) or the library cache; only the interner needs cloning
        // (the target borrow must not conflict with the package-unit borrow).
        let source = others
            .iter()
            .copied()
            .find(|unit| unit.path == member.source_path)
            .map(|unit| {
                (
                    unit.analysis.interner.clone(),
                    &unit.analysis.types,
                    &unit.analysis.resolver,
                    unit.file_interface.clone(),
                )
            })
            .or_else(|| {
                let library = links
                    .libraries
                    .iter()
                    .find(|library| library.path == member.source_path)?;
                let interface =
                    library_cached_file_interface(&library.import, library_resolver, library_cache)
                        .ok()?;
                let analysis =
                    library_cached_analysis(&library.import, library_resolver, library_cache)
                        .ok()?;
                Some((
                    analysis.interner.clone(),
                    &analysis.types,
                    &analysis.resolver,
                    interface,
                ))
            });
        let Some((source_interner, source_types, source_resolver, source_interface)) = source
        else {
            diagnostics.push(mir_issue_diag(
                target_path,
                "package_mir_data_member_unsupported",
                format!(
                    "package MIR could not find const data member source unit `{}`",
                    member.source_path.display()
                ),
            ));
            continue;
        };
        let item = match transplant_data_member(
            member,
            &source_interner,
            source_types,
            source_resolver,
            &source_interface,
            const_path_rewrites
                .get(&member.source_path)
                .unwrap_or(&no_rewrites),
            target,
        ) {
            Ok(item) => item,
            Err(message) => {
                diagnostics.push(mir_issue_diag(
                    target_path,
                    "package_mir_data_member_unsupported",
                    message,
                ));
                continue;
            }
        };
        target.hir.items.push(item);
    }
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

/// Build synthetic-callee parameter metadata with defaults transplanted into the caller.
///
/// Only namespace-call targets for `caller_path` participate. The shared map is empty when there
/// are no such targets; a target without linked parameter metadata gets no entry. Each parameter
/// retains its optional flag, and `default == None` means there is no supplied default expression.
/// Single-module call lowering uses this map to supply omitted imported arguments.
///
/// Defaults use the caller's interner/types and the linked-constant path map. Deterministic
/// call-target order matters because transplanting defaults allocates symbols and types.
///
/// # Errors
///
/// Accumulates diagnostics for unavailable source analyses, unknown nominal identities, and
/// unsupported defaults. Caller arena/cache mutations are not rolled back on failure.
fn imported_function_params_for_caller<'a>(
    caller_path: &Path,
    caller: &mut AnalyzedModule,
    others: impl IntoIterator<Item = &'a AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Result<
    std::sync::Arc<HashMap<DefId, Vec<radix_mir_lower::lower::ImportedCallableParam>>>,
    Vec<Diagnostic>,
> {
    let others = others.into_iter().collect::<Vec<_>>();
    // Never walk the std `HashMap` directly: each transplanted default interns
    // symbols/types into the caller, so the visit order fixes the emitted ids.
    let mut targets = links
        .calls
        .iter()
        .filter(|((path, _, _), _)| path == caller_path)
        .collect::<Vec<_>>();
    if targets.is_empty() {
        return Ok(std::sync::Arc::new(HashMap::new()));
    }
    targets.sort_by(|((_, lhs_def, lhs_name), _), ((_, rhs_def, rhs_name), _)| {
        (lhs_def.0, lhs_name).cmp(&(rhs_def.0, rhs_name))
    });
    let const_members: HashSet<DefId> = links
        .data_members
        .iter()
        .map(|member| member.synthetic)
        .collect();
    let mut const_path_rewrites: HashMap<&PathBuf, HashMap<DefId, DefId>> = HashMap::new();
    for ((source_path, def_id), synthetic) in &links.sources {
        if const_members.contains(synthetic) {
            const_path_rewrites
                .entry(source_path)
                .or_default()
                .insert(*def_id, *synthetic);
        }
    }
    let no_rewrites = HashMap::new();
    let mut parameters = HashMap::new();
    let mut diagnostics = Vec::new();
    for (_, synthetic) in targets {
        let Some(imported) = links.imported_function_params.get(synthetic) else {
            continue;
        };
        // The source analysis is borrowed from the sibling nodes (disjoint
        // from `caller`) or the library cache; only the interner needs cloning
        // (the caller borrow must not conflict with the package-unit borrow).
        let source = others
            .iter()
            .copied()
            .find(|unit| unit.path == imported.source_path)
            .map(|unit| {
                (
                    unit.analysis.interner.clone(),
                    &unit.analysis.types,
                    &unit.analysis.resolver,
                    unit.file_interface.clone(),
                )
            })
            .or_else(|| {
                let library = links
                    .libraries
                    .iter()
                    .find(|library| library.path == imported.source_path)?;
                let interface =
                    library_cached_file_interface(&library.import, library_resolver, library_cache)
                        .ok()?;
                let analysis =
                    library_cached_analysis(&library.import, library_resolver, library_cache)
                        .ok()?;
                Some((
                    analysis.interner.clone(),
                    &analysis.types,
                    &analysis.resolver,
                    interface,
                ))
            });
        let Some((source_interner, source_types, source_resolver, source_interface)) = source
        else {
            diagnostics.push(mir_issue_diag(
                caller_path,
                "package_mir_imported_default_unsupported",
                format!(
                    "package MIR could not find callable source unit `{}`",
                    imported.source_path.display()
                ),
            ));
            continue;
        };
        let source_exports = exported_nominal_names(&source_interface);
        let nominal_map = match build_nominal_remap(
            source_types,
            &source_interner,
            source_resolver,
            source_interface.identity.as_ref(),
            &source_exports,
            &HashSet::new(),
            caller,
            &HashMap::new(),
        ) {
            Ok(map) => map,
            Err(message) => {
                diagnostics.push(mir_issue_diag(
                    caller_path,
                    "package_mir_imported_default_unsupported",
                    message,
                ));
                continue;
            }
        };
        let empty_def_remap = HashMap::new();
        let empty_source_names = HashMap::new();
        let empty_shared_nominals = HashMap::new();
        let param_symbols =
            super::intern_param_symbols(source_types, &source_interner, &mut caller.interner);
        let record_field_symbols = super::intern_record_field_symbols(
            source_types,
            &source_interner,
            &mut caller.interner,
        );
        let nominal = NominalImportContext {
            nominal_map: &nominal_map,
            def_remap: &empty_def_remap,
            source_names: &empty_source_names,
            shared_nominals: &empty_shared_nominals,
            param_symbols: &param_symbols,
            record_field_symbols: &record_field_symbols,
        };
        let mut imported_types = HashMap::new();
        let mut params = Vec::with_capacity(imported.params.len());
        let mut failed = false;
        for param in &imported.params {
            let default = match &param.default {
                Some(default) => match transplant_expr(
                    default,
                    &source_interner,
                    source_types,
                    &mut caller.interner,
                    &mut caller.types,
                    &mut imported_types,
                    Some(&nominal),
                    const_path_rewrites
                        .get(&imported.source_path)
                        .unwrap_or(&no_rewrites),
                ) {
                    Ok(expression) => Some(expression),
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            caller_path,
                            "package_mir_imported_default_unsupported",
                            message,
                        ));
                        failed = true;
                        break;
                    }
                },
                None => None,
            };
            params.push(radix_mir_lower::lower::ImportedCallableParam {
                optional: param.optional,
                default,
            });
        }
        if !failed {
            parameters.insert(*synthetic, params);
        }
    }
    if diagnostics.is_empty() {
        Ok(std::sync::Arc::new(parameters))
    } else {
        Err(diagnostics)
    }
}

/// Build one synthetic constant item with its name, initializer, and types rehomed.
///
/// `member.konst` and all source tables must come from the same analysis. The member's synthetic
/// ID becomes the item definition and item HIR ID; nested expression IDs/spans remain copied.
/// Presentation annotations are discarded because the item is for execution, not re-emission.
///
/// # Errors
///
/// Returns an unknown-nominal or unsupported-initializer message. Target types/text may already
/// have been interned before failure.
fn transplant_data_member(
    member: &DataMemberLink,
    source_interner: &Interner,
    source_types: &TypeTable,
    source_resolver: &Resolver,
    source_interface: &FileInterface,
    const_path_rewrites: &HashMap<DefId, DefId>,
    target: &mut AnalyzedModule,
) -> Result<HirItem, String> {
    let mut imported = HashMap::new();
    let source_exports = exported_nominal_names(source_interface);
    // Build the canonical nominal remap so const
    // types/initializers referencing library nominals unify with the target's
    // semantic types (the linked source module's identity is the key).
    let nominal_map = build_nominal_remap(
        source_types,
        source_interner,
        source_resolver,
        source_interface.identity.as_ref(),
        &source_exports,
        &HashSet::new(),
        target,
        &HashMap::new(),
    )?;
    let empty_def_remap = HashMap::new();
    let empty_source_names = HashMap::new();
    let empty_shared_nominals = HashMap::new();
    let param_symbols =
        super::intern_param_symbols(source_types, source_interner, &mut target.interner);
    let record_field_symbols =
        super::intern_record_field_symbols(source_types, source_interner, &mut target.interner);
    let nominal = NominalImportContext {
        nominal_map: &nominal_map,
        def_remap: &empty_def_remap,
        source_names: &empty_source_names,
        shared_nominals: &empty_shared_nominals,
        param_symbols: &param_symbols,
        record_field_symbols: &record_field_symbols,
    };
    let konst = HirConst {
        name: remap_symbol(member.konst.name, source_interner, &mut target.interner),
        ty: member.konst.ty.map(|ty| {
            import_semantic_type_with_nominal(
                source_types,
                &mut target.types,
                ty,
                &mut imported,
                Some(&nominal),
            )
        }),
        value: transplant_expr(
            &member.konst.value,
            source_interner,
            source_types,
            &mut target.interner,
            &mut target.types,
            &mut imported,
            Some(&nominal),
            const_path_rewrites,
        )?,
        mutable: member.konst.mutable,
        is_await: member.konst.is_await,
        // The authored form belongs to the source module's re-emission only.
        statica: member
            .konst
            .statica
            .as_ref()
            .map(|statica| radix_module::hir::HirStatic {
                authored: None,
                size_decl: statica.size_decl,
            }),
    };
    Ok(HirItem {
        annotations: Vec::new(),
        // Only the synthesized item's identity is new. Nested initializer expression IDs remain
        // copied from the source; this transplant does not allocate a fresh HIR subtree.
        id: HirId(member.synthetic.0),
        def_id: member.synthetic,
        kind: HirItemKind::Constant(konst),
        span: member.konst.value.span,
    })
}

/// Re-intern one genuine source text symbol in the target table.
///
/// The optional-symbol adapter is always given `Some`, so its fallback does not admit synthetic
/// tokens outside the source string table. Every caller must supply a resolvable text handle.
///
/// # Panics
///
/// Panics through `Interner::resolve` when `symbol` is outside `source`.
fn remap_symbol(symbol: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    remap_optional_symbol(Some(symbol), source, target).unwrap_or(symbol)
}

/// Re-intern literal payload text (string, ascii, byte and regex contents, templates, string
/// keys) byte for byte. Payloads are data, not identifiers, so they skip the NFKC normalization
/// identifier interning applies (`…` would become `...`).
///
/// # Panics
///
/// Panics through `Interner::resolve` when `symbol` is outside `source`.
fn remap_payload_symbol(symbol: Symbol, source: &Interner, target: &mut Interner) -> Symbol {
    target.intern_raw(source.resolve(symbol))
}

/// Copy an admitted initializer/default expression into a caller's symbol and type arenas.
///
/// Preserve expression IDs and spans, import optional expression types, and recursively carry
/// literals, arithmetic, collection/formatting forms, type ascriptions, and unrouted conversions.
/// `const_path_rewrites` admits only paths to linked constants; calls, field accesses, struct
/// literals, and other unhandled shapes return an error rather than retaining foreign definitions.
/// `nominal == None` supplies no nominal-import context; `imported` memoizes type imports across
/// this transplant. Neither parameter makes arbitrary cross-analysis expressions safe.
///
/// # Errors
///
/// Returns a message for an unsupported expression, an unlinked path, or a routed conversion.
/// The destination arenas may have grown before the error; no rollback or HIR-ID allocation is
/// performed here.
fn transplant_expr(
    expr: &HirExpression,
    source_interner: &Interner,
    source_types: &TypeTable,
    entry_interner: &mut Interner,
    entry_types: &mut TypeTable,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
    const_path_rewrites: &HashMap<DefId, DefId>,
) -> Result<HirExpression, String> {
    let ty = expr.ty.map(|ty| {
        import_semantic_type_with_nominal(source_types, entry_types, ty, imported, nominal)
    });
    let kind = match &expr.kind {
        HirExpressionKind::Literal(literal) => {
            HirExpressionKind::Literal(transplant_literal(literal, source_interner, entry_interner))
        }
        HirExpressionKind::Vacua => HirExpressionKind::Vacua,
        HirExpressionKind::Binary(op, lhs, rhs) => HirExpressionKind::Binary(
            *op,
            Box::new(transplant_expr(
                lhs,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
            Box::new(transplant_expr(
                rhs,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
        ),
        HirExpressionKind::Unary(op, inner) => HirExpressionKind::Unary(
            *op,
            Box::new(transplant_expr(
                inner,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?),
        ),
        HirExpressionKind::Array(elements) => {
            let mut transplanted = Vec::with_capacity(elements.len());
            for element in elements {
                transplanted.push(match element {
                    radix_module::hir::HirArrayElement::Expr(element) => {
                        radix_module::hir::HirArrayElement::Expr(transplant_expr(
                            element,
                            source_interner,
                            source_types,
                            entry_interner,
                            entry_types,
                            imported,
                            nominal,
                            const_path_rewrites,
                        )?)
                    }
                    radix_module::hir::HirArrayElement::Spread(element) => {
                        radix_module::hir::HirArrayElement::Spread(transplant_expr(
                            element,
                            source_interner,
                            source_types,
                            entry_interner,
                            entry_types,
                            imported,
                            nominal,
                            const_path_rewrites,
                        )?)
                    }
                    radix_module::hir::HirArrayElement::Infer(span) => {
                        radix_module::hir::HirArrayElement::Infer(*span)
                    }
                });
            }
            HirExpressionKind::Array(transplanted)
        }
        HirExpressionKind::Tuple(items, type_args) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_expr(
                    item,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?);
            }
            let type_args = type_args.as_ref().map(|args| {
                args.iter()
                    .map(|ty| {
                        import_semantic_type_with_nominal(
                            source_types,
                            entry_types,
                            *ty,
                            imported,
                            nominal,
                        )
                    })
                    .collect()
            });
            HirExpressionKind::Tuple(transplanted, type_args)
        }
        HirExpressionKind::Scriptum(template, items) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_expr(
                    item,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?);
            }
            HirExpressionKind::Scriptum(
                remap_payload_symbol(*template, source_interner, entry_interner),
                transplanted,
            )
        }
        HirExpressionKind::Scribe(kind, items) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_expr(
                    item,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?);
            }
            HirExpressionKind::Scribe(*kind, transplanted)
        }
        // Static type ascription (`∷`): the source expression and the target
        // type both travel. Const data members across library boundaries use
        // this shape for typed literals (`sit f32 GELU_ALPHA ← (0.79… ∷
        // f32)`), so the transplant must carry it through the entry's
        // top-level-const seam instead of failing closed.
        HirExpressionKind::Verte {
            source,
            target,
            entries,
        } => {
            let source = Box::new(transplant_expr(
                source,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?);
            let target = import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *target,
                imported,
                nominal,
            );
            let entries = match entries {
                Some(fields) => {
                    let mut transplanted = Vec::with_capacity(fields.len());
                    for field in fields {
                        let key = match &field.key {
                            radix_module::hir::HirObjectKey::Ident(symbol) => {
                                radix_module::hir::HirObjectKey::Ident(remap_symbol(
                                    *symbol,
                                    source_interner,
                                    entry_interner,
                                ))
                            }
                            radix_module::hir::HirObjectKey::String(symbol) => {
                                radix_module::hir::HirObjectKey::String(remap_payload_symbol(
                                    *symbol,
                                    source_interner,
                                    entry_interner,
                                ))
                            }
                            radix_module::hir::HirObjectKey::Computed(expr) => {
                                radix_module::hir::HirObjectKey::Computed(transplant_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )?)
                            }
                            radix_module::hir::HirObjectKey::Spread(expr) => {
                                radix_module::hir::HirObjectKey::Spread(transplant_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )?)
                            }
                        };
                        let value = field
                            .value
                            .as_ref()
                            .map(|value| {
                                transplant_expr(
                                    value,
                                    source_interner,
                                    source_types,
                                    entry_interner,
                                    entry_types,
                                    imported,
                                    nominal,
                                    const_path_rewrites,
                                )
                            })
                            .transpose()?;
                        transplanted.push(HirObjectField { key, value });
                    }
                    Some(transplanted)
                }
                None => None,
            };
            HirExpressionKind::Verte {
                source,
                target,
                entries,
            }
        }
        // Runtime conversion (`↦ target`): module-level collection consts
        // convert their literal at initialization (for example, an array to a set).
        // The source expression, the conversion target
        // (type or clamp range), the codegen hint symbols, and the optional
        // inline recovery all travel; cross-analysis definitions inside them
        // still fail closed through the recursive transplant below.
        HirExpressionKind::Conversio {
            route,
            source,
            target,
            params,
            recovery,
            implicit,
        } => {
            // A routed conversion (ordo row, registered `@ conversio`)
            // names definitions of the source analysis; fail closed rather
            // than transplant them unmapped.
            if route.is_some() {
                return Err(
                    "package MIR cannot transplant a const data member initializer with an ordo or registered conversio row"
                        .to_string(),
                );
            }
            let source = Box::new(transplant_expr(
                source,
                source_interner,
                source_types,
                entry_interner,
                entry_types,
                imported,
                nominal,
                const_path_rewrites,
            )?);
            let target = match target {
                radix_module::hir::HirConversioTarget::Type(ty) => {
                    radix_module::hir::HirConversioTarget::Type(import_semantic_type_with_nominal(
                        source_types,
                        entry_types,
                        *ty,
                        imported,
                        nominal,
                    ))
                }
                radix_module::hir::HirConversioTarget::Intervallum(range) => {
                    radix_module::hir::HirConversioTarget::Intervallum(Box::new(transplant_expr(
                        range,
                        source_interner,
                        source_types,
                        entry_interner,
                        entry_types,
                        imported,
                        nominal,
                        const_path_rewrites,
                    )?))
                }
            };
            let params = params
                .iter()
                .map(|param| remap_symbol(*param, source_interner, entry_interner))
                .collect();
            let recovery = match recovery {
                Some(recovery) => Some(Box::new(transplant_expr(
                    recovery,
                    source_interner,
                    source_types,
                    entry_interner,
                    entry_types,
                    imported,
                    nominal,
                    const_path_rewrites,
                )?)),
                None => None,
            };
            let implicit = implicit
                .clone()
                .map(|site| radix_module::hir::HirStoreSite {
                    slot: site
                        .slot
                        .map(|slot| remap_symbol(slot, source_interner, entry_interner)),
                    ..site
                });
            HirExpressionKind::Conversio {
                route: None,
                source,
                target,
                params,
                recovery,
                implicit,
            }
        }
        // Const-to-const reference: the initializer names another linked
        // const data member of the same source unit. Rewriting to its synthetic def
        // id materializes the reference through the entry's top-level-const
        // seam, exactly like the entry's own rewritten member references.
        // Paths without a linked const target — functions, non-linked
        // definitions, anything else the source analysis resolves — fail
        // closed below.
        HirExpressionKind::Path(def_id) => match const_path_rewrites.get(def_id) {
            Some(synthetic) => HirExpressionKind::Path(*synthetic),
            None => {
                return Err(
                    "package MIR cannot transplant const data member initializer Path reference without a linked const data member target"
                        .to_string(),
                );
            }
        },
        _ => {
            return Err(
                "package MIR cannot transplant const data member initializer with unsupported expression shape"
                    .to_string(),
            );
        }
    };
    Ok(HirExpression {
        id: expr.id,
        kind,
        ty,
        span: expr.span,
    })
}

/// Copy literal payloads, re-interning every text-backed component in the caller.
///
/// Owned integer/JSON payloads are cloned and scalar payloads are copied. Decimal digit text
/// must travel independently of its approximate floating value.
fn transplant_literal(
    literal: &HirLiteral,
    source_interner: &Interner,
    entry_interner: &mut Interner,
) -> HirLiteral {
    match literal {
        HirLiteral::String(symbol) => HirLiteral::String(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Ascii(symbol) => HirLiteral::Ascii(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Octeti(symbol) => HirLiteral::Octeti(remap_payload_symbol(
            *symbol,
            source_interner,
            entry_interner,
        )),
        HirLiteral::Regex(pattern, flags) => HirLiteral::Regex(
            remap_payload_symbol(*pattern, source_interner, entry_interner),
            flags
                .as_ref()
                .map(|flags| remap_payload_symbol(*flags, source_interner, entry_interner)),
        ),
        HirLiteral::Int(value) => HirLiteral::Int(*value),
        // Canonical integer digits are owned text, not an interner symbol.
        HirLiteral::BigInt(digits) => HirLiteral::BigInt(digits.clone()),
        // Plain floating payloads copy directly. The FloatText case must also re-intern its
        // decimal digits so lowering can derive the exact scaled carrier, not only an f64.
        HirLiteral::Float(value) => HirLiteral::Float(*value),
        HirLiteral::FloatText { value, text } => HirLiteral::FloatText {
            value: *value,
            text: remap_symbol(*text, source_interner, entry_interner),
        },
        HirLiteral::JsonValor(value) => HirLiteral::JsonValor(value.clone()),
        HirLiteral::Bool(value) => HirLiteral::Bool(*value),
        HirLiteral::Nil => HirLiteral::Nil,
    }
}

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

/// Re-key variant payload/order/parent metadata and nominal enum owners before applying extras.
///
/// Source-local and destination definition numbers can overlap. Moving existing keys first
/// prevents an unrelated source payload from contaminating a remapped variant during gap filling.
/// Display-name keys prefer variant mappings, and variant positions are rebuilt after the move.
/// This does not re-key every struct table; remapped struct facts are installed separately.
fn rewrite_validation_def_ids(
    context: &mut radix_mir::MirValidationContext<'_>,
    variant_remap: &HashMap<DefId, DefId>,
    struct_remap: &HashMap<DefId, DefId>,
) {
    let remap_variant = |id: DefId| variant_remap.get(&id).copied().unwrap_or(id);
    let remap_nominal = |id: DefId| struct_remap.get(&id).copied().unwrap_or(id);

    for (def, fields) in std::mem::take(&mut context.variant_fields) {
        let slot = context
            .variant_fields
            .entry(remap_variant(def))
            .or_default();
        for (name, ty) in fields {
            slot.entry(name).or_insert(ty);
        }
    }

    for (def, order) in std::mem::take(&mut context.variant_field_order) {
        context
            .variant_field_order
            .entry(remap_variant(def))
            .or_insert(order);
    }

    for (def, name) in std::mem::take(&mut context.display_names) {
        let dest = variant_remap
            .get(&def)
            .or_else(|| struct_remap.get(&def))
            .copied()
            .unwrap_or(def);
        context.display_names.entry(dest).or_insert(name);
    }

    for (variant, parent) in std::mem::take(&mut context.variant_parents) {
        context
            .variant_parents
            .entry(remap_variant(variant))
            .or_insert(remap_nominal(parent));
    }

    for (enum_def, variants) in std::mem::take(&mut context.enum_variants) {
        context
            .enum_variants
            .entry(remap_nominal(enum_def))
            .or_insert_with(|| variants.into_iter().map(remap_variant).collect());
    }
    // The conversation-owner identities are validation metadata too. They must
    // follow their struct types into the package's canonical nominal namespace,
    // or linked MIR has canonical receiver DefIds but source-local expected IDs.
    context.sermo_def = context.sermo_def.map(remap_nominal);
    context.meus_def = context.meus_def.map(remap_nominal);
    context.tuus_def = context.tuus_def.map(remap_nominal);
    context.rebuild_variant_positions();
}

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
    let target_snapshot = TypeTable::from_snapshot(target_types.snapshot())
        .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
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
    let target_snapshot = TypeTable::from_snapshot(target_types.snapshot())
        .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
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
    if has_embedded_symbols {
        let mut snapshot = context.types.snapshot();
        snapshot.remap_record_field_symbols(|symbol| remap_symbol(symbol, source, target));
        snapshot.remap_param_symbols(|symbol| remap_symbol(symbol, source, target));
        let remapped_types = TypeTable::from_snapshot(snapshot)
            .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
        context = context.with_owned_types(remapped_types);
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
        | MirTensorEdgeTypeIdentity::Sparsa(inner, _) => {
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
        | MirTensorEdgeTypeIdentity::SizedInstans(_) => {}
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
    // Specialization needs the joined imported-device index to register concrete instances
    // and reject signature-only routes. Consumer-local roles and launch entries join the
    // same composition call, so there is no second, competing source of device facts.
    let (mut program, prior_context) = merged.validated.into_parts();
    let joined_validation =
        extra_validation.map(|validation| validation.joined_with_context(&prior_context));
    let (extra, registrations) =
        radix_mir_lower::lower::instantiate_merged_generic_calls_with_tensor_edge_policy(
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
        )
        .map_err(|errors| {
            errors
                .into_iter()
                // Preserve named issues such as `imported_device_body_missing`: consumers
                // distinguish unsupported device composition without matching localized prose.
                .map(|error| mir_error_diag(diagnostic_path, error))
                .collect::<Vec<_>>()
        })?;
    merged.monomorphizations.extend(extra);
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
                MirIntrinsic::FilumReduce(reduction) => {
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
            Type::Struct(entry_def) | Type::Enum(entry_def) | Type::Interface(entry_def) => {
                Some((*source_def, *entry_def))
            }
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
                    MirIntrinsic::TensorLimes(radix_mir::MirEdgePolicy::Custom {
                        policy_def,
                        ..
                    }) => {
                        if let Some(rewritten) = struct_remap.get(policy_def) {
                            *policy_def = *rewritten;
                        }
                    }
                    MirIntrinsic::Sermo(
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
        | MirTerminatorKind::ReturnThread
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
            Type::Primitive(Primitive::Vacuum)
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
    let bundle = super::air_backward::prepare(&mut unit.analysis)
        .map_err(|message| vec![mir_lowering_diag(&unit.path, message)])?;

    let result = if unit.analysis.cli_program.is_some() {
        let fields = cli_entry_records
            .get(&unit.path)
            .cloned()
            .unwrap_or_default();
        lower_analyzed_unit(
            unit.analysis.application_view(),
            radix_mir_lower::lower::MirLoweringOptions {
                cli_parsed_record_fields_by_type: std::sync::Arc::new(fields.into_iter().collect()),
                kernel_lowering,
                infer_kernel_helpers,
                imported_function_params: std::sync::Arc::new(
                    imported_function_params
                        .iter()
                        .map(|(def, params)| (*def, params.clone()))
                        .collect(),
                ),
                ..Default::default()
            },
        )
    } else {
        lower_analyzed_unit(
            unit.analysis.application_view(),
            radix_mir_lower::lower::MirLoweringOptions {
                kernel_lowering,
                infer_kernel_helpers,
                imported_function_params: std::sync::Arc::new(
                    imported_function_params
                        .iter()
                        .map(|(def, params)| (*def, params.clone()))
                        .collect(),
                ),
                ..Default::default()
            },
        )
    };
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
    let (program, incoming_context) = incoming.validated.into_parts();
    let parts = LibraryMirParts {
        program,
        environments: incoming.closure_environments,
        templates: incoming.generic_templates,
        generic_params: incoming.generic_params,
        tensor_edge_policy_metadata: incoming.tensor_edge_policy_metadata,
        device_function_metadata: incoming.device_function_metadata,
        display_tokens: incoming_context.display_tokens,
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
    merge_shifted_device_function_metadata(
        &mut merged.device_function_metadata,
        &library.device_function_metadata,
        offset,
        diagnostic_path,
    )?;
    context
        .display_tokens
        .absorb(&library.display_tokens, |id| MirFunctionId(id.0 + offset));
    merge_tensor_edge_policy_metadata(
        &mut merged.tensor_edge_policy_metadata,
        &library.tensor_edge_policy_metadata,
    );
    if !prior_templates.is_empty() || !library.templates.is_empty() {
        let mut current_templates = library.templates.clone();
        shift_templates(&mut current_templates, offset);
        let mut templates = prior_templates.to_vec();
        templates.extend(current_templates);
        let mut generic_params = prior_generic_params.to_vec();
        generic_params.extend(library.generic_params.clone());
        let mut types = TypeTable::from_snapshot(context.types.snapshot())
            .map_err(|message| vec![mir_lowering_diag(diagnostic_path, message)])?;
        let (monomorphizations, registrations) =
            radix_mir_lower::lower::instantiate_merged_generic_calls_with_tensor_edge_policy(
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
            )
            .map_err(|errors| {
                errors
                    .into_iter()
                    .map(|error| mir_error_diag(diagnostic_path, error))
                    .collect::<Vec<_>>()
            })?;
        merged.monomorphizations.extend(monomorphizations);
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
    let (program, mut context) = merged.validated.into_parts();
    assign_clone_display_tokens(
        &mut context.display_tokens,
        &merged.monomorphizations,
        template_tokens,
    );
    sync_context_closure_environments(&mut context, &merged.closure_environments);
    if let Some(extra) = extra {
        extra.apply(&mut context);
    }
    merged.validated = radix_mir::ValidatedMir::new(program, context)
        .map_err(|errors| validation_diagnostics(diagnostic_path, errors))?;
    Ok(merged)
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
        | MirTerminatorKind::ReturnThread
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
    if let MirIntrinsic::TensorLimes(radix_mir::MirEdgePolicy::Custom {
        remap, transform, ..
    }) = &mut call.intrinsic
    {
        shift_function_id(remap, offset);
        if let Some(transform) = transform {
            shift_function_id(transform, offset);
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
        | MirAggregateKind::SharedCell => {}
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

// Library reachability: lower first, then retain bodies reachable from synthetic references.

/// Collect package-synthetic path targets from every retained package unit's rewritten HIR.
///
/// These include namespace calls and linked constant reads. Scanning all bodies, rather than
/// following execution from the entry, deliberately overapproximates the library pruning seeds;
/// unused package-unit functions can keep referenced library bodies alive.
fn collect_package_synthetic_references(package: &AnalyzedProgram) -> HashSet<DefId> {
    let mut references = HashSet::new();
    for unit in package.nodes.values() {
        let mut collector = SyntheticReferenceCollector::default();
        radix_module::hir::visit::walk_program(&mut collector, &unit.analysis.hir);
        references.extend(collector.references);
    }
    references
}

/// Collect static custom edge-policy callbacks as package reachability edges.
/// A generic `limes<P>()` template has only a Deferred policy at this stage,
/// so the ordinary MIR reference scan cannot see the callback that will be
/// installed after cross-unit specialization. Resolve imported methods through
/// the caller's canonical nominal map, matching the later sidecar rewrite.
fn collect_tensor_edge_policy_callback_references(
    package: &AnalyzedProgram,
    method_targets: &HashMap<PathBuf, HashMap<(DefId, String), DefId>>,
    references: &mut HashSet<DefId>,
) {
    for unit in package.nodes.values() {
        let methods = method_targets.get(&unit.path);
        for provider in &unit.analysis.tensor_edge_policies.provider_impls {
            let radix_module::semantic::ResolvedTensorEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            } = provider.policy
            else {
                continue;
            };
            let callback = |name: &str, source: DefId| {
                methods
                    .and_then(|targets| targets.get(&(policy_def, name.to_owned())).copied())
                    .unwrap_or(source)
            };
            references.insert(callback("remap", remap));
            if let Some(transform) = transform {
                references.insert(callback("transform", transform));
            }
        }
    }
}

/// HIR visitor retaining only package-synthetic path targets for library reachability seeds.
///
/// The set deduplicates repeated uses; ordinary source-local definitions are not package seeds.
#[derive(Default)]
struct SyntheticReferenceCollector {
    /// Distinct package-synthetic paths observed anywhere in the visited HIR.
    references: HashSet<DefId>,
}

impl radix_module::hir::visit::HirVisitor for SyntheticReferenceCollector {
    /// Retain synthetic path edges and continue into children so nested uses also seed pruning.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && def_id.is_package_mir_synthetic()
        {
            self.references.insert(*def_id);
        }
        radix_module::hir::visit::walk_expr(self, expr);
    }
}

/// Owned executable and template parts staged for pruning and package append.
///
/// Program/environment vectors can be drained independently of the source validation token.
/// Templates and device rows may reserve IDs absent from the executable vector. All semantic
/// identities and text must already be remapped before append; MIR IDs still use local numbering.
struct LibraryMirParts {
    /// Executable bodies in this library's MIR function-ID space.
    program: MirProgram,
    /// Live closure capture metadata using the same local function/environment numbering.
    environments: Vec<MirClosureEnvironment>,
    /// Extracted generic bodies, absent from the executable function vector.
    templates: Vec<MirFunction>,
    /// Parameter/witness metadata keyed by the templates' merged source definitions.
    generic_params: Vec<(DefId, Vec<radix_mir_lower::lower::MirGenericParam>)>,
    /// Portable policy/provider facts needed before cross-library specialization.
    tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata,
    /// Synthetic-kernel metadata carried from the lowered unit; merged with
    /// the same ID shift as the program.
    device_function_metadata: MirDeviceFunctionMetadataMap,
    /// The unit's display-token table, keyed by the unit's own function ids
    /// (absorbed with the merge shift like the program itself).
    display_tokens: radix_mir::MirDisplayTokens,
}

/// Prune library bodies using a global fixpoint over linked definition-source edges.
///
/// `reachable_seed` starts with package synthetic uses and static policy callbacks; it is extended
/// in place with discovered cross-library sources. Per-library walks follow function constants,
/// direct/closure calls, and reachable template bodies. All blocks are scanned, not only
/// control-flow-reachable blocks. An empty library slice is a no-op.
///
/// At the fixpoint, drop unkept executable functions and their device/display rows, retain closure
/// environments referenced by kept bodies, compact executable IDs, and keep only seeded generic
/// templates plus their parameter records. Metadata rows outside the executable vector survive
/// as template rows. This transforms bare parts; append-time validation supplies the next proof.
/// The seed only grows, and a finite collection of definition edges bounds the fixpoint. Do not
/// prune per library after one walk: a later library can discover an edge back into an earlier one.
fn prune_unreachable_library_functions(
    library_parts: &mut [LibraryMirParts],
    reachable_seed: &mut HashSet<DefId>,
) {
    if library_parts.is_empty() {
        return;
    }
    loop {
        let mut new_seed = HashSet::new();
        let mut keep_sets = Vec::with_capacity(library_parts.len());
        for library in library_parts.iter() {
            let (reachable, definitions) = reachable_library_function_set(
                &library.program,
                &library.templates,
                reachable_seed,
            );
            keep_sets.push(reachable);
            new_seed.extend(definitions);
        }
        let grew = new_seed
            .iter()
            .any(|definition| !reachable_seed.contains(definition));
        reachable_seed.extend(new_seed);
        if grew {
            continue;
        }
        // Final keep sets (computed against the settled seed): filter each
        // library program to its reachable functions and keep only the
        // closure environments those functions reference.
        for (library, keep) in library_parts.iter_mut().zip(keep_sets.iter()) {
            let mut referenced_environments = HashSet::new();
            for function_id in keep.iter().copied() {
                referenced_environments.extend(
                    scan_mir_function_references(&library.program, function_id).environments,
                );
            }
            // Rows keyed by a pruned program function go with it. A key that
            // names no program function at all is a generic template's row
            // (templates have no `program.functions` entry) and stays.
            let program_ids: HashSet<MirFunctionId> = library
                .program
                .functions
                .iter()
                .map(|function| function.id)
                .collect();
            library
                .device_function_metadata
                .retain(|key, _| keep.contains(key) || !program_ids.contains(key));
            library
                .display_tokens
                .by_function
                .retain(|function, _| keep.contains(function));
            library
                .program
                .functions
                .retain(|function| keep.contains(&function.id));
            library
                .environments
                .retain(|environment| referenced_environments.contains(&environment.id));
            // Keep retained program IDs dense for subsequent package transformations. The
            // append offset itself uses the maximum reserved ID, not the function count.
            reindex_function_ids(
                &mut library.program,
                &mut library.templates,
                &mut library.environments,
                &mut library.device_function_metadata,
                &mut library.display_tokens,
            );
            library.templates.retain(|template| {
                template
                    .source
                    .is_some_and(|source| reachable_seed.contains(&source))
            });
            library.generic_params.retain(|(source, _)| {
                library
                    .templates
                    .iter()
                    .any(|template| template.source == Some(*source))
            });
        }
        break;
    }
}

/// Compact kept executable function IDs to vector-order `0..K` and rewrite handled references.
///
/// The caller must already have pruned device rows belonging to discarded functions. Metadata
/// keys/parents and display-token keys follow the map; absent keys keep their IDs. Template IDs
/// remain outside the executable mapping, but their body references are visited. Block/local/temp
/// and closure-environment IDs are unchanged. If program IDs are already contiguous in vector
/// order, metadata is still remapped before returning early. Template calls to retained local
/// helpers must follow the executable map or risk naming an unrelated compacted function.
///
/// # Panics
///
/// When compaction is needed, panics if a retained closure environment's body function is not a
/// retained program function; pruning must preserve that relationship before calling.
fn reindex_function_ids(
    program: &mut MirProgram,
    templates: &mut [MirFunction],
    environments: &mut [MirClosureEnvironment],
    device_function_metadata: &mut MirDeviceFunctionMetadataMap,
    display_tokens: &mut radix_mir::MirDisplayTokens,
) {
    let mut remap = HashMap::new();
    for (function, index) in program.functions.iter().zip(0_u32..) {
        remap.insert(function.id, MirFunctionId(index));
    }
    remap_device_function_metadata(device_function_metadata, &remap);
    display_tokens.by_function = std::mem::take(&mut display_tokens.by_function)
        .into_iter()
        .map(|(function, id)| (remap.get(&function).copied().unwrap_or(function), id))
        .collect();
    let contiguous = program
        .functions
        .iter()
        .zip(0_u32..)
        .all(|(function, index)| function.id.0 == index);
    if contiguous {
        return;
    }
    for function in &mut program.functions {
        function.id = remap[&function.id];
        for block in &mut function.blocks {
            for statement in &mut block.statements {
                remap_statement_function_ids(statement, &remap);
            }
            remap_terminator_function_ids(&mut block.terminator, &remap);
        }
    }
    for template in templates {
        for block in &mut template.blocks {
            for statement in &mut block.statements {
                remap_statement_function_ids(statement, &remap);
            }
            remap_terminator_function_ids(&mut block.terminator, &remap);
        }
    }
    for environment in environments {
        environment.function = remap[&environment.function];
    }
}

/// Re-key device metadata rows through an old-to-new function-id map. A row
/// keyed outside the map (a generic template) keeps its key; a kept row's
/// parent follows the map too (a parent outside the map keeps its id).
fn remap_device_function_metadata(
    metadata: &mut MirDeviceFunctionMetadataMap,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    let rows = std::mem::take(metadata);
    for (key, mut row) in rows {
        remap_function_id(&mut row.identity.parent, remap);
        let mut key = key;
        remap_function_id(&mut key, remap);
        metadata.insert(key, row);
    }
}

/// Replace a mapped function ID; absence means the current identity is retained.
fn remap_function_id(id: &mut MirFunctionId, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    if let Some(next) = remap.get(id) {
        *id = *next;
    }
}

/// Remap a function constant through a compaction map; other payloads are unchanged.
fn remap_constant_function_ids(
    constant: &mut MirConstant,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    if let MirConstant::Function(id) = constant {
        remap_function_id(id, remap);
    }
}

/// Remap direct and closure body IDs or a value callee's function constant.
///
/// Definition identities and closure-environment operands are not traversed here.
fn remap_callee_function_ids(
    callee: &mut MirCallee,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match callee {
        MirCallee::Function(id) => remap_function_id(id, remap),
        MirCallee::Closure(closure) => remap_function_id(&mut closure.function, remap),
        MirCallee::Value(operand) => remap_operand_function_ids(operand, remap),
        MirCallee::Definition { .. } => {}
    }
}

/// Remap function constants only; place/temp/value operands retain their contents.
///
/// Unlike uniform shifting, this helper does not walk place projections.
fn remap_operand_function_ids(
    operand: &mut MirOperand,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    if let MirOperand::Constant(constant) = operand {
        remap_constant_function_ids(constant, remap);
    }
}

/// Remap function references in handled computation operands and closure body targets.
///
/// Closure-environment operands are not traversed by the closure arm.
fn remap_value_function_ids(value: &mut MirValue, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    match &mut value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            remap_operand_function_ids(operand, remap);
        }
        MirValueKind::Closure(closure) => remap_function_id(&mut closure.function, remap),
        MirValueKind::Binary { lhs, rhs, .. } => {
            remap_operand_function_ids(lhs, remap);
            remap_operand_function_ids(rhs, remap);
        }
        MirValueKind::Option(op) => remap_option_function_ids(op, remap),
        MirValueKind::TensorExtent { tensor, .. } => remap_operand_function_ids(tensor, remap),
    }
}

/// Remap function constants/callees through option operations and both coalesce operands.
fn remap_option_function_ids(op: &mut MirOptionOp, remap: &HashMap<MirFunctionId, MirFunctionId>) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => remap_operand_function_ids(operand, remap),
        MirOptionOp::Coalesce { value, fallback } => {
            remap_operand_function_ids(value, remap);
            remap_operand_function_ids(fallback, remap);
        }
        MirOptionOp::Chain { base, link } => {
            remap_operand_function_ids(base, remap);
            remap_option_chain_link_function_ids(link, remap);
        }
        MirOptionOp::None => {}
    }
}

/// Remap index operands and optional-call callees/arguments, not nominal field identities.
fn remap_option_chain_link_function_ids(
    link: &mut MirOptionChainLink,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(operand) => remap_operand_function_ids(operand, remap),
        MirOptionChainLink::Call { callee, args } => {
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
        }
    }
}

/// Remap function constants in ordered, named, and keyed aggregate inputs.
fn remap_aggregate_function_ids(
    aggregate: &mut MirAggregate,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        remap_operand_function_ids(operand, remap);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                remap_operand_function_ids(&mut item.value, remap);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                remap_operand_function_ids(&mut item.key, remap);
                remap_operand_function_ids(&mut item.value, remap);
            }
        }
    }
}

/// Remap a function-constant case value without changing the branch target.
fn remap_switch_case_function_ids(
    case: &mut MirSwitchCase,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    remap_constant_function_ids(&mut case.value, remap);
}

/// Remap handled function references in computation/call/constructor inputs and edge callbacks.
///
/// Statement destinations are not traversed; their local storage identities do not compact.
fn remap_statement_function_ids(
    statement: &mut MirStatement,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => remap_value_function_ids(value, remap),
        MirStatementKind::Call { callee, args, .. } => {
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            for arg in &mut call.args {
                remap_operand_function_ids(arg, remap);
            }
            if let MirIntrinsic::TensorLimes(radix_mir::MirEdgePolicy::Custom {
                remap: callback,
                transform,
                ..
            }) = &mut call.intrinsic
            {
                remap_function_id(callback, remap);
                if let Some(transform) = transform {
                    remap_function_id(transform, remap);
                }
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            remap_aggregate_function_ids(aggregate, remap);
        }
    }
}

/// Remap function constants and callees in return, call, branch, and switch inputs.
///
/// CFG targets and try-call destination places remain unchanged.
fn remap_terminator_function_ids(
    terminator: &mut MirTerminator,
    remap: &HashMap<MirFunctionId, MirFunctionId>,
) {
    match &mut terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            remap_operand_function_ids(operand, remap);
        }
        MirTerminatorKind::TryCall { callee, args, .. } => {
            remap_callee_function_ids(callee, remap);
            for arg in args {
                remap_operand_function_ids(arg, remap);
            }
        }
        MirTerminatorKind::Branch { condition, .. } => remap_operand_function_ids(condition, remap),
        MirTerminatorKind::Switch { value, cases, .. } => {
            remap_operand_function_ids(value, remap);
            for case in cases {
                remap_switch_case_function_ids(case, remap);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Find per-library reachable function IDs and outgoing definition sources from a shared seed.
///
/// Seed executable functions by source definition, and also inspect seeded templates outside the
/// program vector. Follow discovered function IDs until each has been visited. Definition sources
/// are deduplicated in encounter order and returned for the outer cross-library fixpoint. The
/// function-ID set can include dangling targets; missing bodies yield empty scans, not errors.
fn reachable_library_function_set(
    program: &MirProgram,
    templates: &[MirFunction],
    reachable_seed: &HashSet<DefId>,
) -> (HashSet<MirFunctionId>, Vec<DefId>) {
    let mut work: Vec<MirFunctionId> = Vec::new();
    for function in &program.functions {
        if let Some(source) = function.source
            && reachable_seed.contains(&source)
        {
            work.push(function.id);
        }
    }
    let mut reachable = HashSet::new();
    let mut definitions = Vec::new();
    let mut seen_definitions = HashSet::new();
    // A generic template has no row in `program.functions`, so its body is
    // invisible to the function walk below. A reachable template still calls
    // sibling-library functions (`Definition` edges) and local helpers
    // (`Function` edges), and those must stay reachable too.
    for template in templates {
        if template
            .source
            .is_some_and(|source| reachable_seed.contains(&source))
        {
            let scan = scan_mir_function_body_references(template);
            work.extend(scan.functions);
            for definition in scan.definitions {
                if seen_definitions.insert(definition) {
                    definitions.push(definition);
                }
            }
        }
    }
    while let Some(function_id) = work.pop() {
        if !reachable.insert(function_id) {
            continue;
        }
        let scan = scan_mir_function_references(program, function_id);
        work.extend(scan.functions);
        for definition in scan.definitions {
            if seen_definitions.insert(definition) {
                definitions.push(definition);
            }
        }
    }
    (reachable, definitions)
}

/// References observed by a body scan for conservative library reachability.
///
/// Vectors retain duplicates and encounter order; consumers perform their own set/fixpoint work.
/// This is not a validator or a control-flow reachability result.
#[derive(Default)]
struct MirReferenceScan {
    /// Direct, closure-body, callback, and function-constant targets in the local MIR program.
    functions: Vec<MirFunctionId>,
    /// Source definitions to propagate as seeds into sibling library programs/templates.
    definitions: Vec<DefId>,
    /// Environment IDs used by closure construction, calls, values, or projections.
    environments: Vec<MirClosureEnvironmentId>,
}

/// Scan a function by ID, returning empty vectors if no executable body has that ID.
///
/// Templates require `scan_mir_function_body_references` because they are not in this vector.
fn scan_mir_function_references(
    program: &MirProgram,
    function_id: MirFunctionId,
) -> MirReferenceScan {
    let Some(function) = program
        .functions
        .iter()
        .find(|function| function.id == function_id)
    else {
        return MirReferenceScan::default();
    };
    scan_mir_function_body_references(function)
}

/// Scan every block for referenced functions, definition sources, and closure environments.
fn scan_mir_function_body_references(function: &MirFunction) -> MirReferenceScan {
    let mut scan = MirReferenceScan::default();
    for block in &function.blocks {
        for statement in &block.statements {
            scan_statement_references(statement, &mut scan);
        }
        scan_terminator_references(&block.terminator, &mut scan);
    }
    scan
}

/// Collect references in statement values/arguments/aggregates and static edge-policy callbacks.
///
/// Destination places are not inspected by this scan.
fn scan_statement_references(statement: &MirStatement, scan: &mut MirReferenceScan) {
    match &statement.kind {
        MirStatementKind::Assign { value, .. } => scan_value_references(value, scan),
        MirStatementKind::Call { callee, args, .. } => {
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            for arg in &call.args {
                scan_operand_references(arg, scan);
            }
            if let MirIntrinsic::TensorLimes(radix_mir::MirEdgePolicy::Custom {
                remap,
                transform,
                ..
            }) = &call.intrinsic
            {
                scan.functions.push(*remap);
                scan.functions.extend(*transform);
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            scan_aggregate_references(aggregate, scan);
        }
    }
}

/// Collect references in return/call/branch/switch inputs, not control-flow targets.
///
/// Try-call destination and error places are not inspected.
fn scan_terminator_references(terminator: &MirTerminator, scan: &mut MirReferenceScan) {
    match &terminator.kind {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            scan_operand_references(operand, scan);
        }
        MirTerminatorKind::TryCall { callee, args, .. } => {
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
        }
        MirTerminatorKind::Branch { condition, .. } => {
            scan_operand_references(condition, scan);
        }
        MirTerminatorKind::Switch { value, cases, .. } => {
            scan_operand_references(value, scan);
            for case in cases {
                scan_constant_references(&case.value, scan);
            }
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
}

/// Collect operand references and explicit closure body/environment identities from computations.
fn scan_value_references(value: &MirValue, scan: &mut MirReferenceScan) {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            scan_operand_references(operand, scan);
        }
        MirValueKind::Closure(closure) => {
            scan.functions.push(closure.function);
            scan.environments.push(closure.environment_id);
            scan_operand_references(&closure.environment, scan);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            scan_operand_references(lhs, scan);
            scan_operand_references(rhs, scan);
        }
        MirValueKind::Option(op) => scan_option_references(op, scan),
        MirValueKind::TensorExtent { tensor, .. } => scan_operand_references(tensor, scan),
    }
}

/// Inspect place projections or constants; local temp/value IDs add no call-graph edges.
fn scan_operand_references(operand: &MirOperand, scan: &mut MirReferenceScan) {
    match operand {
        MirOperand::Place(place) => scan_place_references(place, scan),
        MirOperand::Constant(constant) => scan_constant_references(constant, scan),
        MirOperand::Temp(_) | MirOperand::Value(_) => {}
    }
}

/// Record closure-capture environments and recurse into index-expression operands.
fn scan_place_references(place: &MirPlace, scan: &mut MirReferenceScan) {
    for projection in &place.projections {
        match projection {
            MirProjection::ClosureCapture { environment, .. } => {
                scan.environments.push(*environment);
            }
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                scan_operand_references(operand, scan);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::SharedCell => {}
        }
    }
}

/// Record function constants as call-graph edges even when no direct call uses them.
fn scan_constant_references(constant: &MirConstant, scan: &mut MirReferenceScan) {
    if let MirConstant::Function(function_id) = constant {
        scan.functions.push(*function_id);
    }
}

/// Record direct, closure, value, or unresolved definition call targets.
///
/// Definition sources feed the cross-library fixpoint; closure calls also keep their environment.
fn scan_callee_references(callee: &MirCallee, scan: &mut MirReferenceScan) {
    match callee {
        MirCallee::Function(function_id) => scan.functions.push(*function_id),
        MirCallee::Closure(closure) => {
            scan.functions.push(closure.function);
            scan.environments.push(closure.environment_id);
            scan_operand_references(&closure.environment, scan);
        }
        MirCallee::Value(operand) => scan_operand_references(operand, scan),
        MirCallee::Definition { source, .. } => scan.definitions.push(*source),
    }
}

/// Record closure-environment constructors and references in all constructor field representations.
fn scan_aggregate_references(aggregate: &MirAggregate, scan: &mut MirReferenceScan) {
    if let MirAggregateKind::ClosureEnvironment(environment_id) = &aggregate.kind {
        scan.environments.push(*environment_id);
    }
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        scan_operand_references(operand, scan);
                    }
                }
            }
        }
        MirAggregateFields::Named(items) => {
            for item in items {
                scan_operand_references(&item.value, scan);
            }
        }
        MirAggregateFields::Keyed(items) => {
            for item in items {
                scan_operand_references(&item.key, scan);
                scan_operand_references(&item.value, scan);
            }
        }
    }
}

/// Collect references through option computations, including chain links and fallback operands.
fn scan_option_references(op: &MirOptionOp, scan: &mut MirReferenceScan) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand)
        | MirOptionOp::Unwrap { value: operand, .. } => scan_operand_references(operand, scan),
        MirOptionOp::Coalesce { value, fallback } => {
            scan_operand_references(value, scan);
            scan_operand_references(fallback, scan);
        }
        MirOptionOp::Chain { base, link } => {
            scan_operand_references(base, scan);
            scan_option_chain_references(link, scan);
        }
        MirOptionOp::None => {}
    }
}

/// Collect optional-call targets/arguments and index operands; field links add no function edges.
fn scan_option_chain_references(link: &MirOptionChainLink, scan: &mut MirReferenceScan) {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
        MirOptionChainLink::Index(operand) => scan_operand_references(operand, scan),
        MirOptionChainLink::Call { callee, args } => {
            scan_callee_references(callee, scan);
            for arg in args {
                scan_operand_references(arg, scan);
            }
        }
    }
}

#[cfg(test)]
#[path = "prune_device_metadata_test.rs"]
mod prune_device_metadata_tests;

#[cfg(test)]
#[path = "metadata_merge_test.rs"]
mod metadata_merge_tests;

#[cfg(test)]
#[path = "display_tokens_clone_test.rs"]
mod display_tokens_clone_tests;
