//! Declaration and import facts shared by HIR-to-MIR body lowering and validation.
//!
//! This module reshapes one coherent `AnalyzedModuleApplicationView` into callable,
//! aggregate, conversion, and provider lookup tables. The HIR, resolver, type arena,
//! interner, library registry, and optional package identities must describe the same
//! analysis. Existing `DefId`, `TypeId`, and `Symbol` keys retain that analysis's
//! namespaces; recognized package function exports additionally receive synthetic
//! consumer-local definitions in the provider band. Collection does not remap
//! producer identities or repeat resolution/typechecking.
//!
//! `LoweringContextMaps::collect` drives a private `LoweringContextCollector` that records
//! package targets before visiting declarations, supplements them with resolver-owned imported
//! interfaces, and then consumes the collector to freeze body-facing maps into one shared
//! `Arc<FrozenDeclarationMaps>`. Builders receive immutable snapshots; borrowed constants,
//! fields, and parameter defaults remain tied to the analyzed HIR even when the collector is
//! gone. Imported initializers are owned, already-remapped interface expressions. Field and
//! variant vectors preserve declaration/interface order where hash maps cannot; imported nominal
//! enumeration itself has no ordering guarantee.
//!
//! Collection returns data, not a validation proof or diagnostics. Absent return types
//! omit signature entries; missing optional metadata stays absent rather than being
//! diagnosed here. Body lowering and the validator in `radix-mir` enforce their own
//! requirements later. Collection only allocates in-memory tables: it does not mutate
//! analyzed input, read files, invoke tools, or execute provider/device operations.
//!
//! The parent `lower.rs` owns phase order, body construction, and the final handoff.
//! Its `build_lowering_validation` recollects declaration facts, attaches lowering-owned
//! types, layouts, symbols, closure and display metadata, and constructs `ValidatedMir`.
//! `aggregate.rs` and `runtime.rs` consume the body-facing maps. `union_dispatch.rs`
//! uses the collected implementor vectors for static type-test dispatch, not runtime
//! implementor discovery; collecting a vector does not prove its exhaustiveness.
//! Package linking in `radix-program` consumes the separately transferred
//! imported-device routes and canonical external identities.

use super::package_instantiate::ImportedDeviceRoute;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering context
use super::*;
use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirAnnotation, HirAnnotationValue, HirConst, HirEnum, HirExpression, HirExpressionKind, HirFunction, HirImport,
    HirInterface, HirItemKind, HirMethod, HirStruct, LibraryItem, LibraryItemKind, LibraryProvider,
};
use radix_mir::MirExternalFunctionIdentity;
use radix_mir::MirProviderKind;
use radix_mir::{MirFunctionSignature, MirLayoutTable, MirParamSignature};
use radix_semantic_core::SymbolKind;
use radix_semantic_core::file_interface::InterfaceConstValue;
use radix_semantic_core::kernel::{
    is_kernel_glob_import_path, is_kernel_import_path, resolve_kernel_module, resolve_kernel_module_name,
};
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use std::sync::Arc;

/// One positional slot in a local callable's argument-lowering metadata.
///
/// Entries borrow defaults from the analyzed HIR; they do not evaluate them.
/// `function_param_map` preserves parameter order and prepends a receiver slot
/// for methods, matching the argument order expected by direct-call lowering.
#[derive(Debug, Clone)]
pub(super) struct CallableParamMeta<'a> {
    /// Declared parameter name; `None` on the synthetic method receiver.
    pub name: Option<Symbol>,
    /// Declared type in the analyzed unit's arena. `None` marks the synthetic
    /// method receiver: callers supply it explicitly, so it needs no omitted value.
    pub ty: Option<TypeId>,
    /// Source parameter passing mode.
    pub mode: HirParamMode,
    /// Whether omission without a default is allowed. Direct-call lowering tries
    /// `default` first, then uses this flag to supply an absent optional value;
    /// `false` with no default requires an explicitly supplied argument.
    pub optional: bool,
    /// HIR initializer to lower at a call site when this argument is omitted.
    /// `None` means no default; `optional` then decides whether omission is valid.
    pub default: Option<&'a HirExpression>,
}

/// Runtime channel struct definitions recognized during declaration collection.
///
/// `sermo`, `meus`, and `tuus` are native opaque channel resources; `scrinium` remains a regular
/// frame struct. Absent definitions simply match nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ChannelStructDefs {
    pub(super) sermo: Option<DefId>,
    pub(super) meus: Option<DefId>,
    pub(super) tuus: Option<DefId>,
    pub(super) scrinium: Option<DefId>,
}

impl ChannelStructDefs {
    /// Whether `def` is one of the three native conversation/ownership resource definitions.
    pub(super) fn is_native_resource(self, def: DefId) -> bool {
        Some(def) == self.sermo || Some(def) == self.meus || Some(def) == self.tuus
    }
}

/// Package product and module path active during declaration collection.
///
/// Own-function external identities require both a product name and non-empty canonical module
/// segments; `canonical_segments` enforces that rule in one place.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PackageIdentity {
    product: String,
    module_segments: Vec<String>,
}

impl PackageIdentity {
    fn canonical_segments(&self) -> Option<(&str, &[String])> {
        (!self.module_segments.is_empty()).then_some((self.product.as_str(), self.module_segments.as_slice()))
    }
}

/// Callable posture, error channels, literal-return tags, and access-marker metadata.
#[derive(Clone, Default)]
pub(super) struct CallableDeclarationMaps {
    /// Concrete field-walk instances have no generic arguments.
    pub(super) field_walk_instances: FxHashSet<DefId>,
    /// Whether a local kernel or recorded imported device export has an error exit;
    /// handled-block lowering uses this to enable device fault markers.
    pub(super) fault_delivery: bool,
    /// Callable definition → alternate-exit type; absent entries have no recorded error channel.
    pub(super) function_errors: FxHashMap<DefId, MirType>,
    /// Local zero-argument functions whose sole statement returns a same-typed float literal.
    pub(super) literal_return_functions: FxHashSet<DefId>,
    /// Local callable definition → async posture, including explicit `false` entries.
    pub(super) function_async: FxHashMap<DefId, bool>,
    /// Local callable definition → generator posture, including explicit `false` entries.
    pub(super) function_generator: FxHashMap<DefId, bool>,
    /// Callable definition → per-ABI-parameter payload type for parameters carrying an access
    /// marker (`ref`, `mut`, `copy`, `own`). Absent definitions have no access-marked parameters.
    pub(super) function_access_params: FxHashMap<DefId, Vec<Option<TypeId>>>,
}

/// Enum and variant metadata shared across body lowering.
#[derive(Clone, Default)]
pub(super) struct EnumDeclarationMaps {
    pub(super) conversion_fault: Option<DefId>,
    /// Variant definition → owning enum, for both local and imported declarations.
    pub(super) variant_parents: FxHashMap<DefId, DefId>,
    /// Enum definition → variant definitions in declaration/interface order.
    pub(super) enum_variants: FxHashMap<DefId, Vec<DefId>>,
    /// (Enum definition, variant symbol) → variant definition for named lookup.
    pub(super) enum_variant_by_name: FxHashMap<(DefId, Symbol), DefId>,
    /// Local enum definition → generic parameter symbols in declaration order.
    pub(super) enum_type_params: FxHashMap<DefId, Vec<Symbol>>,
    /// Variant definition → payload types by field name; order is stored in `variant_fields`.
    pub(super) variant_field_tys: FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
}

/// Struct, method, hook, contract-implementor, and user-conversion dispatch maps.
#[derive(Clone, Default)]
pub(super) struct DispatchDeclarationMaps {
    /// Struct definition → generic parameter symbols in declaration/interface order.
    pub(super) struct_type_params: FxHashMap<DefId, Vec<Symbol>>,
    /// Ordered conversion pair → resolver-selected user conversion function.
    pub(super) conversion_rows: FxHashMap<ConversionPair, DefId>,
    /// (Owner definition, method name) → direct method target, including imported aliases.
    pub(super) method_targets: FxHashMap<(DefId, Symbol), MethodTarget>,
    /// Method definitions (local and linked imported) whose declared return type is optional.
    pub(super) optional_return_methods: FxHashSet<DefId>,
    /// Struct definition → its local post-construction `creo` method, when declared.
    pub(super) creo_hooks: FxHashMap<DefId, DefId>,
    /// Contract definition → ordered, reachable (struct definition, receiver type) cases.
    pub(super) interface_implementors: FxHashMap<DefId, Vec<(DefId, TypeId)>>,
}

/// Local and imported constant, static-field, and struct-default lookup tables.
#[derive(Clone, Default)]
pub(super) struct ConstDeclarationMaps<'a> {
    /// Constant definition → borrowed declaration, retaining its initializer for inlining.
    pub(super) top_level_consts: FxHashMap<DefId, &'a HirConst>,
    /// Const-member (`fixum`) genus fields keyed by `(struct, field)`; a read through
    /// the type name inlines the field's folded initializer.
    pub(super) static_fields: FxHashMap<(DefId, Symbol), &'a HirField>,
    /// Const-member (`fixum`) fields of imported genus exports by `(struct, field)`:
    /// the interface's folded initializer, inlined by a `module.Tab.Z` read.
    pub(super) imported_static_fields: FxHashMap<(DefId, Symbol), HirExpression>,
    /// Folded scalar, text, or list values of imported constants by (module binding, member):
    /// a single-file `module.NAME` read inlines the interface's value.
    pub(super) imported_constants: FxHashMap<(DefId, Symbol), InterfaceConstValue>,
    /// Folded constants bound directly by a selective import, keyed by its local definition.
    pub(super) imported_constant_bindings: FxHashMap<DefId, InterfaceConstValue>,
    /// Imported struct → field defaults in interface order. Expressions are owned
    /// consumer-local copies, not references into the producer's HIR or arenas.
    pub(super) imported_struct_defaults: FxHashMap<DefId, Vec<(Symbol, HirExpression)>>,
}

/// Provider import routes, imported nominal members, and GPU builtin binding facts.
#[derive(Clone, Default)]
pub(super) struct ImportDeclarationMaps {
    /// Import-item definition → provider route and any package-resolved call targets.
    pub(super) provider_imports: FxHashMap<DefId, ProviderImport>,
    /// (Import-item definition, exported type name) → imported semantic type.
    pub(super) imported_type_members: FxHashMap<(DefId, Symbol), MirType>,
    /// (Imported struct, method name) → provider fallback with the canonical method name.
    pub(super) imported_method_providers: FxHashMap<(DefId, Symbol), ImportedMethodProvider>,
    /// Analyzed binding definition → kernel builtin; duplicate definitions keep the last value.
    pub(super) gpu_builtins: FxHashMap<DefId, MirKernelBuiltin>,
}

/// Immutable snapshot of all body-facing declaration maps produced by `LoweringContextMaps::collect`.
///
/// Shared across every `FunctionBuilderContext` in the module through one `Arc`, so per-body setup
/// clones a single pointer instead of two dozen individual maps. `variant_fields` stays an `Arc`
/// so `FunctionBuilderContext::variant_fields` can share it in O(1) while preserving its public
/// test seam.
#[derive(Clone, Default)]
pub(super) struct FrozenDeclarationMaps<'a> {
    pub(super) space_methods: FxHashMap<DefId, &'a radix_hir::HirSpaceMethod>,
    pub(super) space_method_params: FxHashMap<DefId, &'a [radix_hir::HirTypeParam]>,
    pub(super) imported_space_methods: Arc<FxHashMap<DefId, ImportedSpaceMethod>>,
    pub(super) local_functions: FxHashMap<DefId, &'a HirFunction>,
    pub(super) callables: CallableDeclarationMaps,
    pub(super) enums: EnumDeclarationMaps,
    /// Variant definition → ordered payload names, common fields before variant fields.
    pub(super) variant_fields: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    pub(super) dispatch: DispatchDeclarationMaps,
    pub(super) consts: ConstDeclarationMaps<'a>,
    pub(super) imports: ImportDeclarationMaps,
    pub(super) channels: ChannelStructDefs,
    /// Route spellings served by an `@ ad` handler this module can see: imported
    /// files first, then local handlers. Mirrors the checker's `ImportDecls::ad_routes`
    /// membership, which decides a direct route source's stream failure payload.
    pub(super) served_ad_routes: FxHashSet<Symbol>,
}

impl<'a> FrozenDeclarationMaps<'a> {
    pub(super) fn local_function(&self, def: DefId) -> Option<&'a HirFunction> {
        self.local_functions.get(&def).copied()
    }

    pub(super) fn space_method(&self, def: DefId) -> Option<&radix_hir::HirSpaceMethod> {
        self.space_methods.get(&def).copied().or_else(|| {
            self.imported_space_methods
                .get(&def)
                .map(|imported| &imported.method)
        })
    }

    pub(super) fn space_method_params(&self, def: DefId) -> &[radix_hir::HirTypeParam] {
        self.space_method_params
            .get(&def)
            .copied()
            .or_else(|| {
                self.imported_space_methods
                    .get(&def)
                    .map(|imported| imported.type_params.as_slice())
            })
            .unwrap_or(&[])
    }
}

/// Private mutable collection phase consumed by `LoweringContextMaps::collect`.
///
/// Separating the collector from `LoweringContextMaps` makes emptied post-freeze scratch maps
/// unrepresentable: once `freeze` consumes the collector by value, only the immutable snapshot,
/// imported-device routes, and validation seed remain.
struct LoweringContextCollector<'a> {
    interner: &'a Interner,
    callables: CallableDeclarationMaps,
    enums: EnumDeclarationMaps,
    variant_fields: FxHashMap<DefId, Vec<Symbol>>,
    dispatch: DispatchDeclarationMaps,
    consts: ConstDeclarationMaps<'a>,
    imports: ImportDeclarationMaps,
    channels: ChannelStructDefs,
    served_ad_routes: FxHashSet<Symbol>,
    package: Option<PackageIdentity>,
    /// Import-item definition → (exported function name → synthetic external definition).
    package_file_interface_exports: FxHashMap<DefId, FxHashMap<Symbol, DefId>>,
    /// Imported-device routes by import-item definition.
    imported_device_routes: FxHashMap<DefId, Vec<ImportedDeviceRoute>>,
    /// Analyzed builtin binding facts, folded into `imports.gpu_builtins` when frozen.
    gpu_builtins: Vec<(DefId, radix_mir::MirKernelBuiltin)>,
    validation: MirValidationContext<'a>,
}

/// Frozen declaration facts collected before any function body needs cross-item lookups.
///
/// Construct through `collect` using a coherent analyzed view. Body-facing maps live behind
/// `frozen` (shared with every `FunctionBuilderContext` via one `Arc`), while validation and
/// imported-device routes remain owned here.
///
/// The validation context is only a declaration-level seed: it initially borrows
/// analyzed types and symbols and has no computed layouts or closure environments.
/// The parent lowerer completes it before validating a finished MIR program.
pub struct LoweringContextMaps<'a> {
    /// Immutable body-facing declaration snapshot shared with every `FunctionBuilderContext`.
    frozen: Arc<FrozenDeclarationMaps<'a>>,
    /// Imported-device routes by import-item definition: role, launch visibility,
    /// provider identity, and body channel for later package composition. Collection
    /// preserves a missing body channel; it does not grant execution permission.
    imported_device_routes: FxHashMap<DefId, Vec<ImportedDeviceRoute>>,
    /// Declaration metadata for MIR validation, not yet a complete execution context.
    /// The caller supplies final types, layouts, symbols, closures, and display facts.
    pub(super) validation: MirValidationContext<'a>,
    /// Shared lazily built lookup index for read-only generic type instantiation across all bodies.
    existing_type_index: Arc<std::cell::OnceCell<radix_mir::generic::ExistingTypeIndex>>,
}

impl<'a> LoweringContextMaps<'a> {
    /// Drain imported-device routes into the lowered output for later package linking.
    ///
    /// Leaves the stored map empty, so subsequent calls return an empty map. The
    /// transfer does not validate bodies or admit routes; package composition joins
    /// them to linked template definitions and checks their execution requirements.
    pub(super) fn take_imported_device_routes(&mut self) -> FxHashMap<DefId, Vec<ImportedDeviceRoute>> {
        std::mem::take(&mut self.imported_device_routes)
    }

    /// Collect and freeze declaration/import facts from one analyzed module.
    ///
    /// The caller must supply matching HIR, resolver, types, symbols, and side
    /// tables. The returned maps retain borrows for `'a` and preserve existing
    /// identities; collecting does not mutate the input or validate its coherence.
    /// Structs, enums, and imports must be included even without executable MIR
    /// bodies because later body lowering and validation depend on their metadata.
    ///
    /// Collection is infallible at this boundary: absent optional facts omit entries,
    /// and ordinary map insertion replaces duplicate keys unless noted otherwise.
    /// Local items are visited in HIR order; imported nominal enumeration may repeat
    /// aliases in unspecified order, so no canonical alias spelling is selected for
    /// display names here. Ordered field/variant vectors retain their own order.
    /// Collection neither emits diagnostics nor certifies that the resulting MIR
    /// will pass validation.
    pub(super) fn collect(unit: AnalyzedModuleApplicationView<'a>) -> Self {
        Self::collect_with_imported_space_methods(unit, Arc::default())
    }

    pub(super) fn collect_with_imported_space_methods(
        unit: AnalyzedModuleApplicationView<'a>,
        imported_space_methods: Arc<FxHashMap<DefId, ImportedSpaceMethod>>,
    ) -> Self {
        let mut collector = LoweringContextCollector::new(unit);
        // Provider imports copy resolved function targets during the HIR visit;
        // package identities must therefore exist before that visit begins.
        collector.record_package_import_identities(unit);
        // Imported handlers join before the visit so a local `@ ad` annotation
        // with the same spelling shadows them, exactly like the checker's map.
        collector.record_imported_ad_routes(unit);
        collector.visit_program(unit.hir);
        collector.record_backward_companions(unit);
        collector.record_conversion_rows(unit);
        for item in unit.libraries.items.values() {
            collector.record_library_item_identity(item);
        }
        // Imported declarations have resolver-owned interfaces, not local HIR
        // items. Add them before freezing so all bodies see the same nominal facts.
        collector.record_imported_struct_items(unit);
        collector.record_imported_type_members(unit);
        collector.record_imported_constants(unit);
        collector.record_imported_enum_items(unit);
        collector.record_top_level_consts_and_static_fields(unit);
        collector.freeze(unit, imported_space_methods)
    }

    /// Assemble a body context by sharing the frozen declaration maps through one `Arc`.
    ///
    /// Use only after `collect`. The supplied interner must preserve the analyzed
    /// symbols and include `empty_textus` and all diagnostic symbols. Field/type,
    /// parameter, imported-callable, shape, policy, and CLI tables must use the same
    /// identity namespaces.
    ///
    /// The result owns its shared-map references and does not borrow `self`, but
    /// retains `'a` borrows of analyzed HIR and the supplied interner. The collector
    /// may be dropped independently; the borrowed input must remain alive for `'a`.
    pub(super) fn builder_context(
        &self,
        interner: &'a Interner,
        empty_textus: radix_lexer::Symbol,
        diagnostics: DiagnosticSymbols,
        body_tables: Arc<super::BodyDeclarationTables<'a>>,
        shapes: Arc<super::ShapeLoweringFacts>,
        tensor_edges: super::TensorEdgeLoweringContext,
        cli: super::CliLoweringContext,
        kernel_lowering: KernelLowering,
    ) -> FunctionBuilderContext<'a> {
        FunctionBuilderContext {
            interner: Some(interner),
            empty_textus,
            diagnostics,
            frozen: Arc::clone(&self.frozen),
            variant_fields: Arc::clone(&self.frozen.variant_fields),
            body_tables,
            shapes,
            tensor_edges,
            cli,
            kernel_lowering,
            existing_type_index: Arc::clone(&self.existing_type_index),
        }
    }
}

impl<'a> LoweringContextCollector<'a> {
    fn new(unit: AnalyzedModuleApplicationView<'a>) -> Self {
        use radix_semantic_core::builtins::faults::{self, FaultFamilyKind};
        let conversion_fault = faults::def_id(unit.resolver, unit.interner, FaultFamilyKind::Conversio);
        Self {
            interner: unit.interner,
            callables: CallableDeclarationMaps::default(),
            enums: EnumDeclarationMaps { conversion_fault, ..Default::default() },
            variant_fields: FxHashMap::default(),
            dispatch: DispatchDeclarationMaps::default(),
            consts: ConstDeclarationMaps::default(),
            imports: ImportDeclarationMaps::default(),
            channels: ChannelStructDefs::default(),
            served_ad_routes: FxHashSet::default(),
            package: None,
            package_file_interface_exports: FxHashMap::default(),
            imported_device_routes: FxHashMap::default(),
            gpu_builtins: unit.gpu_builtins.to_vec(),
            validation: MirValidationContext {
                // Interim borrow of the analyzed unit's arena; the lowering
                // entry point replaces it with the lowering-owned extension
                // table (via `with_owned_types`) before the context escapes.
                // Walk-time reads here (primitives, declared structs) resolve
                // identically in both tables.
                types: radix_mir::MirTypeTable::Borrowed(unit.types),
                // Placeholder: body lowering never reads `.layouts`; the real
                // table is built once at the lowering entry point and moved
                // into the escaping context via `validation_context`.
                layouts: MirLayoutTable::default(),
                interner: radix_mir::MirInterner::Borrowed(unit.interner),
                functions: FxHashMap::default(),
                grid_reduce_helper_indexes: FxHashMap::default(),
                carried_ranges: Vec::new(),
                proven_int_ranges: FxHashMap::default(),
                method_defs: FxHashSet::default(),
                contract_method_defs: FxHashSet::default(),
                external_function_identities: FxHashMap::default(),
                package_product: None,
                struct_fields: FxHashMap::default(),
                struct_field_order: FxHashMap::default(),
                variant_field_order: FxHashMap::default(),
                display_names: FxHashMap::default(),
                norma_symbols: FxHashMap::default(),
                display_tokens: radix_mir::MirDisplayTokens::default(),
                struct_type_params: FxHashMap::default(),
                struct_contracts: FxHashMap::default(),
                enum_type_params: FxHashMap::default(),
                optional_struct_fields: FxHashMap::default(),
                nullable_struct_fields: FxHashMap::default(),
                mutable_struct_fields: FxHashMap::default(),
                opaque_structs: FxHashSet::default(),
                conversion_faults: conversion_fault.into_iter().collect(),
                sermo_def: None,
                meus_def: None,
                tuus_def: None,
                json_struct_field_keys: FxHashMap::default(),
                variant_parents: FxHashMap::default(),
                enum_variants: FxHashMap::default(),
                variant_positions: FxHashMap::default(),
                variant_fields: FxHashMap::default(),
                scalar_value_domains: FxHashMap::default(),
                closure_environments: FxHashMap::default(),
                ad_routes: FxHashMap::default(),
                wasm_route_aliases: FxHashMap::default(),
            },
        }
    }

    fn record_top_level_consts_and_static_fields(&mut self, unit: AnalyzedModuleApplicationView<'a>) {
        for item in &unit.hir.items {
            match &item.kind {
                HirItemKind::Constant(konst) => {
                    self.consts.top_level_consts.insert(item.def_id, konst);
                }
                HirItemKind::Struct(strukt) => {
                    for field in strukt.fields.iter().filter(|field| field.is_static()) {
                        self.consts
                            .static_fields
                            .insert((item.def_id, field.name), field);
                    }
                }
                HirItemKind::Function(_)
                | HirItemKind::Enum(_)
                | HirItemKind::Interface(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Import(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Space(_) => {}
            }
        }
    }

    fn collect_function_access_params(
        &self,
        unit: AnalyzedModuleApplicationView<'a>,
    ) -> FxHashMap<DefId, Vec<Option<TypeId>>> {
        let mut function_access_params = FxHashMap::default();
        for (def_id, signature) in &self.validation.functions {
            let markers: Vec<Option<TypeId>> = signature
                .params
                .iter()
                .map(|param| {
                    let (marker, payload) = self
                        .validation
                        .types
                        .peel_access_marker(param.ty.semantic_id());
                    marker.map(|_| payload)
                })
                .collect();
            if markers.iter().any(Option::is_some) {
                function_access_params.insert(*def_id, markers);
            }
        }
        for item in &unit.hir.items {
            if let HirItemKind::Interface(interface) = &item.kind {
                for method in &interface.methods {
                    let markers: Vec<Option<TypeId>> = std::iter::once(None)
                        .chain(method.params.iter().map(|param| {
                            let (marker, payload) = self.validation.types.peel_access_marker(param.ty);
                            marker.map(|_| payload)
                        }))
                        .collect();
                    if markers.iter().any(Option::is_some) {
                        function_access_params
                            .entry(method.def_id)
                            .or_insert(markers);
                    }
                }
            }
        }
        function_access_params
    }

    fn collect_literal_return_functions(unit: AnalyzedModuleApplicationView<'a>) -> FxHashSet<DefId> {
        unit.hir
            .items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Function(function) = &item.kind else {
                    return None;
                };
                if !function.params.is_empty()
                    || !function.type_params.is_empty()
                    || function.err_ty.is_some()
                    || function.is_async
                    || function.is_generator
                    || function.cli_args.is_some()
                {
                    return None;
                }
                let body = function.body.as_ref()?;
                if body.breakable.is_some() || body.expr.is_some() {
                    return None;
                }
                let [statement] = body.statements.as_slice() else {
                    return None;
                };
                let HirStatementKind::Return(Some(value)) = &statement.kind else {
                    return None;
                };
                (value.ty.is_some()
                    && value.ty == function.ret_ty
                    && matches!(
                        value.kind,
                        HirExpressionKind::Literal(
                            radix_hir::HirLiteral::Infinity
                                | radix_hir::HirLiteral::NaN
                                | radix_hir::HirLiteral::Float(_)
                                | radix_hir::HirLiteral::FloatText { .. },
                        )
                    ))
                .then_some(item.def_id)
            })
            .collect()
    }

    /// Consume the mutable collector and produce the immutable `LoweringContextMaps`.
    fn freeze(
        mut self,
        unit: AnalyzedModuleApplicationView<'a>,
        imported_space_methods: Arc<FxHashMap<DefId, ImportedSpaceMethod>>,
    ) -> LoweringContextMaps<'a> {
        self.callables.function_access_params = self.collect_function_access_params(unit);
        self.callables.literal_return_functions = Self::collect_literal_return_functions(unit);
        self.dispatch
            .struct_type_params
            .clone_from(&self.validation.struct_type_params);
        self.imports.gpu_builtins = self.gpu_builtins.into_iter().collect();

        let frozen = Arc::new(FrozenDeclarationMaps {
            space_method_params: unit
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Space(space) => Some(
                        space
                            .methods
                            .iter()
                            .map(|method| (method.def_id, space.type_params.as_slice())),
                    ),
                    _ => None,
                })
                .flatten()
                .collect(),
            space_methods: unit
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Space(space) => Some(space.methods.iter()),
                    _ => None,
                })
                .flatten()
                .map(|method| (method.def_id, method))
                .collect(),
            imported_space_methods,
            local_functions: unit
                .hir
                .items
                .iter()
                .filter_map(|item| match &item.kind {
                    HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
                    _ => None,
                })
                .collect(),
            callables: self.callables,
            enums: self.enums,
            variant_fields: Arc::new(self.variant_fields),
            dispatch: self.dispatch,
            consts: self.consts,
            imports: self.imports,
            channels: self.channels,
            served_ad_routes: self.served_ad_routes,
        });
        LoweringContextMaps {
            frozen,
            imported_device_routes: self.imported_device_routes,
            validation: self.validation,
            existing_type_index: Arc::new(std::cell::OnceCell::new()),
        }
    }

    /// Record local callable posture, plus a signature when a return type exists.
    ///
    /// Async generators use an already-interned `AsyncCursor` return type if found;
    /// otherwise the declared return type is retained. No type is allocated here.
    /// Package-aware functions also receive external identities when the current
    /// module path is nonempty, so callers and definitions can name the same symbol.
    fn record_function_item(&mut self, def_id: DefId, function: &HirFunction) {
        if function.field_walk_instance {
            self.callables.field_walk_instances.insert(def_id);
        }
        self.callables
            .function_async
            .insert(def_id, function.is_async);
        self.callables
            .function_generator
            .insert(def_id, function.is_generator);
        if let Some(err_ty) = function.err_ty {
            self.callables
                .function_errors
                .insert(def_id, MirType::semantic(err_ty));
            self.callables.fault_delivery |= function.is_kernel;
        }
        if let Some(return_ty) = function.ret_ty {
            let return_ty = if function.is_async && function.is_generator {
                let alternate = function
                    .err_ty
                    .unwrap_or_else(|| self.validation.types.primitive(Primitive::Never));
                self.validation
                    .types
                    .find_equal(&Type::AsyncCursor(return_ty, alternate))
                    .unwrap_or(return_ty)
            } else {
                return_ty
            };
            // Signatures describe MIR storage, keeping borrowed byte-list references for the
            // two-word carrier ABI and peeling other access markers.
            let return_ty = super::return_storage_ty(self.validation.types.as_table(), return_ty);
            self.validation.functions.insert(
                def_id,
                function_signature(
                    self.validation.types.as_table(),
                    function
                        .params
                        .iter()
                        .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
                    return_ty,
                    function.err_ty,
                ),
            );
        }
        // Cross-module calls and their defining module must agree on a
        // canonical symbol even though their definition IDs are module-local.
        if let Some((product, module_segments)) = self
            .package
            .as_ref()
            .and_then(PackageIdentity::canonical_segments)
        {
            self.validation.external_function_identities.insert(
                def_id,
                MirExternalFunctionIdentity::new(
                    product.to_owned(),
                    module_segments.to_vec(),
                    self.interner.resolve(function.name),
                ),
            );
        }
    }

    /// Record a contract's method signatures for callers that reach them through a bound.
    ///
    /// A call on a type parameter keeps the contract method's `DefId` until monomorphization
    /// picks the witness, so package MIR link validation and per-call argument checks need a
    /// signature for a method whose contract has no program body. The receiver is prepended in
    /// the same slot an imported method uses: every such call has a generic-parameter receiver,
    /// so the contract's first type parameter names it and binds to the caller's parameter type.
    /// A contract that declares no type parameter declares no receiver name either; its receiver
    /// is the unspecified `ignotum` sink, which the checker accepts from any implementor. These
    /// entries add no dispatch target: bound calls are redirected when the witness is selected.
    ///
    /// The claimed ordering contract also records its `compare` signature under its own
    /// definition: an ordering bound lowers a `T`-receiver call with the contract's definition
    /// as its callee sentinel until monomorphization selects the concrete or built-in witness,
    /// and a retained generic template keeps that callee, so package link validation must find
    /// the same signature under the identity the call names. No dispatch target is added.
    fn record_interface_item(&mut self, item_def_id: DefId, interface: &HirInterface) {
        let declared_receiver = interface
            .type_params
            .first()
            .and_then(|param| self.validation.types.find_equal(&Type::Param(param.name)));
        let receiver_ty = declared_receiver.unwrap_or_else(|| self.validation.types.primitive(Primitive::Unknown));
        for method in &interface.methods {
            self.validation.contract_method_defs.insert(method.def_id);
            if let Some(err_ty) = method.err_ty {
                self.callables
                    .function_errors
                    .insert(method.def_id, MirType::semantic(err_ty));
            }
            // An absent declared return means the contract yields nothing, matching the
            // checker's `vacuum` substitution at the contract's own signature collection.
            let return_ty = method
                .ret_ty
                .unwrap_or_else(|| self.validation.types.primitive(Primitive::Void));
            let return_ty = super::return_storage_ty(self.validation.types.as_table(), return_ty);
            let params = std::iter::once(HirParamSignatureProxy { ty: receiver_ty, optional: false }).chain(
                method
                    .params
                    .iter()
                    .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
            );
            self.validation.functions.insert(
                method.def_id,
                function_signature(self.validation.types.as_table(), params, return_ty, method.err_ty),
            );
        }
        if self.validation.types.ordering_contract == Some(item_def_id)
            && let Some(compare) = self
                .interner
                .lookup(radix_semantic_core::radix_contract::ORDERING_METHOD)
            && let Some(method) = interface
                .methods
                .iter()
                .find(|method| method.name == compare)
            && let Some(signature) = self.validation.functions.get(&method.def_id)
        {
            self.validation
                .functions
                .insert(item_def_id, signature.clone());
        }
    }

    /// Register resolver-owned `@ radix backward` companion signatures in validation metadata.
    ///
    /// Concrete companions get generated MIR bodies, while generic companions stay unlowered until
    /// specialization; generic wrappers in `generic_templates` still name their companion `DefId`
    /// directly, so package MIR link validation needs each companion's signature here.
    fn record_backward_companions(&mut self, unit: AnalyzedModuleApplicationView<'a>) {
        for (_primal, backward) in unit.radix_lanes.iter_backward() {
            let Some(symbol) = unit.resolver.get_symbol(backward.companion_def_id) else {
                continue;
            };
            let Some(ty_id) = symbol.ty else {
                continue;
            };
            let Type::Func(sig) = self.validation.types.get(ty_id).clone() else {
                continue;
            };
            let return_ty = super::return_storage_ty(self.validation.types.as_table(), sig.ret);
            self.validation.functions.insert(
                backward.companion_def_id,
                function_signature(
                    self.validation.types.as_table(),
                    sig.params
                        .iter()
                        .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
                    return_ty,
                    sig.err,
                ),
            );
        }
    }

    /// Record the route spellings of handlers served by imported files.
    ///
    /// The checker seeds its `ImportDecls::ad_routes` map with these same
    /// entries before local annotations join, so membership alone decides a
    /// direct route source's stream failure payload; duplicate spellings stay.
    fn record_imported_ad_routes(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        for route in unit.resolver.imported_ad_routes() {
            if !route.external {
                self.served_ad_routes.insert(route.route);
            }
        }
    }

    /// Record the first `@ ad` route annotation as exact route text → handler definition,
    /// and its spelling among the routes this module can see.
    ///
    /// Placement, handler shape, and uniqueness belong to the semantic
    /// `passes::routes` checks; this collector assumes they succeeded. It
    /// performs no legality check and would replace an existing duplicate route.
    fn record_ad_route(&mut self, item: &HirItem) {
        if item.is_external_route(self.interner) {
            return;
        }
        if let Some((route, authored)) = item.annotations.iter().find_map(|annotation| {
            Some((
                annotation.ad_route(self.interner)?,
                annotation.authored_ad_route(self.interner)?,
            ))
        }) {
            self.served_ad_routes.insert(route);
            self.validation.wasm_route_aliases.insert(
                self.interner.resolve(route).to_owned(),
                self.interner.resolve(authored).to_owned(),
            );
            self.validation
                .ad_routes
                .insert(self.interner.resolve(route).to_owned(), item.def_id);
        }
    }

    /// Record a local struct's instance schema, display/JSON metadata, and methods.
    ///
    /// Static fields are excluded from the instance schema. Defaults allow field
    /// omission, but only `sponte` fields are also marked nullable. Contract cases
    /// and methods are registered only if the arena contains the struct's receiver
    /// type; a missing type does not cause a diagnostic here.
    fn record_struct_item(&mut self, def_id: DefId, annotations: &[radix_hir::HirAnnotation], strukt: &HirStruct) {
        self.validation
            .struct_type_params
            .insert(def_id, strukt.type_params.iter().map(|param| param.name).collect());
        // These spellings select runtime channel types whose payloads are not
        // ordinary aggregate storage; `scrinium` remains a normal frame struct.
        match self.interner.resolve(strukt.name) {
            "sermo" => {
                self.channels.sermo = Some(def_id);
                self.validation.sermo_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "meus" => {
                self.channels.meus = Some(def_id);
                self.validation.meus_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "tuus" => {
                self.channels.tuus = Some(def_id);
                self.validation.tuus_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "scrinium" => {
                self.channels.scrinium = Some(def_id);
            }
            _ => {}
        }
        let receiver_ty = self.validation.types.find_struct(def_id);
        let mut fields = FxHashMap::default();
        let mut optional_fields = FxHashSet::default();
        let mut nullable_fields = FxHashSet::default();
        let mut mutable_fields = FxHashSet::default();
        let mut json_field_keys = FxHashMap::default();
        let is_json_struct = annotations_contain_family(annotations, self.interner, "json");
        if is_json_struct {
            for field in &strukt.fields {
                if !field.is_static() {
                    // WHY: the annotation's literal payload is interned with its escapes
                    // undecoded, exactly like every other text literal, so the wire name is
                    // the decoded text; `json_annotation_nomen` applies the ordinary decoder.
                    let key = json_annotation_nomen(&field.annotations, self.interner)
                        .unwrap_or_else(|| self.interner.resolve(field.name).to_owned());
                    json_field_keys.insert(field.name, key);
                }
            }
        }
        for field in &strukt.fields {
            if !field.is_static() {
                fields.insert(field.name, MirType::semantic(field.ty));
                if field.sponte || field.init.is_some() {
                    optional_fields.insert(field.name);
                }
                if field.sponte {
                    nullable_fields.insert(field.name);
                }
                if field.modifier == Some(radix_syntax::FieldModifier::Mut) {
                    mutable_fields.insert(field.name);
                }
            }
        }
        self.validation
            .display_names
            .insert(def_id, self.interner.resolve(strukt.name).to_owned());
        self.validation.struct_field_order.insert(
            def_id,
            strukt
                .fields
                .iter()
                .filter(|field| !field.is_static())
                .map(|field| field.name)
                .collect(),
        );
        self.validation.struct_fields.insert(def_id, fields);
        self.validation
            .optional_struct_fields
            .insert(def_id, optional_fields);
        self.validation
            .nullable_struct_fields
            .insert(def_id, nullable_fields);
        self.validation
            .mutable_struct_fields
            .insert(def_id, mutable_fields);
        if is_json_struct {
            self.validation
                .json_struct_field_keys
                .insert(def_id, json_field_keys);
        }

        if let Some(receiver_ty) = receiver_ty {
            for contract in &strukt.implements {
                self.validation
                    .struct_contracts
                    .entry(def_id)
                    .or_default()
                    .insert(contract.contract);
                self.dispatch
                    .interface_implementors
                    .entry(contract.contract)
                    .or_default()
                    .push((def_id, receiver_ty));
            }
            for method in &strukt.methods {
                self.record_method_item(def_id, strukt.name, receiver_ty, method);
            }
        }
    }

    /// Mirror resolver-owned imported enum variants into body and validation maps.
    ///
    /// Imported definitions and symbols are already in the consumer's namespaces.
    /// Each variant/payload vector preserves interface order, with common payload
    /// fields first; enum enumeration and alias spelling selection are unordered.
    /// This path copies resolver rows without checking variant usability and adds
    /// no variant-position entries. Imported generic unions record their
    /// declaration params so payload construction through an `Applied` nominal
    /// instantiates against them. Display names use an
    /// empty enum prefix if the nominal-name lookup has no entry.
    fn record_imported_enum_items(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        let nominal_names = unit.resolver.imported_file_nominal_names();
        for (def, name) in &nominal_names {
            self.validation
                .display_names
                .insert(*def, self.interner.resolve(*name).to_owned());
        }
        for (enum_def, _, variants) in unit.resolver.imported_file_enums() {
            // Imported generic unions must register their declaration params, the
            // same way imported generic structs do: variant payload construction
            // through an `Applied` nominal instantiates against these bindings
            // (the own-item path in `record_enum_item` only covers unions declared
            // in this unit).
            if let Some(params) = unit.resolver.imported_enum_type_params(enum_def) {
                let params = params.to_vec();
                self.enums.enum_type_params.insert(enum_def, params.clone());
                self.validation.enum_type_params.insert(enum_def, params);
            }
            let enum_name = self
                .validation
                .display_names
                .get(&enum_def)
                .cloned()
                .unwrap_or_default();
            let variant_defs = variants
                .iter()
                .map(|variant| variant.def_id)
                .collect::<Vec<_>>();
            self.enums
                .enum_variants
                .insert(enum_def, variant_defs.clone());
            self.validation.enum_variants.insert(enum_def, variant_defs);
            for variant in &variants {
                self.enums
                    .enum_variant_by_name
                    .insert((enum_def, variant.name), variant.def_id);
            }
            let commune = unit
                .resolver
                .commune_fields(enum_def)
                .iter()
                .map(|field| (field.name, field.ty))
                .collect::<Vec<_>>();
            for variant in &variants {
                self.enums.variant_parents.insert(variant.def_id, enum_def);
                self.validation
                    .variant_parents
                    .insert(variant.def_id, enum_def);
                self.validation
                    .display_names
                    .insert(variant.def_id, format!("{enum_name}.{}", self.interner.resolve(variant.name)));
                let field_names = commune
                    .iter()
                    .map(|(name, _)| *name)
                    .chain(variant.fields.iter().map(|field| field.name))
                    .collect::<Vec<_>>();
                self.validation
                    .variant_field_order
                    .insert(variant.def_id, field_names.clone());
                self.variant_fields.insert(variant.def_id, field_names);
                let mut fields = FxHashMap::default();
                for (name, ty) in &commune {
                    fields.insert(*name, MirType::semantic(*ty));
                }
                for field in &variant.fields {
                    fields.insert(field.name, MirType::semantic(field.ty));
                }
                self.enums
                    .variant_field_tys
                    .insert(variant.def_id, fields.clone());
                self.validation
                    .variant_fields
                    .insert(variant.def_id, fields);
            }
        }
    }

    /// Import resolver-owned struct schemas, defaults, contracts, and method routes.
    ///
    /// Field order follows the interface; optional or nonrequired fields may be
    /// omitted, while only optional fields are nullable. Initializers are owned
    /// consumer-local interface expressions, and const initializers also feed
    /// static-field reads. An entry in `defaults` means an initializer exists,
    /// independently of the field's omission/nullable flags. Methods retain
    /// canonical and surface-name provider fallbacks for calls that have no direct
    /// method target. Provider imports must already be collected.
    fn record_imported_struct_items(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        for (def_id, imported_fields, _, type_params) in unit.resolver.imported_file_structs() {
            let mut fields = FxHashMap::default();
            let mut optional_fields = FxHashSet::default();
            let mut nullable_fields = FxHashSet::default();
            let mut mutable_fields = FxHashSet::default();
            let mut defaults = Vec::new();
            self.validation
                .struct_field_order
                .insert(def_id, imported_fields.iter().map(|field| field.name).collect());
            for field in imported_fields {
                fields.insert(field.name, MirType::semantic(field.ty));
                if let Some(init) = field.init {
                    if field.modifier == Some(radix_syntax::FieldModifier::Const) {
                        self.consts
                            .imported_static_fields
                            .insert((def_id, field.name), init.clone());
                    }
                    defaults.push((field.name, init));
                }
                if field.optional || !field.required {
                    optional_fields.insert(field.name);
                }
                if field.optional {
                    nullable_fields.insert(field.name);
                }
                if field.modifier == Some(radix_syntax::FieldModifier::Mut) {
                    mutable_fields.insert(field.name);
                }
            }
            self.validation.struct_fields.insert(def_id, fields);
            // Imported generic structs must register their declaration params:
            // field projection through an `Applied` nominal instantiates
            // against these bindings (the own-item path in `record_struct_item`
            // only covers structs declared in this unit).
            self.validation
                .struct_type_params
                .insert(def_id, type_params);
            self.validation
                .optional_struct_fields
                .insert(def_id, optional_fields);
            self.validation
                .nullable_struct_fields
                .insert(def_id, nullable_fields);
            self.validation
                .mutable_struct_fields
                .insert(def_id, mutable_fields);
            if !defaults.is_empty() {
                self.consts
                    .imported_struct_defaults
                    .insert(def_id, defaults);
            }
        }

        self.record_imported_struct_contracts(unit);
        self.record_imported_linked_method_targets(unit);

        // A direct single-file MIR route has no sibling body to link for an
        // imported nominal method. Preserve the typed method surface as a
        // provider call rather than reject it as an unsupported local method.
        // A direct method target or a call rewritten by package linking takes
        // precedence over this fallback during call lowering.
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            for import_item in &import.items {
                let binding = import_item.alias.unwrap_or(import_item.name);
                let Some(provider) = self
                    .imports
                    .provider_imports
                    .get(&import_item.def_id)
                    .cloned()
                else {
                    continue;
                };
                for (def_id, _, methods, _) in unit.resolver.imported_file_structs_for_namespace(binding) {
                    for method in methods {
                        let target = ImportedMethodProvider { provider: provider.clone(), canonical_name: method.name };
                        self.imports
                            .imported_method_providers
                            .insert((def_id, method.name), target.clone());
                        self.imports
                            .imported_method_providers
                            .insert((def_id, method.surface_name), target);
                    }
                }
            }
        }
    }

    /// Register the package linker’s synthetic targets for imported nominal methods.
    ///
    /// Ordinary calls are rewritten into synthetic definition calls before MIR lowering. A
    /// `SinkInto` node remains an operator so lowering can make its error channel fatal, and an
    /// optional-chain call (`maybe?method(...)`) stays a guarded call until lowering; both need
    /// the direct method target in order to avoid reverting to an unavailable provider call or a
    /// non-callable member value. The optional identity metadata is absent for plain single-file
    /// analysis.
    fn record_imported_linked_method_targets(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        let Some(package_identities) = unit.package_import_identities else {
            return;
        };
        if package_identities.method_targets.is_empty() {
            return;
        }

        let bindings = unit
            .hir
            .items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Import(import) = &item.kind else {
                    return None;
                };
                Some(
                    import
                        .items
                        .iter()
                        .map(|item| item.alias.unwrap_or(item.name)),
                )
            })
            .flatten()
            .chain(
                unit.resolver
                    .deprecated_io_console(self.interner)
                    .and_then(|def| unit.resolver.get_symbol(def))
                    .map(|symbol| symbol.name),
            );
        for (owner_def, _, methods, _type_params) in
            bindings.flat_map(|binding| unit.resolver.imported_file_structs_for_namespace(binding))
        {
            let Some(receiver_ty) = self.validation.types.find_struct(owner_def) else {
                continue;
            };
            for method in &methods {
                let name = self.interner.resolve(method.name).to_owned();
                let Some(target_def) = package_identities
                    .method_targets
                    .get(&(owner_def, name))
                    .copied()
                else {
                    continue;
                };
                let target = MethodTarget { def_id: target_def };
                self.dispatch
                    .method_targets
                    .insert((owner_def, method.name), target);
                self.dispatch
                    .method_targets
                    .insert((owner_def, method.surface_name), target);
                let (return_ty, error_ty) =
                    imported_method_call_signature(self.validation.types.as_table(), &method.sig);
                if self
                    .validation
                    .types
                    .as_table()
                    .nullable_inner(return_ty)
                    .is_some()
                {
                    self.dispatch.optional_return_methods.insert(target_def);
                }
                self.callables
                    .function_async
                    .insert(target_def, method.sig.is_async);
                if let Some(err_ty) = error_ty {
                    self.callables
                        .function_errors
                        .insert(target_def, MirType::semantic(err_ty));
                }
                self.validation.method_defs.insert(target_def);
                let params = std::iter::once(HirParamSignatureProxy { ty: receiver_ty, optional: false }).chain(
                    method
                        .sig
                        .params
                        .iter()
                        .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
                );
                self.validation.functions.insert(
                    target_def,
                    function_signature(self.validation.types.as_table(), params, return_ty, error_ty),
                );
            }
        }
    }

    /// Register imported struct conformance separately from executable dispatch cases.
    ///
    /// Every declared contract is added to validation's assignability metadata.
    /// Dispatch additionally requires package identities for the effective import
    /// binding, a nongeneric struct, and an arena receiver type. Eligible methods
    /// are registered under consumer-local definitions that package linking rewrites
    /// to linked bodies; other imported implementors remain out of the dispatch list.
    /// Repeated eligible cases are suppressed so a type test is not emitted twice.
    fn record_imported_struct_contracts(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        let mut contracts = unit.resolver.imported_struct_contracts();
        if contracts.is_empty() {
            return;
        }
        contracts.sort_by_key(|(def_id, _)| def_id.0);
        for (def_id, declared) in &contracts {
            self.validation
                .struct_contracts
                .entry(*def_id)
                .or_default()
                .extend(declared.iter().map(|contract| contract.contract));
        }
        let Some(package_identities) = unit.package_import_identities else {
            return;
        };
        let nominal_names = unit.resolver.imported_file_nominal_names();
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            for import_item in &import.items {
                // The package-identity map is keyed by the binding this module
                // actually binds (`import_binding`: the alias when one is
                // spelled, else the imported name), and the resolver installs
                // the file interface under that same binding. Look the binding
                // up once and use it for both so an aliased import registers
                // its implementors like the plain spelling does.
                let binding = import_item.alias.unwrap_or(import_item.name);
                let Some(target_segments) = package_identities
                    .imports
                    .get(self.interner.resolve(binding))
                else {
                    continue;
                };
                for (def_id, _, methods, type_params) in unit.resolver.imported_file_structs_for_namespace(binding) {
                    let Some((_, owner_name)) = nominal_names
                        .iter()
                        .find(|(nominal_def, _)| *nominal_def == def_id)
                    else {
                        continue;
                    };
                    let Some((_, declared)) = contracts.iter().find(|(def, _)| *def == def_id) else {
                        continue;
                    };
                    // Generic implementors are not lowered across modules.
                    if !type_params.is_empty() {
                        continue;
                    }
                    let Some(receiver_ty) = self.validation.types.find_struct(def_id) else {
                        continue;
                    };
                    for method in &methods {
                        self.record_imported_method_target(
                            def_id,
                            *owner_name,
                            receiver_ty,
                            method,
                            &package_identities.product,
                            target_segments,
                        );
                    }
                    for contract in declared {
                        let implementors = self
                            .dispatch
                            .interface_implementors
                            .entry(contract.contract)
                            .or_default();
                        if !implementors.contains(&(def_id, receiver_ty)) {
                            implementors.push((def_id, receiver_ty));
                        }
                    }
                }
            }
        }
    }

    /// Register an imported method's direct target and receiver-first validation signature.
    ///
    /// The owner, receiver type, method definition, and signature must already use
    /// consumer-local identities. Both canonical and surface method names resolve
    /// to the same definition. Its owner-qualified external identity matches the
    /// defining package module. The error channel is recorded if present; unlike
    /// local method recording, this path adds no async/generator posture entries.
    fn record_imported_method_target(
        &mut self,
        owner_def_id: DefId,
        owner_name: radix_lexer::Symbol,
        receiver_ty: TypeId,
        method: &radix_semantic_core::scope::ImportedFileInterfaceMethod,
        product: &str,
        module_segments: &[String],
    ) {
        let target = MethodTarget { def_id: method.def_id };
        self.dispatch
            .method_targets
            .insert((owner_def_id, method.name), target);
        self.dispatch
            .method_targets
            .insert((owner_def_id, method.surface_name), target);
        if let Some(err_ty) = method.sig.err {
            self.callables
                .function_errors
                .insert(method.def_id, MirType::semantic(err_ty));
        }
        self.validation.method_defs.insert(method.def_id);
        self.validation.external_function_identities.insert(
            method.def_id,
            MirExternalFunctionIdentity::new(
                product.to_owned(),
                module_segments.to_vec(),
                format!("{}.{}", self.interner.resolve(owner_name), self.interner.resolve(method.name)),
            ),
        );
        let params = std::iter::once(HirParamSignatureProxy { ty: receiver_ty, optional: false }).chain(
            method
                .sig
                .params
                .iter()
                .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
        );
        self.validation.functions.insert(
            method.def_id,
            function_signature(self.validation.types.as_table(), params, method.sig.ret, method.sig.err),
        );
    }

    /// Index imported type members for qualified type tests represented as value fields.
    ///
    /// Keys use the import-item definition and exported member symbol, resolving
    /// the namespace through its alias when present. Exports with no resolver type
    /// entry are skipped rather than assigned a guessed type.
    fn record_imported_type_members(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            for import_item in &import.items {
                let namespace = import_item.alias.unwrap_or(import_item.name);
                for export in unit.resolver.imported_file_type_exports(namespace) {
                    let Some(ty) = unit.resolver.namespace_file_type(namespace, export.member) else {
                        continue;
                    };
                    self.imports
                        .imported_type_members
                        .insert((import_item.def_id, export.member), MirType::semantic(ty));
                }
            }
        }
    }

    /// Record folded values for imported constants read through either a module namespace or a
    /// selective local binding.
    ///
    /// A direct single-file route has no sibling body to link, so reads can inline
    /// the interface's scalar, text, or list value. Only observed qualified reads and selected
    /// imports with a canonical constant value are indexed; missing values add no entry.
    /// Package-linked reads rewritten to definition paths no longer match the qualified scan.
    /// Collection copies values without evaluating HIR.
    fn record_imported_constants(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        // Discover uses, not every possible export: unlike the declaration
        // collector, this visitor must recurse into bodies and nested expressions.
        /// Observe qualified constant reads throughout the module, including nested bodies.
        struct Reads<'u> {
            /// Matching resolver and HIR used to distinguish modules from ordinary fields.
            unit: AnalyzedModuleApplicationView<'u>,
            /// Observed module/member pairs with cloned canonical interface values.
            found: FxHashMap<(DefId, Symbol), InterfaceConstValue>,
        }
        impl HirVisitor for Reads<'_> {
            /// Descend into all children so enclosing field/call expressions cannot hide a use.
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Field(object, member) = &expr.kind
                    && let HirExpressionKind::Path(module) = &object.kind
                    && let Some(namespace) = self.unit.resolver.get_symbol(*module)
                    && namespace.kind == SymbolKind::Module
                    && let Some(value) = self
                        .unit
                        .resolver
                        .namespace_file_const_value_canonical(namespace.name, *member)
                {
                    self.found.insert((*module, *member), value.clone());
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut reads = Reads { unit, found: FxHashMap::default() };
        radix_hir::visit::walk_program(&mut reads, unit.hir);
        self.consts.imported_constants = reads.found;
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if !import.selective {
                continue;
            }
            for binding in &import.items {
                if let Some(value) = unit
                    .resolver
                    .namespace_file_const_value_canonical(import.path, binding.name)
                {
                    self.consts
                        .imported_constant_bindings
                        .insert(binding.def_id, value.clone());
                }
            }
        }
    }

    /// Record a local method target and its receiver-first validation signature.
    ///
    /// `receiver_ty` must name the owning struct in the analyzed arena. The
    /// receiver is required, followed by declared parameters; no signature is
    /// added without a return type. A package method identity includes its
    /// owner name so equal method spellings on different classes stay distinct.
    /// Async/generator posture and alternate exits are still recorded, and a
    /// method named `creo` becomes the owner's hook.
    fn record_method_item(&mut self, owner_def_id: DefId, owner_name: Symbol, receiver_ty: TypeId, method: &HirMethod) {
        self.callables
            .function_async
            .insert(method.def_id, method.func.is_async);
        self.callables
            .function_generator
            .insert(method.def_id, method.func.is_generator);
        self.dispatch
            .method_targets
            .insert((owner_def_id, method.func.name), MethodTarget { def_id: method.def_id });
        if self.interner.resolve(method.func.name) == "creo" {
            self.dispatch.creo_hooks.insert(owner_def_id, method.def_id);
        }
        if let Some(err_ty) = method.func.err_ty {
            self.callables
                .function_errors
                .insert(method.def_id, MirType::semantic(err_ty));
            self.callables.fault_delivery |= method.func.is_kernel;
        }
        self.validation.method_defs.insert(method.def_id);
        if let Some((product, module_segments)) = self
            .package
            .as_ref()
            .and_then(PackageIdentity::canonical_segments)
        {
            self.validation.external_function_identities.insert(
                method.def_id,
                MirExternalFunctionIdentity::new(
                    product.to_owned(),
                    module_segments.to_vec(),
                    format!(
                        "{}.{}",
                        self.interner.resolve(owner_name),
                        self.interner.resolve(method.func.name)
                    ),
                ),
            );
        }
        if let Some(return_ty) = method.func.ret_ty {
            // Method signatures use the same storage law as assembled MIR functions.
            let return_ty = super::return_storage_ty(self.validation.types.as_table(), return_ty);
            if self
                .validation
                .types
                .as_table()
                .nullable_inner(return_ty)
                .is_some()
            {
                self.dispatch.optional_return_methods.insert(method.def_id);
            }
            let params = std::iter::once(HirParamSignatureProxy { ty: receiver_ty, optional: false }).chain(
                method
                    .func
                    .params
                    .iter()
                    .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
            );
            self.validation.functions.insert(
                method.def_id,
                function_signature(self.validation.types.as_table(), params, return_ty, method.func.err_ty),
            );
        }
    }

    /// Copy resolver conversion callables for failable-call error recovery.
    ///
    /// Ordered source/destination pairs come from the coherence registry, not
    /// enum structure. Rows without a callable (including builtin conversions)
    /// are skipped; if a pair appears twice, its first callable wins.
    fn record_conversion_rows(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        for row in unit.resolver.conversion_rows() {
            if let Some(fn_def_id) = row.fn_def_id {
                self.dispatch
                    .conversion_rows
                    .entry(row.pair)
                    .or_insert(fn_def_id);
            }
        }
    }

    /// Record a local enum's generic parameters, variant tags, and payload schemas.
    ///
    /// Variant position is its declaration-order tag. Payload order is common
    /// fields followed by each variant's fields; separate type maps support named
    /// lookup without losing that order. Empty parameter/payload vectors are valid.
    fn record_enum_item(&mut self, enum_item: &HirEnum, enum_def_id: DefId) {
        let enum_type_params = enum_item
            .type_params
            .iter()
            .map(|param| param.name)
            .collect::<Vec<_>>();
        self.enums
            .enum_type_params
            .insert(enum_def_id, enum_type_params.clone());
        self.validation
            .enum_type_params
            .insert(enum_def_id, enum_type_params);
        let variants = enum_item
            .variants
            .iter()
            .map(|variant| variant.def_id)
            .collect::<Vec<_>>();
        for (position, variant) in variants.iter().enumerate() {
            self.validation.variant_positions.insert(*variant, position);
        }
        self.enums
            .enum_variants
            .insert(enum_def_id, variants.clone());
        self.validation.enum_variants.insert(enum_def_id, variants);
        for variant in &enum_item.variants {
            self.enums
                .enum_variant_by_name
                .insert((enum_def_id, variant.name), variant.def_id);
        }
        for variant in &enum_item.variants {
            self.enums
                .variant_parents
                .insert(variant.def_id, enum_def_id);
            self.validation
                .variant_parents
                .insert(variant.def_id, enum_def_id);
            // Include the parent name even without a payload so display can
            // distinguish identically named members of different enums.
            self.validation.display_names.insert(
                variant.def_id,
                format!(
                    "{}.{}",
                    self.interner.resolve(enum_item.name),
                    self.interner.resolve(variant.name)
                ),
            );
            let field_names = enum_item
                .commune_fields
                .iter()
                .chain(variant.fields.iter())
                .map(|field| field.name)
                .collect::<Vec<_>>();
            self.validation
                .variant_field_order
                .insert(variant.def_id, field_names.clone());
            self.variant_fields.insert(variant.def_id, field_names);
            let mut fields = FxHashMap::default();
            for field in enum_item.commune_fields.iter().chain(variant.fields.iter()) {
                fields.insert(field.name, MirType::semantic(field.ty));
            }
            self.enums
                .variant_field_tys
                .insert(variant.def_id, fields.clone());
            self.validation
                .variant_fields
                .insert(variant.def_id, fields);
        }
    }

    /// Record provider routing for each bound import, preserving the raw path symbol.
    ///
    /// Known kernel paths select kernel providers; unknown or ordinary paths use
    /// package providers. A kernel glob resolves each imported module name instead
    /// of the glob path. Precollected package exports become optional direct-call
    /// targets; no target map means provider routing, not an unresolved import error.
    fn record_import_item(&mut self, import: &HirImport) {
        let path = self.interner.resolve(import.path);

        for import_item in &import.items {
            let kind = if is_kernel_glob_import_path(path) {
                let module_name = self.interner.resolve(import_item.name);
                resolve_kernel_module_name(module_name).map_or(MirProviderKind::Package, MirProviderKind::Kernel)
            } else if is_kernel_import_path(path) {
                resolve_kernel_module(path).map_or(MirProviderKind::Package, MirProviderKind::Kernel)
            } else {
                MirProviderKind::Package
            };
            self.imports.provider_imports.insert(
                import_item.def_id,
                ProviderImport {
                    kind,
                    module: vec![import.path],
                    item: import_item.name,
                    namespace: !import.selective && import.target.is_none(),
                    file_interface_functions: self
                        .package_file_interface_exports
                        .get(&import_item.def_id)
                        .cloned(),
                },
            );
        }
    }

    /// Precollect canonical identities and signatures for relative package imports.
    ///
    /// Without package identities this does nothing. Otherwise it records the
    /// current product/module and considers `./` imports whose effective binding
    /// occurs in the supplied map. Each nongeneric function export receives a
    /// consumer-local definition starting at `PROVIDER_DEF_ID_BASE`, a validation
    /// signature, an optional error channel, and a canonical external identity.
    /// The per-import export map lets body lowering emit a definition call rather
    /// than a provider call; the defining module records the same canonical identity.
    /// Generic exports stay outside this concrete-target table. The synthetic-ID
    /// counter is local to this collection and increments once per recorded export;
    /// it does not check exhaustion of the reserved provider band. It is not a
    /// persistent identity: cross-module matching uses the canonical external name.
    ///
    /// After finding a nonempty function-export list, this also preserves any
    /// supplied device routes for the binding, including generic functions. Device
    /// bodies are not validated or composed here. Run before visiting imports so
    /// their provider records can copy the completed concrete-target maps.
    fn record_package_import_identities(&mut self, unit: AnalyzedModuleApplicationView<'a>) {
        let Some(package_identities) = unit.package_import_identities else {
            return;
        };
        self.package = Some(PackageIdentity {
            product: package_identities.product.clone(),
            module_segments: package_identities.module_segments.clone(),
        });
        self.validation.package_product = Some(package_identities.product.clone());
        if package_identities.imports.is_empty() {
            return;
        }
        let mut next_synthetic = radix_types::PROVIDER_DEF_ID_BASE;
        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            if !self.interner.resolve(import.path).starts_with("./") {
                continue;
            }
            for import_item in &import.items {
                // The package-identity map is keyed by the binding this module
                // actually binds (`import_binding`: the alias when one is
                // spelled, else the imported name), and the resolver installs
                // the file interface under that same binding. Look the
                // binding up once and use it for both, like
                // `record_imported_struct_contracts` does, so an aliased
                // import records its identities like the plain spelling
                // does.
                let binding = import_item.alias.unwrap_or(import_item.name);
                let Some(target_segments) = package_identities
                    .imports
                    .get(self.interner.resolve(binding))
                else {
                    continue;
                };
                let exports = unit.resolver.namespace_file_function_exports(binding);
                if exports.is_empty() {
                    continue;
                }
                let mut by_verb = FxHashMap::default();
                for (verb, sig) in exports {
                    if !sig.type_params.is_empty() {
                        // Generic exports are not direct concrete targets;
                        // leave them on the provider route for later instantiation.
                        continue;
                    }
                    let def_id = DefId(next_synthetic);
                    next_synthetic += 1;
                    self.validation.functions.insert(
                        def_id,
                        function_signature(
                            self.validation.types.as_table(),
                            sig.params
                                .iter()
                                .map(|param| HirParamSignatureProxy { ty: param.ty, optional: param.optional }),
                            sig.ret,
                            sig.err,
                        ),
                    );
                    if let Some(error_ty) = sig.err {
                        // Imported package exports have synthetic definition ids
                        // which are absent from the local HIR function walk. Keep
                        // their interface error channel in the same lookup used
                        // by direct-call lowering, so they emit `TryCall` just
                        // like local failable definitions.
                        self.callables
                            .function_errors
                            .insert(def_id, MirType::semantic(error_ty));
                    }
                    self.validation.external_function_identities.insert(
                        def_id,
                        MirExternalFunctionIdentity::new(
                            package_identities.product.clone(),
                            target_segments.clone(),
                            self.interner.resolve(verb),
                        ),
                    );
                    by_verb.insert(verb, def_id);
                }
                if !by_verb.is_empty() {
                    self.package_file_interface_exports
                        .insert(import_item.def_id, by_verb);
                }
                // Keep device routes at import scope: a generic export skipped
                // above still needs its role, visibility, and body channel during
                // concrete composition. The supplied per-module interface, not a
                // process-wide registry, owns these facts.
                if let Some(interface) = package_identities
                    .device_interfaces
                    .get(self.interner.resolve(binding))
                {
                    self.callables.fault_delivery |= ImportedDeviceRoute::interface_has_failable_kernel(interface);
                    let routes =
                        ImportedDeviceRoute::from_interface(&package_identities.product, target_segments, interface);
                    if !routes.is_empty() {
                        self.imported_device_routes
                            .insert(import_item.def_id, routes);
                    }
                }
            }
        }
    }

    /// Give library function and constant exports their canonical external identities.
    ///
    /// Builtin and package providers both supply the product component. Other
    /// declaration kinds are ignored: their nominal type identity is not a value
    /// ABI entry. Constants intentionally share the external-function identity
    /// shape so package consumers can name linked data as well as callables.
    fn record_library_item_identity(&mut self, item: &LibraryItem) {
        if !matches!(item.kind, LibraryItemKind::Function | LibraryItemKind::Const) {
            return;
        }
        let product = match &item.identity.provider {
            LibraryProvider::Builtin(name) | LibraryProvider::Package(name) => name.clone(),
        };
        self.validation.external_function_identities.insert(
            item.def_id,
            MirExternalFunctionIdentity::new(product, item.identity.module_path.clone(), item.exported_name.clone()),
        );
    }
}

/// Test an annotation family's exact interned spelling; no field values are inspected.
fn annotations_contain_family(annotations: &[HirAnnotation], interner: &Interner, family: &str) -> bool {
    annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == family)
}

/// Read a JSON field-name override from the first field of the first `json` annotation.
///
/// Accepts a stored string or an expression containing a string literal. The
/// payload symbol keeps its authored escapes (the lexer stores literal text
/// undecoded), so the returned wire name is the decoded text, the same
/// `decode_textus_literal` ordinary text literals use at their consumers.
/// Missing annotations/fields and all other values return `None`, so the
/// caller retains the declared field name. Field keys and subsequent
/// annotations are not searched.
fn json_annotation_nomen(annotations: &[HirAnnotation], interner: &Interner) -> Option<String> {
    let annotation = annotations
        .iter()
        .find(|annotation| interner.resolve(annotation.family) == "json")?;
    let field = annotation.fields.first()?;
    let symbol = match &field.value {
        HirAnnotationValue::String(symbol) => *symbol,
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::String(symbol)) => *symbol,
            _ => return None,
        },
        _ => return None,
    };
    Some(radix_lexer::string_literal::decode_textus_literal(interner.resolve(symbol)))
}

/// Common signature input for HIR parameters and resolver-owned imported parameters.
///
/// Keeping only validation-relevant facts avoids borrowing either parameter node
/// shape; default expressions remain in separate argument-lowering metadata.
struct HirParamSignatureProxy {
    /// Semantic parameter type in the same arena as the signature's return/error types.
    ty: TypeId,
    /// Whether the corresponding argument may be omitted.
    optional: bool,
}

/// Lower an imported async method's promise shape into the result and error channels used by MIR.
///
/// Syntax-built file interfaces encode async errors inside `PromissumFailable`, whereas MIR calls
/// carry the success payload and alternate exit separately. A declared `FuncSig::err` takes
/// precedence when present; synchronous signatures and async generators retain their declared
/// return shape.
fn imported_method_call_signature(types: &TypeTable, signature: &radix_types::FuncSig) -> (TypeId, Option<TypeId>) {
    if !signature.is_async || signature.is_generator {
        return (signature.ret, signature.err);
    }
    let mut result = signature.ret;
    while let Type::Alias(_, inner) = types.get(result) {
        result = *inner;
    }
    match types.get(result) {
        Type::Promise(payload) => (*payload, signature.err),
        Type::PromiseFailable(payload, error) => (*payload, signature.err.or(Some(*error))),
        _ => (signature.ret, signature.err),
    }
}

/// Wrap semantic types into a validation signature without allocating types or layouts.
///
/// Iterator order is call order, including a receiver if the caller prepends one. The semantic
/// access wrapper must remain available for external ABI declarations; local MIR signatures are
/// later aligned to their payload types, with access intent held in `MirParamMode`.
/// Empty parameters are valid; `error_ty == None` means no alternate exit. This helper does not
/// preserve default expressions.
fn function_signature(
    types: &TypeTable,
    params: impl Iterator<Item = HirParamSignatureProxy>,
    return_ty: TypeId,
    error_ty: Option<TypeId>,
) -> MirFunctionSignature {
    MirFunctionSignature {
        params: params
            .map(|param| MirParamSignature {
                ty: MirType::semantic(super::async_surface::carrier_storage_type(types, param.ty)),
                optional: param.optional,
            })
            .collect(),
        return_ty: MirType::semantic(return_ty),
        error_ty: error_ty.map(MirType::semantic),
    }
}

/// Collect ordered argument/default metadata for local functions and struct methods.
///
/// The result is keyed by callable definition and borrows defaults from `unit.hir`.
/// Free functions may have an empty vector. Methods prepend a required, untyped
/// receiver placeholder; structs without an arena type are skipped. `None` for
/// that slot is not an unknown authored parameter type: method-call lowering must
/// supply the receiver explicitly, never synthesize an omitted receiver. Imports
/// and callables without local HIR declarations have no entries; linked-callable
/// metadata arrives separately through lowering options.
/// Like declaration collection, this scan assumes coherent analyzed input and does
/// not diagnose missing types or evaluate defaults.
pub(super) fn function_param_map(
    unit: AnalyzedModuleApplicationView<'_>,
) -> FxHashMap<DefId, Vec<CallableParamMeta<'_>>> {
    let mut params = FxHashMap::default();
    for item in &unit.hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                params.insert(
                    item.def_id,
                    function
                        .params
                        .iter()
                        .map(|param| CallableParamMeta {
                            name: Some(param.name),
                            ty: Some(param.ty),
                            mode: param.mode,
                            optional: param.optional,
                            default: param.default.as_ref(),
                        })
                        .collect(),
                );
            }
            HirItemKind::Struct(strukt) => {
                if unit.types.find_struct(item.def_id).is_none() {
                    continue;
                }
                for method in &strukt.methods {
                    params.insert(
                        method.def_id,
                        std::iter::once(CallableParamMeta {
                            name: None,
                            ty: None,
                            mode: HirParamMode::Owned,
                            optional: false,
                            default: None,
                        })
                        .chain(method.func.params.iter().map(|param| CallableParamMeta {
                            name: Some(param.name),
                            ty: Some(param.ty),
                            mode: param.mode,
                            optional: param.optional,
                            default: param.default.as_ref(),
                        }))
                        .collect(),
                    );
                }
            }
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Import(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Space(_) => {}
        }
    }
    params
}

/// Collect struct field nodes for aggregate lowering.
///
/// Keys are local struct definitions; values borrow only instance fields in
/// declaration order, preserving default initializers for construction. A struct
/// with no instance fields has an empty vector; imports and nonstruct items have
/// no entry. Static fields are kept in the separate static-field lookup.
///
/// Unlike validation's type-only field table, aggregate lowering needs actual
/// HIR nodes. The caller must keep the analyzed HIR and its identity arenas alive
/// together; this scan does not check field types or lower their initializers.
pub(super) fn struct_field_map(unit: AnalyzedModuleApplicationView<'_>) -> FxHashMap<DefId, Vec<&HirField>> {
    // The visitor's item borrow is shorter than the analyzed module's lifetime.
    // Scan explicitly so retained field/default references can outlive the scan.
    let mut structs = FxHashMap::default();
    for item in &unit.hir.items {
        if let HirItemKind::Struct(strukt) = &item.kind {
            let fields = strukt
                .fields
                .iter()
                .filter(|field| !field.is_static())
                .collect();
            structs.insert(item.def_id, fields);
        }
    }
    structs
}

impl HirVisitor for LoweringContextCollector<'_> {
    /// Collect item declarations without recursively visiting their executable bodies.
    ///
    /// Struct recording handles methods explicitly. Constants/static initializers
    /// are retained by a later borrowed-node scan, while imported declarations
    /// come from the resolver. Interfaces contribute only contract-method
    /// signatures, since a contract declares no body, fields, or dispatch target;
    /// alias and schema items add no maps here.
    fn visit_item(&mut self, item: &HirItem) {
        // Do not call `walk_item`: this is a declaration index, not expression
        // lowering, and method signatures are already handled by their owner.
        match &item.kind {
            HirItemKind::Function(function) => {
                self.record_function_item(item.def_id, function);
                self.record_ad_route(item);
            }
            HirItemKind::Struct(strukt) => {
                self.record_struct_item(item.def_id, &item.annotations, strukt);
            }
            HirItemKind::Enum(enum_item) => self.record_enum_item(enum_item, item.def_id),
            HirItemKind::Import(import) => self.record_import_item(import),
            HirItemKind::Interface(interface) => {
                self.record_interface_item(item.def_id, interface);
            }
            HirItemKind::TypeAlias(_) | HirItemKind::Schema(_) | HirItemKind::Constant(_) | HirItemKind::Space(_) => {}
        }
    }
}

#[cfg(test)]
#[path = "context_test.rs"]
mod context_tests;

#[cfg(test)]
#[path = "context_proof_test.rs"]
mod context_proof_tests;
