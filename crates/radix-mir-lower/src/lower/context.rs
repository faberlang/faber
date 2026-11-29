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
//! `LoweringContextMaps::collect` records package targets before visiting declarations,
//! supplements them with resolver-owned imported interfaces, then moves body-facing
//! maps into shared `Arc`s. Builders receive immutable snapshots; borrowed constants,
//! fields, and parameter defaults remain tied to the analyzed HIR even when the map
//! collector is dropped. Imported initializers are owned, already-remapped interface
//! expressions. Field and variant vectors preserve declaration/interface order where
//! hash maps cannot; imported nominal enumeration itself has no ordering guarantee.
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
    HirItemKind, HirMethod, HirStruct, LibraryItem, LibraryItemKind, LibraryProvider,
};
use radix_mir::MirExternalFunctionIdentity;
use radix_mir::MirProviderKind;
use radix_mir::{MirFunctionSignature, MirLayoutTable, MirParamSignature};
use radix_semantic::SymbolKind;
use radix_semantic::analyzed_application::AnalyzedModuleApplicationView;
use radix_semantic::file_interface::InterfaceConstValue;
use radix_semantic::kernel::{
    is_kernel_glob_import_path, is_kernel_import_path, resolve_kernel_module, resolve_kernel_module_name,
};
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
    /// Whether omission without a default is allowed. Direct-call lowering tries
    /// `default` first, then uses this flag to supply an absent optional value;
    /// `false` with no default requires an explicitly supplied argument.
    pub optional: bool,
    /// HIR initializer to lower at a call site when this argument is omitted.
    /// `None` means no default; `optional` then decides whether omission is valid.
    pub default: Option<&'a HirExpression>,
}

/// Immutable snapshot of the body-facing collection maps.
///
/// `collect` moves each completed map here with `mem::take`; the corresponding
/// scratch maps in `LoweringContextMaps` are empty afterward. `builder_context`
/// clones these `Arc`s, not their contents, so per-body setup does not copy every
/// declaration. HIR references inside the maps still borrow the analyzed unit.
struct FrozenMaps<'a> {
    /// Whether a local kernel or recorded imported device export has an error exit;
    /// handled-block lowering uses this to enable device fault markers.
    fault_delivery: bool,
    /// Callable definition → alternate-exit type; absent entries have no recorded error channel.
    function_errors: Arc<FxHashMap<DefId, MirType>>,
    /// Local zero-argument functions whose sole statement returns a same-typed float literal.
    literal_return_functions: Arc<FxHashSet<DefId>>,
    /// Local callable definition → async posture, including explicit `false` entries.
    function_async: Arc<FxHashMap<DefId, bool>>,
    /// Local callable definition → generator posture, including explicit `false` entries.
    function_generator: Arc<FxHashMap<DefId, bool>>,
    /// Callable definition → per-ABI-parameter payload type for parameters carrying an access
    /// marker (`ref`, `mut`, `copy`, `own`). Absent definitions have no access-marked parameters.
    function_access_params: Arc<FxHashMap<DefId, Vec<Option<TypeId>>>>,
    /// Variant definition → owning enum, for both local and imported declarations.
    variant_parents: Arc<FxHashMap<DefId, DefId>>,
    /// Enum definition → variant definitions in declaration/interface order.
    enum_variants: Arc<FxHashMap<DefId, Vec<DefId>>>,
    /// Struct definition → generic parameter symbols in declaration/interface order.
    struct_type_params: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    /// (Enum definition, variant symbol) → variant definition for named lookup.
    enum_variant_by_name: Arc<FxHashMap<(DefId, Symbol), DefId>>,
    /// Local enum definition → generic parameter symbols in declaration order.
    enum_type_params: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    /// Variant definition → ordered payload names, common fields before variant fields.
    variant_fields: Arc<FxHashMap<DefId, Vec<Symbol>>>,
    /// Variant definition → payload types by field name; order is stored separately.
    variant_field_tys: Arc<FxHashMap<DefId, FxHashMap<Symbol, MirType>>>,
    /// Ordered conversion pair → resolver-selected user conversion function.
    conversion_rows: Arc<FxHashMap<ConversionPair, DefId>>,
    /// Constant definition → borrowed declaration, retaining its initializer for inlining.
    top_level_consts: Arc<FxHashMap<DefId, &'a HirConst>>,
    /// Const-member (`fixum`) genus fields keyed by `(struct, field)`; a read through
    /// the type name inlines the field's folded initializer.
    static_fields: Arc<FxHashMap<(DefId, Symbol), &'a HirField>>,
    /// Const-member (`fixum`) fields of imported genus exports by `(struct, field)`:
    /// the interface's folded initializer, inlined by a `module.Tab.Z` read.
    imported_static_fields: Arc<FxHashMap<(DefId, Symbol), HirExpression>>,
    /// Folded scalar, text, or list values of imported constants by (module binding, member):
    /// a single-file `module.NAME` read inlines the interface's value.
    imported_constants: Arc<FxHashMap<(DefId, Symbol), InterfaceConstValue>>,
    /// Folded constants bound directly by a selective import, keyed by its local definition.
    imported_constant_bindings: Arc<FxHashMap<DefId, InterfaceConstValue>>,
    /// Imported struct → field defaults in interface order. Expressions are owned
    /// consumer-local copies, not references into the producer's HIR or arenas.
    imported_struct_defaults: Arc<FxHashMap<DefId, Vec<(Symbol, HirExpression)>>>,
    /// Import-item definition → provider route and any package-resolved call targets.
    provider_imports: Arc<FxHashMap<DefId, ProviderImport>>,
    /// (Import-item definition, exported type name) → imported semantic type.
    imported_type_members: Arc<FxHashMap<(DefId, Symbol), MirType>>,
    /// (Owner definition, method name) → direct method target, including imported aliases.
    method_targets: Arc<FxHashMap<(DefId, Symbol), MethodTarget>>,
    /// Struct definition → its local post-construction `creo` method, when declared.
    creo_hooks: Arc<FxHashMap<DefId, DefId>>,
    /// Contract definition → ordered, reachable (struct definition, receiver type) cases.
    interface_implementors: Arc<FxHashMap<DefId, Vec<(DefId, TypeId)>>>,
    /// (Imported struct, method name) → provider fallback with the canonical method name.
    imported_method_providers: Arc<FxHashMap<(DefId, Symbol), ImportedMethodProvider>>,
    /// Analyzed binding definition → kernel builtin; duplicate definitions keep the last value.
    gpu_builtins: Arc<FxHashMap<DefId, MirKernelBuiltin>>,
}

/// Declaration facts collected before any function body needs cross-item lookups.
///
/// Construct through `collect` using a coherent analyzed view. During collection,
/// mutable maps accumulate declarations; on return, body-facing maps live in
/// `frozen`, while validation and package-identity metadata remain owned here.
/// Callers must use `builder_context` rather than read the emptied scratch maps.
///
/// The validation context is only a declaration-level seed: it initially borrows
/// analyzed types and symbols and has no computed layouts or closure environments.
/// The parent lowerer completes it before validating a finished MIR program.
pub struct LoweringContextMaps<'a> {
    /// Analyzed interner used to resolve annotation, import, and declaration names.
    interner: &'a Interner,
    /// Set by failable local kernels or failable exports in recorded device interfaces.
    fault_delivery: bool,
    /// Callable definition → error type; normal-only or unrecorded callables have no entry.
    function_errors: FxHashMap<DefId, MirType>,
    /// Local function/method async flags; imported targets are not enrolled here.
    function_async: FxHashMap<DefId, bool>,
    /// Local function/method generator flags; imported targets are not enrolled here.
    function_generator: FxHashMap<DefId, bool>,
    /// Variant definition → parent enum; copied into validation as well as builder maps.
    variant_parents: FxHashMap<DefId, DefId>,
    /// Enum declaration → ordered variant defs (local + imported file-interface
    /// enums). Zero-init of a no-initializer enum-typed local picks the first
    /// variant; `variant_parents` only knows the reverse direction.
    enum_variants: FxHashMap<DefId, Vec<DefId>>,
    /// (enum declaration, variant name) → variant def. Compiler-synthesized
    /// arms (the `capta` boundary's `thrown { error }` wrap) resolve the
    /// builtin enum's variants by name, exactly as authored patterns do.
    enum_variant_by_name: FxHashMap<(DefId, Symbol), DefId>,
    /// Local enum → declared generic parameters, with an empty vector for nongeneric enums.
    enum_type_params: FxHashMap<DefId, Vec<Symbol>>,
    /// Variant → ordered payload symbols, common fields first; empty for payload-free variants.
    variant_fields: FxHashMap<DefId, Vec<Symbol>>,
    /// Variant → field-name/type lookup accompanying the ordered payload symbols.
    variant_field_tys: FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
    /// User conversion functions keyed by ordered (source, destination) type pair.
    /// Resolver registry rows, not destination-enum shape, select the callable.
    conversion_rows: FxHashMap<ConversionPair, DefId>,
    /// Local struct named `sermo`, used by channel intrinsics; `None` if not encountered.
    sermo_def: Option<DefId>,
    /// Local struct named `meus`, used by channel send intrinsics; `None` if absent.
    meus_def: Option<DefId>,
    /// Local struct named `tuus`, used by channel receive intrinsics; `None` if absent.
    tuus_def: Option<DefId>,
    /// Local struct named `scrinium`, used for channel frames; `None` if absent.
    scrinium_def: Option<DefId>,
    /// Local constant declarations borrowed for expression inlining, keyed by definition.
    top_level_consts: FxHashMap<DefId, &'a HirConst>,
    /// Local static field nodes by (struct, field), kept separate from instance-field maps.
    static_fields: FxHashMap<(DefId, Symbol), &'a HirField>,
    /// Imported const-field initializers by (struct, field); only fields with defaults appear.
    imported_static_fields: FxHashMap<(DefId, Symbol), HirExpression>,
    /// Folded values for observed (module binding, constant member) reads in this HIR.
    imported_constants: FxHashMap<(DefId, Symbol), InterfaceConstValue>,
    /// Folded constants introduced as local names by selective imports.
    imported_constant_bindings: FxHashMap<DefId, InterfaceConstValue>,
    /// Import-item definition → raw provider route plus any resolved package targets.
    provider_imports: FxHashMap<DefId, ProviderImport>,
    /// (Import-item definition, type member) → resolver-known nominal type for qualified tests.
    imported_type_members: FxHashMap<(DefId, Symbol), MirType>,
    /// Imported nominal methods by canonical and surface names, used if no direct target exists.
    imported_method_providers: FxHashMap<(DefId, Symbol), ImportedMethodProvider>,
    /// Imported struct → owned, consumer-local field defaults in interface order.
    /// No entry means no initializers were supplied, not that construction is invalid.
    imported_struct_defaults: FxHashMap<DefId, Vec<(Symbol, HirExpression)>>,
    /// Import-item definition → (exported function name → synthetic external definition).
    /// Only nongeneric exports of recognized relative package imports are recorded;
    /// an empty map means no such targets, not that the provider route is invalid.
    package_file_interface_exports: FxHashMap<DefId, FxHashMap<Symbol, DefId>>,
    /// Imported-device routes by import-item definition: role, launch visibility,
    /// provider identity, and body channel for later package composition. Collection
    /// preserves a missing body channel; it does not grant execution permission.
    imported_device_routes: FxHashMap<DefId, Vec<ImportedDeviceRoute>>,
    /// Current package product; `None` means the caller supplied no package identities.
    package_product: Option<String>,
    /// Current module's canonical path segments. Empty without package identities or
    /// when the supplied path is empty; own-function external identities then stay absent.
    package_module_segments: Vec<String>,
    /// (Struct definition, method symbol) → direct local or package-imported method definition.
    method_targets: FxHashMap<(DefId, Symbol), MethodTarget>,
    /// Genus → its `creo` post-construction hook method. Typed construction
    /// calls the hook once the fields are initialized.
    creo_hooks: FxHashMap<DefId, DefId>,
    /// Contract → (struct definition, receiver type) cases for type-test dispatch.
    /// Local cases retain declaration order; eligible package-imported nongeneric
    /// cases are appended, with repeated imported cases suppressed.
    interface_implementors: FxHashMap<DefId, Vec<(DefId, TypeId)>>,
    /// Analyzed builtin binding facts, converted from a vector to a lookup map when frozen.
    gpu_builtins: Vec<(DefId, radix_mir::MirKernelBuiltin)>,
    /// Shared body-facing snapshot, populated only after all collection passes finish.
    frozen: FrozenMaps<'a>,
    /// Declaration metadata for MIR validation, not yet a complete execution context.
    /// The caller supplies final types, layouts, symbols, closures, and display facts.
    pub(super) validation: MirValidationContext<'a>,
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
    /// will pass validation. Body-facing scratch maps are drained into `frozen` on
    /// return; the validation seed and package-route tables remain owned by `Self`.
    pub(super) fn collect(unit: AnalyzedModuleApplicationView<'a>) -> Self {
        let mut maps = Self {
            interner: unit.interner,
            fault_delivery: false,
            function_errors: FxHashMap::default(),
            function_async: FxHashMap::default(),
            function_generator: FxHashMap::default(),
            variant_parents: FxHashMap::default(),
            enum_variants: FxHashMap::default(),
            enum_variant_by_name: FxHashMap::default(),
            enum_type_params: FxHashMap::default(),
            variant_fields: FxHashMap::default(),
            variant_field_tys: FxHashMap::default(),
            conversion_rows: FxHashMap::default(),
            sermo_def: None,
            meus_def: None,
            tuus_def: None,
            scrinium_def: None,
            top_level_consts: FxHashMap::default(),
            static_fields: FxHashMap::default(),
            imported_static_fields: FxHashMap::default(),
            imported_constants: FxHashMap::default(),
            imported_constant_bindings: FxHashMap::default(),
            provider_imports: FxHashMap::default(),
            imported_type_members: FxHashMap::default(),
            imported_method_providers: FxHashMap::default(),
            imported_struct_defaults: FxHashMap::default(),
            package_file_interface_exports: FxHashMap::default(),
            imported_device_routes: FxHashMap::default(),
            package_product: None,
            package_module_segments: Vec::new(),
            method_targets: FxHashMap::default(),
            creo_hooks: FxHashMap::default(),
            interface_implementors: FxHashMap::default(),
            gpu_builtins: unit.gpu_builtins.to_vec(),
            frozen: FrozenMaps {
                fault_delivery: false,
                function_errors: Arc::new(FxHashMap::default()),
                literal_return_functions: Arc::new(FxHashSet::default()),
                function_async: Arc::new(FxHashMap::default()),
                function_generator: Arc::new(FxHashMap::default()),
                function_access_params: Arc::new(FxHashMap::default()),
                variant_parents: Arc::new(FxHashMap::default()),
                enum_variants: Arc::new(FxHashMap::default()),
                struct_type_params: Arc::new(FxHashMap::default()),
                enum_variant_by_name: Arc::new(FxHashMap::default()),
                enum_type_params: Arc::new(FxHashMap::default()),
                variant_fields: Arc::new(FxHashMap::default()),
                variant_field_tys: Arc::new(FxHashMap::default()),
                conversion_rows: Arc::new(FxHashMap::default()),
                top_level_consts: Arc::new(FxHashMap::default()),
                static_fields: Arc::new(FxHashMap::default()),
                imported_static_fields: Arc::new(FxHashMap::default()),
                imported_constants: Arc::new(FxHashMap::default()),
                imported_constant_bindings: Arc::new(FxHashMap::default()),
                imported_struct_defaults: Arc::new(FxHashMap::default()),
                provider_imports: Arc::new(FxHashMap::default()),
                imported_type_members: Arc::new(FxHashMap::default()),
                method_targets: Arc::new(FxHashMap::default()),
                creo_hooks: Arc::new(FxHashMap::default()),
                interface_implementors: Arc::new(FxHashMap::default()),
                imported_method_providers: Arc::new(FxHashMap::default()),
                gpu_builtins: Arc::new(FxHashMap::default()),
            },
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
                method_defs: FxHashSet::default(),
                external_function_identities: FxHashMap::default(),
                package_product: None,
                struct_fields: FxHashMap::default(),
                struct_field_order: FxHashMap::default(),
                variant_field_order: FxHashMap::default(),
                display_names: FxHashMap::default(),
                display_tokens: radix_mir::MirDisplayTokens::default(),
                struct_type_params: FxHashMap::default(),
                struct_contracts: FxHashMap::default(),
                enum_type_params: FxHashMap::default(),
                optional_struct_fields: FxHashMap::default(),
                nullable_struct_fields: FxHashMap::default(),
                mutable_struct_fields: FxHashMap::default(),
                opaque_structs: FxHashSet::default(),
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
            },
        };
        // Provider imports copy resolved function targets during the HIR visit;
        // package identities must therefore exist before that visit begins.
        maps.record_package_import_identities(unit);
        maps.visit_program(unit.hir);
        maps.record_conversion_rows(unit);
        for item in unit.libraries.items.values() {
            maps.record_library_item_identity(item);
        }
        // Imported declarations have resolver-owned interfaces, not local HIR
        // items. Add them before freezing so all bodies see the same nominal facts.
        maps.record_imported_struct_items(unit);
        maps.record_imported_type_members(unit);
        maps.record_imported_constants(unit);
        maps.record_imported_enum_items(unit);
        for item in &unit.hir.items {
            match &item.kind {
                HirItemKind::Constant(konst) => {
                    maps.top_level_consts.insert(item.def_id, konst);
                }
                HirItemKind::Struct(strukt) => {
                    for field in strukt.fields.iter().filter(|field| field.is_static()) {
                        maps.static_fields.insert((item.def_id, field.name), field);
                    }
                }
                _ => {}
            }
        }
        let mut function_access_params = FxHashMap::default();
        for (def_id, signature) in &maps.validation.functions {
            let markers: Vec<Option<TypeId>> = signature
                .params
                .iter()
                .map(|param| {
                    let (marker, payload) = maps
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
                            let (marker, payload) = maps.validation.types.peel_access_marker(param.ty);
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
        // No declaration writes may follow this handoff: builders only read
        // `frozen`, and subsequent writes to the emptied scratch maps would be lost.
        let literal_return_functions = unit
            .hir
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
                let HirStatementKind::Redde(Some(value)) = &statement.kind else {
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
            .collect();
        maps.frozen = FrozenMaps {
            fault_delivery: maps.fault_delivery,
            function_errors: Arc::new(core::mem::take(&mut maps.function_errors)),
            literal_return_functions: Arc::new(literal_return_functions),
            function_async: Arc::new(core::mem::take(&mut maps.function_async)),
            function_generator: Arc::new(core::mem::take(&mut maps.function_generator)),
            function_access_params: Arc::new(function_access_params),
            variant_parents: Arc::new(core::mem::take(&mut maps.variant_parents)),
            enum_variants: Arc::new(core::mem::take(&mut maps.enum_variants)),
            struct_type_params: Arc::new(maps.validation.struct_type_params.clone()),
            enum_variant_by_name: Arc::new(core::mem::take(&mut maps.enum_variant_by_name)),
            enum_type_params: Arc::new(core::mem::take(&mut maps.enum_type_params)),
            variant_fields: Arc::new(core::mem::take(&mut maps.variant_fields)),
            variant_field_tys: Arc::new(core::mem::take(&mut maps.variant_field_tys)),
            conversion_rows: Arc::new(core::mem::take(&mut maps.conversion_rows)),
            top_level_consts: Arc::new(core::mem::take(&mut maps.top_level_consts)),
            static_fields: Arc::new(core::mem::take(&mut maps.static_fields)),
            imported_static_fields: Arc::new(core::mem::take(&mut maps.imported_static_fields)),
            imported_constants: Arc::new(core::mem::take(&mut maps.imported_constants)),
            imported_constant_bindings: Arc::new(core::mem::take(&mut maps.imported_constant_bindings)),
            imported_struct_defaults: Arc::new(core::mem::take(&mut maps.imported_struct_defaults)),
            provider_imports: Arc::new(core::mem::take(&mut maps.provider_imports)),
            imported_type_members: Arc::new(core::mem::take(&mut maps.imported_type_members)),
            method_targets: Arc::new(core::mem::take(&mut maps.method_targets)),
            creo_hooks: Arc::new(core::mem::take(&mut maps.creo_hooks)),
            interface_implementors: Arc::new(core::mem::take(&mut maps.interface_implementors)),
            imported_method_providers: Arc::new(core::mem::take(&mut maps.imported_method_providers)),
            gpu_builtins: Arc::new(
                core::mem::take(&mut maps.gpu_builtins)
                    .into_iter()
                    .collect::<FxHashMap<DefId, MirKernelBuiltin>>(),
            ),
        };
        maps
    }

    /// Assemble a body context by sharing the frozen declaration maps through `Arc`.
    ///
    /// Use only after `collect`. The supplied interner must preserve the analyzed
    /// symbols and include `empty_textus` and all diagnostic symbols. Field/type,
    /// parameter, imported-callable, and CLI tables must use the same identity
    /// namespaces; empty tables mean no corresponding declarations or adapter facts.
    /// `cli_adapter_active` selects whether CLI adapter lowering is in progress.
    ///
    /// The result owns its shared-map references and does not borrow `self`, but
    /// retains `'a` borrows of analyzed HIR and the supplied interner. The collector
    /// may be dropped independently; the borrowed input must remain alive for `'a`.
    /// Shape/index facts and tensor policies initially default to empty, the tensor
    /// work queue is fresh, kernel lowering defaults to device mode, and i64 range
    /// edge guards are enabled. The parent `MirLowerer::builder_context` replaces
    /// these with analyzed facts, its shared queue, and the requested options before
    /// lowering a body. This assembly performs no validation or diagnostic emission.
    pub(super) fn builder_context(
        &self,
        interner: &'a Interner,
        empty_textus: radix_lexer::Symbol,
        diagnostics: DiagnosticSymbols,
        structs: Arc<FxHashMap<DefId, Vec<&'a HirField>>>,
        struct_field_types: Arc<FxHashMap<DefId, FxHashMap<radix_lexer::Symbol, MirType>>>,
        function_params: Arc<FxHashMap<DefId, Vec<CallableParamMeta<'a>>>>,
        imported_function_params: Arc<FxHashMap<DefId, Vec<super::ImportedCallableParam>>>,
        cli_parsed_record_fields_by_type: Arc<FxHashMap<radix_types::TypeId, Vec<MirRuntimeRecordField>>>,
        cli_record_fields_by_type: Arc<FxHashMap<radix_types::TypeId, Vec<MirRuntimeRecordField>>>,
        cli_adapter_active: bool,
    ) -> FunctionBuilderContext<'a> {
        FunctionBuilderContext {
            interner: Some(interner),
            empty_textus,
            diagnostic_format_templates: diagnostics.format_templates,
            diagnostic_separator: diagnostics.separator,
            diagnostic_nihil: diagnostics.nihil,
            diagnostic_lockstep_length_mismatch: diagnostics.lockstep_length_mismatch,
            diagnostic_ordo_no_member: diagnostics.ordo_no_member,
            diagnostic_potentia_negative_exponent: diagnostics.potentia_negative_exponent,
            diagnostic_numerus_division_failed: diagnostics.numerus_division_failed,
            diagnostic_modulus_division_failed: diagnostics.modulus_division_failed,
            diagnostic_numerus_overflow: diagnostics.numerus_overflow,
            diagnostic_negative_shift_count: diagnostics.negative_shift_count,
            diagnostic_range_step_not_positive: diagnostics.range_step_not_positive,
            diagnostic_map_changed_size: diagnostics.map_changed_size,
            diagnostic_ponde_invalid_index: diagnostics.ponde_invalid_index,
            diagnostic_accipe_invalid_index: diagnostics.accipe_invalid_index,
            diagnostic_at_out_of_range: diagnostics.at_out_of_range,
            diagnostic_slice_out_of_range: diagnostics.slice_out_of_range,
            diagnostic_take_out_of_range: diagnostics.take_out_of_range,
            diagnostic_take_last_out_of_range: diagnostics.take_last_out_of_range,
            diagnostic_drop_out_of_range: diagnostics.drop_out_of_range,
            diagnostic_ranged_push_past_maximum: diagnostics.ranged_push_past_maximum,
            diagnostic_ranged_remove_below_minimum: diagnostics.ranged_remove_below_minimum,
            diagnostic_bounded_push_past_capacity: diagnostics.bounded_push_past_capacity,
            diagnostic_rounding_hints: diagnostics.rounding_hints,
            fault_delivery: self.frozen.fault_delivery,
            function_errors: Arc::clone(&self.frozen.function_errors),
            function_async: Arc::clone(&self.frozen.function_async),
            function_generator: Arc::clone(&self.frozen.function_generator),
            function_access_params: Arc::clone(&self.frozen.function_access_params),
            function_params,
            imported_function_params,
            tensor_edge_policies: Arc::new(radix_hir::TensorEdgePolicyTable::default()),
            pending_tensor_limes: Arc::new(std::sync::Mutex::new(Vec::new())),
            shape_calls: Arc::new(FxHashMap::default()),
            shape_functions: Arc::new(FxHashMap::default()),
            call_size_bindings: Arc::new(FxHashMap::default()),
            shape_stores: Arc::new(FxHashMap::default()),
            proven_indexes: Arc::new(FxHashSet::default()),
            function_size_bindings: Arc::new(FxHashMap::default()),
            structs,
            struct_field_types,
            imported_struct_defaults: Arc::clone(&self.frozen.imported_struct_defaults),
            variant_parents: Arc::clone(&self.frozen.variant_parents),
            enum_variants: Arc::clone(&self.frozen.enum_variants),
            struct_type_params: Arc::clone(&self.frozen.struct_type_params),
            enum_variant_by_name: Arc::clone(&self.frozen.enum_variant_by_name),
            enum_type_params: Arc::clone(&self.frozen.enum_type_params),
            variant_fields: Arc::clone(&self.frozen.variant_fields),
            variant_field_tys: Arc::clone(&self.frozen.variant_field_tys),
            conversion_rows: Arc::clone(&self.frozen.conversion_rows),
            sermo_def: self.sermo_def,
            meus_def: self.meus_def,
            tuus_def: self.tuus_def,
            scrinium_def: self.scrinium_def,
            literal_return_functions: Arc::clone(&self.frozen.literal_return_functions),
            top_level_consts: Arc::clone(&self.frozen.top_level_consts),
            static_fields: Arc::clone(&self.frozen.static_fields),
            imported_static_fields: Arc::clone(&self.frozen.imported_static_fields),
            imported_constants: Arc::clone(&self.frozen.imported_constants),
            imported_constant_bindings: Arc::clone(&self.frozen.imported_constant_bindings),
            provider_imports: Arc::clone(&self.frozen.provider_imports),
            imported_type_members: Arc::clone(&self.frozen.imported_type_members),
            method_targets: Arc::clone(&self.frozen.method_targets),
            creo_hooks: Arc::clone(&self.frozen.creo_hooks),
            interface_implementors: Arc::clone(&self.frozen.interface_implementors),
            imported_method_providers: Arc::clone(&self.frozen.imported_method_providers),
            gpu_builtins: Arc::clone(&self.frozen.gpu_builtins),
            cli_parsed_record_fields_by_type,
            cli_record_fields_by_type,
            cli_adapter_active,
            kernel_lowering: KernelLowering::Device,
            range_guard_i64_edges: true,
        }
    }

    /// Record local callable posture, plus a signature when a return type exists.
    ///
    /// Async generators use an already-interned `AsyncCursor` return type if found;
    /// otherwise the declared return type is retained. No type is allocated here.
    /// Package-aware functions also receive external identities when the current
    /// module path is nonempty, so callers and definitions can name the same symbol.
    fn record_function_item(&mut self, def_id: DefId, function: &HirFunction) {
        self.function_async.insert(def_id, function.is_async);
        self.function_generator
            .insert(def_id, function.is_generator);
        if let Some(err_ty) = function.err_ty {
            self.function_errors
                .insert(def_id, MirType::semantic(err_ty));
            self.fault_delivery |= function.is_kernel;
        }
        if let Some(return_ty) = function.ret_ty {
            let return_ty = if function.is_async && function.is_generator {
                let alternate = function
                    .err_ty
                    .unwrap_or_else(|| self.validation.types.primitive(Primitive::Numquam));
                self.validation
                    .types
                    .find_equal(&Type::AsyncCursor(return_ty, alternate))
                    .unwrap_or(return_ty)
            } else {
                return_ty
            };
            // Signatures describe MIR storage, and storage keeps an access-marked return's
            // payload: the marker is ABI intent, matching the assembled function's return type.
            let return_ty = self.validation.types.peel_access_marker(return_ty).1;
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
        if let Some(product) = &self.package_product
            && !self.package_module_segments.is_empty()
        {
            self.validation.external_function_identities.insert(
                def_id,
                MirExternalFunctionIdentity::new(
                    product.clone(),
                    self.package_module_segments.clone(),
                    self.interner.resolve(function.name),
                ),
            );
        }
    }

    /// Record the first `@ ad` route annotation as exact route text → handler definition.
    ///
    /// Placement, handler shape, and uniqueness belong to the semantic
    /// `passes::ad_routes` checks; this collector assumes they succeeded. It
    /// performs no legality check and would replace an existing duplicate route.
    fn record_ad_route(&mut self, item: &HirItem) {
        if let Some(route) = item
            .annotations
            .iter()
            .find_map(|annotation| annotation.ad_route(self.interner))
        {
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
                self.sermo_def = Some(def_id);
                self.validation.sermo_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "meus" => {
                self.meus_def = Some(def_id);
                self.validation.meus_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "tuus" => {
                self.tuus_def = Some(def_id);
                self.validation.tuus_def = Some(def_id);
                self.validation.opaque_structs.insert(def_id);
            }
            "scrinium" => {
                self.scrinium_def = Some(def_id);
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
                if field.modifier == Some(radix_syntax::FieldModifier::Varia) {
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
                self.interface_implementors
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
                self.enum_type_params.insert(enum_def, params.clone());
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
            self.enum_variants.insert(enum_def, variant_defs.clone());
            self.validation.enum_variants.insert(enum_def, variant_defs);
            for variant in &variants {
                self.enum_variant_by_name
                    .insert((enum_def, variant.name), variant.def_id);
            }
            let commune = unit
                .resolver
                .commune_fields(enum_def)
                .iter()
                .map(|field| (field.name, field.ty))
                .collect::<Vec<_>>();
            for variant in &variants {
                self.variant_parents.insert(variant.def_id, enum_def);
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
                self.variant_field_tys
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
                        self.imported_static_fields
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
                if field.modifier == Some(radix_syntax::FieldModifier::Varia) {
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
                self.imported_struct_defaults.insert(def_id, defaults);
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
                let Some(provider) = self.provider_imports.get(&import_item.def_id).cloned() else {
                    continue;
                };
                for (def_id, _, methods, _) in unit.resolver.imported_file_structs_for_namespace(binding) {
                    for method in methods {
                        let target = ImportedMethodProvider { provider: provider.clone(), canonical_name: method.name };
                        self.imported_method_providers
                            .insert((def_id, method.name), target.clone());
                        self.imported_method_providers
                            .insert((def_id, method.surface_name), target);
                    }
                }
            }
        }
    }

    /// Register the package linker’s synthetic targets for imported nominal methods.
    ///
    /// Ordinary calls are rewritten into synthetic definition calls before MIR lowering. A
    /// `SinkInto` node remains an operator so lowering can make its error channel fatal; it needs
    /// the same direct target in order to avoid reverting to an unavailable provider call. The
    /// optional identity metadata is absent for plain single-file analysis, and generic imported
    /// methods remain on the existing provider/instantiation path.
    fn record_imported_linked_method_targets(&mut self, unit: AnalyzedModuleApplicationView<'_>) {
        let Some(package_identities) = unit.package_import_identities else {
            return;
        };
        if package_identities.method_targets.is_empty() {
            return;
        }

        for item in &unit.hir.items {
            let HirItemKind::Import(import) = &item.kind else {
                continue;
            };
            for import_item in &import.items {
                let binding = import_item.alias.unwrap_or(import_item.name);
                for (owner_def, _, methods, type_params) in unit.resolver.imported_file_structs_for_namespace(binding) {
                    if !type_params.is_empty() {
                        continue;
                    }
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
                        self.method_targets.insert((owner_def, method.name), target);
                        self.method_targets
                            .insert((owner_def, method.surface_name), target);
                        let (return_ty, error_ty) =
                            imported_method_call_signature(self.validation.types.as_table(), &method.sig);
                        self.function_async.insert(target_def, method.sig.is_async);
                        if let Some(err_ty) = error_ty {
                            self.function_errors
                                .insert(target_def, MirType::semantic(err_ty));
                        }
                        self.validation.method_defs.insert(target_def);
                        let params = std::iter::once(HirParamSignatureProxy { ty: receiver_ty, optional: false })
                            .chain(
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
        method: &radix_semantic::scope::ImportedFileInterfaceMethod,
        product: &str,
        module_segments: &[String],
    ) {
        let target = MethodTarget { def_id: method.def_id };
        self.method_targets
            .insert((owner_def_id, method.name), target);
        self.method_targets
            .insert((owner_def_id, method.surface_name), target);
        if let Some(err_ty) = method.sig.err {
            self.function_errors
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
                    self.imported_type_members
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
        self.imported_constants = reads.found;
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
                    self.imported_constant_bindings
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
        self.function_async
            .insert(method.def_id, method.func.is_async);
        self.function_generator
            .insert(method.def_id, method.func.is_generator);
        self.method_targets
            .insert((owner_def_id, method.func.name), MethodTarget { def_id: method.def_id });
        if self.interner.resolve(method.func.name) == "creo" {
            self.creo_hooks.insert(owner_def_id, method.def_id);
        }
        if let Some(err_ty) = method.func.err_ty {
            self.function_errors
                .insert(method.def_id, MirType::semantic(err_ty));
            self.fault_delivery |= method.func.is_kernel;
        }
        self.validation.method_defs.insert(method.def_id);
        if let Some(product) = &self.package_product
            && !self.package_module_segments.is_empty()
        {
            self.validation.external_function_identities.insert(
                method.def_id,
                MirExternalFunctionIdentity::new(
                    product.clone(),
                    self.package_module_segments.clone(),
                    format!(
                        "{}.{}",
                        self.interner.resolve(owner_name),
                        self.interner.resolve(method.func.name)
                    ),
                ),
            );
        }
        if let Some(return_ty) = method.func.ret_ty {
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
                self.conversion_rows.entry(row.pair).or_insert(fn_def_id);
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
        self.enum_type_params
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
        self.enum_variants.insert(enum_def_id, variants.clone());
        self.validation.enum_variants.insert(enum_def_id, variants);
        for variant in &enum_item.variants {
            self.enum_variant_by_name
                .insert((enum_def_id, variant.name), variant.def_id);
        }
        for variant in &enum_item.variants {
            self.variant_parents.insert(variant.def_id, enum_def_id);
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
            self.variant_field_tys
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
            self.provider_imports.insert(
                import_item.def_id,
                ProviderImport {
                    kind,
                    module: vec![import.path],
                    item: import_item.name,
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
        self.package_product = Some(package_identities.product.clone());
        self.package_module_segments
            .clone_from(&package_identities.module_segments);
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
                        self.function_errors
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
                    self.fault_delivery |= ImportedDeviceRoute::interface_has_failable_kernel(interface);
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
    Some(radix_lexer::textus_literal::decode_textus_literal(interner.resolve(symbol)))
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
        Type::Promissum(payload) => (*payload, signature.err),
        Type::PromissumFailable(payload, error) => (*payload, signature.err.or(Some(*error))),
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
    _types: &TypeTable,
    params: impl Iterator<Item = HirParamSignatureProxy>,
    return_ty: TypeId,
    error_ty: Option<TypeId>,
) -> MirFunctionSignature {
    MirFunctionSignature {
        params: params
            .map(|param| MirParamSignature { ty: MirType::semantic(param.ty), optional: param.optional })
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
                        std::iter::once(CallableParamMeta { name: None, ty: None, optional: false, default: None })
                            .chain(method.func.params.iter().map(|param| CallableParamMeta {
                                name: Some(param.name),
                                ty: Some(param.ty),
                                optional: param.optional,
                                default: param.default.as_ref(),
                            }))
                            .collect(),
                    );
                }
            }
            _ => {}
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

impl HirVisitor for LoweringContextMaps<'_> {
    /// Collect item declarations without recursively visiting their executable bodies.
    ///
    /// Struct recording handles methods explicitly. Constants/static initializers
    /// are retained by a later borrowed-node scan, while imported declarations
    /// come from the resolver. Interface, alias, and schema items add no maps here.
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
            HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Constant(_) => {}
        }
    }
}

#[cfg(test)]
#[path = "context_test.rs"]
mod context_tests;
