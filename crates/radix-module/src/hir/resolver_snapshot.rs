//! Translation between [`radix_semantic::Resolver`] import state and the FHIR wire snapshot.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::TensorEdgePolicyRequirement;
use radix_lexer::Symbol as LexSymbol;
use radix_semantic::file_interface::{
    InterfaceBodyChannel, InterfaceCanonicalBody, InterfaceConstValue, InterfaceDeprecation, InterfaceDeviceContract,
    InterfaceDeviceRole, InterfaceDeviceVisibility, InterfaceEligibilityContract, InterfaceEligibilityProof,
    InterfaceLibraryIdentity, InterfaceNominalKind, InterfaceUnavailable,
};
use radix_semantic::passes::visibility_annotation::VisibilityTier;
use radix_semantic::scope::{
    ConversionPair, ConversionRow, ImportedEnumVariant, ImportedFileExport, ImportedFileInterface,
    ImportedFileInterfaceMethod, ImportedFileStruct, ImportedFileStructField, ImportedFileType, LegacyNominalEntry,
    Resolver, ResolverSnapshotInput, ScopeId, SymbolKind,
};

fn deprecation_to_wire(dep: &InterfaceDeprecation) -> radix_hir_fhir::DeprecationWire {
    radix_hir_fhir::DeprecationWire {
        since: dep.since.clone(),
        note: dep.note.clone(),
        replace: dep.replace.clone(),
        retired: dep.retired.clone(),
    }
}

fn deprecation_from_wire(wire: &radix_hir_fhir::DeprecationWire) -> InterfaceDeprecation {
    InterfaceDeprecation {
        since: wire.since.clone(),
        note: wire.note.clone(),
        replace: wire.replace.clone(),
        retired: wire.retired.clone(),
    }
}

fn interface_eligibility_to_wire(contract: &InterfaceEligibilityContract) -> radix_hir_fhir::EligibilityContractWire {
    radix_hir_fhir::EligibilityContractWire {
        proof: match contract.proof {
            InterfaceEligibilityProof::PureStaticV1 => radix_hir_fhir::EligibilityProofWire::PureStaticV1,
            InterfaceEligibilityProof::ScalarF32V1 => radix_hir_fhir::EligibilityProofWire::ScalarF32V1,
        },
        body: match &contract.body {
            InterfaceBodyChannel::Source => radix_hir_fhir::DeviceBodyChannelWire::Source,
            InterfaceBodyChannel::Missing => radix_hir_fhir::DeviceBodyChannelWire::Missing,
            InterfaceBodyChannel::Canonical(body) => radix_hir_fhir::DeviceBodyChannelWire::Canonical {
                template: body.template.clone(),
                device_mode: body.device_mode,
            },
        },
    }
}

fn interface_eligibility_from_wire(contract: radix_hir_fhir::EligibilityContractWire) -> InterfaceEligibilityContract {
    InterfaceEligibilityContract {
        proof: match contract.proof {
            radix_hir_fhir::EligibilityProofWire::PureStaticV1 => InterfaceEligibilityProof::PureStaticV1,
            radix_hir_fhir::EligibilityProofWire::ScalarF32V1 => InterfaceEligibilityProof::ScalarF32V1,
        },
        body: match contract.body {
            radix_hir_fhir::DeviceBodyChannelWire::Source => InterfaceBodyChannel::Source,
            radix_hir_fhir::DeviceBodyChannelWire::Missing => InterfaceBodyChannel::Missing,
            radix_hir_fhir::DeviceBodyChannelWire::Canonical { template, device_mode } => {
                InterfaceBodyChannel::Canonical(InterfaceCanonicalBody::new(template, device_mode))
            }
        },
    }
}

fn interface_device_to_wire(contract: &InterfaceDeviceContract) -> radix_hir_fhir::DeviceContractWire {
    use radix_hir_fhir::{DeviceBodyChannelWire, DeviceContractWire, DeviceRoleWire, DeviceVisibilityWire};
    DeviceContractWire {
        role: DeviceRoleWire::Kernel,
        visibility: match contract.visibility {
            InterfaceDeviceVisibility::Public => DeviceVisibilityWire::Public,
            InterfaceDeviceVisibility::Private => DeviceVisibilityWire::Private,
        },
        body: match &contract.body {
            InterfaceBodyChannel::Source => DeviceBodyChannelWire::Source,
            InterfaceBodyChannel::Missing => DeviceBodyChannelWire::Missing,
            InterfaceBodyChannel::Canonical(body) => {
                DeviceBodyChannelWire::Canonical { template: body.template.clone(), device_mode: body.device_mode }
            }
        },
    }
}

fn interface_device_from_wire(contract: radix_hir_fhir::DeviceContractWire) -> InterfaceDeviceContract {
    use radix_hir_fhir::{DeviceBodyChannelWire, DeviceVisibilityWire};
    InterfaceDeviceContract {
        role: InterfaceDeviceRole::Kernel,
        visibility: match contract.visibility {
            DeviceVisibilityWire::Public => InterfaceDeviceVisibility::Public,
            DeviceVisibilityWire::Private => InterfaceDeviceVisibility::Private,
        },
        body: match contract.body {
            DeviceBodyChannelWire::Source => InterfaceBodyChannel::Source,
            DeviceBodyChannelWire::Missing => InterfaceBodyChannel::Missing,
            DeviceBodyChannelWire::Canonical { template, device_mode } => {
                InterfaceBodyChannel::Canonical(InterfaceCanonicalBody::new(template, device_mode))
            }
        },
    }
}

fn interface_unavailable_to_wire(gate: &InterfaceUnavailable) -> radix_hir_fhir::UnavailableWire {
    radix_hir_fhir::UnavailableWire { target: gate.target.clone(), reason: gate.reason.clone() }
}

fn interface_unavailable_from_wire(gate: radix_hir_fhir::UnavailableWire) -> InterfaceUnavailable {
    InterfaceUnavailable { target: gate.target, reason: gate.reason }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn interface_const_value_to_wire(value: &InterfaceConstValue) -> radix_hir_fhir::ConstValueWire {
    use radix_hir_fhir::ConstValueWire;
    match value {
        InterfaceConstValue::Int(int) => ConstValueWire::Int { high: (*int >> 64) as i64, low: *int as u64 },
        InterfaceConstValue::Float(float) => ConstValueWire::Float(*float),
        InterfaceConstValue::Bool(flag) => ConstValueWire::Bool(*flag),
        InterfaceConstValue::Text(text) => ConstValueWire::Text(text.clone()),
        InterfaceConstValue::List(items) => {
            ConstValueWire::List(items.iter().map(interface_const_value_to_wire).collect())
        }
    }
}

fn interface_const_value_from_wire(value: radix_hir_fhir::ConstValueWire) -> InterfaceConstValue {
    use radix_hir_fhir::ConstValueWire;
    match value {
        ConstValueWire::Int { high, low } => InterfaceConstValue::Int((i128::from(high) << 64) | i128::from(low)),
        ConstValueWire::Float(float) => InterfaceConstValue::Float(float),
        ConstValueWire::Bool(flag) => InterfaceConstValue::Bool(flag),
        ConstValueWire::Text(text) => InterfaceConstValue::Text(text),
        ConstValueWire::List(items) => InterfaceConstValue::List(
            items
                .into_iter()
                .map(interface_const_value_from_wire)
                .collect(),
        ),
    }
}

fn interface_nominal_kind_from_wire(kind: radix_hir_fhir::NominalKind) -> InterfaceNominalKind {
    match kind {
        radix_hir_fhir::NominalKind::Struct => InterfaceNominalKind::Struct,
        radix_hir_fhir::NominalKind::Enum => InterfaceNominalKind::Enum,
        radix_hir_fhir::NominalKind::Interface => InterfaceNominalKind::Interface,
        radix_hir_fhir::NominalKind::Space => InterfaceNominalKind::Space,
    }
}

fn interface_nominal_kind_to_wire(kind: InterfaceNominalKind) -> radix_hir_fhir::NominalKind {
    match kind {
        InterfaceNominalKind::Struct => radix_hir_fhir::NominalKind::Struct,
        InterfaceNominalKind::Enum => radix_hir_fhir::NominalKind::Enum,
        InterfaceNominalKind::Interface => radix_hir_fhir::NominalKind::Interface,
        InterfaceNominalKind::Space => radix_hir_fhir::NominalKind::Space,
    }
}

fn nominal_kind_wire_sort_key(kind: radix_hir_fhir::NominalKind) -> u8 {
    match kind {
        radix_hir_fhir::NominalKind::Struct => 0,
        radix_hir_fhir::NominalKind::Enum => 1,
        radix_hir_fhir::NominalKind::Interface => 2,
        radix_hir_fhir::NominalKind::Space => 3,
    }
}

/// Reconstruct an emission-facing [`Resolver`] from a decoded FHIR [`radix_hir_fhir::ResolverSnapshot`].
#[must_use]
pub fn resolver_from_snapshot(snapshot: radix_hir_fhir::ResolverSnapshot) -> Resolver {
    use radix_hir_fhir::FileExportSnapshot;

    let conversion_rows = snapshot
        .conversion_rows
        .into_iter()
        .fold(FxHashMap::default(), |mut rows, snapshot| {
            rows.entry(ConversionPair::new(snapshot.source, snapshot.destination))
                .or_insert_with(Vec::new)
                .push(ConversionRow {
                    pair: ConversionPair::new(snapshot.source, snapshot.destination),
                    fn_def_id: snapshot.fn_def_id,
                    span: snapshot.span,
                    scope: ScopeId(0),
                    builtin: snapshot.builtin,
                });
            rows
        });

    let namespace_exports: FxHashMap<LexSymbol, FxHashMap<LexSymbol, VisibilityTier>> = snapshot
        .namespace_exports
        .into_iter()
        .map(|(ns, members)| {
            (
                ns,
                members
                    .into_iter()
                    .map(|member| (member, VisibilityTier::Public))
                    .collect(),
            )
        })
        .collect();

    let import_field = |field: radix_hir_fhir::StructFieldSnapshot| ImportedFileStructField {
        name: field.name,
        ty: field.ty,
        optional: field.optional,
        required: field.required,
        modifier: field.modifier,
        visibility: field.visibility,
        init: field.init,
    };
    let mut imported_enums = Vec::new();
    let mut imported_spaces = Vec::new();
    let file_interfaces: FxHashMap<LexSymbol, ImportedFileInterface> = snapshot
        .file_interfaces
        .into_iter()
        .map(|(ns, iface)| {
            let device_contracts = iface.device_contracts;
            let eligibility_contracts = iface.eligibility_contracts;
            let unavailable = iface.unavailable;
            let const_values = iface.const_values;
            let const_members: FxHashSet<LexSymbol> = iface.const_members.into_iter().collect();
            let shader_contract_roles: FxHashMap<LexSymbol, String> = iface.shader_contract_roles.into_iter().collect();
            let module_deprecation = iface.module_deprecation.as_ref().map(deprecation_from_wire);
            let api_deprecated_exports: FxHashMap<LexSymbol, InterfaceDeprecation> = iface
                .deprecated
                .into_iter()
                .map(|(member, wire)| (member, deprecation_from_wire(&wire)))
                .collect();
            let api_deprecated_members: FxHashMap<(LexSymbol, LexSymbol), InterfaceDeprecation> = iface
                .deprecated_members
                .into_iter()
                .map(|(key, wire)| (key, deprecation_from_wire(&wire)))
                .collect();
            let canonical_exports: FxHashMap<LexSymbol, LexSymbol> = iface.canonical_exports.into_iter().collect();
            let identity = iface.identity.map(|identity| InterfaceLibraryIdentity {
                provider: identity.provider,
                package: identity.package,
                module_path: identity.module_path,
            });
            let exports: FxHashMap<LexSymbol, ImportedFileExport> = iface
                .exports
                .into_iter()
                .map(|(member, export)| {
                    let imported = match export {
                        FileExportSnapshot::Function(sig) => ImportedFileExport::Function(sig, Vec::new()),
                        FileExportSnapshot::Type { ty, def_id } => ImportedFileExport::Type(ImportedFileType {
                            ty,
                            def_id,
                            methods: Vec::new(),
                            decl_param_kinds: Vec::new(),
                        }),
                        FileExportSnapshot::Enum { def_id, ty, variants, shared_fields } => {
                            let variants: Vec<ImportedEnumVariant> = variants
                                .into_iter()
                                .map(|variant| ImportedEnumVariant {
                                    def_id: variant.def_id,
                                    name: variant.name,
                                    fields: variant.fields.into_iter().map(import_field).collect(),
                                    payload_unresolved: variant.payload_unresolved,
                                })
                                .collect();
                            let shared_fields: Vec<ImportedFileStructField> =
                                shared_fields.into_iter().map(import_field).collect();
                            imported_enums.push((def_id, ty, variants, shared_fields));
                            ImportedFileExport::Type(ImportedFileType {
                                ty,
                                def_id: Some(def_id),
                                methods: Vec::new(),
                                decl_param_kinds: Vec::new(),
                            })
                        }
                        FileExportSnapshot::Struct {
                            def_id,
                            ty,
                            type_params,
                            fields,
                            methods,
                            is_json,
                            implements,
                        } => {
                            let imported_fields: Vec<ImportedFileStructField> =
                                fields.into_iter().map(import_field).collect();
                            let imported_methods = methods
                                .into_iter()
                                .map(|method| ImportedFileInterfaceMethod {
                                    def_id: method.def_id,
                                    name: method.name,
                                    surface_name: method.surface_name,
                                    deprecated_surfaces: Vec::new(),
                                    sig: method.sig,
                                    axis: Vec::new(),
                                    mutates_receiver: None,
                                    visibility: method.visibility,
                                    unavailable: method
                                        .unavailable
                                        .into_iter()
                                        .map(interface_unavailable_from_wire)
                                        .collect(),
                                })
                                .collect();
                            ImportedFileExport::Struct(ImportedFileStruct {
                                is_json,
                                implements,
                                def_id,
                                ty,
                                fields: imported_fields,
                                methods: imported_methods,
                                type_params,
                            })
                        }
                        FileExportSnapshot::Space { def_id, ty, axes, methods } => {
                            imported_spaces.push((member, def_id, ty, axes, methods));
                            ImportedFileExport::Type(ImportedFileType {
                                ty,
                                def_id: Some(def_id),
                                methods: Vec::new(),
                                decl_param_kinds: Vec::new(),
                            })
                        }
                    };
                    (member, imported)
                })
                .collect();
            (
                ns,
                ImportedFileInterface {
                    exports,
                    deprecated_exports: FxHashMap::default(),
                    tensor_edge_policy_requirements: iface
                        .tensor_edge_policy_requirements
                        .into_iter()
                        .map(|(member, row)| {
                            let requirements = row
                                .requirements
                                .into_iter()
                                .map(|wire| TensorEdgePolicyRequirement {
                                    policy_type: wire.policy_type,
                                    element_type: wire.element_type,
                                    rank: wire.rank,
                                })
                                .collect();
                            (member, (row.function, requirements))
                        })
                        .collect(),
                    comparable_functions: FxHashMap::default(),
                    function_param_names: FxHashMap::default(),
                    unbound_size_params: FxHashMap::default(),
                    word_policy_params: FxHashMap::default(),
                    shader_contract_roles,
                    module_deprecation,
                    api_deprecated_exports,
                    api_deprecated_members,
                    canonical_exports,
                    strict_members: false,
                    source_helpers: FxHashMap::default(),
                    source_kernels: FxHashSet::default(),
                    identity,
                    const_members,
                    const_values: const_values
                        .into_iter()
                        .map(|(member, value)| (member, interface_const_value_from_wire(value)))
                        .collect(),
                    unavailable: unavailable
                        .into_iter()
                        .map(|(member, gates)| {
                            (
                                member,
                                gates
                                    .into_iter()
                                    .map(interface_unavailable_from_wire)
                                    .collect(),
                            )
                        })
                        .collect(),
                    eligibility_contracts: eligibility_contracts
                        .into_iter()
                        .map(|(member, contract)| (member, interface_eligibility_from_wire(contract)))
                        .collect(),
                    field_walk_templates: iface
                        .field_walk_templates
                        .into_iter()
                        .map(|sym| (sym, None))
                        .collect(),
                    air_callables: iface.air_callables.into_iter().collect(),
                    device_contracts: device_contracts
                        .into_iter()
                        .map(|(member, contract)| (member, interface_device_from_wire(contract)))
                        .collect(),
                },
            )
        })
        .collect();

    Resolver::from_snapshot_input(ResolverSnapshotInput {
        namespace_exports,
        file_interfaces,
        used_namespaces: snapshot.used_namespaces.into_iter().collect(),
        legacy_unique_nominals: snapshot
            .imported_nominal_types
            .into_iter()
            .map(|((kind, name), ty)| ((interface_nominal_kind_from_wire(kind), name), ty))
            .collect(),
        legacy_ambiguous_nominals: snapshot
            .ambiguous_imported_nominal_types
            .into_iter()
            .map(|(kind, name)| (interface_nominal_kind_from_wire(kind), name))
            .collect(),
        conversion_rows,
        selective_shader_contract_roles: snapshot
            .selective_shader_contract_roles
            .into_iter()
            .collect(),
        imported_enums,
        imported_spaces,
        module_bindings: snapshot.module_bindings,
    })
}

/// Produce a serializable FHIR wire snapshot of a [`Resolver`]'s import state.
#[must_use]
pub fn resolver_to_snapshot(resolver: &Resolver) -> radix_hir_fhir::ResolverSnapshot {
    use radix_hir_fhir::{
        FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot, StructFieldSnapshot, StructMethodSnapshot,
    };

    let view = resolver.snapshot_view();

    let mut namespace_exports: Vec<_> = view
        .namespace_exports
        .iter()
        .map(|(&ns, members)| {
            let mut members: Vec<_> = members.keys().copied().collect();
            members.sort_by_key(|member| member.0);
            (ns, members)
        })
        .collect();
    namespace_exports.sort_by_key(|(ns, _)| ns.0);

    let mut file_interfaces: Vec<_> = view
        .file_interfaces
        .iter()
        .map(|(&ns, imported)| {
            let mut exports: Vec<_> = imported
                .exports
                .iter()
                .map(|(&member, export)| {
                    let snapshot = match export {
                        ImportedFileExport::Function(sig, _) => FileExportSnapshot::Function(sig.clone()),
                        ImportedFileExport::Type(ty) => {
                            if let Some(def_id) = ty.def_id
                                && let Some(variants) = view.enum_variants.get(&def_id)
                            {
                                let to_wire_field = |field: &ImportedFileStructField| StructFieldSnapshot {
                                    name: field.name,
                                    ty: field.ty,
                                    optional: field.optional,
                                    required: field.required,
                                    modifier: field.modifier,
                                    visibility: field.visibility,
                                    init: field.init.clone(),
                                };
                                FileExportSnapshot::Enum {
                                    def_id,
                                    ty: ty.ty,
                                    variants: variants
                                        .iter()
                                        .map(|variant| radix_hir_fhir::EnumVariantSnapshot {
                                            def_id: variant.def_id,
                                            name: variant.name,
                                            fields: variant.fields.iter().map(to_wire_field).collect(),
                                            payload_unresolved: variant.payload_unresolved,
                                        })
                                        .collect(),
                                    shared_fields: view
                                        .commune_fields
                                        .get(&def_id)
                                        .into_iter()
                                        .flatten()
                                        .map(|field| StructFieldSnapshot {
                                            name: field.name,
                                            ty: field.ty,
                                            optional: false,
                                            required: true,
                                            modifier: None,
                                            visibility: radix_syntax::MemberVisibility::Public,
                                            init: None,
                                        })
                                        .collect(),
                                }
                            } else if let Some(def_id) = ty.def_id
                                && resolver
                                    .get_symbol(def_id)
                                    .is_some_and(|sym| sym.kind == SymbolKind::Space)
                                && let Some(meta) = view.spaces.get(&def_id)
                            {
                                FileExportSnapshot::Space {
                                    def_id,
                                    ty: ty.ty,
                                    axes: meta
                                        .axes
                                        .iter()
                                        .map(|&(axis_def, axis_name)| (axis_name, axis_def))
                                        .collect(),
                                    methods: meta
                                        .methods
                                        .iter()
                                        .map(|&(method_def, method_name)| (method_name, method_def))
                                        .collect(),
                                }
                            } else {
                                FileExportSnapshot::Type { ty: ty.ty, def_id: ty.def_id }
                            }
                        }
                        ImportedFileExport::Struct(strukt) => FileExportSnapshot::Struct {
                            is_json: strukt.is_json,
                            implements: strukt.implements.clone(),
                            def_id: strukt.def_id,
                            ty: strukt.ty,
                            type_params: strukt.type_params.clone(),
                            fields: strukt
                                .fields
                                .iter()
                                .map(|field| StructFieldSnapshot {
                                    name: field.name,
                                    ty: field.ty,
                                    optional: field.optional,
                                    required: field.required,
                                    modifier: field.modifier,
                                    visibility: field.visibility,
                                    init: field.init.clone(),
                                })
                                .collect(),
                            methods: strukt
                                .methods
                                .iter()
                                .map(|method| StructMethodSnapshot {
                                    def_id: method.def_id,
                                    name: method.name,
                                    surface_name: method.surface_name,
                                    sig: method.sig.clone(),
                                    visibility: method.visibility,
                                    unavailable: method
                                        .unavailable
                                        .iter()
                                        .map(interface_unavailable_to_wire)
                                        .collect(),
                                })
                                .collect(),
                        },
                    };
                    (member, snapshot)
                })
                .collect();
            exports.sort_by_key(|(member, _)| member.0);
            let mut unavailable: Vec<_> = imported
                .unavailable
                .iter()
                .map(|(&member, gates)| {
                    (
                        member,
                        gates
                            .iter()
                            .map(interface_unavailable_to_wire)
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            unavailable.sort_by_key(|(member, _)| member.0);
            let mut const_values: Vec<_> = imported
                .const_values
                .iter()
                .map(|(&member, value)| (member, interface_const_value_to_wire(value)))
                .collect();
            const_values.sort_by_key(|(member, _)| member.0);
            let mut eligibility_contracts: Vec<_> = imported
                .eligibility_contracts
                .iter()
                .map(|(&member, contract)| (member, interface_eligibility_to_wire(contract)))
                .collect();
            eligibility_contracts.sort_by_key(|(member, _)| member.0);
            let mut device_contracts: Vec<_> = imported
                .device_contracts
                .iter()
                .map(|(&member, contract)| (member, interface_device_to_wire(contract)))
                .collect();
            device_contracts.sort_by_key(|(member, _)| member.0);
            let mut const_members: Vec<_> = imported.const_members.iter().copied().collect();
            const_members.sort_by_key(|member| member.0);
            let mut canonical_exports: Vec<_> = imported
                .canonical_exports
                .iter()
                .map(|(&canonical, &projected)| (canonical, projected))
                .collect();
            canonical_exports.sort_by_key(|(canonical, _)| canonical.0);
            let identity = imported
                .identity
                .as_ref()
                .map(|identity| radix_hir_fhir::InterfaceLibraryIdentityWire {
                    provider: identity.provider.clone(),
                    package: identity.package.clone(),
                    module_path: identity.module_path.clone(),
                });
            let mut tensor_edge_policy_requirements: Vec<_> = imported
                .tensor_edge_policy_requirements
                .iter()
                .map(|(&member, (function, requirements))| {
                    (
                        member,
                        radix_hir_fhir::TensorEdgePolicyFunctionRequirementsWire {
                            function: *function,
                            requirements: requirements
                                .iter()
                                .map(|req| radix_hir_fhir::TensorEdgePolicyRequirementWire {
                                    policy_type: req.policy_type,
                                    element_type: req.element_type,
                                    rank: req.rank,
                                })
                                .collect(),
                        },
                    )
                })
                .collect();
            tensor_edge_policy_requirements.sort_by_key(|(member, _)| member.0);
            let mut field_walk_templates: Vec<_> = imported.field_walk_templates.keys().copied().collect();
            field_walk_templates.sort_by_key(|member| member.0);
            let mut air_callables: Vec<_> = imported.air_callables.iter().copied().collect();
            air_callables.sort_by_key(|member| member.0);
            let mut shader_contract_roles: Vec<_> = imported
                .shader_contract_roles
                .iter()
                .map(|(&member, role)| (member, role.clone()))
                .collect();
            shader_contract_roles.sort_by_key(|(member, _)| member.0);
            let module_deprecation = imported
                .module_deprecation
                .as_ref()
                .map(deprecation_to_wire);
            let mut deprecated: Vec<_> = imported
                .api_deprecated_exports
                .iter()
                .map(|(&member, dep)| (member, deprecation_to_wire(dep)))
                .collect();
            deprecated.sort_by_key(|(member, _)| member.0);
            let mut deprecated_members: Vec<_> = imported
                .api_deprecated_members
                .iter()
                .map(|(&key, dep)| (key, deprecation_to_wire(dep)))
                .collect();
            deprecated_members.sort_by_key(|((owner, member), _)| (owner.0, member.0));
            (
                ns,
                FileInterfaceSnapshot {
                    eligibility_contracts,
                    device_contracts,
                    exports,
                    unavailable,
                    const_values,
                    const_members,
                    canonical_exports,
                    tensor_edge_policy_requirements,
                    field_walk_templates,
                    air_callables,
                    identity,
                    shader_contract_roles,
                    module_deprecation,
                    deprecated,
                    deprecated_members,
                },
            )
        })
        .collect();
    file_interfaces.sort_by_key(|(ns, _)| ns.0);

    let mut used_namespaces: Vec<_> = view.used_namespaces.iter().copied().collect();
    used_namespaces.sort_by_key(|namespace| namespace.0);

    let mut imported_nominal_types = Vec::new();
    let mut ambiguous_imported_nominal_types = Vec::new();
    for ((kind, name), entry) in resolver.legacy_nominal_entries() {
        let wire_kind = interface_nominal_kind_to_wire(kind);
        match entry {
            LegacyNominalEntry::Unique(ty) => {
                imported_nominal_types.push(((wire_kind, name), ty));
            }
            LegacyNominalEntry::Ambiguous => {
                ambiguous_imported_nominal_types.push((wire_kind, name));
            }
            LegacyNominalEntry::SnapshotAmbiguousWithType(ty) => {
                imported_nominal_types.push(((wire_kind, name), ty));
                ambiguous_imported_nominal_types.push((wire_kind, name));
            }
        }
    }
    imported_nominal_types.sort_by_key(|((kind, name), _)| (nominal_kind_wire_sort_key(*kind), name.0));
    ambiguous_imported_nominal_types.sort_by_key(|(kind, name)| (nominal_kind_wire_sort_key(*kind), name.0));

    let mut conversion_rows = view
        .conversion_rows
        .values()
        .flat_map(|rows| {
            rows.iter()
                .map(|row| radix_hir_fhir::ConversionRowSnapshot {
                    source: row.pair.source,
                    destination: row.pair.destination,
                    fn_def_id: row.fn_def_id,
                    span: row.span,
                    builtin: row.builtin,
                })
        })
        .collect::<Vec<_>>();
    conversion_rows.sort_by_key(|row| {
        (
            row.destination.0,
            row.source.0,
            row.builtin,
            row.fn_def_id.is_some(),
            row.fn_def_id.map_or(0, |def_id| def_id.0),
            row.span.start,
            row.span.end,
        )
    });

    let mut module_bindings: Vec<_> = view
        .symbols
        .values()
        .filter(|symbol| symbol.kind == SymbolKind::Module)
        .map(|symbol| (symbol.def_id, symbol.name))
        .collect();
    module_bindings.sort_by_key(|(def_id, _)| def_id.0);

    let mut selective_shader_contract_roles: Vec<_> = view
        .selective_shader_contract_roles
        .iter()
        .map(|(id, role)| (*id, role.clone()))
        .collect();
    selective_shader_contract_roles.sort_by_key(|(id, _)| id.0);

    ResolverSnapshot {
        selective_shader_contract_roles,
        namespace_exports,
        file_interfaces,
        used_namespaces,
        imported_nominal_types,
        ambiguous_imported_nominal_types,
        conversion_rows,
        module_bindings,
    }
}
