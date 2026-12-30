//! Contract trait-graph analysis and synthesis for the Rust backend.
//!
//! U2 (type-algebra-error-lifecycle): nominal relations become a real Rust
//! trait graph so `implet` / `∩` / `∪` subsume and dispatch at the rust target
//! instead of checking green and failing to build. Class inheritance
//! (`extends`/`abstractus`) was removed (DECISIONS D8.1); a genus is always a
//! plain struct.
//!
//! MECHANISM:
//! - every implendum is a `pub trait` (existing item emission);
//! - every genus is a struct plus synthesized `impl Trait for Struct` blocks
//!   for the contracts its `implet` clause names;
//! - subsumption positions render as trait objects: `&dyn Trait` for reference
//!   params, `Box<dyn Trait>` for owned/return/error-channel positions.
//!
//! NAMING
//! ======
//! - nominal unions render as sealed enums `__U_<M1>_<M2>…` keyed by the
//!   canonical BO-S-4 member order, so wrapper identity is stable;
//! - `∩` renders as supertrait composition: a named alias owns its trait name
//!   (`trait Reversible: Readable + Seekable {}`), anonymous intersections
//!   synthesize `__I_<A>_<B>…`.
//!
//! LIMITATIONS
//! ===========
//! Contracts are analyzed within one HIR module. Generic genera with `implet`
//! carry their type parameters mechanically but have no corpus coverage.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Uniform result channel for caller symmetry.
#![allow(clippy::unnecessary_wraps)]
use crate::module::RustCodegen;
use crate::types::{planned_partial_eq, type_supports_partial_eq};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{DefId, HirItemKind, HirMethod, HirModule, HirStruct};
use radix_types::{ContractRef, Primitive, Type, TypeId, TypeTable};
use std::cell::RefCell;

/// Snapshot a claimed-name registry so later codegen can claim more names
/// without a re-entrant `RefCell` borrow while the iteration is live.
fn snapshot_name_registry(
    registry: &RefCell<FxHashMap<Vec<TypeId>, String>>,
) -> Vec<(Vec<TypeId>, String)> {
    registry
        .borrow()
        .iter()
        .map(|(members, name)| (members.clone(), name.clone()))
        .collect()
}

/// Contract facts over one module's genera.
pub(crate) struct HeritageGraph<'a> {
    structs: FxHashMap<DefId, &'a HirStruct>,
    /// The compiler-supplied ordering contract (D1.4): never a Rust trait
    /// impl; conforming genera get a `FaberOrd` impl instead.
    ordering_contract: Option<DefId>,
}

impl<'a> HeritageGraph<'a> {
    pub(crate) fn new(hir: &'a HirModule, ordering_contract: Option<DefId>) -> Self {
        let structs = hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Struct(strukt) => Some((item.def_id, strukt)),
                _ => None,
            })
            .collect();
        Self {
            structs,
            ordering_contract,
        }
    }

    /// Genera whose `implet` clause names the ordering contract (D1.4).
    pub(crate) fn ordering_generic_defs(&self) -> Vec<DefId> {
        let Some(contract) = self.ordering_contract else {
            return Vec::new();
        };
        self.implementors(contract)
    }

    pub(crate) fn struct_item(&self, def_id: DefId) -> Option<&'a HirStruct> {
        self.structs.get(&def_id).copied()
    }

    /// The contracts this genus declares in its `implet` clause, each with
    /// its type arguments (D1.2).
    pub(crate) fn implemented_contracts(&self, def_id: DefId) -> Vec<&'a ContractRef> {
        let mut contracts: Vec<&'a ContractRef> = Vec::new();
        if let Some(strukt) = self.struct_item(def_id) {
            for contract in &strukt.implements {
                if Some(contract.contract) == self.ordering_contract {
                    continue;
                }
                if !contracts.contains(&contract) {
                    contracts.push(contract);
                }
            }
        }
        contracts
    }

    /// Genera whose `implet` clause names `contract`, in definition order.
    pub(crate) fn implementors(&self, contract: DefId) -> Vec<DefId> {
        let mut generic_defs: Vec<DefId> = self
            .structs
            .iter()
            .filter(|(_, strukt)| strukt.implements.iter().any(|c| c.contract == contract))
            .map(|(def_id, _)| *def_id)
            .collect();
        generic_defs.sort_by_key(|def_id| def_id.0);
        generic_defs
    }

    /// The contract definitions this genus declares, without arguments.
    pub(crate) fn implemented_interfaces(&self, def_id: DefId) -> Vec<DefId> {
        let mut interfaces: Vec<DefId> = Vec::new();
        for contract in self.implemented_contracts(def_id) {
            if !interfaces.contains(&contract.contract) {
                interfaces.push(contract.contract);
            }
        }
        interfaces
    }
}

/// Sanitize a single path segment into one Rust identifier fragment.
fn sanitize_ident_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for ch in segment.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

/// Sanitize a Faber name into one Rust identifier segment.
pub(crate) fn sanitize_ident(name: &str) -> String {
    let last = name.rsplit("::").next().unwrap_or(name);
    sanitize_ident_segment(last)
}

/// Sanitize a module-qualified path into one Rust identifier segment.
///
/// Leading `crate::` is omitted so names stay concise; path separators become
/// `__` so `a::b::T` and `a_b::T` do not collapse together.
fn sanitize_path(path: &str) -> String {
    let trimmed = path.strip_prefix("crate::").unwrap_or(path);
    trimmed
        .split("::")
        .filter(|segment| !segment.is_empty())
        .map(sanitize_ident_segment)
        .collect::<Vec<_>>()
        .join("__")
}

/// Whether a payload type renders as an unsized `dyn Trait` dispatch type:
/// an interface or an `∩` intersection. Sized carriers (every genus, runtime
/// library types) pass through.
pub(crate) fn type_renders_as_dyn_trait(codegen: &RustCodegen<'_>, ty: &Type) -> bool {
    match ty {
        Type::Interface(def_id) => {
            codegen.library_runtime_type(*def_id).is_none()
                && codegen.runtime_interface_type(*def_id).is_none()
        }
        Type::Intersection(_) => true,
        _ => false,
    }
}

/// Emit the whole contract trait graph after ordinary item emission:
/// synthesized `impl Trait for Struct` blocks, composed ∩ traits, and sealed ∪
/// wrapper enums. Rust items are order-independent, so this pass may
/// follow the main walk and the entry emission that lazily claim names.
///
/// # Errors
///
/// Returns [`CodegenError`] when a heritage shape cannot lower (e.g. an ∩
/// member that is not a dispatchable trait).
pub(crate) fn generate_heritage_items(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_trait_impls(codegen, hir, types, writer)?;
    generate_composed_traits(codegen, types, writer)?;
    generate_union_wrappers(codegen, types, writer)?;
    Ok(())
}

fn generate_trait_impls(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        let def_id = item.def_id;
        if codegen.imported_namespace_type_path(def_id).is_some()
            || codegen.should_elide_runtime_frame_carrier(def_id)
        {
            continue;
        }

        let has_policy = strukt
            .type_params
            .iter()
            .any(|param| param.kind == radix_syntax::GenericParamKind::Policy);
        if has_policy
            && !crate::module::has_finite_policies(&strukt.type_params)
            && (!codegen.heritage().implemented_contracts(def_id).is_empty()
                || snapshot_name_registry(codegen.composed_trait_registry())
                    .iter()
                    .any(|(members, _)| composed_covers(codegen, types, def_id, members)))
        {
            return Err(CodegenError::not_yet(
                format!(
                    "heritage for `{}` requires finite policy specialization",
                    codegen.resolve_def(def_id)
                ),
                vec![],
            ));
        }

        let instances = if crate::module::has_finite_policies(&strukt.type_params) {
            crate::module::policy_instances(&strukt.type_params)?
        } else {
            vec![Vec::new()]
        };
        for bindings in instances {
            let previous = codegen.replace_policy_bindings(bindings);
            let result = (|| {
                for contract in codegen.heritage().implemented_contracts(def_id) {
                    write_impl_trait_for_struct(codegen, def_id, strukt, contract, types, writer)?;
                }
                // Implement composed traits wherever the declared contracts
                // cover every constituent.
                for (members, name) in snapshot_name_registry(codegen.composed_trait_registry()) {
                    if composed_covers(codegen, types, def_id, &members) {
                        write_impl_composed_for_struct(codegen, def_id, strukt, &name, writer);
                    }
                }
                Ok(())
            })();
            codegen.replace_policy_bindings(previous);
            result?;
        }
    }
    Ok(())
}

/// Whether `def_id`'s declared contracts cover every ∩ constituent.
fn composed_covers(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    members: &[TypeId],
) -> bool {
    members.iter().all(|member| match types.get(*member) {
        Type::Interface(iface) => codegen
            .heritage()
            .implemented_interfaces(def_id)
            .contains(iface),
        _ => false,
    })
}

/// The trait surface's method names, from the local interface item, or from the
/// surface an imported library contract installed. The latter is how a genus in
/// an emitted library module implements a contract declared by a sibling module.
fn trait_surface_methods(
    codegen: &RustCodegen<'_>,
    trait_def: DefId,
) -> Result<Vec<String>, CodegenError> {
    if let Some(interface) = codegen.hir_interface(trait_def) {
        return Ok(interface
            .methods
            .iter()
            .map(|method| codegen.resolve_symbol(method.name).to_owned())
            .collect());
    }
    if let Some(methods) = codegen.imported_interface_methods(trait_def) {
        return Ok(methods
            .iter()
            .map(|name| codegen.resolve_symbol(*name).to_owned())
            .collect());
    }
    Err(CodegenError {
        message: format!(
            "heritage trait `{}` has no local trait surface for impl synthesis",
            codegen.resolve_def(trait_def)
        ),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_heritage_trait_surface_missing",
        )],
    })
}

/// The method names of every contract `struct_def` implements. `None` when a
/// surface is missing: a caller then excludes every generator method of the
/// genus from lazy splitting, because a name inside an unverifiable surface
/// could produce an inherent lazy item the trait impl cannot name.
pub(crate) fn contract_surface_names(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
) -> Option<FxHashSet<String>> {
    let heritage = codegen.heritage();
    let mut names = FxHashSet::default();
    for contract in heritage.implemented_contracts(struct_def) {
        names.extend(trait_surface_methods(codegen, contract.contract).ok()?);
    }
    Some(names)
}

fn write_impl_trait_for_struct(
    codegen: &RustCodegen<'_>,
    struct_def: DefId,
    strukt: &HirStruct,
    contract: &ContractRef,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let trait_def = contract.contract;
    // A contract declared by a sibling module (norma:console implements Sink
    // from norma:sink) has no trait item in this unit, so the bare name does
    // not resolve. Use the installed cross-module path when there is one.
    let trait_name = codegen
        .imported_namespace_type_path(trait_def)
        .map_or_else(|| codegen.resolve_def(trait_def).to_owned(), str::to_owned);
    let surface = trait_surface_methods(codegen, trait_def)?;
    let own: Vec<&HirMethod> = strukt.methods.iter().collect();

    writer.write("impl");
    write_type_params(codegen, strukt, writer);
    writer.write(" ");
    writer.write(&trait_name);
    // D1.2: the trait's arguments are the ones the `implet` clause wrote
    // (`impl Orderable<Persona> for Persona`).
    if !contract.args.is_empty() {
        let args: Vec<String> = contract
            .args
            .iter()
            .map(|arg| crate::types::type_to_rust(codegen, *arg, types))
            .collect();
        writer.write("<");
        writer.write(&args.join(", "));
        writer.write(">");
    }
    writer.write(" for ");
    writer.write(&crate::decl::struct_declaration_name(codegen, strukt));
    write_type_params(codegen, strukt, writer);
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        for method_name in &surface {
            if result.is_err() {
                return;
            }
            let Some(method) = own
                .iter()
                .find(|method| codegen.resolve_symbol(method.func.name) == method_name)
                .copied()
            else {
                continue;
            };
            let mutating =
                crate::decl::contract_method_takes_mut_self(codegen, trait_def, method_name);
            result = crate::decl::emit_trait_impl_method(
                codegen, struct_def, method, &own, mutating, types, writer,
            );
        }
    });
    result?;
    writer.writeln("}");
    writer.newline();
    Ok(())
}

fn write_impl_composed_for_struct(
    codegen: &RustCodegen<'_>,
    _struct_def: DefId,
    strukt: &HirStruct,
    trait_name: &str,
    writer: &mut CodeWriter,
) {
    // The composed trait only composes existing supertraits; the impl needs
    // no methods of its own beyond the per-supertrait impls already emitted.
    writer.write("impl");
    write_type_params(codegen, strukt, writer);
    writer.write(" ");
    writer.write(trait_name);
    writer.write(" for ");
    writer.write(&crate::decl::struct_declaration_name(codegen, strukt));
    write_type_params(codegen, strukt, writer);
    writer.writeln(" { }");
    writer.newline();
}

fn write_type_params(codegen: &RustCodegen<'_>, strukt: &HirStruct, writer: &mut CodeWriter) {
    let params: Vec<_> = strukt
        .type_params
        .iter()
        .filter(|param| param.kind != radix_syntax::GenericParamKind::Policy)
        .collect();
    if params.is_empty() {
        return;
    }
    writer.write("<");
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_symbol(param.name));
    }
    writer.write(">");
}

/// Emit composed ∩ traits (`trait Reversible: Readable + Seekable {}`) from
/// the names claimed during type rendering (aliases claim their own name;
/// anonymous intersections claim `__I_…`).
///
/// # Errors
///
/// Returns [`CodegenError`] when an ∩ member is not a dispatchable trait.
fn generate_composed_traits(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let registry = snapshot_name_registry(codegen.composed_trait_registry());
    for (members, name) in registry {
        let mut supertraits = Vec::new();
        for member in &members {
            supertraits.push(composed_member_trait_name_pub(codegen, *member, types)?);
        }
        writer.write("pub trait ");
        writer.write(&name);
        writer.write(": ");
        writer.write(&supertraits.join(" + "));
        writer.writeln(" { }");
        writer.newline();
    }
    Ok(())
}

pub(crate) fn composed_member_trait_name_pub(
    codegen: &RustCodegen<'_>,
    member: TypeId,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    match types.get(member) {
        Type::Interface(def_id) => Ok(codegen
            .imported_namespace_type_path(*def_id)
            .map_or_else(|| codegen.resolve_def(*def_id).to_owned(), str::to_owned)),
        _ => Err(CodegenError {
            message: format!(
                "intersection member `{}` is not a dispatchable trait at the Rust target",
                crate::types::type_to_rust(codegen, member, types)
            ),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_intersection_member_not_trait",
            )],
        }),
    }
}

/// Emit sealed ∪ wrapper enums with `From<Member>` conversions.
fn generate_union_wrappers(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let registry = snapshot_name_registry(codegen.union_wrapper_registry());
    for (members, name) in registry {
        // SCR-06 (R-PLAN-03): plan rows prove strict equality per member.
        // When every member carries a row the rows are the authority (an
        // ineligible member refuses the derive; a fully proven set grants it
        // even where the carrier fallback would refuse); otherwise rows may
        // only refuse and the conservative carrier fallback applies.
        let planned = members
            .iter()
            .map(|member| planned_partial_eq(codegen, *member))
            .collect::<Vec<_>>();
        let derives_partial_eq = if planned.iter().all(Option::is_some) {
            planned.iter().all(|eligible| *eligible == Some(true))
        } else if planned.contains(&Some(false)) {
            false
        } else {
            members
                .iter()
                .all(|member| type_supports_partial_eq(codegen, *member, types))
        };
        let has_function = members
            .iter()
            .any(|member| crate::types::type_is_function_value(*member, types));
        if has_function {
            writer.writeln("#[derive(Clone)]");
        } else if derives_partial_eq {
            writer.writeln("#[derive(Clone, Debug, PartialEq)]");
        } else {
            writer.writeln("#[derive(Clone, Debug)]");
        }
        let variants = union_member_variant_names(codegen, &members, types);
        writer.write("pub enum ");
        writer.write(&name);
        writer.writeln(" {");
        writer.indented(|writer| {
            for (member, variant) in members.iter().zip(&variants) {
                writer.write(variant);
                writer.write("(");
                writer.write(&union_member_payload_type(codegen, *member, types));
                writer.writeln("),");
            }
        });
        writer.writeln("}");
        if has_function {
            writer.writeln(&format!("impl std::fmt::Debug for {name} {{"));
            writer.indented(|writer| {
                writer.writeln(
                    "fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {",
                );
                writer.indented(|writer| {
                    writer.writeln("match self {");
                    writer.indented(|writer| {
                        for (member, variant) in members.iter().zip(&variants) {
                            if crate::types::type_is_function_value(*member, types) {
                                writer.writeln(&format!(
                                    "Self::{variant}(_) => f.write_str(\"<closure>\"),"
                                ));
                            } else {
                                match crate::type_shape::type_from_id(*member, types) {
                                    Type::Primitive(Primitive::String) => writer.writeln(&format!(
                                        "Self::{variant}(value) => std::fmt::Display::fmt(value, f),"
                                    )),
                                    Type::Primitive(Primitive::Bool) => {
                                        let tokens = codegen.display_tokens();
                                        let yes = crate::display_tokens::literal(&tokens.true_);
                                        let no = crate::display_tokens::literal(&tokens.false_);
                                        writer.writeln(&format!("Self::{variant}(value) => f.write_str(if *value {{ {yes} }} else {{ {no} }}),"));
                                    }
                                    Type::Primitive(Primitive::Float) => {
                                        let helper = crate::runtime_spelling::runtime_helper(
                                            &radix_codegen_shared::runtime_api::DISPLAY_FRACTUS,
                                        );
                                        writer.writeln(&format!(
                                            "Self::{variant}(value) => f.write_str(&{helper}(*value)),"
                                        ));
                                    }
                                    _ => writer.writeln(&format!(
                                        "Self::{variant}(value) => std::fmt::Debug::fmt(value, f),"
                                    )),
                                }
                            }
                        }
                    });
                    writer.writeln("}");
                });
                writer.writeln("}");
            });
            writer.writeln("}");
        }
        let has_builtin_fault = members
            .iter()
            .any(|member| crate::decl::is_builtin_fault_enum_type(codegen, *member, types));
        if has_builtin_fault {
            writer.writeln(&format!("impl ::core::fmt::Display for {name} {{"));
            writer.indented(|writer| {
                writer.writeln(
                    "fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {",
                );
                writer.indented(|writer| {
                    writer.writeln("match self {");
                    writer.indented(|writer| {
                        for (member, variant) in members.iter().zip(&variants) {
                            if crate::decl::is_builtin_fault_enum_type(codegen, *member, types) {
                                writer.writeln(&format!(
                                    "Self::{variant}(value) => ::core::fmt::Display::fmt(value, f),"
                                ));
                            } else if crate::types::type_is_function_value(*member, types) {
                                writer.writeln(&format!(
                                    "Self::{variant}(_) => f.write_str(\"<closure>\"),"
                                ));
                            } else {
                                match crate::type_shape::type_from_id(*member, types) {
                                    Type::Primitive(
                                        Primitive::String
                                        | Primitive::Int
                                        | Primitive::Signed
                                        | Primitive::Unsigned,
                                    ) => writer.writeln(&format!(
                                        "Self::{variant}(value) => ::core::fmt::Display::fmt(value, f),"
                                    )),
                                    Type::SizedNumeric(Primitive::Int, width)
                                        if !width.is_decimal() && !width.is_unbounded() =>
                                    {
                                        writer.writeln(&format!(
                                            "Self::{variant}(value) => ::core::fmt::Display::fmt(value, f),"
                                        ));
                                    }
                                    Type::Primitive(Primitive::Bool) => {
                                        let tokens = codegen.display_tokens();
                                        let yes = crate::display_tokens::literal(&tokens.true_);
                                        let no = crate::display_tokens::literal(&tokens.false_);
                                        writer.writeln(&format!(
                                            "Self::{variant}(value) => f.write_str(if *value {{ {yes} }} else {{ {no} }}),"
                                        ));
                                    }
                                    Type::Primitive(Primitive::Float)
                                    | Type::SizedNumeric(Primitive::Float, _) => {
                                        let helper = crate::runtime_spelling::runtime_helper(
                                            &radix_codegen_shared::runtime_api::DISPLAY_FRACTUS,
                                        );
                                        writer.writeln(&format!(
                                            "Self::{variant}(value) => f.write_str(&{helper}(*value)),"
                                        ));
                                    }
                                    Type::Primitive(Primitive::None) => {
                                        let none = crate::display_tokens::literal(
                                            &codegen.display_tokens().none,
                                        );
                                        writer.writeln(&format!(
                                            "Self::{variant}(_) => f.write_str({none}),"
                                        ));
                                    }
                                    _ => writer.writeln(&format!(
                                        "Self::{variant}(value) => ::core::fmt::Debug::fmt(value, f),"
                                    )),
                                }
                            }
                        }
                    });
                    writer.writeln("}");
                });
                writer.writeln("}");
            });
            writer.writeln("}");
        }
        if let Some((member, variant)) = members.iter().zip(&variants).find(|(member, _)| {
            !matches!(
                types.get(**member),
                Type::Interface(_) | Type::Intersection(_)
            ) && !crate::types::type_is_function_value(**member, types)
        }) {
            let payload = union_member_payload_type(codegen, *member, types);
            writer.writeln(&format!("impl faber::FaberZero for {name} {{"));
            writer.indented(|writer| {
                writer.write("fn faber_zero() -> Self { Self::");
                writer.write(variant);
                writer.write("(<");
                writer.write(&payload);
                writer.writeln(" as faber::FaberZero>::faber_zero()) }");
            });
            writer.writeln("}");
        }
        writer.newline();

        for (member, variant) in members.iter().zip(&variants) {
            if crate::types::type_is_function_value(*member, types) {
                continue;
            }
            let payload = union_member_payload_type(codegen, *member, types);
            let wrap = if matches!(types.get(*member), Type::Interface(_)) {
                format!("Self::{variant}(Box::new(value))")
            } else {
                format!("Self::{variant}(value)")
            };
            writer.writeln(&format!("impl From<{payload}> for {name} {{"));
            writer.indented(|writer| {
                writer.writeln(&format!("fn from(value: {payload}) -> Self {{ {wrap} }}"));
            });
            writer.writeln("}");
            writer.newline();
        }
    }
    Ok(())
}

/// Base (leaf) variant name for one union member.
fn union_member_base_variant_name(
    codegen: &RustCodegen<'_>,
    member: TypeId,
    types: &TypeTable,
) -> String {
    // Callable modifiers are part of Faber's type identity even though Rust's
    // Fn carrier erases them. Keep distinct union wrappers and variants apart.
    if let Type::Func(sig) = crate::type_shape::type_from_id(member, types) {
        let carrier = sanitize_ident(&crate::types::type_to_rust(codegen, member, types));
        return format!(
            "{carrier}_c{}p{}r{}s{}a{}g{}",
            u8::from(sig.is_capturing),
            u8::from(sig.is_pure),
            u8::from(sig.is_readonly),
            u8::from(sig.is_static),
            u8::from(sig.is_async),
            u8::from(sig.is_generator)
        );
    }
    match types.get(member) {
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            sanitize_ident(codegen.resolve_def(*def_id))
        }
        Type::Primitive(prim) => match prim {
            Primitive::Ascii => "ascii".to_owned(),
            Primitive::String => "textus".to_owned(),
            Primitive::Int => "numerus".to_owned(),
            Primitive::Float => "fractus".to_owned(),
            Primitive::Bool => "bivalens".to_owned(),
            Primitive::None => "nihil".to_owned(),
            Primitive::Void => "vacuum".to_owned(),
            Primitive::Never => "numquam".to_owned(),
            Primitive::Json => "json".to_owned(),
            Primitive::Unknown => "ignotum".to_owned(),
            Primitive::Value => "valor".to_owned(),
            Primitive::Bytes => "octeti".to_owned(),
            Primitive::Regex => "regex".to_owned(),
            Primitive::Match => "match".to_owned(),
            Primitive::Instant => "instans".to_owned(),
            Primitive::Signed | Primitive::Unsigned | Primitive::Decimal => {
                prim.canonical_name().to_owned()
            }
        },
        _ => sanitize_ident(&crate::types::type_to_rust(codegen, member, types)),
    }
}

/// Module-qualified variant name used when two or more members of the same
/// union share a leaf base name.
fn union_member_qualified_variant_name(
    codegen: &RustCodegen<'_>,
    member: TypeId,
    types: &TypeTable,
    fallback: &str,
) -> String {
    let qualified = match types.get(member) {
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            sanitize_path(&codegen.rust_type_path_for_def(*def_id))
        }
        Type::Func(sig) => {
            let carrier = sanitize_path(&crate::types::type_to_rust(codegen, member, types));
            format!(
                "{carrier}_c{}p{}r{}s{}a{}g{}",
                u8::from(sig.is_capturing),
                u8::from(sig.is_pure),
                u8::from(sig.is_readonly),
                u8::from(sig.is_static),
                u8::from(sig.is_async),
                u8::from(sig.is_generator)
            )
        }
        _ => sanitize_path(&crate::types::type_to_rust(codegen, member, types)),
    };
    if qualified.is_empty() {
        fallback.to_owned()
    } else {
        qualified
    }
}

/// Variant names for every member of one canonical union, in member order.
///
/// Unique base names keep their existing spelling so unaffected unions and
/// wrappers do not churn. Any group of members sharing a base name is
/// disambiguated using each member's sanitized module-qualified Rust path;
/// if two distinct members still collide, a deterministic `_d<def_id>` or
/// `_m<index>` suffix breaks the remaining tie.
pub(crate) fn union_member_variant_names(
    codegen: &RustCodegen<'_>,
    members: &[TypeId],
    types: &TypeTable,
) -> Vec<String> {
    let base: Vec<String> = members
        .iter()
        .map(|member| union_member_base_variant_name(codegen, *member, types))
        .collect();
    let mut base_counts: FxHashMap<&str, usize> = FxHashMap::default();
    for name in &base {
        *base_counts.entry(name.as_str()).or_insert(0) += 1;
    }

    let mut names: Vec<String> = members
        .iter()
        .zip(&base)
        .map(|(member, short)| {
            if base_counts.get(short.as_str()).copied().unwrap_or(0) > 1 {
                union_member_qualified_variant_name(codegen, *member, types, short)
            } else {
                short.clone()
            }
        })
        .collect();

    let mut name_counts: FxHashMap<String, usize> = FxHashMap::default();
    for name in &names {
        *name_counts.entry(name.clone()).or_insert(0) += 1;
    }
    if name_counts.values().any(|count| *count > 1) {
        let mut seen: FxHashMap<String, usize> = FxHashMap::default();
        for (index, member) in members.iter().enumerate() {
            if name_counts.get(&names[index]).copied().unwrap_or(0) > 1 {
                let candidate = match types.get(*member) {
                    Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                        format!("{}_d{}", names[index], def_id.0)
                    }
                    _ => {
                        let occ = seen.entry(names[index].clone()).or_insert(0);
                        let suffix = *occ;
                        *occ += 1;
                        format!("{}_m{suffix}", names[index])
                    }
                };
                names[index] = candidate;
            }
        }
        let mut used: FxHashSet<String> = FxHashSet::default();
        for name in &mut names {
            if !used.insert(name.clone()) {
                let mut n = 1usize;
                loop {
                    let alt = format!("{name}_{n}");
                    if used.insert(alt.clone()) {
                        *name = alt;
                        break;
                    }
                    n += 1;
                }
            }
        }
    }

    names
}

/// Variant name for one canonical union member within `members`.
pub(crate) fn union_member_variant_name(
    codegen: &RustCodegen<'_>,
    members: &[TypeId],
    member: TypeId,
    types: &TypeTable,
) -> String {
    let index = members
        .iter()
        .position(|candidate| *candidate == member)
        .or_else(|| {
            members
                .iter()
                .position(|candidate| types.equals(*candidate, member))
        });
    if let Some(index) = index {
        let names = union_member_variant_names(codegen, members, types);
        return names[index].clone();
    }
    union_member_base_variant_name(codegen, member, types)
}

/// Payload type for one union member: primitives and sized nominals inline,
/// interfaces boxed (`Box<dyn Trait>` — the spec's wrapper shape).
pub(crate) fn union_member_payload_type(
    codegen: &RustCodegen<'_>,
    member: TypeId,
    types: &TypeTable,
) -> String {
    match types.get(member) {
        Type::Interface(_) => {
            format!(
                "Box<{}>",
                crate::types::type_to_rust(codegen, member, types)
            )
        }
        _ => crate::types::type_to_rust(codegen, member, types),
    }
}

/// Wrapper enum name from the canonical member set (BO-S-4 order is the
/// identity — stable for free).
pub(crate) fn union_wrapper_name(
    codegen: &RustCodegen<'_>,
    members: &[TypeId],
    types: &TypeTable,
) -> String {
    let mut name = String::from("__U");
    for variant in union_member_variant_names(codegen, members, types) {
        name.push('_');
        name.push_str(&variant);
    }
    name
}

/// Whether a union requires a sealed enum rather than dynamic `Valor` storage.
/// Function members need their typed callable carrier; primitive-only unions
/// keep the existing value boundary.
pub(crate) fn union_is_nominal(members: &[TypeId], types: &TypeTable) -> bool {
    members.iter().any(|member| {
        matches!(
            types.get(*member),
            Type::Struct(_) | Type::Enum(_) | Type::Interface(_)
        ) || crate::types::type_is_function_value(*member, types)
    })
}

/// Anonymous composed-trait name from the canonical member set.
pub(crate) fn anonymous_composed_trait_name(
    codegen: &RustCodegen<'_>,
    members: &[TypeId],
    types: &TypeTable,
) -> String {
    let mut name = String::from("__I");
    for member in members {
        name.push('_');
        match types.get(*member) {
            Type::Interface(def_id) | Type::Struct(def_id) => {
                name.push_str(&sanitize_ident(codegen.resolve_def(*def_id)));
            }
            _ => name.push_str(&sanitize_ident(&crate::types::type_to_rust(
                codegen, *member, types,
            ))),
        }
    }
    name
}
