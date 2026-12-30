//! Type-arena admission for unbounded integers before target emission.
//!
//! `numerus<inf>` needs a carrier that cannot silently truncate it to a machine width. This gate
//! scans the complete analyzed `TypeTable`, not HIR reachability, for its `SizedNumeric` entry.
//! The local target list controls exemptions; it is not a test of compiled-in backend availability
//! or a capability query for MIR execution. Type construction owns arena validity.
//!
//! Callers receive `Ok(())` or a named `CodegenError`; the literal helper constructs the same
//! rejection for emitter fallback arms. Neither path mutates types, emits diagnostics directly,
//! performs I/O or launches tools. `radix-module` dispatch and individual emission adapters decide
//! when to apply the gate; actual integer representation belongs to the selected consumer.

use crate::CodegenError;
use crate::symbolic_int_gate::{TypeRoots, push_child_types};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{
    HirVisitor, walk_cape, walk_expr, walk_field, walk_function, walk_local, walk_pattern,
};
use radix_hir::{
    DefId, HirCatch, HirConst, HirEnum, HirExpression, HirExpressionKind, HirField, HirFunction,
    HirInterface, HirItemKind, HirLocal, HirModule, HirParam, HirPattern, HirStruct, HirTypeAlias,
    HirTypeParam, HirVariant,
};
use radix_lexer::Symbol;
use radix_target::Target;
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

const ISSUE: &str = "inf_target_unsupported";

/// Targets exempt from this arena scan: source/artifact preservation and selected carriers.
///
/// This is the gate's local allowlist, not a complete inventory of runtime representations.
/// Swift is admitted only with its explicit Magnus HIR gate.
/// Go is not exempt here, even though the runtime catalog contains Go `inf` rows.
fn target_admits_inf(target: Target) -> bool {
    matches!(
        target,
        Target::HirFaber
            | Target::HirFhir
            | Target::HirRust
            | Target::HirPython
            | Target::HirTypeScript
            | Target::HirSwift
            | Target::MirWasm
    )
}

/// Construct the unsupported-`inf` error for an emitter's beyond-`u64` literal fallback.
///
/// `target` is a caller-supplied display label, copied verbatim into the message and named
/// diagnostic argument. This function does not inspect a literal or check target support;
/// callers must already have decided to reject it. The issue is `inf_target_unsupported`,
/// shared with [`reject_unbounded_integer`].
#[must_use]
pub fn big_literal_unsupported(target: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "an integer literal beyond u64 needs the unbounded integer `inf`, which has no bignum \
             carrier on the {target} target yet"
        ),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("type", "inf"),
            DiagnosticArg::new("target", target),
        ],
    )
}

/// Reject any unbounded integer entry unless `target` is locally exempt.
///
/// Unused entries count. `Ok(())` means the target is exempt or no
/// `SizedNumeric(Primitive::Numerus, width)` has an unbounded width; it does not prove that
/// the target is available or that any particular integer operation is implemented.
///
/// # Errors
///
/// Returns a [`CodegenError`] (`inf_target_unsupported`) when the complete arena names an
/// unbounded integer and `target` is not on the local admission list. The diagnostic carries
/// `type = inf` and the canonical CLI target name as well as the issue.
pub fn reject_unbounded_integer(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    if target_admits_inf(target) {
        return Ok(());
    }
    reject_unbounded_integer_for_plugin_or_target(types, target.as_str(), None)
}

fn is_admitted_plugin(target: &str, plugin: &str) -> bool {
    (target == "rust" && plugin == "faber-emit-rust")
        || (matches!(target, "wasm" | "wasm-text") && plugin == "faber-emit-wasm")
        || (target == "isa" && plugin == "faber-emit-isa")
        || (target == "python" && plugin == "faber-emit-python")
}

/// Device-only external emitters whose emitted artifacts contain only kernels and their
/// transitive callees, never unrelated host functions from the same source module.
fn is_device_only_plugin(target: &str, plugin: &str) -> bool {
    (target == "cuda" && plugin == "faber-emit-cuda")
        || (matches!(target, "wgsl" | "wgsl-text") && plugin == "faber-emit-wgsl")
}

/// Reject unbounded integers for external emitters except admitted plugin routes.
///
/// # Errors
/// Returns a named unsupported-target error if the arena contains an unbounded integer.
pub fn reject_unbounded_integer_for_plugin(
    types: &TypeTable,
    target: &str,
    plugin: &str,
) -> Result<(), CodegenError> {
    if is_admitted_plugin(target, plugin) {
        return Ok(());
    }
    reject_unbounded_integer_for_plugin_or_target(types, target, Some(plugin))
}

/// Reject unbounded integers for external emitters, scoping device-only routes to kernels.
///
/// For device-only external emitters (`cuda`, `wgsl`), only `HirFunction::is_kernel` functions and
/// the functions, methods, constants, and nominal declarations transitively reachable from them in
/// `hir` are checked. All other non-admitted routes keep the whole-arena scan.
///
/// # Errors
/// Returns a named unsupported-target error (`inf_target_unsupported`) if an unbounded integer is
/// reachable from the device compilation unit (for device-only routes) or present anywhere in
/// `types` (for all other non-admitted routes).
pub fn reject_unbounded_integer_for_plugin_in_hir(
    hir: &radix_hir::HirModule,
    types: &TypeTable,
    target: &str,
    plugin: &str,
) -> Result<(), CodegenError> {
    if is_admitted_plugin(target, plugin) {
        return Ok(());
    }
    if is_device_only_plugin(target, plugin) {
        if device_unit_names_inf(hir, types) {
            return Err(unbounded_integer_error(target, Some(plugin)));
        }
        return Ok(());
    }
    reject_unbounded_integer_for_plugin_or_target(types, target, Some(plugin))
}

fn reject_unbounded_integer_for_plugin_or_target(
    types: &TypeTable,
    target: &str,
    plugin: Option<&str>,
) -> Result<(), CodegenError> {
    // Admission is by arena, not by use: a target that cannot carry `inf` is
    // refused even when no surviving expression mentions the type, so the scan
    // visits every index rather than walking HIR.
    let names_inf = (0..types.type_count()).any(|index| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        is_unbounded_int(types.get(ty))
    });
    if !names_inf {
        return Ok(());
    }
    Err(unbounded_integer_error(target, plugin))
}

fn is_unbounded_int(ty: &Type) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded())
}

fn unbounded_integer_error(target: &str, plugin: Option<&str>) -> CodegenError {
    let mut args = vec![
        DiagnosticArg::new("issue", ISSUE),
        DiagnosticArg::new("type", "inf"),
        DiagnosticArg::new("target", target),
    ];
    if let Some(plugin) = plugin {
        args.push(DiagnosticArg::new("plugin", plugin));
    }
    let message = format!(
        "the unbounded integer `inf` is not supported on the {target} target: \
         it has no bignum carrier there yet"
    );
    let message = match plugin {
        Some(plugin) => format!("{message} (inf_target_unsupported, plugin {plugin})"),
        None => message,
    };
    CodegenError::not_yet(message, args)
}

struct ModuleDeviceIndex<'a> {
    functions: HashMap<DefId, &'a HirFunction>,
    methods_by_def: HashMap<DefId, &'a HirFunction>,
    structs: HashMap<DefId, &'a HirStruct>,
    enums: HashMap<DefId, &'a HirEnum>,
    interfaces: HashMap<DefId, &'a HirInterface>,
    aliases: HashMap<DefId, &'a HirTypeAlias>,
    constants: HashMap<DefId, &'a HirConst>,
    variant_to_enum: HashMap<DefId, DefId>,
}

impl<'a> ModuleDeviceIndex<'a> {
    fn from_hir(hir: &'a HirModule) -> (Self, Vec<DefId>) {
        let mut index = Self {
            functions: HashMap::new(),
            methods_by_def: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            interfaces: HashMap::new(),
            aliases: HashMap::new(),
            constants: HashMap::new(),
            variant_to_enum: HashMap::new(),
        };
        let mut kernel_defs = Vec::new();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    index.functions.insert(item.def_id, func);
                    if func.is_kernel {
                        kernel_defs.push(item.def_id);
                    }
                }
                HirItemKind::Struct(strukt) => {
                    index.structs.insert(item.def_id, strukt);
                    for method in &strukt.methods {
                        index.methods_by_def.insert(method.def_id, &method.func);
                        if method.func.is_kernel {
                            kernel_defs.push(method.def_id);
                        }
                    }
                }
                HirItemKind::Enum(enum_item) => {
                    index.enums.insert(item.def_id, enum_item);
                    for variant in &enum_item.variants {
                        index.variant_to_enum.insert(variant.def_id, item.def_id);
                    }
                }
                HirItemKind::Interface(interface) => {
                    index.interfaces.insert(item.def_id, interface);
                }
                HirItemKind::TypeAlias(alias) => {
                    index.aliases.insert(item.def_id, alias);
                }
                HirItemKind::Constant(constant) => {
                    index.constants.insert(item.def_id, constant);
                }
                HirItemKind::Schema(_) | HirItemKind::Import(_) | HirItemKind::Space(_) => {}
            }
        }
        (index, kernel_defs)
    }
}

struct DeviceReachCollector<'a> {
    roots: &'a mut Vec<TypeId>,
    refs: &'a mut Vec<DefId>,
    method_calls: &'a mut Vec<(Option<TypeId>, Option<DefId>, Symbol)>,
}

impl DeviceReachCollector<'_> {
    fn type_roots(&mut self) -> TypeRoots<'_> {
        TypeRoots::new(self.roots)
    }
}

impl HirVisitor for DeviceReachCollector<'_> {
    fn visit_function(&mut self, function: &HirFunction) {
        self.type_roots().visit_function_signature(function);
        walk_function(self, function);
    }

    fn visit_type_param(&mut self, type_param: &HirTypeParam) {
        self.type_roots().visit_type_param(type_param);
    }

    fn visit_param(&mut self, param: &HirParam) {
        self.roots.push(param.ty);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    fn visit_field(&mut self, field: &HirField) {
        self.roots.push(field.ty);
        walk_field(self, field);
    }

    fn visit_variant(&mut self, variant: &HirVariant) {
        self.type_roots().visit_variant(variant);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.type_roots().push(local.ty);
        walk_local(self, local);
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        self.type_roots().push(cape.binding_ty);
        walk_cape(self, cape);
    }

    fn visit_pattern(&mut self, pattern: &HirPattern) {
        if let HirPattern::Variant(def_id, _) = pattern {
            self.refs.push(*def_id);
        }
        self.type_roots().visit_pattern_types(pattern);
        walk_pattern(self, pattern);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.type_roots().visit_expr_types(expr);
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.refs.push(*def_id),
            HirExpressionKind::Call(callee, _, _, err_conv) => {
                if let Some(def_id) = err_conv {
                    self.refs.push(*def_id);
                }
                if let HirExpressionKind::Field(base, member) = &callee.kind
                    && let HirExpressionKind::Path(owner) = &base.kind
                {
                    self.method_calls.push((base.ty, Some(*owner), *member));
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, err_conv) => {
                if let Some(def_id) = err_conv {
                    self.refs.push(*def_id);
                }
                let path_owner = match &receiver.kind {
                    HirExpressionKind::Path(def_id) => Some(*def_id),
                    _ => None,
                };
                self.method_calls.push((receiver.ty, path_owner, *method));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn collect_receiver_struct_defs(
    types: &TypeTable,
    ty: TypeId,
    seen: &mut HashSet<TypeId>,
    structs: &mut Vec<DefId>,
    is_open: &mut bool,
) {
    if (ty.0 as usize) >= types.type_count() || !seen.insert(ty) {
        return;
    }
    match types.get(ty) {
        Type::Struct(def_id) => structs.push(*def_id),
        Type::Ref(_, inner)
        | Type::Alias(_, inner)
        | Type::Option(inner)
        | Type::Applied(inner, _) => {
            collect_receiver_struct_defs(types, *inner, seen, structs, is_open);
        }
        Type::Union(members) | Type::Intersection(members) => {
            for member in members {
                collect_receiver_struct_defs(types, *member, seen, structs, is_open);
            }
        }
        Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) => *is_open = true,
        _ => {}
    }
}

fn device_unit_names_inf(hir: &HirModule, types: &TypeTable) -> bool {
    let (index, pending_defs) = ModuleDeviceIndex::from_hir(hir);
    if pending_defs.is_empty() {
        return false;
    }

    let mut visited_defs = HashSet::new();
    let mut visited_types = HashSet::new();
    let mut pending_defs = pending_defs;
    let mut pending_types = Vec::new();
    let mut method_calls = Vec::new();

    while !pending_defs.is_empty() || !pending_types.is_empty() || !method_calls.is_empty() {
        while let Some(def_id) = pending_defs.pop() {
            if !visited_defs.insert(def_id) {
                continue;
            }
            let mut collector = DeviceReachCollector {
                roots: &mut pending_types,
                refs: &mut pending_defs,
                method_calls: &mut method_calls,
            };
            if let Some(func) = index
                .functions
                .get(&def_id)
                .or_else(|| index.methods_by_def.get(&def_id))
            {
                collector.visit_function(func);
            } else if let Some(constant) = index.constants.get(&def_id) {
                collector.type_roots().push(constant.ty);
                collector.visit_expr(&constant.value);
            } else if let Some(strukt) = index.structs.get(&def_id) {
                // Only inspect fields, type parameters, and implemented contracts here.
                // Struct methods enter the unit only when reached by a call site.
                collector.type_roots().extend_contracts(&strukt.implements);
                for type_param in &strukt.type_params {
                    collector.visit_type_param(type_param);
                }
                for field in &strukt.fields {
                    collector.visit_field(field);
                }
            } else if let Some(enum_item) = index.enums.get(&def_id) {
                collector
                    .type_roots()
                    .extend_variant_fields(&enum_item.commune_fields);
                for type_param in &enum_item.type_params {
                    collector.visit_type_param(type_param);
                }
                for variant in &enum_item.variants {
                    collector.visit_variant(variant);
                }
            } else if let Some(interface) = index.interfaces.get(&def_id) {
                for type_param in &interface.type_params {
                    collector.visit_type_param(type_param);
                }
                for method in &interface.methods {
                    collector.type_roots().push(method.ret_ty);
                    collector.type_roots().push(method.err_ty);
                    for param in &method.params {
                        collector.visit_param(param);
                    }
                }
            } else if let Some(alias) = index.aliases.get(&def_id) {
                for type_param in &alias.type_params {
                    collector.visit_type_param(type_param);
                }
                collector.roots.push(alias.ty);
            } else if let Some(&enum_def) = index.variant_to_enum.get(&def_id) {
                pending_defs.push(enum_def);
            }
        }

        while let Some((receiver_ty, path_owner, method_name)) = method_calls.pop() {
            let mut matched = false;
            if let Some(owner) = path_owner
                && let Some(strukt) = index.structs.get(&owner)
            {
                matched = true;
                for method in &strukt.methods {
                    if method.func.name == method_name {
                        pending_defs.push(method.def_id);
                    }
                }
            }
            if !matched {
                if let Some(ty) = receiver_ty {
                    let mut seen_tys = HashSet::new();
                    let mut owner_defs = Vec::new();
                    let mut is_open = false;
                    collect_receiver_struct_defs(
                        types,
                        ty,
                        &mut seen_tys,
                        &mut owner_defs,
                        &mut is_open,
                    );
                    if is_open {
                        for strukt in index.structs.values() {
                            for method in &strukt.methods {
                                if method.func.name == method_name {
                                    pending_defs.push(method.def_id);
                                }
                            }
                        }
                    } else {
                        for owner in owner_defs {
                            if let Some(strukt) = index.structs.get(&owner) {
                                for method in &strukt.methods {
                                    if method.func.name == method_name {
                                        pending_defs.push(method.def_id);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for strukt in index.structs.values() {
                        for method in &strukt.methods {
                            if method.func.name == method_name {
                                pending_defs.push(method.def_id);
                            }
                        }
                    }
                }
            }
        }

        while let Some(ty_id) = pending_types.pop() {
            if (ty_id.0 as usize) >= types.type_count() || !visited_types.insert(ty_id) {
                continue;
            }
            let ty = types.get(ty_id);
            if is_unbounded_int(ty) {
                return true;
            }
            match ty {
                Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                    pending_defs.push(*def_id);
                }
                _ => push_child_types(ty, &mut pending_types),
            }
        }
    }

    false
}

/// Reject a rational type for an emitter route unless it explicitly supports it.
///
/// # Errors
/// Returns a named refusal if the type arena contains rational and the route is not admitted.
pub fn reject_rational_route(
    types: &TypeTable,
    route: &str,
    admitted: bool,
) -> Result<(), CodegenError> {
    if admitted
        || !(0..types.type_count()).any(|index| {
            #[expect(clippy::cast_possible_truncation, reason = "TypeId is bounded by u32")]
            let ty = TypeId(index as u32);
            matches!(types.get(ty), Type::Rational)
        })
    {
        return Ok(());
    }
    Err(rational_target_unsupported(route))
}

/// Reject rational reachable from a module's emitted type roots.
///
/// # Errors
/// Returns the route-named refusal when the HIR mentions rational.
pub fn reject_rational_in_hir(
    hir: &radix_hir::HirModule,
    types: &TypeTable,
    route: &str,
) -> Result<(), CodegenError> {
    if crate::symbolic_int_gate::types_in_hir(hir, types, |ty| {
        matches!(ty, Type::Rational).then_some(())
    })
    .is_some()
    {
        Err(rational_target_unsupported(route))
    } else {
        Ok(())
    }
}

/// Construct the named refusal for a route known to carry rational.
#[must_use]
pub fn rational_target_unsupported(route: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("rational is not supported on the {route} target"),
        vec![
            DiagnosticArg::new("issue", "rational_type_target_unsupported"),
            DiagnosticArg::new("type", "rational"),
            DiagnosticArg::new("target", route),
        ],
    )
}

/// Whether a registered route explicitly supports rational types.
#[must_use]
pub fn target_admits_rational(target: Target) -> bool {
    matches!(target, Target::HirFhir | Target::HirFaber)
}

/// Preflight a target against the rational type arena.
///
/// # Errors
/// Returns a named refusal when the target does not support rational.
pub fn reject_rational_type(types: &TypeTable, target: Target) -> Result<(), CodegenError> {
    reject_rational_route(types, target.as_str(), target_admits_rational(target))
}

#[cfg(test)]
#[path = "unbounded_gate_test.rs"]
mod tests;
