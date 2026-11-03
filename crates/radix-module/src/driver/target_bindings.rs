//! Resolve caller-supplied route maps for WGSL graphics emission.
//!
//! `Config` carries already loaded maps; this module reads no manifest and performs no I/O.
//! Routes use the original import specifier and exported name, not a consumer's namespace alias.
//! Functions match provider runtime calls in lowered MIR; types and annotation contracts match
//! exports in the analyzed HIR/resolver. Each input must carry its matching interner and identity
//! namespace. The resulting call/type/stage tables stay local to that analyzed/lowered program.
//! The carrier exists independently of backend features; resolution helpers require `mir-wgsl`.
//!
//! The driver selects manifest-bound stages before its built-in graphics or compute routes.
//! Function and type maps serve the built-in graphics route; annotation maps select the separate
//! typed-parameter stage route. Filling one map does not imply that every route consumes it.
//!
//! Unmatched routes are ignored here rather than inventing bindings. A missing function binding
//! can therefore become a later emitter refusal. Function/type spellings are opaque; this layer
//! does not validate their target-language syntax. Annotation spellings are interpreted here:
//! only `vertex`/`fragment` function stages and `builtin(...)` field attributes are recognized.
//! Invalid matched annotation spellings or conflicting stages return text errors for the driver
//! to wrap as `wgsl_annotation_binding_invalid`. Field builtin names are retained without
//! validation, and later annotations overwrite earlier field bindings. The driver's
//! `generate_wgsl_text_output` owns route selection, downstream admission, and output.

use std::collections::BTreeMap;

/// Route-to-spelling maps handed to the compiler for one target.
///
/// `functions` keys a bound function call by `<import specifier>.<name>`
/// (for example `provider:module.name`); `types` keys a bound type by the same
/// route shape and is read by stage-parameter admission, not call resolution. `annotations`
/// maps imported contract routes to stage or field-attribute descriptions. Default construction
/// leaves all maps empty. Unmatched routes do not bind anything, and constructing this carrier
/// does not prove that spellings are valid or that a target backend is available. Route lookup is
/// exact string matching: this layer does not normalize specifiers, aliases, or whitespace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TargetBindings {
    /// Function route to target callee spelling; copied verbatim for matched provider calls.
    /// Empty means no provider calls are bound here, not that such calls are supported.
    pub functions: BTreeMap<String, String>,
    /// Exported nominal-type route to target spelling; unresolved routes are ignored.
    /// Empty supplies no bound imported types for stage-parameter admission.
    pub types: BTreeMap<String, String>,
    /// Imported annotation-contract route to a stage (`vertex` or `fragment`) or field
    /// attribute (`builtin(position)`, for example). The WGSL path interprets matched entries
    /// according to their use site: stages on top-level functions, builtins on struct fields.
    /// Unknown matched spellings fail there. Empty disables this source of stage/IO facts.
    pub annotations: BTreeMap<String, String>,
}

impl TargetBindings {
    /// True only when all three route maps are empty.
    /// Does not resolve routes or test whether any entry will match a program.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty() && self.types.is_empty() && self.annotations.is_empty()
    }
}

/// Build the bound-call table for the functions of one lowered program.
///
/// A provider runtime call arrives with `module = [import specifier, import
/// alias]` and the called name; its route is `<specifier>.<name>`. A same-module
/// `Call` callee has no library route and is never bound here. The interner must match the MIR.
/// Scans statements in every function, not just stage entries. An absent provider module path
/// or missing route is skipped; repeated keys replace the same table entry. No errors are
/// reported for unused routes or opaque spellings; emission decides whether missing calls fail.
/// Only statement-form provider runtime calls are visited, not ordinary calls or terminators.
/// Lookup ignores the import alias, but the output key retains the full provider module path so
/// distinct MIR call identities remain distinguishable after sharing a configured spelling.
///
/// # Panics
///
/// Panics if a visited provider specifier or callee symbol is outside `interner`. In-range symbols
/// from an unrelated interner cannot be detected.
#[cfg(feature = "mir-wgsl")]
#[must_use]
pub(super) fn wgsl_bound_call_table(
    bindings: &TargetBindings,
    program: &crate::mir::MirProgram,
    interner: &crate::lexer::Interner,
) -> crate::mir::WgslBoundCallTable {
    use crate::mir::{MirIntrinsic, MirRuntimeCall, MirStatementKind, WgslCalleeKey};

    let mut table = crate::mir::WgslBoundCallTable::new();
    if bindings.functions.is_empty() {
        return table;
    }
    let statements = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements);
    for statement in statements {
        let MirStatementKind::RuntimeCall {
            call: MirRuntimeCall { intrinsic: MirIntrinsic::Provider(provider), .. },
            ..
        } = &statement.kind
        else {
            continue;
        };
        let Some(specifier) = provider.module.first() else {
            continue;
        };
        let route = format!("{}.{}", interner.resolve(*specifier), interner.resolve(provider.name));
        if let Some(spelling) = bindings.functions.get(&route) {
            table.insert(
                WgslCalleeKey::Provider { module: provider.module.clone(), name: provider.name },
                spelling.clone(),
            );
        }
    }
    table
}

/// A bound type resolved to its identity: the opaque target spelling and the
/// name the library declared the type with.
#[cfg(feature = "mir-wgsl")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BoundType {
    /// Opaque target spelling, emitted verbatim by the leaf emitter.
    pub spelling: String,
    /// The type's exported name as the library declared it.
    pub type_name: String,
}

/// Imported nominal `DefId` to bound spelling/name in the analyzed module's identity namespace.
/// An absent entry means no matching type route, not an unknown semantic type.
#[cfg(feature = "mir-wgsl")]
pub(super) type BoundTypeTable = std::collections::HashMap<crate::hir::DefId, BoundType>;

/// Resolve `bindings.types` routes to the imported nominals' identities.
///
/// A route is `<import specifier>.<exported name>`. The import's namespace
/// (alias or name) is asked for its exported types; each export whose route
/// has a `types` entry is keyed by the export's `DefId`. A route naming no
/// export of any import in the unit binds nothing. HIR, resolver, and interner must be from
/// the same analysis. Multiple routes to one exported identity overwrite in traversal order;
/// export order within a namespace is unspecified, so conflicting aliases have no stable
/// precedence. This does not diagnose conflicting spellings or validate the target type syntax.
///
/// # Panics
///
/// Panics if a visited import-path or exported-member symbol is outside `interner`; arena
/// provenance itself is not checked.
#[cfg(feature = "mir-wgsl")]
#[must_use]
pub(super) fn wgsl_bound_type_table(
    bindings: &TargetBindings,
    hir: &crate::hir::HirModule,
    resolver: &crate::semantic::Resolver,
    interner: &crate::lexer::Interner,
) -> BoundTypeTable {
    let mut table = BoundTypeTable::new();
    if bindings.types.is_empty() {
        return table;
    }
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let specifier = interner.resolve(import.path);
        for import_item in &import.items {
            let namespace = import_item.alias.unwrap_or(import_item.name);
            for export in resolver.imported_file_type_exports(namespace) {
                let type_name = interner.resolve(export.member);
                let Some(spelling) = bindings.types.get(&format!("{specifier}.{type_name}")) else {
                    continue;
                };
                table.insert(
                    export.def_id,
                    BoundType { spelling: spelling.clone(), type_name: type_name.to_owned() },
                );
            }
        }
    }
    table
}

/// Stage and IO facts resolved from manifest-bound annotation contracts.
///
/// This table covers imported annotation contracts, not the separate built-in stage markers.
/// A function acquires a stage when its annotation's resolved contract route maps to `vertex`
/// or `fragment`. Struct-field contracts map to `builtin(<name>)`; the name is stored without
/// checking WGSL validity. An empty table means no matching annotations were found.
#[cfg(feature = "mir-wgsl")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct WgslStageBindings {
    /// Function item `DefId` to its manifest-bound stage.
    pub stages: std::collections::HashMap<crate::hir::DefId, crate::mir::MirKernelShaderStage>,
    /// `(struct DefId, field-name Symbol)` to the unwrapped builtin name, such as `position`.
    /// Keys use this analysis's interner; the last matched annotation for a field wins.
    pub builtin_fields: std::collections::HashMap<(crate::hir::DefId, crate::lexer::Symbol), String>,
}

/// Contract identity (`DefId` of the imported class) to its library route
/// `<import specifier>.<exported name>`, resolved the same way bound types are.
/// Using the resolved export identity prevents a same-spelled local annotation class from
/// acquiring an imported contract's target binding. Repeated identities use the last route;
/// export enumeration within a namespace is unspecified, so alias conflicts have no stable winner.
#[cfg(feature = "mir-wgsl")]
fn contract_routes(
    hir: &crate::hir::HirModule,
    resolver: &crate::semantic::Resolver,
    interner: &crate::lexer::Interner,
) -> std::collections::HashMap<crate::hir::DefId, String> {
    let mut routes = std::collections::HashMap::new();
    for item in &hir.items {
        let crate::hir::HirItemKind::Import(import) = &item.kind else {
            continue;
        };
        let specifier = interner.resolve(import.path);
        for import_item in &import.items {
            let namespace = import_item.alias.unwrap_or(import_item.name);
            for export in resolver.imported_file_type_exports(namespace) {
                routes.insert(export.def_id, format!("{specifier}.{}", interner.resolve(export.member)));
            }
        }
    }
    routes
}

/// Resolve imported annotation contracts on top-level functions and struct fields.
///
/// HIR/resolver/interner must belong to the same analysis. Annotations with no resolved
/// contract, no imported route, or no map entry are ignored. Duplicate identical stage
/// annotations are accepted; differing stages on one function are rejected. Field attributes
/// use last-wins replacement, and even an empty `builtin()` name is retained for the consumer.
///
/// # Errors
///
/// Returns text identifying an unknown matched function-stage spelling, differing stages on
/// one function, or a matched field spelling without the exact `builtin(...)` wrapper. The
/// partially built local table is discarded; the driver supplies diagnostic issue/context.
///
/// # Panics
///
/// Panics if an import or exported-member symbol visited during route construction is outside
/// `interner`. All semantic identities must already belong to the supplied HIR/resolver pair.
#[cfg(feature = "mir-wgsl")]
pub(super) fn wgsl_stage_bindings(
    bindings: &TargetBindings,
    hir: &crate::hir::HirModule,
    resolver: &crate::semantic::Resolver,
    interner: &crate::lexer::Interner,
) -> Result<WgslStageBindings, String> {
    let mut out = WgslStageBindings::default();
    if bindings.annotations.is_empty() {
        return Ok(out);
    }
    let routes = contract_routes(hir, resolver, interner);
    // A resolved contract without a configured route is ordinary annotation metadata, not a
    // malformed stage declaration. Only explicitly bound contracts select this path.
    let bound = |annotation: &crate::hir::HirAnnotation| -> Option<(String, String)> {
        let route = routes.get(&annotation.contract_id?)?.clone();
        let spelling = bindings.annotations.get(&route)?.clone();
        Some((route, spelling))
    };
    for item in &hir.items {
        match &item.kind {
            crate::hir::HirItemKind::Function(_) => {
                for annotation in &item.annotations {
                    let Some((route, spelling)) = bound(annotation) else {
                        continue;
                    };
                    let stage = match spelling.as_str() {
                        "vertex" => crate::mir::MirKernelShaderStage::Vertex,
                        "fragment" => crate::mir::MirKernelShaderStage::Fragment,
                        other => {
                            return Err(format!(
                                "annotation `{route}` is bound to `{other}`, which is not a function stage"
                            ));
                        }
                    };
                    if out
                        .stages
                        .insert(item.def_id, stage)
                        .is_some_and(|prior| prior != stage)
                    {
                        return Err(format!("conflicting stage annotations on one function (`{route}`)"));
                    }
                }
            }
            crate::hir::HirItemKind::Struct(strukt) => {
                for field in &strukt.fields {
                    for annotation in &field.annotations {
                        let Some((route, spelling)) = bound(annotation) else {
                            continue;
                        };
                        let Some(name) = spelling
                            .strip_prefix("builtin(")
                            .and_then(|rest| rest.strip_suffix(')'))
                        else {
                            return Err(format!(
                                "annotation `{route}` is bound to `{spelling}`, which is not a field attribute"
                            ));
                        };
                        out.builtin_fields
                            .insert((item.def_id, field.name), name.to_owned());
                    }
                }
            }
            _ => {}
        }
    }
    Ok(out)
}
