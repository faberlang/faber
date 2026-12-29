//! Transplant imported `spatium` method bodies and enclosing space type parameters
//! into each caller's HIR, type, and interner namespaces before package MIR lowering.
//!
//! Portable `FileInterface` snapshots intentionally omit executable method bodies, so
//! package MIR lowering carries each imported method body from its defining module
//! (sibling unit or cached library) using `SpaceMethodSpec::origin`.

use super::*;
use radix_mir_lower::lower::ImportedSpaceMethod;
use radix_module::file_interface::InterfaceLibraryIdentity;
use radix_module::hir::{
    HirArrayElement, HirBlock, HirCallArg, HirConversionTarget, HirNonNullKind, HirObjectKey,
    HirOptionalChainKind, HirSpaceDecl, HirSpaceMethod, HirStoreSite, HirTypeParam,
    HirTypeParamConstraint, HirTypeParamDomain,
};
use radix_types::space::{SpaceDomainSpec, SpaceMemberOrigin};

pub(super) type ImportedSpaceMethods = std::sync::Arc<HashMap<DefId, ImportedSpaceMethod>>;

/// Portable identity of a defining space declaration `(provider, package, module_path, space)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SpaceOriginKey {
    provider: String,
    package: Option<String>,
    module_path: Vec<String>,
    space: String,
}

impl SpaceOriginKey {
    fn from_member(origin: &SpaceMemberOrigin) -> Self {
        Self {
            provider: origin.provider.clone(),
            package: origin.package.clone(),
            module_path: origin.module_path.clone(),
            space: origin.space.clone(),
        }
    }

    fn matches_identity(&self, identity: &InterfaceLibraryIdentity) -> bool {
        identity.provider == self.provider
            && identity.package == self.package
            && identity.module_path == self.module_path
    }
}

struct OwnedSpaceSource {
    interner: Interner,
    types: TypeTable,
    resolver: Resolver,
    interface: FileInterface,
    space: HirSpaceDecl,
}

/// Collect transplanted imported space methods for one caller unit.
///
/// Walks `caller.types.space_domains()` in ascending `DefId` order so type and symbol
/// allocation into `caller` stays deterministic across runs.
pub(super) fn imported_space_methods_for_caller<'a>(
    caller_path: &Path,
    caller: &mut AnalyzedModule,
    others: impl IntoIterator<Item = &'a AnalyzedProgramNode>,
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
    next_synthetic: &mut u32,
) -> Result<ImportedSpaceMethods, Vec<Diagnostic>> {
    let local_method_defs: HashSet<DefId> = caller
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Space(space) => Some(space.methods.iter().map(|method| method.def_id)),
            _ => None,
        })
        .flatten()
        .collect();

    let mut domains: Vec<(DefId, SpaceDomainSpec)> = caller
        .types
        .space_domains()
        .map(|(def_id, spec)| (def_id, spec.clone()))
        .collect();
    let has_imported_methods = domains.iter().any(|(_, domain)| {
        domain
            .methods
            .iter()
            .any(|method| !local_method_defs.contains(&method.def_id))
    });
    if !has_imported_methods {
        return Ok(ImportedSpaceMethods::default());
    }
    domains.sort_by_key(|(def_id, _)| def_id.0);

    let others: Vec<&AnalyzedProgramNode> = others.into_iter().collect();
    let mut imported = HashMap::new();
    let mut diagnostics = Vec::new();
    let empty_shared_nominals = HashMap::new();
    let empty_shared_variants = HashMap::new();
    let empty_def_remap = HashMap::new();
    let empty_source_names = HashMap::new();

    for (_, domain) in &domains {
        // Group imported methods of this domain by their defining space so sibling
        // intra-space calls share the exact same remapped size-parameter DefIds.
        let mut grouped: BTreeMap<SpaceOriginKey, Vec<usize>> = BTreeMap::new();
        for (method_idx, method_spec) in domain.methods.iter().enumerate() {
            if local_method_defs.contains(&method_spec.def_id)
                || imported.contains_key(&method_spec.def_id)
            {
                continue;
            }
            let Some(origin) = &method_spec.origin else {
                diagnostics.push(mir_issue_diag(
                    caller_path,
                    "package_mir_imported_space_method_unsupported",
                    format!(
                        "package MIR could not locate defining space for imported point method `{}`",
                        caller.interner.resolve(method_spec.name)
                    ),
                ));
                continue;
            };
            grouped
                .entry(SpaceOriginKey::from_member(origin))
                .or_default()
                .push(method_idx);
        }

        for (origin_key, method_indices) in grouped {
            let Some(source) =
                find_defining_space(&origin_key, &others, links, library_resolver, library_cache)
            else {
                diagnostics.push(mir_issue_diag(
                    caller_path,
                    "package_mir_imported_space_method_unsupported",
                    format!(
                        "package MIR could not find defining space `{}` for imported point methods",
                        origin_key.space
                    ),
                ));
                continue;
            };

            let source_exports = exported_nominal_names(&source.interface);
            let nominal_map = match build_nominal_remap(
                &source.types,
                &source.interner,
                &source.resolver,
                source.interface.identity.as_ref(),
                &source_exports,
                &HashSet::new(),
                caller,
                &empty_shared_nominals,
            ) {
                Ok(map) => map,
                Err(message) => {
                    diagnostics.push(mir_issue_diag(
                        caller_path,
                        "package_mir_imported_space_method_unsupported",
                        message,
                    ));
                    continue;
                }
            };
            let variant_map = build_variant_remap(
                &source.interner,
                &source.resolver,
                source.interface.identity.as_ref(),
                &source_exports,
                caller,
                &empty_shared_nominals,
                &empty_shared_variants,
            )
            .map(|remaps| remaps.variants)
            .unwrap_or_default();

            let param_symbols =
                super::intern_param_symbols(&source.types, &source.interner, &mut caller.interner);
            let record_field_symbols = super::intern_record_field_symbols(
                &source.types,
                &source.interner,
                &mut caller.interner,
            );
            let unmapped_space_refinement = std::cell::Cell::new(false);
            let nominal = NominalImportContext {
                nominal_map: &nominal_map,
                def_remap: &empty_def_remap,
                source_names: &empty_source_names,
                shared_nominals: &empty_shared_nominals,
                param_symbols: &param_symbols,
                record_field_symbols: &record_field_symbols,
                space_refinement_spans: None,
                unmapped_space_refinement: &unmapped_space_refinement,
            };

            let mut def_remap: HashMap<DefId, DefId> = variant_map;
            for src_axis in &source.space.axes {
                let src_axis_name = source.interner.resolve(src_axis.name);
                if let Some(dst_axis) = domain.axes.iter().find(|axis| {
                    axis.origin.as_ref().is_some_and(|origin| {
                        SpaceOriginKey::from_member(origin) == origin_key
                            && origin.member == src_axis_name
                    })
                }) {
                    def_remap.insert(src_axis.def_id, dst_axis.def_id);
                } else if let Some(dst_axis) = domain.axes.iter().find(|axis| {
                    axis.order == src_axis.order
                        && caller.interner.resolve(axis.name) == src_axis_name
                }) {
                    def_remap.insert(src_axis.def_id, dst_axis.def_id);
                }
            }
            for (src_order, src_method) in source.space.methods.iter().enumerate() {
                let src_method_name = source.interner.resolve(src_method.name);
                if let Some(dst_method) = domain.methods.iter().find(|method| {
                    method.origin.as_ref().is_some_and(|origin| {
                        SpaceOriginKey::from_member(origin) == origin_key
                            && origin.member == src_method_name
                    })
                }) {
                    def_remap.insert(src_method.def_id, dst_method.def_id);
                } else if let Some(dst_method) = domain.methods.iter().find(|method| {
                    usize::try_from(method.order).ok() == Some(src_order)
                        && caller.interner.resolve(method.name) == src_method_name
                }) {
                    def_remap.insert(src_method.def_id, dst_method.def_id);
                }
            }

            let mut imported_types = HashMap::new();
            let mut transplanted_params = Vec::with_capacity(source.space.type_params.len());
            for src_param in &source.space.type_params {
                let dst_def = DefId(*next_synthetic);
                *next_synthetic = next_synthetic.checked_add(1).ok_or_else(|| {
                    vec![mir_issue_diag(
                        caller_path,
                        "package_mir_synthetic_def_overflow",
                        "package MIR synthetic definition id overflow while transplanting space parameters",
                    )]
                })?;
                def_remap.insert(src_param.def_id, dst_def);
                transplanted_params.push(transplant_type_param(
                    src_param,
                    dst_def,
                    &source.interner,
                    &source.types,
                    &mut caller.interner,
                    &mut caller.types,
                    &mut imported_types,
                    Some(&nominal),
                ));
            }
            if unmapped_space_refinement.replace(false) {
                imported_types.clear();
                diagnostics.push(mir_issue_diag(
                    caller_path,
                    "package_mir_imported_space_method_unsupported",
                    "imported space method contains a refined point without a checked refinement mapping"
                        .to_owned(),
                ));
                continue;
            }

            for method_idx in method_indices {
                let method_spec = &domain.methods[method_idx];
                let Some(origin) = &method_spec.origin else {
                    continue;
                };
                let Some(src_method) = source
                    .space
                    .methods
                    .iter()
                    .find(|method| source.interner.resolve(method.name) == origin.member)
                else {
                    diagnostics.push(mir_issue_diag(
                        caller_path,
                        "package_mir_imported_space_method_unsupported",
                        format!(
                            "package MIR could not find method `{}` on defining space `{}`",
                            origin.member, origin.space
                        ),
                    ));
                    continue;
                };

                let body = match transplant_space_method_expr(
                    &src_method.body,
                    &source.interner,
                    &source.types,
                    &source.resolver,
                    &mut caller.interner,
                    &mut caller.types,
                    &caller.resolver,
                    &mut imported_types,
                    Some(&nominal),
                    &def_remap,
                ) {
                    Ok(body) => body,
                    Err(message) => {
                        diagnostics.push(mir_issue_diag(
                            caller_path,
                            "package_mir_imported_space_method_unsupported",
                            message,
                        ));
                        continue;
                    }
                };
                if unmapped_space_refinement.replace(false) {
                    imported_types.clear();
                    diagnostics.push(mir_issue_diag(
                        caller_path,
                        "package_mir_imported_space_method_unsupported",
                        "imported space method contains a refined point without a checked refinement mapping"
                            .to_owned(),
                    ));
                    continue;
                }
                let method = HirSpaceMethod {
                    def_id: method_spec.def_id,
                    name: remap_symbol(src_method.name, &source.interner, &mut caller.interner),
                    ret_ty: method_spec.return_ty,
                    body,
                    annotations: Vec::new(),
                    span: src_method.span,
                    axis_deps: method_spec.axis_deps.clone(),
                };
                imported.insert(
                    method_spec.def_id,
                    ImportedSpaceMethod {
                        method,
                        type_params: transplanted_params.clone(),
                    },
                );
            }
        }
    }

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    Ok(std::sync::Arc::new(imported))
}

fn find_defining_space(
    origin_key: &SpaceOriginKey,
    others: &[&AnalyzedProgramNode],
    links: &PackageMirLinks,
    library_resolver: &LibraryResolver,
    library_cache: &mut LibraryInterfaceCache,
) -> Option<OwnedSpaceSource> {
    for unit in others {
        if unit
            .file_interface
            .identity
            .as_ref()
            .is_some_and(|identity| origin_key.matches_identity(identity))
            && let Some(space) = find_space_in_analysis(&unit.analysis, &origin_key.space)
        {
            return Some(OwnedSpaceSource {
                interner: unit.analysis.interner.clone(),
                types: unit.analysis.types.clone(),
                resolver: unit.analysis.resolver.clone(),
                interface: unit.file_interface.clone(),
                space,
            });
        }
    }

    for library in &links.libraries {
        let Ok(interface) =
            library_cached_file_interface(&library.import, library_resolver, library_cache)
        else {
            continue;
        };
        if !interface
            .identity
            .as_ref()
            .is_some_and(|identity| origin_key.matches_identity(identity))
        {
            continue;
        }
        let Ok(analysis) =
            library_cached_analysis(&library.import, library_resolver, library_cache)
        else {
            continue;
        };
        if let Some(space) = find_space_in_analysis(analysis, &origin_key.space) {
            return Some(OwnedSpaceSource {
                interner: analysis.interner.clone(),
                types: analysis.types.clone(),
                resolver: analysis.resolver.clone(),
                interface,
                space,
            });
        }
    }

    None
}

fn find_space_in_analysis(analysis: &AnalyzedModule, space_name: &str) -> Option<HirSpaceDecl> {
    analysis.hir.items.iter().find_map(|item| match &item.kind {
        HirItemKind::Space(space)
            if space.derived.is_none() && analysis.interner.resolve(space.name) == space_name =>
        {
            Some(space.clone())
        }
        _ => None,
    })
}

#[allow(clippy::too_many_arguments)]
fn transplant_type_param(
    param: &HirTypeParam,
    dst_def: DefId,
    source_interner: &Interner,
    source_types: &TypeTable,
    entry_interner: &mut Interner,
    entry_types: &mut TypeTable,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
) -> HirTypeParam {
    let constraint = match &param.constraint {
        HirTypeParamConstraint::Any => HirTypeParamConstraint::Any,
        HirTypeParamConstraint::OneOf(types) => HirTypeParamConstraint::OneOf(
            types
                .iter()
                .map(|ty| {
                    import_semantic_type_with_nominal(
                        source_types,
                        entry_types,
                        *ty,
                        imported,
                        nominal,
                    )
                })
                .collect(),
        ),
        HirTypeParamConstraint::Implements(_) => HirTypeParamConstraint::Any,
        HirTypeParamConstraint::Float => HirTypeParamConstraint::Float,
        HirTypeParamConstraint::Signed => HirTypeParamConstraint::Signed,
        HirTypeParamConstraint::Unsigned => HirTypeParamConstraint::Unsigned,
        HirTypeParamConstraint::Bits => HirTypeParamConstraint::Bits,
        HirTypeParamConstraint::Word => HirTypeParamConstraint::Word,
        HirTypeParamConstraint::Page => HirTypeParamConstraint::Page,
        HirTypeParamConstraint::Decimal => HirTypeParamConstraint::Decimal,
    };
    let domain = param.domain.as_ref().map(|domain| match domain {
        HirTypeParamDomain::Named { enum_name, members } => HirTypeParamDomain::Named {
            enum_name: remap_symbol(*enum_name, source_interner, entry_interner),
            members: members
                .iter()
                .map(|member| remap_symbol(*member, source_interner, entry_interner))
                .collect(),
        },
        HirTypeParamDomain::Members(members) => HirTypeParamDomain::Members(
            members
                .iter()
                .map(|member| remap_symbol(*member, source_interner, entry_interner))
                .collect(),
        ),
    });
    HirTypeParam {
        def_id: dst_def,
        kind: param.kind,
        name: remap_symbol(param.name, source_interner, entry_interner),
        span: param.span,
        constraint,
        default: None,
        domain,
    }
}

#[allow(clippy::too_many_arguments)]
fn transplant_space_method_block(
    block: &HirBlock,
    source_interner: &Interner,
    source_types: &TypeTable,
    source_resolver: &Resolver,
    entry_interner: &mut Interner,
    entry_types: &mut TypeTable,
    entry_resolver: &Resolver,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
    def_remap: &HashMap<DefId, DefId>,
) -> Result<HirBlock, String> {
    if !block.statements.is_empty() || block.breakable.is_some() {
        return Err(
            "package MIR cannot transplant a space method block containing statements or breakable flow"
                .to_string(),
        );
    }
    let expr = block
        .expr
        .as_deref()
        .map(|tail| {
            transplant_space_method_expr(
                tail,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )
            .map(Box::new)
        })
        .transpose()?;
    Ok(HirBlock::simple(Vec::new(), expr, block.span))
}

#[allow(clippy::too_many_arguments)]
fn transplant_space_method_expr(
    expr: &HirExpression,
    source_interner: &Interner,
    source_types: &TypeTable,
    source_resolver: &Resolver,
    entry_interner: &mut Interner,
    entry_types: &mut TypeTable,
    entry_resolver: &Resolver,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
    def_remap: &HashMap<DefId, DefId>,
) -> Result<HirExpression, String> {
    let ty = expr.ty.map(|ty| {
        import_semantic_type_with_nominal(source_types, entry_types, ty, imported, nominal)
    });
    let kind = match &expr.kind {
        HirExpressionKind::Literal(literal) => {
            HirExpressionKind::Literal(transplant_literal(literal, source_interner, entry_interner))
        }
        HirExpressionKind::Empty => HirExpressionKind::Empty,
        HirExpressionKind::Path(def_id) => {
            if let Some(&mapped) = def_remap.get(def_id) {
                HirExpressionKind::Path(mapped)
            } else if let Some(marker) = source_resolver.width_marker(*def_id)
                && let Some(symbol) = source_resolver.get_symbol(*def_id)
                && let Some(dst_name) = entry_interner.lookup(source_interner.resolve(symbol.name))
                && let Some(dst_def) = entry_resolver
                    .lookup_type(dst_name)
                    .or_else(|| entry_resolver.lookup(dst_name))
                    .filter(|&dst| entry_resolver.width_marker(dst) == Some(marker))
            {
                HirExpressionKind::Path(dst_def)
            } else {
                return Err(
                    "package MIR cannot transplant space method Path reference without a mapped axis, size parameter, sibling method, or variant"
                        .to_string(),
                );
            }
        }
        HirExpressionKind::Unary(op, inner) => HirExpressionKind::Unary(
            *op,
            Box::new(transplant_space_method_expr(
                inner,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
        ),
        HirExpressionKind::Binary(op, lhs, rhs) => HirExpressionKind::Binary(
            *op,
            Box::new(transplant_space_method_expr(
                lhs,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            Box::new(transplant_space_method_expr(
                rhs,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
        ),
        HirExpressionKind::Range {
            start,
            end,
            step,
            implied_start,
            descending,
            kind,
            step_fact,
        } => HirExpressionKind::Range {
            start: Box::new(transplant_space_method_expr(
                start,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            end: Box::new(transplant_space_method_expr(
                end,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            step: step
                .as_deref()
                .map(|step| {
                    transplant_space_method_expr(
                        step,
                        source_interner,
                        source_types,
                        source_resolver,
                        entry_interner,
                        entry_types,
                        entry_resolver,
                        imported,
                        nominal,
                        def_remap,
                    )
                    .map(Box::new)
                })
                .transpose()?,
            implied_start: *implied_start,
            descending: *descending,
            kind: *kind,
            step_fact: *step_fact,
        },
        HirExpressionKind::Call(callee, type_args, args, conversion) => {
            if conversion.is_some() {
                return Err(
                    "package MIR cannot transplant a space method call carrying a conversion route"
                        .to_string(),
                );
            }
            let callee = Box::new(transplant_space_method_expr(
                callee,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?);
            let type_args = type_args
                .iter()
                .map(|ty| {
                    import_semantic_type_with_nominal(
                        source_types,
                        entry_types,
                        *ty,
                        imported,
                        nominal,
                    )
                })
                .collect();
            let mut transplanted_args = Vec::with_capacity(args.len());
            for arg in args {
                transplanted_args.push(HirCallArg {
                    name: arg
                        .name
                        .map(|name| remap_symbol(name, source_interner, entry_interner)),
                    spread: arg.spread,
                    marker: arg.marker,
                    expr: transplant_space_method_expr(
                        &arg.expr,
                        source_interner,
                        source_types,
                        source_resolver,
                        entry_interner,
                        entry_types,
                        entry_resolver,
                        imported,
                        nominal,
                        def_remap,
                    )?,
                    span: arg.span,
                });
            }
            HirExpressionKind::Call(callee, type_args, transplanted_args, None)
        }
        HirExpressionKind::Field(object, field) => HirExpressionKind::Field(
            Box::new(transplant_space_method_expr(
                object,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            remap_symbol(*field, source_interner, entry_interner),
        ),
        HirExpressionKind::Index(object, index) => HirExpressionKind::Index(
            Box::new(transplant_space_method_expr(
                object,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            Box::new(transplant_space_method_expr(
                index,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
        ),
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            if then_catch.is_some() {
                return Err(
                    "package MIR cannot transplant a space method conditional with a catch arm"
                        .to_string(),
                );
            }
            HirExpressionKind::If {
                cond: Box::new(transplant_space_method_expr(
                    cond,
                    source_interner,
                    source_types,
                    source_resolver,
                    entry_interner,
                    entry_types,
                    entry_resolver,
                    imported,
                    nominal,
                    def_remap,
                )?),
                then_block: transplant_space_method_block(
                    then_block,
                    source_interner,
                    source_types,
                    source_resolver,
                    entry_interner,
                    entry_types,
                    entry_resolver,
                    imported,
                    nominal,
                    def_remap,
                )?,
                then_catch: None,
                else_block: else_block
                    .as_ref()
                    .map(|else_blk| {
                        transplant_space_method_block(
                            else_blk,
                            source_interner,
                            source_types,
                            source_resolver,
                            entry_interner,
                            entry_types,
                            entry_resolver,
                            imported,
                            nominal,
                            def_remap,
                        )
                    })
                    .transpose()?,
            }
        }
        HirExpressionKind::Block(block) => HirExpressionKind::Block(transplant_space_method_block(
            block,
            source_interner,
            source_types,
            source_resolver,
            entry_interner,
            entry_types,
            entry_resolver,
            imported,
            nominal,
            def_remap,
        )?),
        HirExpressionKind::Conversion {
            route,
            source,
            target,
            params,
            recovery,
            implicit,
        } => {
            if route.is_some() {
                return Err(
                    "package MIR cannot transplant a space method conversion with an explicit route"
                        .to_string(),
                );
            }
            let source = Box::new(transplant_space_method_expr(
                source,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?);
            let HirConversionTarget::Type(ty) = target;
            let target = HirConversionTarget::Type(import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *ty,
                imported,
                nominal,
            ));
            let params = params
                .iter()
                .map(|param| remap_symbol(*param, source_interner, entry_interner))
                .collect();
            let recovery = recovery
                .as_deref()
                .map(|recovery| {
                    transplant_space_method_expr(
                        recovery,
                        source_interner,
                        source_types,
                        source_resolver,
                        entry_interner,
                        entry_types,
                        entry_resolver,
                        imported,
                        nominal,
                        def_remap,
                    )
                    .map(Box::new)
                })
                .transpose()?;
            let implicit = implicit.clone().map(|site| HirStoreSite {
                slot: site
                    .slot
                    .map(|slot| remap_symbol(slot, source_interner, entry_interner)),
                ..site
            });
            HirExpressionKind::Conversion {
                route: None,
                source,
                target,
                params,
                recovery,
                implicit,
            }
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            let source = Box::new(transplant_space_method_expr(
                source,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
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
                            HirObjectKey::Ident(symbol) => HirObjectKey::Ident(remap_symbol(
                                *symbol,
                                source_interner,
                                entry_interner,
                            )),
                            HirObjectKey::String(symbol) => HirObjectKey::String(
                                remap_payload_symbol(*symbol, source_interner, entry_interner),
                            ),
                            HirObjectKey::Computed(expr) => {
                                HirObjectKey::Computed(transplant_space_method_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    source_resolver,
                                    entry_interner,
                                    entry_types,
                                    entry_resolver,
                                    imported,
                                    nominal,
                                    def_remap,
                                )?)
                            }
                            HirObjectKey::Spread(expr) => {
                                HirObjectKey::Spread(transplant_space_method_expr(
                                    expr,
                                    source_interner,
                                    source_types,
                                    source_resolver,
                                    entry_interner,
                                    entry_types,
                                    entry_resolver,
                                    imported,
                                    nominal,
                                    def_remap,
                                )?)
                            }
                        };
                        let value = field
                            .value
                            .as_ref()
                            .map(|value| {
                                transplant_space_method_expr(
                                    value,
                                    source_interner,
                                    source_types,
                                    source_resolver,
                                    entry_interner,
                                    entry_types,
                                    entry_resolver,
                                    imported,
                                    nominal,
                                    def_remap,
                                )
                            })
                            .transpose()?;
                        transplanted.push(HirObjectField { key, value });
                    }
                    Some(transplanted)
                }
                None => None,
            };
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            }
        }
        HirExpressionKind::Widen { operand, from, to } => HirExpressionKind::Widen {
            operand: Box::new(transplant_space_method_expr(
                operand,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            from: import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *from,
                imported,
                nominal,
            ),
            to: import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *to,
                imported,
                nominal,
            ),
        },
        HirExpressionKind::TypeCheck { positive, expr, ty } => HirExpressionKind::TypeCheck {
            positive: *positive,
            expr: Box::new(transplant_space_method_expr(
                expr,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
            ty: import_semantic_type_with_nominal(
                source_types,
                entry_types,
                *ty,
                imported,
                nominal,
            ),
        },
        HirExpressionKind::OptionalChain(operand, chain) => {
            let operand = Box::new(transplant_space_method_expr(
                operand,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?);
            let chain =
                match chain {
                    HirOptionalChainKind::Member(member) => HirOptionalChainKind::Member(
                        remap_symbol(*member, source_interner, entry_interner),
                    ),
                    HirOptionalChainKind::Index(index) => {
                        HirOptionalChainKind::Index(Box::new(transplant_space_method_expr(
                            index,
                            source_interner,
                            source_types,
                            source_resolver,
                            entry_interner,
                            entry_types,
                            entry_resolver,
                            imported,
                            nominal,
                            def_remap,
                        )?))
                    }
                    HirOptionalChainKind::Call(_) => {
                        return Err(
                            "package MIR cannot transplant a space method optional call chain"
                                .to_string(),
                        );
                    }
                };
            HirExpressionKind::OptionalChain(operand, chain)
        }
        HirExpressionKind::NonNull(operand, non_null) => {
            let operand = Box::new(transplant_space_method_expr(
                operand,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?);
            let non_null = match non_null {
                HirNonNullKind::Value => HirNonNullKind::Value,
                HirNonNullKind::Member(member) => {
                    HirNonNullKind::Member(remap_symbol(*member, source_interner, entry_interner))
                }
                HirNonNullKind::Index(index) => {
                    HirNonNullKind::Index(Box::new(transplant_space_method_expr(
                        index,
                        source_interner,
                        source_types,
                        source_resolver,
                        entry_interner,
                        entry_types,
                        entry_resolver,
                        imported,
                        nominal,
                        def_remap,
                    )?))
                }
                HirNonNullKind::Call(_) => {
                    return Err(
                        "package MIR cannot transplant a space method non-null call".to_string()
                    );
                }
            };
            HirExpressionKind::NonNull(operand, non_null)
        }
        HirExpressionKind::Deref(inner) => {
            HirExpressionKind::Deref(Box::new(transplant_space_method_expr(
                inner,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?))
        }
        HirExpressionKind::Ref(kind, inner) => HirExpressionKind::Ref(
            *kind,
            Box::new(transplant_space_method_expr(
                inner,
                source_interner,
                source_types,
                source_resolver,
                entry_interner,
                entry_types,
                entry_resolver,
                imported,
                nominal,
                def_remap,
            )?),
        ),
        HirExpressionKind::Tuple(items, type_args) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_space_method_expr(
                    item,
                    source_interner,
                    source_types,
                    source_resolver,
                    entry_interner,
                    entry_types,
                    entry_resolver,
                    imported,
                    nominal,
                    def_remap,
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
        HirExpressionKind::Array(elements) => {
            let mut transplanted = Vec::with_capacity(elements.len());
            for element in elements {
                transplanted.push(match element {
                    HirArrayElement::Expr(element) => {
                        HirArrayElement::Expr(transplant_space_method_expr(
                            element,
                            source_interner,
                            source_types,
                            source_resolver,
                            entry_interner,
                            entry_types,
                            entry_resolver,
                            imported,
                            nominal,
                            def_remap,
                        )?)
                    }
                    HirArrayElement::Spread(element) => {
                        HirArrayElement::Spread(transplant_space_method_expr(
                            element,
                            source_interner,
                            source_types,
                            source_resolver,
                            entry_interner,
                            entry_types,
                            entry_resolver,
                            imported,
                            nominal,
                            def_remap,
                        )?)
                    }
                    HirArrayElement::Infer(span) => HirArrayElement::Infer(*span),
                });
            }
            HirExpressionKind::Array(transplanted)
        }
        HirExpressionKind::FormatCall(template, items) => {
            let mut transplanted = Vec::with_capacity(items.len());
            for item in items {
                transplanted.push(transplant_space_method_expr(
                    item,
                    source_interner,
                    source_types,
                    source_resolver,
                    entry_interner,
                    entry_types,
                    entry_resolver,
                    imported,
                    nominal,
                    def_remap,
                )?);
            }
            HirExpressionKind::FormatCall(
                remap_payload_symbol(*template, source_interner, entry_interner),
                transplanted,
            )
        }
        _ => {
            return Err(
                "package MIR cannot transplant space method body with unsupported expression shape"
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
