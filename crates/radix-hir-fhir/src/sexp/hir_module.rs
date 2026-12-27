//! Complete module envelope shared by root and provider modules.
use super::hir_decl;
use super::*;
use crate::{
    FunctionProvenanceTableWire, KernelRequirementsWire, ShapeObligationTableWire,
    TensorEdgePolicyTableWire,
};
use radix_hir::{HirId, HirItem, HirItemKind, HirModule};
use radix_types::{ResolvedGenericCall, TypeTable};

/// Block-level range bindings have no HIR node, so analysis reserves this ID for their
/// diagnostic-only kernel reports.
const BLOCK_RANGE_SENTINEL: HirId = HirId(u32::MAX - 2);

/// Semantic side tables decoded beside one module, for reference validation.
///
/// The module envelope does not carry these tables. A caller decodes them from the same
/// snapshot and hands them over so the module decoder collects the `HirId`s they name
/// itself, instead of trusting a caller-built identity list to be complete. Root modules
/// supply every family; a carried provider supplies only the three tables it persists
/// (`resolved_generic_calls`, `tensor_edge_policies`, `shape_obligations`), matching
/// `crate::ProviderUnitWire`.
#[derive(Default, Clone, Copy)]
pub struct ModuleSideTables<'a> {
    /// Checked generic binding rows; each row may name its call expression.
    pub resolved_generic_calls: &'a [ResolvedGenericCall],
    /// Edge-policy dispatch, shifted-view provenance, ordering and word-route rows.
    pub tensor_edge_policies: Option<&'a TensorEdgePolicyTableWire>,
    /// Call, store, and proven-index identities for runtime shape obligations.
    pub shape_obligations: Option<&'a ShapeObligationTableWire>,
    /// Borrow last-use sites per analyzed body.
    pub capability_provenance: Option<&'a FunctionProvenanceTableWire>,
    /// Per-kernel intermediate identities carried through device lowering.
    pub kernel_requirements: Option<&'a KernelRequirementsWire>,
    /// Discard binding initializer expressions.
    pub discard_binding_exprs: &'a [HirId],
}

impl ModuleSideTables<'_> {
    /// Every module-local `HirId` the supplied tables name, in table order.
    ///
    /// Nested payloads are followed: a shifted-view context contributes its own offset
    /// expression beside its key, provenance rows contribute one site per last use, and
    /// shape rows contribute both call keys and initializer keys. The reserved
    /// block-range sentinel is skipped, because analysis records it for ranges without a
    /// node; every other ID must name a node of the completed module.
    pub fn hir_ids(&self) -> Vec<HirId> {
        let mut ids = Vec::new();
        ids.extend(self.discard_binding_exprs.iter().copied());
        ids.extend(self.resolved_generic_calls.iter().filter_map(|c| c.call_id));
        if let Some(provenance) = self.capability_provenance {
            for row in &provenance.functions {
                ids.extend(row.last_uses.iter().map(|u| u.site));
            }
        }
        if let Some(shape) = self.shape_obligations {
            ids.extend(shape.calls.iter().map(|r| r.call));
            ids.extend(shape.call_size_bindings.iter().map(|r| r.call));
            ids.extend(shape.stores.iter().map(|r| r.initializer));
            ids.extend(shape.proven_indexes.iter().copied());
            ids.extend(shape.proven_slices.iter().copied());
            ids.extend(shape.proven_ats.iter().copied());
            ids.extend(shape.suffix_slices.iter().copied());
        }
        if let Some(edge) = self.tensor_edge_policies {
            ids.extend(edge.calls.iter().map(|r| r.call));
            ids.extend(edge.shifted_expressions.iter().copied());
            for (expression, context) in &edge.shifted_view_expressions {
                ids.push(*expression);
                ids.push(context.shift_expression);
            }
            for (_, context) in &edge.shifted_view_bindings {
                ids.push(context.shift_expression);
            }
            for (call, context) in &edge.limes_contexts {
                ids.push(*call);
                ids.push(context.shift_expression);
            }
            ids.extend(edge.ordo_order.iter().map(|r| r.lhs));
            ids.extend(edge.word_routes.iter().map(|r| r.site));
        }
        if let Some(kernels) = self.kernel_requirements {
            for row in &kernels.kernels {
                ids.extend(
                    row.carried_intermediates
                        .iter()
                        .copied()
                        .filter(|id| *id != BLOCK_RANGE_SENTINEL),
                );
            }
        }
        ids
    }
}

fn item(
    v: &HirItem,
    i: &Interner,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    let kind = match &v.kind {
        HirItemKind::Function(f) => hir_function::encode_hir_function_with_mode(f, i, mode)?,
        HirItemKind::Struct(s) => hir_decl::structure_with_mode(s, i, mode)?,
        HirItemKind::Enum(e) => encode_hir_enum(e, i)?,
        HirItemKind::Interface(c) => hir_decl::interface(c, i)?,
        HirItemKind::TypeAlias(a) => encode_hir_type_alias(a, i)?,
        HirItemKind::Schema(s) => encode_hir_schema(s, i),
        HirItemKind::Constant(c) => hir_decl::constant(c, i)?,
        HirItemKind::Import(import) => encode_hir_import(import, i)?,
        HirItemKind::Space(_) => {
            return Err(invalid(
                "space declarations are not yet supported in FHIR serialization",
            ));
        }
    };
    Ok(node(
        "item",
        [
            encode_u64(v.id.0.into()),
            encode_def_id(v.def_id)?,
            hir_decl::annotations(&v.annotations, i)?,
            kind,
            encode_span(v.span),
        ],
    ))
}
fn read_item(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    mode: hir_function::FunctionWireMode,
) -> Result<HirItem, HirArtifactError> {
    let a = children(v, "item", 5)?;
    let kind = match index_tag(&a[3])?.0 {
        "function" => HirItemKind::Function(Box::new(hir_function::decode_hir_function_with_mode(
            &a[3], i, t, mode,
        )?)),
        "struct" => HirItemKind::Struct(hir_decl::read_structure_with_mode(&a[3], i, t, mode)?),
        "enum" => HirItemKind::Enum(decode_hir_enum(&a[3], i, t)?),
        "interface" => HirItemKind::Interface(hir_decl::read_interface(&a[3], i, t)?),
        "type-alias" => HirItemKind::TypeAlias(decode_hir_type_alias(&a[3], i, t)?),
        "schema" => HirItemKind::Schema(decode_hir_schema(&a[3], i, t)?),
        "constant" => HirItemKind::Constant(hir_decl::read_constant(&a[3], i, t)?),
        "import" => HirItemKind::Import(decode_hir_import(&a[3], i)?),
        _ => return Err(invalid("unknown item kind")),
    };
    Ok(HirItem {
        id: HirId(index_number(&a[0])?),
        def_id: decode_def_id(&a[1])?,
        annotations: hir_decl::read_annotations(&a[2], i, t)?,
        kind,
        span: decode_span(&a[4])?,
    })
}
/// Encode a module, preserving declaration order and executable entry metadata.
///
/// # Errors
/// Rejects invalid identities and unsupported expression forms.
///
/// # Panics
/// Panics if a symbol is absent from the interner.
pub fn encode_hir_module(v: &HirModule, i: &Interner) -> Result<Sexp, HirArtifactError> {
    encode_hir_module_with_mode(v, i, hir_function::FunctionWireMode::Legacy169)
}

pub(crate) fn encode_hir_module_with_mode(
    v: &HirModule,
    i: &Interner,
    mode: hir_function::FunctionWireMode,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "module",
        [
            node(
                "items",
                v.items
                    .iter()
                    .map(|v| item(v, i, mode))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            v.entry.as_ref().map_or(Ok(Sexp::Nil), |b| {
                encode_hir_block(b, i, &|e| encode_hir_expression(e, i))
            })?,
            hir_decl::annotations(&v.entry_annotations, i)?,
            v.entry_args_name.map_or(Sexp::Nil, |s| encode_symbol(s, i)),
            Sexp::Bool(v.entry_is_async),
        ],
    ))
}
/// Decode a module against the destination type table and its side tables.
///
/// `tables` are the semantic side tables decoded from the same snapshot. Their node
/// references are collected here and checked against the completed module, so a table
/// entry naming a node the decoded module does not contain is refused, including a
/// reference nested inside a shifted-view context.
///
/// # Errors
/// Rejects malformed declarations, entry nodes, out-of-table types, and side-table
/// references that do not name a module node.
pub fn decode_hir_module(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    tables: &ModuleSideTables<'_>,
) -> Result<HirModule, HirArtifactError> {
    decode_hir_module_with_mode(v, i, t, tables, hir_function::FunctionWireMode::Legacy169)
}

pub(crate) fn decode_hir_module_with_mode(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    tables: &ModuleSideTables<'_>,
    mode: hir_function::FunctionWireMode,
) -> Result<HirModule, HirArtifactError> {
    let a = children(v, "module", 5)?;
    let (tag, items) = index_tag(&a[0])?;
    if tag != "items" {
        return Err(invalid("expected module items"));
    }
    let items = items
        .iter()
        .map(|v| read_item(v, i, t, mode))
        .collect::<Result<_, _>>()?;
    let entry = if matches!(a[1], Sexp::Nil) {
        None
    } else {
        Some(super::hir_body::decode_typed_block(
            &a[1],
            i,
            &|v, i| decode_hir_expression(v, i, t),
            t,
        )?)
    };
    let entry_annotations = hir_decl::read_annotations(&a[2], i, t)?;
    let entry_args_name = if matches!(a[3], Sexp::Nil) {
        None
    } else {
        Some(decode_symbol(&a[3], i)?)
    };
    let entry_is_async = match a[4] {
        Sexp::Bool(b) => b,
        _ => return Err(invalid("expected entry async boolean")),
    };
    let module = HirModule {
        items,
        entry,
        entry_annotations,
        entry_args_name,
        entry_is_async,
    };
    validate_hir_references(
        &module,
        tables
            .hir_ids()
            .into_iter()
            .chain(t.forwarded_builtin_policy_words.keys().copied().map(HirId)),
    )?;
    Ok(module)
}

/// Validate side-table references against all nodes of a completed module.
///
/// IDs are sparse and may refer to declarations, nested statements, expressions,
/// defaults, and annotation payloads. Forward references are therefore valid.
///
/// # Errors
/// Rejects any ID not present in the module.
pub fn validate_hir_references(
    module: &HirModule,
    references: impl IntoIterator<Item = HirId>,
) -> Result<(), HirArtifactError> {
    let registry = crate::validate::collect_hir_registry_for_hir(module, std::iter::empty());
    for id in references {
        if !registry.contains(&id) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirId",
                index: id.0,
                arena_size: registry.len(),
            });
        }
    }
    Ok(())
}
