//! Complete module envelope shared by root and provider modules.
use super::hir_decl;
use super::*;
use radix_hir::{HirId, HirItem, HirItemKind, HirModule};
use radix_types::TypeTable;

fn item(v: &HirItem, i: &Interner) -> Result<Sexp, HirArtifactError> {
    let kind = match &v.kind {
        HirItemKind::Function(f) => encode_hir_function(f, i)?,
        HirItemKind::Struct(s) => hir_decl::structure(s, i)?,
        HirItemKind::Enum(e) => encode_hir_enum(e, i)?,
        HirItemKind::Interface(c) => hir_decl::interface(c, i)?,
        HirItemKind::TypeAlias(a) => encode_hir_type_alias(a, i)?,
        HirItemKind::Schema(s) => encode_hir_schema(s, i),
        HirItemKind::Constant(c) => hir_decl::constant(c, i)?,
        HirItemKind::Import(import) => encode_hir_import(import, i)?,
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
fn read_item(v: &Sexp, i: &mut Interner, t: &TypeTable) -> Result<HirItem, HirArtifactError> {
    let a = children(v, "item", 5)?;
    let kind = match index_tag(&a[3])?.0 {
        "function" => HirItemKind::Function(Box::new(decode_hir_function(&a[3], i, t)?)),
        "struct" => HirItemKind::Struct(hir_decl::read_structure(&a[3], i, t)?),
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
    Ok(node(
        "module",
        [
            node(
                "items",
                v.items
                    .iter()
                    .map(|v| item(v, i))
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
/// Decode a module against the destination type table.
///
/// `references` must contain every module-local HirId referenced by the
/// surrounding side tables; those tables are not inspected by this codec.
/// Validation happens after the complete module has been reconstructed.
///
/// # Errors
/// Rejects malformed declarations, entry nodes, out-of-table types, and
/// supplied references that do not name a module node.
pub fn decode_hir_module(
    v: &Sexp,
    i: &mut Interner,
    t: &TypeTable,
    references: impl IntoIterator<Item = HirId>,
) -> Result<HirModule, HirArtifactError> {
    let a = children(v, "module", 5)?;
    let (tag, items) = index_tag(&a[0])?;
    if tag != "items" {
        return Err(invalid("expected module items"));
    }
    let items = items
        .iter()
        .map(|v| read_item(v, i, t))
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
    validate_hir_references(&module, references)?;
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
