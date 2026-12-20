//! Canonical library provenance sections for the HIR S-expression codec.
use super::*;
use radix_hir::{
    LibraryBinding, LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider, LibraryRegistry,
};

pub(super) fn text(value: &str) -> Sexp {
    Sexp::Str(value.to_owned())
}
pub(super) fn string(value: &Sexp) -> Result<String, HirArtifactError> {
    match value {
        Sexp::Str(s) => Ok(s.clone()),
        _ => Err(invalid("expected library text")),
    }
}
fn optional(value: &Option<String>) -> Sexp {
    value.as_deref().map_or(Sexp::Nil, text)
}
fn read_optional(value: &Sexp) -> Result<Option<String>, HirArtifactError> {
    if matches!(value, Sexp::Nil) {
        Ok(None)
    } else {
        string(value).map(Some)
    }
}
pub(super) fn boolean(value: &Sexp) -> Result<bool, HirArtifactError> {
    match value {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected library boolean")),
    }
}
pub(super) fn identity(value: &LibraryIdentity) -> Sexp {
    let provider = match &value.provider {
        LibraryProvider::Builtin(s) => node("builtin", [text(s)]),
        LibraryProvider::Package(s) => node("package", [text(s)]),
    };
    node(
        "identity",
        [
            provider,
            node("path", value.module_path.iter().map(|s| text(s))),
        ],
    )
}
pub(super) fn read_identity(value: &Sexp) -> Result<LibraryIdentity, HirArtifactError> {
    let args = children(value, "identity", 2)?;
    let (tag, values) = index_tag(&args[0])?;
    let provider = match (tag, values) {
        ("builtin", [s]) => LibraryProvider::Builtin(string(s)?),
        ("package", [s]) => LibraryProvider::Package(string(s)?),
        _ => return Err(invalid("invalid library provider")),
    };
    let (tag, path) = index_tag(&args[1])?;
    if tag != "path" {
        return Err(invalid("expected library path"));
    }
    Ok(LibraryIdentity {
        provider,
        module_path: path.iter().map(string).collect::<Result<_, _>>()?,
    })
}
pub(super) fn kind(value: &LibraryItemKind) -> &'static str {
    match value {
        LibraryItemKind::Interface => "interface",
        LibraryItemKind::Function => "function",
        LibraryItemKind::TypeAlias => "type-alias",
        LibraryItemKind::Struct => "struct",
        LibraryItemKind::Enum => "enum",
        LibraryItemKind::Const => "const",
    }
}
pub(super) fn read_kind(value: &Sexp) -> Result<LibraryItemKind, HirArtifactError> {
    match value {
        Sexp::Symbol(s) => match s.as_str() {
            "interface" => Ok(LibraryItemKind::Interface),
            "function" => Ok(LibraryItemKind::Function),
            "type-alias" => Ok(LibraryItemKind::TypeAlias),
            "struct" => Ok(LibraryItemKind::Struct),
            "enum" => Ok(LibraryItemKind::Enum),
            "const" => Ok(LibraryItemKind::Const),
            _ => Err(invalid("unknown library item kind")),
        },
        _ => Err(invalid("expected library item kind")),
    }
}

/// Encode library provenance in key order, including sorted export names.
///
/// Retains the four legacy schema-169 Rust-runtime field slots on the wire
/// (`nil`, `(methods)`, `nil`, `#f` for canonical HIR) until Canonical HIR
/// `format 1` removes them; `reexports` carry target-neutral
/// `<package>:<segment>/<segment>` identities.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_libraries(value: &LibraryRegistry) -> Result<Sexp, HirArtifactError> {
    let mut bindings: Vec<_> = value.bindings.iter().collect();
    bindings.sort_unstable_by_key(|(key, _)| key.0);
    let bindings = bindings
        .into_iter()
        .map(|(key, binding)| {
            Ok(node(
                "binding",
                [
                    encode_def_id(*key)?,
                    encode_def_id(binding.local_def_id)?,
                    identity(&binding.identity),
                    optional(&binding.rust_runtime_module),
                    node(
                        "methods",
                        binding
                            .rust_runtime_methods
                            .iter()
                            .map(|(k, v)| node("method", [text(k), text(v)])),
                    ),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut items: Vec<_> = value.items.iter().collect();
    items.sort_unstable_by_key(|(key, _)| key.0);
    let items = items
        .into_iter()
        .map(|(key, item)| {
            Ok(node(
                "item",
                [
                    encode_def_id(*key)?,
                    encode_def_id(item.def_id)?,
                    identity(&item.identity),
                    text(&item.exported_name),
                    Sexp::Symbol(kind(&item.kind).into()),
                    Sexp::Bool(item.is_failable),
                    Sexp::Bool(item.is_async),
                    optional(&item.rust_runtime_type),
                    Sexp::Bool(item.elide_rust_decl),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut exports: Vec<_> = value.exports.iter().collect();
    exports.sort_unstable_by_key(|(key, _)| key.0);
    let exports = exports
        .into_iter()
        .map(|(key, names)| {
            let mut names: Vec<_> = names.iter().collect();
            names.sort_unstable();
            Ok(node(
                "export",
                [
                    encode_def_id(*key)?,
                    node("names", names.into_iter().map(|s| text(s))),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let mut reexports: Vec<_> = value.reexports.iter().collect();
    reexports.sort_unstable_by(|((a, an), _), ((b, bn), _)| (a.0, an).cmp(&(b.0, bn)));
    let reexports = reexports
        .into_iter()
        .map(|((key, name), target)| {
            Ok(node(
                "reexport",
                [encode_def_id(*key)?, text(name), text(target)],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "libraries",
        [
            node("bindings", bindings),
            node("items", items),
            node("exports", exports),
            node("reexports", reexports),
        ],
    ))
}

pub(super) fn rows<'a>(value: &'a Sexp, expected: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (tag, rows) = index_tag(value)?;
    if tag != expected {
        return Err(invalid("unexpected library section"));
    }
    Ok(rows)
}
/// Decode library provenance, rejecting duplicate map keys and set members.
///
/// # Errors
/// Rejects malformed sections, identities, atoms and duplicate keys. The artifact
/// integrity validator must still check references in the returned registry.
pub fn decode_libraries(value: &Sexp) -> Result<LibraryRegistry, HirArtifactError> {
    let args = children(value, "libraries", 4)?;
    let mut result = LibraryRegistry::default();
    for row in rows(&args[0], "bindings")? {
        let a = children(row, "binding", 5)?;
        let mut methods = std::collections::BTreeMap::new();
        for method in rows(&a[4], "methods")? {
            let m = children(method, "method", 2)?;
            if methods.insert(string(&m[0])?, string(&m[1])?).is_some() {
                return Err(invalid("duplicate library method"));
            }
        }
        let binding = LibraryBinding {
            local_def_id: decode_def_id(&a[1])?,
            identity: read_identity(&a[2])?,
            rust_runtime_module: read_optional(&a[3])?,
            rust_runtime_methods: methods,
        };
        if result
            .bindings
            .insert(decode_def_id(&a[0])?, binding)
            .is_some()
        {
            return Err(invalid("duplicate library binding"));
        }
    }
    for row in rows(&args[1], "items")? {
        let a = children(row, "item", 9)?;
        let item = LibraryItem {
            def_id: decode_def_id(&a[1])?,
            identity: read_identity(&a[2])?,
            exported_name: string(&a[3])?,
            kind: read_kind(&a[4])?,
            is_failable: boolean(&a[5])?,
            is_async: boolean(&a[6])?,
            rust_runtime_type: read_optional(&a[7])?,
            elide_rust_decl: boolean(&a[8])?,
        };
        if result.items.insert(decode_def_id(&a[0])?, item).is_some() {
            return Err(invalid("duplicate library item"));
        }
    }
    for row in rows(&args[2], "exports")? {
        let a = children(row, "export", 2)?;
        let mut names = std::collections::HashSet::new();
        for name in rows(&a[1], "names")? {
            if !names.insert(string(name)?) {
                return Err(invalid("duplicate library export"));
            }
        }
        if result
            .exports
            .insert(decode_def_id(&a[0])?, names.into_iter().collect())
            .is_some()
        {
            return Err(invalid("duplicate library exports key"));
        }
    }
    for row in rows(&args[3], "reexports")? {
        let a = children(row, "reexport", 3)?;
        if result
            .reexports
            .insert((decode_def_id(&a[0])?, string(&a[1])?), string(&a[2])?)
            .is_some()
        {
            return Err(invalid("duplicate library reexport"));
        }
    }
    Ok(result)
}
