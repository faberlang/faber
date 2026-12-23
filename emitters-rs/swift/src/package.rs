use crate::document::{DocumentError, EmitError};
use crate::loaded_adapter::{EmitOptions, emit_configured};
use crate::{RuntimeHelpers, SwiftNeeds, SwiftOutput};
use radix_hir_fhir::emitter_package::{EmitterPackage, load_units};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub fn emit_swift_package_dir(dir: &Path) -> Result<SwiftOutput, EmitError> {
    emit_swift_package_dir_with_options(dir, &EmitOptions::default())
}

pub fn emit_swift_package_dir_with_options(
    dir: &Path,
    options: &EmitOptions,
) -> Result<SwiftOutput, EmitError> {
    let root = std::fs::canonicalize(dir).map_err(|e| DocumentError::Codec(e.to_string()))?;
    let read = |rel: &str| -> Result<String, String> {
        let path = std::fs::canonicalize(root.join(rel)).map_err(|e| e.to_string())?;
        if !path.starts_with(&root) {
            return Err(format!("transport path `{rel}` escapes package"));
        }
        std::fs::read_to_string(path).map_err(|e| e.to_string())
    };
    let text = read("package.json").map_err(DocumentError::Codec)?;
    let package: EmitterPackage =
        serde_json::from_str(&text).map_err(|e| DocumentError::Codec(e.to_string()))?;
    let units = load_units(&package, read).map_err(DocumentError::Codec)?;
    emit_swift_package_units_with_options(&package, &units, options)
}

pub fn emit_swift_package_units_with_options(
    package: &EmitterPackage,
    units: &[radix_hir_fhir::loaded::LoadedUnit],
    options: &EmitOptions,
) -> Result<SwiftOutput, EmitError> {
    let entry = package
        .entry
        .as_ref()
        .ok_or_else(|| DocumentError::Codec("Swift package requires an entry".into()))?;
    let indexes: HashMap<_, _> = package
        .modules
        .iter()
        .enumerate()
        .map(|(i, m)| (m.source.as_str(), i))
        .collect();
    let mut namespaces = HashMap::new();
    let mut used = HashSet::new();
    for m in &package.modules {
        if &m.source == entry {
            continue;
        }
        let base = if m.segments.is_empty() {
            Path::new(&m.source)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Module")
                .to_owned()
        } else {
            m.segments.join("_")
        };
        let mut chars = base.chars();
        let name: String = chars
            .next()
            .map(|c| c.to_uppercase().chain(chars).collect())
            .unwrap_or_else(|| "Module".into());
        if !used.insert(name.clone()) {
            return Err(
                DocumentError::Codec(format!("Swift package namespace collision: {name}")).into(),
            );
        }
        namespaces.insert(m.source.as_str(), name);
    }
    let entry_index = indexes[entry.as_str()];
    for item in &units[entry_index].artifact.hir.items {
        use radix_hir::HirItemKind;
        let name = match &item.kind {
            HirItemKind::Function(v) => Some(v.name),
            HirItemKind::Struct(v) => Some(v.name),
            HirItemKind::Enum(v) => Some(v.name),
            HirItemKind::Interface(v) => Some(v.name),
            HirItemKind::TypeAlias(v) => Some(v.name),
            HirItemKind::Constant(v) => Some(v.name),
            _ => None,
        };
        if name.is_some_and(|n| used.contains(units[entry_index].interner.resolve(n))) {
            return Err(
                DocumentError::Codec("Swift package entry namespace collision".into()).into(),
            );
        }
    }
    fn visit(
        i: usize,
        package: &EmitterPackage,
        indexes: &HashMap<&str, usize>,
        visited: &mut HashSet<usize>,
        order: &mut Vec<usize>,
    ) {
        if !visited.insert(i) {
            return;
        }
        for edge in &package.modules[i].imports {
            visit(
                indexes[edge.source.as_str()],
                package,
                indexes,
                visited,
                order,
            );
        }
        order.push(i);
    }
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    visit(entry_index, &package, &indexes, &mut visited, &mut order);
    for i in 0..units.len() {
        visit(i, &package, &indexes, &mut visited, &mut order);
    }
    order.retain(|i| *i != entry_index);
    order.push(entry_index);
    let mut needs = SwiftNeeds::default();
    let mut helpers = RuntimeHelpers::default();
    let mut served_routes = Vec::new();
    let mut external_routes = Vec::new();
    let mut failable_exports = Vec::new();
    let mut pieces = Vec::new();
    for i in order {
        let m = &package.modules[i];
        let aliases: HashMap<String, String> = m
            .imports
            .iter()
            .filter_map(|e| {
                namespaces
                    .get(e.source.as_str())
                    .map(|n| (e.binding.clone(), n.clone()))
            })
            .collect();
        let is_entry = i == entry_index;
        let passed_routes = if is_entry {
            (served_routes.clone(), external_routes.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        let output = emit_configured(
            &units[i],
            namespaces.get(m.source.as_str()).map(String::as_str),
            &aliases,
            Some((&needs, helpers)),
            options.library,
            passed_routes,
            &failable_exports,
        )?;
        needs = output.needs;
        helpers = output.runtime_helpers;
        served_routes.extend(output.served_routes);
        external_routes.extend(output.external_routes);
        failable_exports.extend(output.failable_exports);
        pieces.push(output.code);
    }
    Ok(SwiftOutput {
        code: pieces.join("\n"),
        needs,
        runtime_helpers: helpers,
        served_routes,
        external_routes,
        failable_exports,
    })
}
