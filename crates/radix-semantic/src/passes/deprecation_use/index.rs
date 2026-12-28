//! Local declaration and member deprecation index built from `HirModule` + `HirDeprecationTable`.

use handroll::FxHashMap;
use radix_hir::{DefId, HirDeprecation, HirDeprecationTable, HirItemKind, HirModule};
use radix_lexer::{Interner, Symbol};

use crate::file_interface::InterfaceDeprecation;

pub(super) struct DeprecationIndex {
    pub(super) defs: FxHashMap<DefId, (&'static str, String, InterfaceDeprecation)>,
    pub(super) fields: FxHashMap<(DefId, Symbol), (String, InterfaceDeprecation)>,
    pub(super) methods: FxHashMap<(DefId, Symbol), (String, InterfaceDeprecation)>,
    pub(super) variants: FxHashMap<(DefId, Symbol), (String, InterfaceDeprecation)>,
}

impl DeprecationIndex {
    pub(super) fn build(
        hir: &HirModule,
        deprecations: &HirDeprecationTable,
        interner: &Interner,
    ) -> Self {
        let mut defs = FxHashMap::default();
        let mut fields = FxHashMap::default();
        let mut methods = FxHashMap::default();
        let mut variants = FxHashMap::default();

        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) => {
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "function",
                                interner.resolve(func.name).to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                }
                HirItemKind::Struct(strukt) => {
                    let owner_name = interner.resolve(strukt.name);
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "struct",
                                owner_name.to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                    for field in &strukt.fields {
                        if let Some(dep) = deprecations.member(item.def_id, field.name) {
                            let label = format!("{owner_name}.{}", interner.resolve(field.name));
                            fields.insert(
                                (item.def_id, field.name),
                                (label, hir_dep_to_interface(dep, interner)),
                            );
                        }
                    }
                    for method in &strukt.methods {
                        if let Some(dep) = deprecations
                            .def(method.def_id)
                            .or_else(|| deprecations.member(item.def_id, method.func.name))
                        {
                            let label =
                                format!("{owner_name}.{}", interner.resolve(method.func.name));
                            let iface_dep = hir_dep_to_interface(dep, interner);
                            methods.insert(
                                (item.def_id, method.func.name),
                                (label.clone(), iface_dep.clone()),
                            );
                            defs.insert(method.def_id, ("method", label, iface_dep));
                        }
                    }
                }
                HirItemKind::Enum(enum_item) => {
                    let owner_name = interner.resolve(enum_item.name);
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "enum",
                                owner_name.to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                    for shared in &enum_item.commune_fields {
                        if let Some(dep) = deprecations.member(item.def_id, shared.name) {
                            let label = format!("{owner_name}.{}", interner.resolve(shared.name));
                            fields.insert(
                                (item.def_id, shared.name),
                                (label, hir_dep_to_interface(dep, interner)),
                            );
                        }
                    }
                    for variant in &enum_item.variants {
                        if let Some(dep) = deprecations
                            .def(variant.def_id)
                            .or_else(|| deprecations.member(item.def_id, variant.name))
                        {
                            let label = format!("{owner_name}.{}", interner.resolve(variant.name));
                            let iface_dep = hir_dep_to_interface(dep, interner);
                            variants.insert(
                                (item.def_id, variant.name),
                                (label.clone(), iface_dep.clone()),
                            );
                            defs.insert(variant.def_id, ("variant", label, iface_dep));
                        }
                    }
                }
                HirItemKind::Interface(iface) => {
                    let owner_name = interner.resolve(iface.name);
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "interface",
                                owner_name.to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                    for method in &iface.methods {
                        if let Some(dep) = deprecations
                            .def(method.def_id)
                            .or_else(|| deprecations.member(item.def_id, method.name))
                        {
                            let label = format!("{owner_name}.{}", interner.resolve(method.name));
                            let iface_dep = hir_dep_to_interface(dep, interner);
                            methods.insert(
                                (item.def_id, method.name),
                                (label.clone(), iface_dep.clone()),
                            );
                            defs.insert(method.def_id, ("method", label, iface_dep));
                        }
                    }
                }
                HirItemKind::TypeAlias(alias) => {
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "type",
                                interner.resolve(alias.name).to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                }
                HirItemKind::Schema(schema) => {
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "schema",
                                interner.resolve(schema.name).to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                }
                HirItemKind::Constant(constant) => {
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "constant",
                                interner.resolve(constant.name).to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                }
                HirItemKind::Space(space) => {
                    let owner_name = interner.resolve(space.name);
                    if let Some(dep) = deprecations.def(item.def_id) {
                        defs.insert(
                            item.def_id,
                            (
                                "space",
                                owner_name.to_owned(),
                                hir_dep_to_interface(dep, interner),
                            ),
                        );
                    }
                    for axis in &space.axes {
                        if let Some(dep) = deprecations
                            .def(axis.def_id)
                            .or_else(|| deprecations.member(item.def_id, axis.name))
                        {
                            let label = format!("{owner_name}.{}", interner.resolve(axis.name));
                            fields.insert(
                                (item.def_id, axis.name),
                                (label, hir_dep_to_interface(dep, interner)),
                            );
                        }
                    }
                    for method in &space.methods {
                        if let Some(dep) = deprecations
                            .def(method.def_id)
                            .or_else(|| deprecations.member(item.def_id, method.name))
                        {
                            let label = format!("{owner_name}.{}", interner.resolve(method.name));
                            let iface_dep = hir_dep_to_interface(dep, interner);
                            methods.insert(
                                (item.def_id, method.name),
                                (label.clone(), iface_dep.clone()),
                            );
                            defs.insert(method.def_id, ("method", label, iface_dep));
                        }
                    }
                }
                HirItemKind::Import(_) => {}
            }
        }

        Self {
            defs,
            fields,
            methods,
            variants,
        }
    }
}

fn hir_dep_to_interface(dep: &HirDeprecation, interner: &Interner) -> InterfaceDeprecation {
    InterfaceDeprecation {
        since: dep.since.map(|s| interner.resolve(s).to_owned()),
        note: dep.note.map(|s| interner.resolve(s).to_owned()),
        replace: dep.replace.map(|s| interner.resolve(s).to_owned()),
        retired: dep.retired.map(|s| interner.resolve(s).to_owned()),
    }
}
