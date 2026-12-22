//! Storage and snapshots for classes in standalone Rust output.
//! Generic and recursive boxed carriers retain their existing layout.
//!
//! Keep the nominal Rust struct as the carrier, but put its reassignable
//! fields in shared cells, as for list-window elements. Ordinary Rust clones
//! can then cross value boundaries without duplicating object state. Source
//! duplication uses the generated recursive copier instead.

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirItemKind, HirModule, HirStruct};
use radix_lexer::Symbol;
use radix_syntax::FieldModifier;
use radix_types::{AppliedArg, Type, TypeId, TypeTable};
use std::cell::RefCell;

use crate::module::{RustCodegen, StructFieldInfo};
use crate::recursive_fields::BoxedField;
use crate::type_shape::optional_value_type;

#[derive(Default)]
pub(crate) struct ClassState {
    cells: FxHashSet<(DefId, Symbol)>,
    duplicate: FxHashSet<DefId>,
    duplicate_params: FxHashSet<(DefId, usize)>,
    requested: RefCell<FxHashSet<DefId>>,
}

impl ClassState {
    pub(crate) fn plan(codegen: &RustCodegen<'_>, hir: &HirModule, types: &TypeTable) -> Self {
        let classes: FxHashMap<_, _> = hir
            .items
            .iter()
            .filter_map(|item| {
                let HirItemKind::Struct(class) = &item.kind else {
                    return None;
                };
                let owner = item.def_id;
                if codegen.is_frame_stream_def(owner) || codegen.is_runtime_frame_carrier_def(owner)
                {
                    return None;
                }
                let share_storage = class.type_params.is_empty()
                    && class
                        .fields
                        .iter()
                        .all(|field| codegen.boxed_field(owner, field.name).is_none());
                Some((owner, (class, share_storage)))
            })
            .collect();
        let mut participants = optional_classes(hir, types);
        participants.retain(|owner| classes.get(owner).is_some_and(|(_, share)| *share));
        for (&owner, &(class, share_storage)) in &classes {
            for field in class.fields.iter().filter(|field| !field.is_static()) {
                if share_storage
                    && let Some((child, _)) =
                        class_application(class_payload(field.ty, types), types)
                    && classes.get(&child).is_some_and(|(_, share)| *share)
                {
                    participants.extend([owner, child]);
                }
            }
        }

        let mut plan = Self::default();
        let shared_collections =
            !participants.is_empty() && codegen.uses_shared_collection_handles();
        for owner in participants {
            for field in classes[&owner]
                .0
                .fields
                .iter()
                .filter(|field| !field.is_static())
            {
                let cell = field.modifier == Some(FieldModifier::Mut);
                if cell {
                    plan.cells.insert((owner, field.name));
                }
                // An immutable field can hold mutable collection storage without a cell.
                if cell
                    || (shared_collections && shared_collection_payload(field.ty, types).is_some())
                {
                    plan.duplicate.insert(owner);
                }
            }
        }
        if plan.duplicate.is_empty() {
            return plan;
        }

        // A copier can be needed unconditionally (a field holds shared state)
        // or conditionally (a field carries one of this owner's type parameters).
        // For an application, only arguments used by the child's copier matter.
        // Both sets grow monotonically, including across recursive declarations.
        loop {
            let mut changed = false;
            for (&owner, &(class, _)) in &classes {
                for field in class.fields.iter().filter(|field| !field.is_static()) {
                    if !plan.duplicate.contains(&owner)
                        && plan.requires_duplicate(field.ty, types, true, &|_| false)
                    {
                        changed |= plan.duplicate.insert(owner);
                    }
                    for (index, param) in class.type_params.iter().enumerate() {
                        if param.is_typus()
                            && !plan.duplicate_params.contains(&(owner, index))
                            && plan.requires_duplicate(field.ty, types, false, &|name| {
                                name == param.name
                            })
                        {
                            changed |= plan.duplicate_params.insert((owner, index));
                        }
                    }
                }
            }
            if !changed {
                return plan;
            }
        }
    }

    pub(crate) fn field_is_cell(&self, owner: DefId, field: Symbol) -> bool {
        self.cells.contains(&(owner, field))
    }

    fn requires_duplicate(
        &self,
        ty: TypeId,
        types: &TypeTable,
        include_shared: bool,
        is_param: &impl Fn(Symbol) -> bool,
    ) -> bool {
        let ty = class_payload(ty, types);
        if let Type::Param(name) = types.get(ty) {
            return is_param(*name);
        }
        class_application(ty, types).is_some_and(|(owner, args)| {
            (include_shared && self.duplicate.contains(&owner))
                || self
                    .duplicated_args(owner, args)
                    .any(|arg| self.requires_duplicate(arg, types, include_shared, is_param))
        })
    }

    fn duplicated_args<'a>(
        &'a self,
        owner: DefId,
        args: &'a [AppliedArg],
    ) -> impl Iterator<Item = TypeId> + 'a {
        args.iter().enumerate().filter_map(move |(index, arg)| {
            if let AppliedArg::Type(ty) = arg
                && self.duplicate_params.contains(&(owner, index))
            {
                Some(*ty)
            } else {
                None
            }
        })
    }
}

/// Optional class payloads need shared state even without a nested class field.
fn optional_classes(hir: &HirModule, types: &TypeTable) -> FxHashSet<DefId> {
    use radix_hir::visit::{self, HirVisitor};
    struct Finder<'a> {
        types: &'a TypeTable,
        classes: FxHashSet<DefId>,
    }
    impl Finder<'_> {
        fn record(&mut self, ty: Option<TypeId>) {
            if let Some(inner) = ty
                .and_then(|ty| optional_value_type(self.types.peel_access_marker(ty).1, self.types))
                && let Some((owner, _)) =
                    class_application(self.types.peel_access_marker(inner).1, self.types)
            {
                self.classes.insert(owner);
            }
        }
    }
    impl HirVisitor for Finder<'_> {
        fn visit_function(&mut self, function: &radix_hir::HirFunction) {
            self.record(function.ret_ty);
            visit::walk_function(self, function);
        }
        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.record(Some(param.ty));
            if param.sponte
                && let Some((owner, _)) =
                    class_application(self.types.peel_access_marker(param.ty).1, self.types)
            {
                self.classes.insert(owner);
            }
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            self.record(local.ty);
            visit::walk_local(self, local);
        }
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            self.record(expr.ty);
            visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        types,
        classes: FxHashSet::default(),
    };
    finder.visit_program(hir);
    finder.classes
}

fn class_payload(ty: TypeId, types: &TypeTable) -> TypeId {
    let payload = types.peel_access_marker(ty).1;
    optional_value_type(payload, types).map_or(payload, |inner| types.peel_access_marker(inner).1)
}

fn class_application(mut ty: TypeId, types: &TypeTable) -> Option<(DefId, &[AppliedArg])> {
    let mut args = &[][..];
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Struct(owner) => return Some((*owner, args)),
            Type::Applied(base, applied) => {
                if args.is_empty() {
                    args = applied;
                }
                ty = *base;
            }
            _ => return None,
        }
    }
}

const DUPLICATE_METHOD: &str = "__faber_copy_class";
const COPY_CONTEXT: &str = "__FaberClassCopy";

pub(crate) fn shares_class_state(codegen: &RustCodegen<'_>, ty: TypeId, types: &TypeTable) -> bool {
    codegen
        .class_state()
        .requires_duplicate(ty, types, true, &|_| false)
}

pub(crate) fn copy_suffix(
    codegen: &RustCodegen<'_>,
    ty: TypeId,
    optional: bool,
    types: &TypeTable,
) -> Option<String> {
    let state = codegen.class_state();
    let copier = ClassCopier::new(&state, types);
    let copy = copier.call_suffix(
        class_payload(ty, types),
        &format!("&mut {COPY_CONTEXT}::default()"),
    )?;
    Some(if optional {
        format!(".as_ref().map(|__item| __item{copy})")
    } else {
        copy
    })
}

pub(crate) fn write_copy_support(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let state = codegen.class_state();
    if state.requested.borrow().is_empty() {
        return;
    }
    write_copy_context(writer);
    // Rendering each copier can request other copiers, including ones needed
    // only by a callback for an instantiated type argument.
    let mut emitted = FxHashSet::default();
    loop {
        let mut changed = false;
        for item in &hir.items {
            if state.requested.borrow().contains(&item.def_id)
                && emitted.insert(item.def_id)
                && let HirItemKind::Struct(class) = &item.kind
            {
                write_duplicate_impl(codegen, &state, item.def_id, class, types, writer);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

struct ClassCopier<'a> {
    state: &'a ClassState,
    types: &'a TypeTable,
    params: FxHashMap<Symbol, usize>,
}

impl<'a> ClassCopier<'a> {
    fn new(state: &'a ClassState, types: &'a TypeTable) -> Self {
        Self {
            state,
            types,
            params: FxHashMap::default(),
        }
    }

    fn requires_duplicate(&self, ty: TypeId) -> bool {
        self.state
            .requires_duplicate(ty, self.types, true, &|name| {
                self.params.contains_key(&name)
            })
    }

    fn param_index(&self, ty: TypeId) -> Option<usize> {
        if let Type::Param(name) = self.types.get(ty) {
            self.params.get(name).copied()
        } else {
            None
        }
    }

    fn call_suffix(&self, ty: TypeId, context: &str) -> Option<String> {
        let (owner, args) = class_application(ty, self.types)?;
        if !self.requires_duplicate(ty) {
            return None;
        }
        self.state.requested.borrow_mut().insert(owner);
        let mut arguments = vec![context.to_owned()];
        for ty in self.state.duplicated_args(owner, args) {
            // All callbacks share the caller's memo table. Erasing their
            // closure type also avoids recursively changing the Rust type.
            let ty = self.types.peel_access_marker(ty).1;
            if let Some(index) = self.param_index(ty) {
                arguments.push(format!("__copy_param_{index}"));
            } else {
                let value = self.duplicate_arg(ty, "__value");
                arguments.push(format!("&|__copy, __value| {value}"));
            }
        }
        Some(format!(".{DUPLICATE_METHOD}({})", arguments.join(", ")))
    }

    fn duplicate_arg(&self, ty: TypeId, source: &str) -> String {
        if let Some(inner) = optional_value_type(ty, self.types) {
            let copied = self.duplicate_arg(self.types.peel_access_marker(inner).1, "__item");
            format!("{source}.as_ref().map(|__item| {copied})")
        } else {
            self.duplicate_payload(ty, source)
        }
    }

    fn duplicate_payload(&self, ty: TypeId, source: &str) -> String {
        if let Some(index) = self.param_index(ty) {
            return format!("__copy_param_{index}(__copy, &{source})");
        }
        self.call_suffix(ty, "__copy").map_or_else(
            || format!("{source}.clone()"),
            |call| format!("{source}{call}"),
        )
    }
}

/// Memoize by the address of each original cell, not by its payload. Two
/// paths to the same state must still alias after a copy, but equal, distinct
/// cells must remain distinct. All keys borrow their identity from the live
/// source graph for the duration of one copy; no pointer is dereferenced.
fn write_copy_context(writer: &mut CodeWriter) {
    writer.write_raw(concat!(
        "#[derive(Default)]\n",
        "struct __FaberClassCopy(std::collections::HashMap<*const (), ::std::boxed::Box<dyn std::any::Any>>);\n",
        "impl __FaberClassCopy {\n",
        "    fn cell<T: 'static>(\n",
        "        &mut self,\n",
        "        source: &std::rc::Rc<std::cell::RefCell<T>>,\n",
        "        duplicate: impl FnOnce(&mut Self, &T) -> T,\n",
        "    ) -> std::rc::Rc<std::cell::RefCell<T>> {\n",
        "        let key = std::rc::Rc::as_ptr(source).cast();\n",
        "        if let Some(prior) = self.0.get(&key).and_then(|value| value.downcast_ref()) {\n",
        "            return std::rc::Rc::clone(prior);\n",
        "        }\n",
        "        let cell = std::rc::Rc::new(std::cell::RefCell::new(duplicate(self, &source.borrow())));\n",
        "        self.0.insert(key, ::std::boxed::Box::new(cell.clone()));\n",
        "        cell\n",
        "    }\n",
        "}\n\n",
    ));
}

fn write_duplicate_impl(
    codegen: &RustCodegen<'_>,
    state: &ClassState,
    owner: DefId,
    class: &HirStruct,
    types: &TypeTable,
    writer: &mut CodeWriter,
) {
    let mut copier = ClassCopier::new(state, types);
    let fields = codegen.struct_instance_fields(owner);
    let field_tys: Vec<_> = fields.iter().map(|field| field.ty).collect();
    writer.write("impl");
    crate::decl::write_type_param_list_bounded(
        codegen,
        &class.type_params,
        &field_tys,
        types,
        &|_| Some("Clone".to_owned()),
        writer,
    );
    writer.write(&format!(" {}", codegen.rust_ident(class.name)));
    crate::decl::write_type_param_arg_list(codegen, &class.type_params, &field_tys, types, writer);
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.write(&format!(
            "fn {DUPLICATE_METHOD}(&self, __copy: &mut {COPY_CONTEXT}"
        ));
        for (index, param) in class.type_params.iter().enumerate() {
            if state.duplicate_params.contains(&(owner, index)) {
                copier.params.insert(param.name, index);
                let ty = codegen.rust_ident(param.name);
                writer.write(&format!(
                    ", __copy_param_{index}: &dyn Fn(&mut {COPY_CONTEXT}, &{ty}) -> {ty}"
                ));
            }
        }
        writer.writeln(") -> Self {");
        writer.indented(|writer| {
            writer.writeln("Self {");
            writer.indented(|writer| {
                for field in fields {
                    let name = codegen.rust_field_ident(field.name);
                    let boxed = codegen.boxed_field(owner, field.name);
                    let value = if field.shared && boxed.is_none() {
                        let value = duplicate_field(codegen, &copier, &field, "(*__field)", None);
                        format!("__copy.cell(&self.{name}, |__copy, __field| {value})")
                    } else {
                        duplicate_field(codegen, &copier, &field, &format!("self.{name}"), boxed)
                    };
                    writer.writeln(&format!("{name}: {value},"));
                }
            });
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

fn shared_collection_payload(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let ty = optional_value_type(ty, types).unwrap_or(ty);
    crate::expr::type_contains_shared_collection(ty, types).then_some(ty)
}

fn duplicate_field(
    codegen: &RustCodegen<'_>,
    copier: &ClassCopier<'_>,
    field: &StructFieldInfo<'_>,
    source: &str,
    boxed: Option<BoxedField>,
) -> String {
    let types = copier.types;
    let duplicate_class = copier.requires_duplicate(field.ty);
    let collection = if codegen.uses_shared_collection_handles() {
        shared_collection_payload(field.ty, types)
    } else {
        None
    };
    if !duplicate_class && collection.is_none() {
        return format!("{source}.clone()");
    }

    let duplicate = |value: &str| {
        if let Some(ty) = collection {
            crate::expr::shared_collection_duplicate(codegen, ty, value, 0, types)
        } else {
            copier.duplicate_payload(class_payload(field.ty, types), value)
        }
    };
    let rebox = |value: String| format!("{}::new({value})", codegen.rust_box_path());
    match boxed {
        Some(BoxedField::Direct) => rebox(duplicate(source)),
        Some(BoxedField::Nullable) => {
            format!(
                "{source}.as_deref().map(|__item| {})",
                rebox(duplicate("__item"))
            )
        }
        None if field.sponte || optional_value_type(field.ty, types).is_some() => {
            format!("{source}.as_ref().map(|__item| {})", duplicate("__item"))
        }
        None => duplicate(source),
    }
}
