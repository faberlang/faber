//! File-scope items: functions and constants.
//!
//! Every function signature is collected before any body is written, and each
//! function gets a prototype, so calls and recursion work in any source order.
//! C has one global namespace shared with the C library, so item names take a
//! prefix the way bindings do (`f_` for functions, `k_` for constants; locals
//! and parameters are `l_` / `p_`), and nothing C reserves starts with one.

use crate::error::{constant_cycle, unsupported};
use crate::expr::{Operand, Value};
use crate::names::Namer;
use crate::ty::{Inner, Ty, classify, returns};
use crate::{Emitter, Local};
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::ident::sanitize_ident;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirConst, HirExpression, HirExpressionKind, HirFunction, HirItem, HirItemKind,
    HirLiteral, HirModule, HirParamMode, HirStatementKind,
};
use radix_lexer::Symbol;
use std::fmt::Write as _;

/// A function the program defines; a genus method is one with a receiver.
pub(crate) struct Function {
    pub(crate) name: String,
    pub(crate) params: Vec<Ty>,
    /// Per parameter, whether its C storage is a pointer to the caller's cell:
    /// a `ref`/`mut` scalar (or ref optional scalar) parameter. Parallel to
    /// `params`; the call site passes an address, and the body dereferences.
    pub(crate) pointee: Vec<bool>,
    /// Per parameter, what a call that omits its argument passes. Parallel to
    /// `params`; the runner fills a default at the call site, or none for a
    /// plain `optional` slot (`lower_direct_call_args`).
    pub(crate) omissions: Vec<Omission>,
    /// `None` for a function with no result (`void`).
    pub(crate) ret: Option<Ty>,
    /// `⇥ E`'s C carrier. Error payloads must have a pointer representation
    /// because `faber_chan.value` is an unowned `const void *`.
    pub(crate) err: Option<Ty>,
    /// The genus a method belongs to; its receiver follows the arena.
    pub(crate) receiver: Option<DefId>,
}

/// What fills an argument a call leaves out, per parameter.
#[derive(Debug, Clone)]
pub(crate) enum Omission {
    /// The call must provide it.
    Required,
    /// `optional` with no default: the call passes none.
    Omitted,
    /// `optional coalesce <expr>`: the call evaluates the default.
    Default(HirExpression),
}

/// What a `return` in the body being written means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Returns {
    /// The entry block: `return 0;` ends the program successfully.
    Main,
    Void,
    Value(Ty),
}

/// One function's text before its storage class is known: whether it carries
/// `__attribute__((unused))` depends on calls written later (the entry block
/// and later functions), so the text is held without its `static` prefix.
pub(crate) struct FunctionText {
    pub(crate) def_id: DefId,
    /// `<ret> f_name(<unnamed params>)`, no terminator.
    prototype: String,
    /// `<ret> f_name(<named params>) {…}\n`.
    definition: String,
    /// Another unit imports this function: it defines with external linkage
    /// so the importer's translation unit can call it.
    exported: bool,
}

/// A constant and its source location in HIR, retained while initialization
/// dependencies are ordered.
#[derive(Clone, Copy)]
enum ConstantSource<'a> {
    Module(&'a HirItem, &'a HirConst),
    Class(DefId, DefId),
}

struct ConstantNode<'a> {
    def_id: DefId,
    label: String,
    value: &'a HirExpression,
    class_key: Option<(DefId, Symbol)>,
    source: ConstantSource<'a>,
}

struct ConstantDependencies<'a> {
    module_constants: &'a handroll::FxHashSet<DefId>,
    class_constants: &'a handroll::FxHashMap<(DefId, Symbol), DefId>,
    found: &'a mut handroll::FxHashSet<DefId>,
}

impl HirVisitor for ConstantDependencies<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) if self.module_constants.contains(def_id) => {
                self.found.insert(*def_id);
            }
            HirExpressionKind::Field(base, name) => {
                if let HirExpressionKind::Path(genus_id) = &base.kind
                    && let Some(def_id) = self.class_constants.get(&(*genus_id, *name))
                {
                    self.found.insert(*def_id);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// The file-scope text, in the order the translation unit needs it.
#[derive(Default)]
pub(crate) struct Items {
    pub(crate) genera: String,
    pub(crate) genus_order: Vec<DefId>,
    pub(crate) constants: String,
    /// Assignments to module and class constants that cannot be initialized
    /// at file scope (they allocate in the arena `main` owns); they run before
    /// the entry block, in dependency order.
    pub(crate) initializers: String,
    functions: Vec<FunctionText>,
}

impl Items {
    /// One prototype per function. A function nothing calls carries
    /// `__attribute__((unused))`: library modules define many, and
    /// `-Wunused-function` is not undefined behavior.
    pub(crate) fn prototypes(&self, called: &FxHashSet<DefId>) -> String {
        let mut out = String::new();
        for function in &self.functions {
            writeln!(out, "{}{};", storage(called, function), function.prototype).ok();
        }
        out
    }

    /// Every function definition, separated by blank lines.
    pub(crate) fn definitions(&self, called: &FxHashSet<DefId>) -> String {
        let mut out = String::new();
        for function in &self.functions {
            writeln!(out, "{}{}", storage(called, function), function.definition).ok();
        }
        out
    }
}

fn constant_initialization_order(nodes: &[ConstantNode<'_>]) -> Result<Vec<usize>, CodegenError> {
    let indices: handroll::FxHashMap<_, _> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.def_id, index))
        .collect();
    let module_constants: handroll::FxHashSet<_> = nodes
        .iter()
        .filter_map(|node| matches!(node.source, ConstantSource::Module(..)).then_some(node.def_id))
        .collect();
    let class_constants: handroll::FxHashMap<_, _> = nodes
        .iter()
        .filter_map(|node| node.class_key.map(|key| (key, node.def_id)))
        .collect();
    let mut edges = vec![Vec::new(); nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        let mut found = handroll::FxHashSet::default();
        ConstantDependencies {
            module_constants: &module_constants,
            class_constants: &class_constants,
            found: &mut found,
        }
        .visit_expr(node.value);
        let mut dependencies: Vec<_> = found
            .into_iter()
            .filter_map(|def_id| indices.get(&def_id).copied())
            .collect();
        dependencies.sort_unstable();
        edges[index] = dependencies;
    }

    fn visit(
        index: usize,
        nodes: &[ConstantNode<'_>],
        edges: &[Vec<usize>],
        state: &mut [u8],
        stack: &mut Vec<usize>,
        order: &mut Vec<usize>,
    ) -> Result<(), CodegenError> {
        if state[index] == 2 {
            return Ok(());
        }
        if state[index] == 1 {
            let start = stack
                .iter()
                .position(|active| *active == index)
                .unwrap_or(0);
            let mut names: Vec<_> = stack[start..]
                .iter()
                .map(|active| nodes[*active].label.as_str())
                .collect();
            names.push(nodes[index].label.as_str());
            return Err(constant_cycle(&names.join(" -> ")));
        }
        state[index] = 1;
        stack.push(index);
        for dependency in &edges[index] {
            visit(*dependency, nodes, edges, state, stack, order)?;
        }
        stack.pop();
        state[index] = 2;
        order.push(index);
        Ok(())
    }

    let mut state = vec![0; nodes.len()];
    let mut stack = Vec::new();
    let mut order = Vec::with_capacity(nodes.len());
    for index in 0..nodes.len() {
        visit(index, nodes, &edges, &mut state, &mut stack, &mut order)?;
    }
    Ok(order)
}

/// The C storage class of one function text. A function another unit imports
/// defines with external linkage; a called function is `static`; an uncalled
/// one is `static` and marked unused so `-Wunused-function` stays quiet.
fn storage(called: &FxHashSet<DefId>, function: &FunctionText) -> &'static str {
    if function.exported {
        ""
    } else if called.contains(&function.def_id) {
        "static "
    } else {
        "static __attribute__((unused)) "
    }
}

/// The C symbol both sides of a package import agree on: the shared item
/// prefix over the sanitized source spelling. The package assembly derives
/// the same spelling for the importer's prototype with this one function.
#[must_use]
pub fn sanitize_export_name(export: &str) -> String {
    sanitize_ident(&format!("f_{export}"), "l_")
}

/// Whether a constant's value can initialize its file-scope `static`: only
/// a value whose C text needs nothing `main` owns. A folded integer, and a
/// text, boolean, float, decimal or none literal, are self-contained; every
/// other value allocates or calls — a list, set, map or genus is an arena
/// object, and a byte-buffer literal builds one — so it is assigned first in
/// `main`, where the arena lives.
pub(crate) fn file_scope_initializer(value: &Operand, expr: &HirExpression) -> bool {
    value.constant.is_some()
        || matches!(
            &expr.kind,
            HirExpressionKind::Literal(
                HirLiteral::String(_)
                    | HirLiteral::Ascii(_)
                    | HirLiteral::Bool(_)
                    | HirLiteral::Float(_)
                    | HirLiteral::FloatText { .. }
                    | HirLiteral::Nil
            )
        )
}

impl Emitter<'_> {
    /// Collect genera first (so their types classify and spell everywhere),
    /// then constants and every function and method signature, then write
    /// the file-scope text.
    pub(crate) fn items(&mut self, hir: &HirModule) -> Result<Items, CodegenError> {
        let mut order = Vec::new();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(genus) => {
                    if item
                        .annotations
                        .iter()
                        .any(|a| !self.ignorable_annotation(a))
                    {
                        return Err(unsupported("annotation"));
                    }
                    self.collect_genus(item.def_id, genus)?;
                    order.push(item.def_id);
                }
                HirItemKind::Enum(declaration) => {
                    if item
                        .annotations
                        .iter()
                        .any(|a| !self.ignorable_annotation(a))
                    {
                        return Err(unsupported("annotation"));
                    }
                    self.collect_enum(item.def_id, declaration)?;
                    order.push(item.def_id);
                }
                _ => {}
            }
        }
        let mut items = Items::default();
        let mut functions: Vec<(DefId, &HirFunction)> = Vec::new();
        for item in &hir.items {
            if item
                .annotations
                .iter()
                .any(|a| !self.ignorable_annotation(a))
            {
                return Err(unsupported("annotation"));
            }
            match &item.kind {
                // A test function is not part of the program: `faber run`
                // runs the entry block only, and `faber test` is another route.
                HirItemKind::Function(function) if function.test.is_some() => {}
                // A generic function has no C body until it is instantiated at
                // a concrete type. One nothing calls contributes nothing to the
                // program (`faber run` runs the entry only), so it is skipped;
                // a call to one is refused where it is written.
                HirItemKind::Function(function) if !function.type_params.is_empty() => {
                    self.generics.insert(item.def_id);
                }
                HirItemKind::Function(function) => {
                    self.signature(item.def_id, function, None)?;
                    functions.push((item.def_id, &**function));
                }
                // Constants wait for every signature: a value built with a
                // genus's `creo` hook calls a method.
                HirItemKind::Constant(_)
                // Collected with the genera, whose types it shares.
                | HirItemKind::Enum(_)
                // An alias is resolved in the type table; a use of one that
                // names an unsupported type is rejected where it is used.
                | HirItemKind::TypeAlias(_)
                // A schema is an experimental application-owned heading with no
                // runtime effect; `faber run` declares it and runs the entry. A
                // use of the type is rejected where it is used.
                | HirItemKind::Schema(_) => {}
                HirItemKind::Struct(genus) => {
                    for method in &genus.methods {
                        self.signature(method.def_id, &method.func, Some(item.def_id))?;
                        functions.push((method.def_id, &method.func));
                    }
                }
                // A contract is a name for what genera provide; a value typed
                // as one is rejected where its type is classified.
                HirItemKind::Interface(interface) => {
                    if !interface.type_params.is_empty() {
                        return Err(unsupported("generic interface declaration"));
                    }
                }
                HirItemKind::Import(import) => {
                    if let Some(rejection) = self.import_rejection(import) {
                        return Err(rejection);
                    }
                }
            }
        }
        let constant_nodes = self.constant_nodes(hir);
        let init_order = constant_initialization_order(&constant_nodes)?;
        for index in init_order {
            let node = &constant_nodes[index];
            match node.source {
                ConstantSource::Module(item, constant) => {
                    let (declaration, initializer) = self.constant(item, constant)?;
                    items.constants.push_str(&declaration);
                    items.initializers.push_str(&initializer);
                }
                ConstantSource::Class(genus_id, constant_id) => {
                    let (declaration, initializer) = self.class_constant(genus_id, constant_id)?;
                    items.constants.push_str(&declaration);
                    items.initializers.push_str(&initializer);
                }
            }
        }
        items.genus_order = order;
        for (def_id, function) in functions {
            let raw = self.names.resolve_symbol(function.name);
            let exported = self.exported_functions.contains(raw);
            items.functions.push(FunctionText {
                def_id,
                prototype: self.prototype(def_id)?,
                definition: self.definition(def_id, function)?,
                exported,
            });
        }
        Ok(items)
    }

    fn constant_nodes<'a>(&self, hir: &'a HirModule) -> Vec<ConstantNode<'a>> {
        let mut nodes = Vec::new();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Constant(constant) => nodes.push(ConstantNode {
                    def_id: item.def_id,
                    label: self.names.resolve_symbol(constant.name).to_owned(),
                    value: &constant.value,
                    class_key: None,
                    source: ConstantSource::Module(item, constant),
                }),
                HirItemKind::Struct(genus) => {
                    let genus_name = self.names.resolve_symbol(genus.name);
                    for field in &genus.fields {
                        if field.is_static()
                            && let Some(value) = &field.init
                        {
                            nodes.push(ConstantNode {
                                def_id: field.def_id,
                                label: format!(
                                    "{}.{}",
                                    genus_name,
                                    self.names.resolve_symbol(field.name)
                                ),
                                value,
                                class_key: Some((item.def_id, field.name)),
                                source: ConstantSource::Class(item.def_id, field.def_id),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        nodes
    }

    /// What an `import` item means in the emission underway. Package emission
    /// carries a relative local import as the facts the assembly resolved, so
    /// the item itself is silent (`None`); every other import refuses by name
    /// exactly as the single-file route always has.
    fn import_rejection(&self, import: &radix_hir::HirImport) -> Option<CodegenError> {
        if self.package_mode && import.target.is_none() {
            let path = self.names.resolve_symbol(import.path);
            if path.starts_with("./") || path.starts_with("../") {
                // A local package import: its call surface travels as facts.
                return None;
            }
        }
        Some(unsupported("import (library modules)"))
    }

    /// One `extern` prototype per imported function a written call reached,
    /// in first-use order. The definition lives in the exporting unit.
    pub(crate) fn import_prototypes(&self) -> Result<String, CodegenError> {
        let mut out = String::new();
        for import in &self.used_imports {
            let ret = match &import.ret {
                Some(ty) => self.c_type(*ty)?,
                None => "void".to_owned(),
            };
            let mut slots = Vec::with_capacity(import.params.len() + 1);
            if self.arena {
                slots.push("faber_arena *".to_owned());
            }
            for (class, pointer) in &import.params {
                let c = self.c_type(*class)?;
                slots.push(if *pointer { format!("{c} *") } else { c });
            }
            let params = if slots.is_empty() {
                "void".to_owned()
            } else {
                slots.join(", ")
            };
            let space = if ret.ends_with('*') { "" } else { " " };
            writeln!(out, "{ret}{space}{}({params});", import.c_name).ok();
        }
        Ok(out)
    }

    /// A module constant: `static const` with its folded value, registered so
    /// reads of an integer constant fold too. Returns the file-scope
    /// declaration and the assignment `main` runs first, which is empty unless
    /// the value is built at run time: a list or genus, or a text, boolean or
    /// float expression that is not a literal, allocates or calls, and the
    /// arena that serves it belongs to `main`.
    fn constant(
        &mut self,
        item: &HirItem,
        constant: &HirConst,
    ) -> Result<(String, String), CodegenError> {
        if constant.statica.is_none() || constant.mutable || constant.is_await {
            return Err(unsupported("top-level store that is not a module constant"));
        }
        let Some(ty) = constant.ty.or(constant.value.ty) else {
            return Err(unsupported("module constant without a resolved type"));
        };
        let class = classify(self.types, ty)?;
        let value = self.expr(&constant.value)?;
        if value.value != Value::from(class) || (class == Ty::Int && value.constant.is_none()) {
            return Err(unsupported("module constant without a folded value"));
        }
        self.need_class(class);
        let raw = self.names.resolve_symbol(constant.name);
        let name = self.items_scope.claim(&format!("k_{raw}"));
        let literal = file_scope_initializer(&value, &constant.value);
        let (declaration, initializer) = if literal {
            (
                format!(
                    "static {} = {};\n",
                    self.declare(class, &name, false)?,
                    value.text
                ),
                String::new(),
            )
        } else {
            (
                format!("static {};\n", self.declare(class, &name, true)?),
                format!("    {name} = {};\n", value.text),
            )
        };
        self.locals.insert(
            item.def_id,
            Local {
                name,
                ty: class,
                constant: value.constant,
            },
        );
        Ok((declaration, initializer))
    }

    /// Check a function against the subset and record its C signature.
    fn signature(
        &mut self,
        def_id: DefId,
        function: &HirFunction,
        receiver: Option<DefId>,
    ) -> Result<(), CodegenError> {
        if !function.type_params.is_empty() {
            return Err(unsupported("generic function"));
        }
        if function.is_async || function.is_generator {
            return Err(unsupported("async or generator function"));
        }
        if function.is_kernel
            || function.nucleum_fragment
            || function.is_vertex
            || function.is_fragment
        {
            return Err(unsupported("device function"));
        }
        let err = if let Some(err_ty) = function.err_ty {
            if is_void_or_none(self.types, err_ty) {
                return Err(unsupported("void or none error channel type"));
            }
            let class = classify(self.types, err_ty)?;
            if !self.c_type(class)?.ends_with('*') {
                return Err(unsupported("scalar error channel type"));
            }
            self.need_class(class);
            // The channel's carrier is declared in the runtime header.
            self.support.need(crate::helpers::Helper::Trap);
            Some(class)
        } else {
            None
        };
        if function.cli_args.is_some() || function.test.is_some() {
            return Err(unsupported("command or test function"));
        }
        if function.body.is_none() {
            return Err(unsupported("function without a body"));
        }
        let mut params = Vec::with_capacity(function.params.len());
        let mut pointees = Vec::with_capacity(function.params.len());
        let mut omissions = Vec::with_capacity(function.params.len());
        for param in &function.params {
            let (class, pointee, omission) = self.signature_parameter(param)?;
            omissions.push(omission);
            pointees.push(pointee);
            params.push(class);
        }
        let Some(ret_ty) = function.ret_ty else {
            return Err(unsupported("function without a resolved return type"));
        };
        let ret = returns(self.types, ret_ty)?;
        // The result type is spelled in the prototype, so a program whose
        // only use of `bool` or `int64_t` is a signature still needs the header.
        if let Some(class) = ret {
            self.need_class(class);
        }
        let raw = self.names.resolve_symbol(function.name).to_owned();
        let exported = receiver.is_none() && self.exported_functions.contains(&raw);
        // An exported function's symbol is the name both sides agree on: the
        // package assembly derives `f_<export name>` for the importer's
        // prototype, so the definition must claim exactly that spelling.
        let name = if exported {
            let candidate = crate::items::sanitize_export_name(&raw);
            let claimed = self.items_scope.claim(&candidate);
            if claimed != candidate {
                return Err(unsupported("exported function whose C symbol collides"));
            }
            // External linkage always carries a prototype, and the
            // unused-function mark never applies.
            self.called.insert(def_id);
            claimed
        } else {
            let prefix = match receiver {
                Some(genus) => match self.genera.get(&genus) {
                    Some(genus) => genus.c_name.clone(),
                    None => return Err(unsupported("method of a genus outside the program")),
                },
                None => "f".to_owned(),
            };
            self.items_scope.claim(&format!("{prefix}_{raw}"))
        };
        self.functions.insert(
            def_id,
            Function {
                name,
                params,
                pointee: pointees,
                omissions,
                ret,
                err,
                receiver,
            },
        );
        Ok(())
    }

    /// Classify one signature parameter and its omission and access mode.
    fn signature_parameter(
        &mut self,
        param: &radix_hir::HirParam,
    ) -> Result<(Ty, bool, Omission), CodegenError> {
        // A `ref`/`mut` scalar parameter is a pointer to the caller's cell.
        let pointee = crate::ty::classify_ref(self.types, param.ty)?;
        let class = match pointee {
            Some(class) => class,
            None => classify(self.types, param.ty)?,
        };
        // A bare `optional` slot is the optional of its declared type: a
        // call that omits it passes none. `optional coalesce <expr>` is
        // the declared type alone, because the call site fills the
        // default (the runner does this in `lower_direct_call_args`).
        let class = match (param.optional, param.default.is_some()) {
            (true, false) => {
                // The C storage is the optional of the declared type; the
                // HIR type stays the payload, so a body read narrows only
                // where the typechecker proved it present.
                match Inner::from_ty(class) {
                    Some(inner) => Ty::Opt(inner),
                    None => {
                        return Err(unsupported(
                            "optional parameter of a sized integer or optional",
                        ));
                    }
                }
            }
            _ => class,
        };
        let omission = match (param.optional, &param.default) {
            (true, Some(default)) => Omission::Default(default.clone()),
            (true, None) => Omission::Omitted,
            (false, _) => Omission::Required,
        };
        self.need_class(class);
        // `ref` / `mut` on a list or genus passes the caller's pointer,
        // which is what an unmarked one passes too. A scalar pointer is
        // the same idea for a cell. `ref string` is the identity pointer a
        // plain string already is; `mut string` would need a pointer to the
        // caller's pointer, which this subset does not emit.
        let shared = matches!(class, Ty::List(_) | Ty::Genus(_));
        match param.mode {
            HirParamMode::Owned | HirParamMode::Ex => {}
            HirParamMode::De if shared || pointee.is_some() || class == Ty::Text => {}
            HirParamMode::In if shared || pointee.is_some() => {}
            HirParamMode::De | HirParamMode::In | HirParamMode::Axis => {
                return Err(unsupported(
                    "parameter access marker on a scalar, own, or axis",
                ));
            }
        }
        Ok((class, pointee.is_some(), omission))
    }

    /// `<ret> f_name(<params>)`, without storage class or terminator.
    /// Parameter names come from the definition, so the prototype is claimed
    /// there.
    fn prototype(&self, def_id: DefId) -> Result<String, CodegenError> {
        let Some(function) = self.functions.get(&def_id) else {
            return Err(unsupported("function without a recorded signature"));
        };
        let ret = match function.ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        let mut slots = Vec::with_capacity(function.params.len() + 2);
        if self.arena {
            slots.push("faber_arena *".to_owned());
        }
        if let Some(genus) = function.receiver {
            slots.push(self.c_type(Ty::Genus(genus))?);
        }
        for (ty, pointer) in function.params.iter().zip(&function.pointee) {
            let c = self.c_type(*ty)?;
            slots.push(if *pointer { format!("{c} *") } else { c });
        }
        if function.err.is_some() {
            slots.push("faber_chan *".to_owned());
        }
        let params = if slots.is_empty() {
            "void".to_owned()
        } else {
            slots.join(", ")
        };
        let space = if ret.ends_with('*') { "" } else { " " };
        Ok(format!("{ret}{space}{}({params})", function.name))
    }

    fn definition(
        &mut self,
        def_id: DefId,
        function: &HirFunction,
    ) -> Result<String, CodegenError> {
        let Some(signature) = self.functions.get(&def_id) else {
            return Err(unsupported("function without a recorded signature"));
        };
        let (name, param_types, pointees, ret, err, receiver) = (
            signature.name.clone(),
            signature.params.clone(),
            signature.pointee.clone(),
            signature.ret,
            signature.err,
            signature.receiver,
        );
        self.scope = Namer::program_scope();
        self.loops = 0;
        self.current = Some(def_id);
        self.returns = ret.map_or(Returns::Void, Returns::Value);
        let (mut params, param_names) =
            self.definition_parameters(function, &param_types, &pointees, receiver)?;
        if err.is_some() {
            params.push("faber_chan *faber_e".to_owned());
        }
        let mut body = String::new();
        let Some(block) = &function.body else {
            return Err(unsupported("function without a body"));
        };
        self.block(&mut body, block)?;
        // Every function takes the arena; one that neither allocates nor calls
        // still declares it, so the parameter is marked used.
        if self.arena && !crate::mentions_arena(&body) {
            body.insert_str(0, "    (void)faber_a;\n");
        }
        // A parameter the body never reads is still declared (an `optional`
        // slot a callee ignores is one); mark it used so
        // `-Werror=unused-parameter` stays quiet.
        for name in param_names {
            if !crate::mentions_name(&body, &name) {
                body.insert_str(0, &format!("    (void){name};\n"));
            }
        }
        if err.is_some() && !crate::mentions_name(&body, "faber_e") {
            body.insert_str(0, "    (void)faber_e;\n");
        }
        // Typecheck proves every path of a function with a result returns; C
        // cannot always see that (`-Wreturn-type`), so a body that does not end
        // in `return` gets an unreachable trap rather than undefined behavior.
        let ends_in_return = block
            .statements
            .last()
            .is_some_and(|statement| matches!(statement.kind, HirStatementKind::Redde(_)));
        if ret.is_some() && !ends_in_return {
            self.support.need(crate::helpers::Helper::Trap);
            body.push_str("    faber_trap(\"function ended without a return\");\n");
        }
        if err.is_some() && !crate::mentions_name(&body, "faber_fail") {
            // Keep the mandated failure label warning-free when the declared
            // channel has no throwing site in this body.
            body.push_str("    if (0) goto faber_fail;\n");
        }
        if err.is_some() {
            let failure_return = match ret {
                Some(class) => format!("return {};", zero_of(self, class)?),
                None => "return;".to_owned(),
            };
            write!(body, "faber_fail:\n    {failure_return}\n").ok();
        }
        let ret_text = match ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        let space = if ret_text.ends_with('*') { "" } else { " " };
        let params = if params.is_empty() {
            "void".to_owned()
        } else {
            params.join(", ")
        };
        Ok(format!("{ret_text}{space}{name}({params}) {{\n{body}}}\n"))
    }

    /// Declare the arena, receiver, and named parameters for a definition.
    fn definition_parameters(
        &mut self,
        function: &HirFunction,
        param_types: &[Ty],
        pointees: &[bool],
        receiver: Option<DefId>,
    ) -> Result<(Vec<String>, Vec<String>), CodegenError> {
        let mut params = Vec::with_capacity(function.params.len() + 2);
        let mut param_names = Vec::with_capacity(function.params.len());
        if self.arena {
            params.push("faber_arena *faber_a".to_owned());
        }
        // `self` lowers to a path to the genus's own definition.
        if let Some(genus) = receiver {
            params.push(self.declare(Ty::Genus(genus), "faber_self", true)?);
            // A method body that never names `self` still declares the
            // receiver, so mark it used below like any other parameter.
            param_names.push("faber_self".to_owned());
            self.locals.insert(
                genus,
                Local {
                    name: "faber_self".to_owned(),
                    ty: Ty::Genus(genus),
                    constant: None,
                },
            );
        }
        for (index, (param, ty)) in function
            .params
            .iter()
            .zip(param_types.iter().copied())
            .enumerate()
        {
            let Some(kind) = self.names.binding_kind(param.def_id) else {
                return Err(unsupported("parameter the name catalog does not classify"));
            };
            let raw = self.names.resolve_symbol(param.name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            self.need_class(ty);
            // A `ref`/`mut` scalar parameter is a pointer; the body read and
            // store go through it (`Emitter::path`/`Emitter::assign`).
            if pointees.get(index).copied().unwrap_or(false) {
                self.ref_params.insert(param.def_id);
                params.push(format!("{} *{c_name}", self.c_type(ty)?));
            } else {
                params.push(self.declare(ty, &c_name, true)?);
            }
            param_names.push(c_name.clone());
            self.locals.insert(
                param.def_id,
                Local {
                    name: c_name,
                    ty,
                    constant: None,
                },
            );
        }
        Ok((params, param_names))
    }
}

fn is_void_or_none(types: &radix_types::TypeTable, ty: radix_types::TypeId) -> bool {
    match types.get(ty) {
        radix_types::Type::Alias(_, inner) => is_void_or_none(types, *inner),
        radix_types::Type::Primitive(
            radix_types::Primitive::Vacuum
            | radix_types::Primitive::Nihil
            | radix_types::Primitive::Numquam,
        ) => true,
        _ => false,
    }
}

fn zero_of(emitter: &Emitter<'_>, class: Ty) -> Result<String, CodegenError> {
    let c_type = emitter.c_type(class)?;
    if c_type.ends_with('*') {
        Ok("NULL".to_owned())
    } else if class == Ty::Decimal {
        Ok("(faber_dec){0}".to_owned())
    } else if matches!(
        class,
        Ty::Int
            | Ty::Bool
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_)
            | Ty::None
    ) {
        Ok("0".to_owned())
    } else {
        Ok(format!("({c_type}){{0}}"))
    }
}
