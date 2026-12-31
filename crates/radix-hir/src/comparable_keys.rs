//! Generic type-parameter `comparable` constraint inference over HIR.
//!
//! Computes, per generic declaration, which typus parameter positions appear as
//! map keys or set elements (directly or transitively through applied generic
//! types, generic calls, or method calls). Optional types (`Option<T>`) are
//! pointer-backed in Go and therefore always comparable regardless of `T`, so
//! peeling stops at `Type::Option`.

use crate::visit::HirVisitor;
use crate::{
    DefId, HirEnum, HirExpression, HirExpressionKind, HirFunction, HirInterface, HirItemKind,
    HirLocal, HirModule, HirParam, HirStruct, HirTypeParam,
};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Symbol;
use radix_types::{AppliedArg, Type, TypeId, TypeTable};

type FuncSigParams = (Vec<(Option<Symbol>, TypeId)>, Option<TypeId>);

/// Precomputed `comparable` flags and parameter names for imported items.
#[derive(Debug, Default, Clone)]
pub struct ImportedComparableParams {
    /// Precomputed `comparable` flags for imported nominals and selectively
    /// imported functions, keyed by importer `DefId`.
    pub nominals: FxHashMap<DefId, Vec<bool>>,
    /// Precomputed `comparable` flags for imported module functions, keyed by
    /// `(module_def_id, member_name)`.
    pub funcs: FxHashMap<(DefId, Symbol), Vec<bool>>,
    /// Declared parameter names for imported module functions, keyed by
    /// `(module_def_id, member_name)`.
    pub ns_func_param_names: FxHashMap<(DefId, Symbol), Vec<Symbol>>,
    /// Declared parameter names for selectively imported functions, keyed by
    /// importer `DefId`.
    pub def_func_param_names: FxHashMap<DefId, Vec<Symbol>>,
}

/// Collect `comparable` parameter flags for every generic declaration in `hir`,
/// seeded with precomputed flags and parameter names for imported declarations.
#[must_use]
pub fn collect_comparable_type_params(
    hir: &HirModule,
    types: &TypeTable,
    imported: &ImportedComparableParams,
) -> FxHashMap<DefId, Vec<bool>> {
    let mut decl_params: FxHashMap<DefId, Vec<Symbol>> = FxHashMap::default();
    let mut comparable_indices: FxHashMap<DefId, Vec<bool>> = imported.nominals.clone();
    let mut method_defs: FxHashMap<(DefId, Symbol), DefId> = FxHashMap::default();
    let mut func_sigs: FxHashMap<DefId, FuncSigParams> = FxHashMap::default();

    let mut register_params = |def_id: DefId, type_params: &[HirTypeParam]| {
        let names: Vec<Symbol> = HirTypeParam::typus_params(type_params)
            .map(|param| param.name)
            .collect();
        if !names.is_empty() {
            comparable_indices.insert(def_id, vec![false; names.len()]);
            decl_params.insert(def_id, names);
        }
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                register_params(item.def_id, &func.type_params);
                if !func.type_params.is_empty() {
                    func_sigs.insert(
                        item.def_id,
                        (
                            func.params.iter().map(|p| (Some(p.name), p.ty)).collect(),
                            func.ret_ty,
                        ),
                    );
                }
            }
            HirItemKind::Struct(strukt) => {
                register_params(item.def_id, &strukt.type_params);
                for method in &strukt.methods {
                    method_defs.insert((item.def_id, method.func.name), method.def_id);
                    register_params(method.def_id, &method.func.type_params);
                    if !method.func.type_params.is_empty() {
                        func_sigs.insert(
                            method.def_id,
                            (
                                method
                                    .func
                                    .params
                                    .iter()
                                    .map(|p| (Some(p.name), p.ty))
                                    .collect(),
                                method.func.ret_ty,
                            ),
                        );
                    }
                }
            }
            HirItemKind::Enum(enum_item) => register_params(item.def_id, &enum_item.type_params),
            HirItemKind::Interface(interface) => {
                register_params(item.def_id, &interface.type_params);
            }
            HirItemKind::TypeAlias(alias) => register_params(item.def_id, &alias.type_params),
            _ => {}
        }
    }
    if decl_params.is_empty() {
        return comparable_indices;
    }

    loop {
        let mut changed = false;
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) if decl_params.contains_key(&item.def_id) => {
                    let found = collect_comparable_for_function_inner(
                        types,
                        func,
                        &comparable_indices,
                        &method_defs,
                        imported,
                        &decl_params,
                        &func_sigs,
                    );
                    changed |=
                        update_flags(item.def_id, &found, &decl_params, &mut comparable_indices);
                }
                HirItemKind::Struct(strukt) => {
                    if decl_params.contains_key(&item.def_id) {
                        let found = collect_comparable_for_struct_inner(
                            types,
                            strukt,
                            &comparable_indices,
                            &method_defs,
                            imported,
                            &decl_params,
                            &func_sigs,
                        );
                        changed |= update_flags(
                            item.def_id,
                            &found,
                            &decl_params,
                            &mut comparable_indices,
                        );
                    }
                    for method in &strukt.methods {
                        if decl_params.contains_key(&method.def_id) {
                            let found = collect_comparable_for_function_inner(
                                types,
                                &method.func,
                                &comparable_indices,
                                &method_defs,
                                imported,
                                &decl_params,
                                &func_sigs,
                            );
                            changed |= update_flags(
                                method.def_id,
                                &found,
                                &decl_params,
                                &mut comparable_indices,
                            );
                        }
                    }
                }
                HirItemKind::Enum(enum_item) if decl_params.contains_key(&item.def_id) => {
                    let found = collect_comparable_for_enum(
                        types,
                        enum_item,
                        &comparable_indices,
                        &method_defs,
                        &imported.funcs,
                    );
                    changed |=
                        update_flags(item.def_id, &found, &decl_params, &mut comparable_indices);
                }
                HirItemKind::Interface(interface) if decl_params.contains_key(&item.def_id) => {
                    let found = collect_comparable_for_interface(
                        types,
                        interface,
                        &comparable_indices,
                        &method_defs,
                        &imported.funcs,
                    );
                    changed |=
                        update_flags(item.def_id, &found, &decl_params, &mut comparable_indices);
                }
                HirItemKind::TypeAlias(alias) if decl_params.contains_key(&item.def_id) => {
                    let mut collector = ComparableParamCollector::new(
                        types,
                        &comparable_indices,
                        &method_defs,
                        &imported.funcs,
                        &decl_params,
                        &func_sigs,
                    )
                    .with_imported_param_names(
                        &imported.ns_func_param_names,
                        &imported.def_func_param_names,
                    );
                    collector.collect_ty(alias.ty);
                    changed |= update_flags(
                        item.def_id,
                        &collector.comparable,
                        &decl_params,
                        &mut comparable_indices,
                    );
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    comparable_indices
}

fn update_flags(
    def_id: DefId,
    found: &FxHashSet<Symbol>,
    decl_params: &FxHashMap<DefId, Vec<Symbol>>,
    comparable_indices: &mut FxHashMap<DefId, Vec<bool>>,
) -> bool {
    let Some(names) = decl_params.get(&def_id) else {
        return false;
    };
    let Some(flags) = comparable_indices.get_mut(&def_id) else {
        return false;
    };
    let mut changed = false;
    for (idx, name) in names.iter().enumerate() {
        if found.contains(name) && !flags[idx] {
            flags[idx] = true;
            changed = true;
        }
    }
    changed
}

/// Collect comparable parameter symbols referenced by `func`.
#[must_use]
pub fn collect_comparable_for_function(
    types: &TypeTable,
    func: &HirFunction,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported_funcs: &FxHashMap<(DefId, Symbol), Vec<bool>>,
) -> FxHashSet<Symbol> {
    let empty_decl_params = FxHashMap::default();
    let empty_func_sigs = FxHashMap::default();
    let imported = ImportedComparableParams {
        funcs: imported_funcs.clone(),
        ..Default::default()
    };
    collect_comparable_for_function_inner(
        types,
        func,
        comparable_indices,
        method_defs,
        &imported,
        &empty_decl_params,
        &empty_func_sigs,
    )
}

fn collect_comparable_for_function_inner(
    types: &TypeTable,
    func: &HirFunction,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported: &ImportedComparableParams,
    decl_params: &FxHashMap<DefId, Vec<Symbol>>,
    func_sigs: &FxHashMap<DefId, FuncSigParams>,
) -> FxHashSet<Symbol> {
    if func.type_params.is_empty() {
        return FxHashSet::default();
    }
    let mut collector = ComparableParamCollector::new(
        types,
        comparable_indices,
        method_defs,
        &imported.funcs,
        decl_params,
        func_sigs,
    )
    .with_imported_param_names(
        &imported.ns_func_param_names,
        &imported.def_func_param_names,
    );
    collector.collect_function(func);
    collector.comparable
}

/// Collect comparable parameter symbols referenced by `strukt` (fields and methods).
#[must_use]
pub fn collect_comparable_for_struct(
    types: &TypeTable,
    strukt: &HirStruct,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported_funcs: &FxHashMap<(DefId, Symbol), Vec<bool>>,
) -> FxHashSet<Symbol> {
    let empty_decl_params = FxHashMap::default();
    let empty_func_sigs = FxHashMap::default();
    let imported = ImportedComparableParams {
        funcs: imported_funcs.clone(),
        ..Default::default()
    };
    collect_comparable_for_struct_inner(
        types,
        strukt,
        comparable_indices,
        method_defs,
        &imported,
        &empty_decl_params,
        &empty_func_sigs,
    )
}

fn collect_comparable_for_struct_inner(
    types: &TypeTable,
    strukt: &HirStruct,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported: &ImportedComparableParams,
    decl_params: &FxHashMap<DefId, Vec<Symbol>>,
    func_sigs: &FxHashMap<DefId, FuncSigParams>,
) -> FxHashSet<Symbol> {
    if strukt.type_params.is_empty() {
        return FxHashSet::default();
    }
    let mut collector = ComparableParamCollector::new(
        types,
        comparable_indices,
        method_defs,
        &imported.funcs,
        decl_params,
        func_sigs,
    )
    .with_imported_param_names(
        &imported.ns_func_param_names,
        &imported.def_func_param_names,
    );
    for field in &strukt.fields {
        collector.collect_ty(field.ty);
    }
    for method in &strukt.methods {
        collector.collect_function(&method.func);
    }
    collector.comparable
}

/// Collect comparable parameter symbols referenced by `interface`.
#[must_use]
pub fn collect_comparable_for_interface(
    types: &TypeTable,
    interface: &HirInterface,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported_funcs: &FxHashMap<(DefId, Symbol), Vec<bool>>,
) -> FxHashSet<Symbol> {
    if interface.type_params.is_empty() {
        return FxHashSet::default();
    }
    let empty_decl_params = FxHashMap::default();
    let empty_func_sigs = FxHashMap::default();
    let mut collector = ComparableParamCollector::new(
        types,
        comparable_indices,
        method_defs,
        imported_funcs,
        &empty_decl_params,
        &empty_func_sigs,
    );
    for method in &interface.methods {
        for param in &method.params {
            collector.collect_ty(param.ty);
        }
        if let Some(ret_ty) = method.ret_ty {
            collector.collect_ty(ret_ty);
        }
        if let Some(err_ty) = method.err_ty {
            collector.collect_ty(err_ty);
        }
    }
    collector.comparable
}

/// Collect comparable parameter symbols referenced by `enum_item`.
#[must_use]
pub fn collect_comparable_for_enum(
    types: &TypeTable,
    enum_item: &HirEnum,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
    method_defs: &FxHashMap<(DefId, Symbol), DefId>,
    imported_funcs: &FxHashMap<(DefId, Symbol), Vec<bool>>,
) -> FxHashSet<Symbol> {
    if enum_item.type_params.is_empty() {
        return FxHashSet::default();
    }
    let empty_decl_params = FxHashMap::default();
    let empty_func_sigs = FxHashMap::default();
    let mut collector = ComparableParamCollector::new(
        types,
        comparable_indices,
        method_defs,
        imported_funcs,
        &empty_decl_params,
        &empty_func_sigs,
    );
    for field in &enum_item.commune_fields {
        collector.collect_ty(field.ty);
    }
    for variant in &enum_item.variants {
        for field in &variant.fields {
            collector.collect_ty(field.ty);
        }
    }
    collector.comparable
}

struct ComparableParamCollector<'a> {
    types: &'a TypeTable,
    comparable_indices: &'a FxHashMap<DefId, Vec<bool>>,
    method_defs: &'a FxHashMap<(DefId, Symbol), DefId>,
    imported_funcs: &'a FxHashMap<(DefId, Symbol), Vec<bool>>,
    ns_func_param_names: Option<&'a FxHashMap<(DefId, Symbol), Vec<Symbol>>>,
    def_func_param_names: Option<&'a FxHashMap<DefId, Vec<Symbol>>>,
    decl_params: &'a FxHashMap<DefId, Vec<Symbol>>,
    func_sigs: &'a FxHashMap<DefId, FuncSigParams>,
    visited: FxHashSet<TypeId>,
    comparable: FxHashSet<Symbol>,
}

impl<'a> ComparableParamCollector<'a> {
    fn new(
        types: &'a TypeTable,
        comparable_indices: &'a FxHashMap<DefId, Vec<bool>>,
        method_defs: &'a FxHashMap<(DefId, Symbol), DefId>,
        imported_funcs: &'a FxHashMap<(DefId, Symbol), Vec<bool>>,
        decl_params: &'a FxHashMap<DefId, Vec<Symbol>>,
        func_sigs: &'a FxHashMap<DefId, FuncSigParams>,
    ) -> Self {
        Self {
            types,
            comparable_indices,
            method_defs,
            imported_funcs,
            ns_func_param_names: None,
            def_func_param_names: None,
            decl_params,
            func_sigs,
            visited: FxHashSet::default(),
            comparable: FxHashSet::default(),
        }
    }

    fn with_imported_param_names(
        mut self,
        ns_func_param_names: &'a FxHashMap<(DefId, Symbol), Vec<Symbol>>,
        def_func_param_names: &'a FxHashMap<DefId, Vec<Symbol>>,
    ) -> Self {
        self.ns_func_param_names = Some(ns_func_param_names);
        self.def_func_param_names = Some(def_func_param_names);
        self
    }

    fn collect_ty(&mut self, ty: TypeId) {
        if !self.visited.insert(ty) {
            return;
        }
        match self.types.get(ty) {
            Type::Map(key, value) => {
                collect_comparable_key_params(
                    *key,
                    self.types,
                    &mut FxHashSet::default(),
                    &mut self.comparable,
                );
                self.collect_ty(*key);
                self.collect_ty(*value);
            }
            Type::Set(elem) => {
                collect_comparable_key_params(
                    *elem,
                    self.types,
                    &mut FxHashSet::default(),
                    &mut self.comparable,
                );
                self.collect_ty(*elem);
            }
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _) => self.collect_ty(*inner),
            Type::Ledger(a, b) | Type::PromiseFailable(a, b) | Type::AsyncCursor(a, b) => {
                self.collect_ty(*a);
                self.collect_ty(*b);
            }
            Type::Record(fields) => {
                for field_ty in fields.values() {
                    self.collect_ty(*field_ty);
                }
            }
            Type::Func(sig) => {
                for param in &sig.params {
                    self.collect_ty(param.ty);
                }
                self.collect_ty(sig.ret);
                if let Some(err) = sig.err {
                    self.collect_ty(err);
                }
            }
            Type::Applied(base, args) => {
                self.collect_ty(*base);
                if let Some(base_def) =
                    applied_base_def_id(self.types, *base, self.comparable_indices)
                    && let Some(required) = self.comparable_indices.get(&base_def)
                {
                    self.propagate_required_type_args(required, args);
                }
                for arg in args {
                    if let AppliedArg::Type(arg_ty) = arg {
                        self.collect_ty(*arg_ty);
                    }
                }
            }
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                for member in members {
                    self.collect_ty(*member);
                }
            }
            Type::Point(space) | Type::Field { domain: space, .. } => {
                fn collect_space_ref(
                    collector: &mut ComparableParamCollector<'_>,
                    space: &radix_types::SpaceRef,
                ) {
                    match space {
                        radix_types::SpaceRef::Named(_) => {}
                        radix_types::SpaceRef::Specialize { base, args } => {
                            collect_space_ref(collector, base);
                            for arg in args {
                                if let AppliedArg::Type(arg_ty) = arg {
                                    collector.collect_ty(*arg_ty);
                                }
                            }
                        }
                        radix_types::SpaceRef::Refine { base, .. }
                        | radix_types::SpaceRef::Apply { base, .. } => {
                            collect_space_ref(collector, base);
                        }
                        radix_types::SpaceRef::Mapping {
                            domain: left,
                            codomain: right,
                        }
                        | radix_types::SpaceRef::Binder {
                            domain: left,
                            body: right,
                            ..
                        }
                        | radix_types::SpaceRef::Binary { left, right, .. }
                        | radix_types::SpaceRef::Relation { left, right } => {
                            collect_space_ref(collector, left);
                            collect_space_ref(collector, right);
                        }
                    }
                }
                collect_space_ref(self, space);
                if let Type::Field { element, .. } = self.types.get(ty) {
                    self.collect_ty(*element);
                }
            }
            Type::Rational
            | Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Space(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Error => {}
        }
    }

    fn collect_function(&mut self, func: &HirFunction) {
        if let Some(ret_ty) = func.ret_ty {
            self.collect_ty(ret_ty);
        }
        if let Some(err_ty) = func.err_ty {
            self.collect_ty(err_ty);
        }
        crate::visit::walk_function(self, func);
    }

    fn propagate_required_type_args(&mut self, required: &[bool], args: &[AppliedArg]) {
        let mut type_arg_idx = 0;
        for arg in args {
            if let AppliedArg::Type(arg_ty) = arg {
                if required.get(type_arg_idx).copied().unwrap_or(false) {
                    collect_comparable_key_params(
                        *arg_ty,
                        self.types,
                        &mut FxHashSet::default(),
                        &mut self.comparable,
                    );
                }
                type_arg_idx += 1;
            }
        }
    }

    fn propagate_call_flags(&mut self, required: &[bool], type_args: &[TypeId]) {
        for (idx, arg_ty) in type_args.iter().enumerate() {
            if required.get(idx).copied().unwrap_or(false) {
                collect_comparable_key_params(
                    *arg_ty,
                    self.types,
                    &mut FxHashSet::default(),
                    &mut self.comparable,
                );
            }
        }
    }

    fn propagate_inferred_def_call(
        &mut self,
        callee_def: DefId,
        required: &[bool],
        args: &[crate::HirCallArg],
        expr_ty: Option<TypeId>,
        callee_ty: Option<TypeId>,
    ) {
        if let Some(param_names) = self.decl_params.get(&callee_def)
            && let Some((param_tys, ret_ty)) = self.func_sigs.get(&callee_def)
        {
            self.propagate_inferred_from_sig(
                required,
                param_names,
                param_tys,
                *ret_ty,
                args,
                expr_ty,
            );
            return;
        }
        let imported_param_names = self
            .def_func_param_names
            .and_then(|map| map.get(&callee_def).map(Vec::as_slice));
        self.propagate_inferred_from_callee_ty(
            required,
            callee_ty,
            imported_param_names,
            args,
            expr_ty,
        );
    }

    fn propagate_inferred_from_callee_ty(
        &mut self,
        required: &[bool],
        callee_ty: Option<TypeId>,
        imported_param_names: Option<&[Symbol]>,
        args: &[crate::HirCallArg],
        expr_ty: Option<TypeId>,
    ) {
        let Some(callee_ty) = callee_ty else {
            return;
        };
        let Type::Func(sig) = self.types.get(callee_ty) else {
            return;
        };
        let param_names: Vec<Symbol> = sig
            .type_params
            .iter()
            .filter(|p| p.sort == radix_types::GenericParamSort::Type)
            .map(|p| p.name)
            .collect();
        let param_tys: Vec<(Option<Symbol>, TypeId)> = sig
            .params
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                (
                    imported_param_names.and_then(|names| names.get(idx).copied()),
                    p.ty,
                )
            })
            .collect();
        self.propagate_inferred_from_sig(
            required,
            &param_names,
            &param_tys,
            Some(sig.ret),
            args,
            expr_ty,
        );
    }

    fn propagate_inferred_from_sig(
        &mut self,
        required: &[bool],
        param_names: &[Symbol],
        param_tys: &[(Option<Symbol>, TypeId)],
        ret_ty: Option<TypeId>,
        args: &[crate::HirCallArg],
        expr_ty: Option<TypeId>,
    ) {
        let mut subst: FxHashMap<Symbol, TypeId> = FxHashMap::default();
        let mut positional_idx = 0usize;
        for arg in args {
            let pattern_ty = if let Some(arg_name) = arg.name {
                param_tys
                    .iter()
                    .find_map(|(param_name, ty)| (*param_name == Some(arg_name)).then_some(*ty))
            } else {
                let ty = param_tys.get(positional_idx).map(|(_, ty)| *ty);
                positional_idx += 1;
                ty
            };
            if let (Some(pattern_ty), Some(arg_ty)) = (pattern_ty, arg.expr.ty) {
                infer_type_param_subst(self.types, pattern_ty, arg_ty, &mut subst);
            }
        }
        if let (Some(ret_pattern), Some(ret_concrete)) = (ret_ty, expr_ty) {
            infer_type_param_subst(self.types, ret_pattern, ret_concrete, &mut subst);
        }
        for (idx, param_name) in param_names.iter().enumerate() {
            if required.get(idx).copied().unwrap_or(false)
                && let Some(&arg_ty) = subst.get(param_name)
            {
                collect_comparable_key_params(
                    arg_ty,
                    self.types,
                    &mut FxHashSet::default(),
                    &mut self.comparable,
                );
            }
        }
    }
}

impl HirVisitor for ComparableParamCollector<'_> {
    fn visit_param(&mut self, param: &HirParam) {
        self.collect_ty(param.ty);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.collect_ty(ty);
        }
        crate::visit::walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.collect_ty(ty);
        }
        match &expr.kind {
            HirExpressionKind::Call(callee, type_args, args, _) => match &callee.kind {
                HirExpressionKind::Path(callee_def) => {
                    if let Some(required) = self.comparable_indices.get(callee_def) {
                        if type_args.is_empty() {
                            self.propagate_inferred_def_call(
                                *callee_def,
                                required,
                                args,
                                expr.ty,
                                callee.ty,
                            );
                        } else {
                            self.propagate_call_flags(required, type_args);
                        }
                    }
                }
                HirExpressionKind::Field(object, member) => {
                    if let HirExpressionKind::Path(module_def) = object.kind
                        && let Some(required) = self.imported_funcs.get(&(module_def, *member))
                    {
                        if type_args.is_empty() {
                            let imported_param_names = self
                                .ns_func_param_names
                                .and_then(|map| map.get(&(module_def, *member)).map(Vec::as_slice));
                            self.propagate_inferred_from_callee_ty(
                                required,
                                callee.ty,
                                imported_param_names,
                                args,
                                expr.ty,
                            );
                        } else {
                            self.propagate_call_flags(required, type_args);
                        }
                    }
                }
                _ => {}
            },
            HirExpressionKind::MethodCall(receiver, method_name, type_args, args, _) => {
                if let Some(receiver_ty) = receiver.ty
                    && let Some(owner_def) = receiver_owner_def_id(self.types, receiver_ty)
                    && let Some(&method_def) = self.method_defs.get(&(owner_def, *method_name))
                    && let Some(required) = self.comparable_indices.get(&method_def)
                {
                    if type_args.is_empty() {
                        self.propagate_inferred_def_call(method_def, required, args, expr.ty, None);
                    } else {
                        self.propagate_call_flags(required, type_args);
                    }
                }
            }
            _ => {}
        }
        crate::visit::walk_expr(self, expr);
    }
}

fn infer_type_param_subst(
    types: &TypeTable,
    mut pattern_ty: TypeId,
    mut concrete_ty: TypeId,
    subst: &mut FxHashMap<Symbol, TypeId>,
) {
    loop {
        match types.get(pattern_ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => pattern_ty = *inner,
            _ => break,
        }
    }
    loop {
        match types.get(concrete_ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => concrete_ty = *inner,
            _ => break,
        }
    }
    if let Type::Param(sym) = types.get(pattern_ty) {
        subst.entry(*sym).or_insert(concrete_ty);
        return;
    }
    match (types.get(pattern_ty), types.get(concrete_ty)) {
        (Type::Array(a), Type::Array(b))
        | (Type::Queue(a), Type::Queue(b))
        | (Type::Stack(a), Type::Stack(b))
        | (Type::Option(a), Type::Option(b))
        | (Type::Set(a), Type::Set(b))
        | (Type::Promise(a), Type::Promise(b))
        | (Type::Cursor(a), Type::Cursor(b))
        | (Type::Atomic(a), Type::Atomic(b))
        | (Type::Complex(a), Type::Complex(b)) => {
            infer_type_param_subst(types, *a, *b, subst);
        }
        (Type::Map(ak, av), Type::Map(bk, bv))
        | (Type::Ledger(ak, av), Type::Ledger(bk, bv))
        | (Type::PromiseFailable(ak, av), Type::PromiseFailable(bk, bv))
        | (Type::AsyncCursor(ak, av), Type::AsyncCursor(bk, bv)) => {
            infer_type_param_subst(types, *ak, *bk, subst);
            infer_type_param_subst(types, *av, *bv, subst);
        }
        (Type::Tuple(as_), Type::Tuple(bs)) => {
            for (a, b) in as_.iter().zip(bs.iter()) {
                infer_type_param_subst(types, *a, *b, subst);
            }
        }
        (Type::Applied(_, a_args), Type::Applied(_, b_args)) => {
            for (a, b) in a_args.iter().zip(b_args.iter()) {
                if let (AppliedArg::Type(at), AppliedArg::Type(bt)) = (a, b) {
                    infer_type_param_subst(types, *at, *bt, subst);
                }
            }
        }
        _ => {}
    }
}

fn collect_comparable_key_params(
    ty: TypeId,
    types: &TypeTable,
    visited: &mut FxHashSet<TypeId>,
    out: &mut FxHashSet<Symbol>,
) {
    if !visited.insert(ty) {
        return;
    }
    match types.get(ty) {
        Type::Param(sym) => {
            out.insert(*sym);
        }
        Type::Alias(_, inner) | Type::Ref(_, inner) => {
            collect_comparable_key_params(*inner, types, visited, out);
        }
        Type::Record(fields) => {
            for field_ty in fields.values() {
                collect_comparable_key_params(*field_ty, types, visited, out);
            }
        }
        Type::Tuple(members) => {
            for member in members {
                collect_comparable_key_params(*member, types, visited, out);
            }
        }
        Type::Applied(base, args) => {
            let mut resolved_base = *base;
            loop {
                match types.get(resolved_base) {
                    Type::Alias(_, inner) | Type::Ref(_, inner) => resolved_base = *inner,
                    _ => break,
                }
            }
            if matches!(
                types.get(resolved_base),
                Type::Struct(_) | Type::Interface(_) | Type::Enum(_)
            ) {
                return;
            }
            collect_comparable_key_params(resolved_base, types, visited, out);
            for arg in args {
                if let AppliedArg::Type(arg_ty) = arg {
                    collect_comparable_key_params(*arg_ty, types, visited, out);
                }
            }
        }
        // Option<T> emits as `*T` (always comparable as a pointer); slices,
        // maps, sets, and funcs are never comparable regardless of `K`.
        _ => {}
    }
}

fn applied_base_def_id(
    types: &TypeTable,
    mut ty: TypeId,
    comparable_indices: &FxHashMap<DefId, Vec<bool>>,
) -> Option<DefId> {
    loop {
        match types.get(ty) {
            Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
                return Some(*def_id);
            }
            Type::Alias(def_id, inner) => {
                if comparable_indices.contains_key(def_id) {
                    return Some(*def_id);
                }
                ty = *inner;
            }
            _ => return None,
        }
    }
}

fn receiver_owner_def_id(types: &TypeTable, mut ty: TypeId) -> Option<DefId> {
    loop {
        match types.get(ty) {
            Type::Struct(def_id) | Type::Interface(def_id) => return Some(*def_id),
            Type::Applied(base, _) | Type::Alias(_, base) | Type::Ref(_, base) => ty = *base,
            _ => return None,
        }
    }
}
