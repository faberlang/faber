//! Static HIR and type-table prepass helpers for Rust module code generation.
//!
//! Extracted from `module.rs` to keep individual source files compact.

#![allow(clippy::too_many_lines)]

use super::{CallableGenerics, FunctionParamInfo, RustCodegen};
use handroll::FxHashSet;
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirAnnotation, HirAnnotationValue, HirBlock, HirExpression, HirExpressionKind,
    HirFunction, HirItemKind, HirLiteral, HirModule, HirParam,
};
use radix_lexer::Symbol;
use radix_syntax::GenericParamKind;
use radix_types::{Type, TypeId, TypeTable};
use std::sync::Arc;

pub(super) fn struct_defs_with_list_windows(
    hir: &HirModule,
    types: &TypeTable,
) -> FxHashSet<DefId> {
    // Rust's generic window helper clones its slots. For nominal class values,
    // mutable fields need shared cells so that this shallow slot clone keeps
    // object state aliased while whole-slot replacement remains local.
    struct WindowElements<'a> {
        types: &'a TypeTable,
        structs: FxHashSet<DefId>,
    }

    impl HirVisitor for WindowElements<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(object, index) = &expr.kind
                && index.ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(self.types.peel_access_marker(ty).1),
                        Type::Range(..)
                    )
                })
                && let Some(object_ty) = object.ty
                && let Some(element) = list_element_for_type(self.types, object_ty)
                && let Some(def_id) = struct_type_def(self.types, element)
            {
                self.structs.insert(def_id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    fn list_element_for_type(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(*element),
            Type::Alias(_, inner) | Type::Ref(_, inner) => list_element_for_type(types, *inner),
            Type::Applied(base, _) => list_element_for_type(types, *base),
            _ => None,
        }
    }

    fn struct_type_def(types: &TypeTable, ty: TypeId) -> Option<DefId> {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Struct(def_id) => Some(*def_id),
            Type::Alias(_, inner) | Type::Ref(_, inner) => struct_type_def(types, *inner),
            Type::Applied(base, _) => struct_type_def(types, *base),
            _ => None,
        }
    }

    let mut visitor = WindowElements {
        types,
        structs: FxHashSet::default(),
    };
    visitor.visit_program(hir);
    visitor.structs
}

pub(super) fn has_read_modify_write_map_store(hir: &HirModule, types: &TypeTable) -> bool {
    struct ReadsMap<'a> {
        types: &'a TypeTable,
        binding: DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for ReadsMap<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Index(object, _) = &expr.kind
                && matches!(object.kind, HirExpressionKind::Path(def_id) if def_id == self.binding)
                && object.ty.is_some_and(|ty| {
                    crate::type_shape::type_id_is_map(
                        self.types.peel_access_marker(ty).1,
                        self.types,
                    )
                })
            {
                self.found = true;
            }
            if !self.found {
                radix_hir::visit::walk_expr(self, expr);
            }
        }
    }

    struct StoresMapReadModifyWrite<'a> {
        types: &'a TypeTable,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for StoresMapReadModifyWrite<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, value) = &expr.kind
                && let HirExpressionKind::Index(object, _) = &target.kind
                && let HirExpressionKind::Path(binding) = object.kind
                && object.ty.is_some_and(|ty| {
                    crate::type_shape::type_id_is_map(
                        self.types.peel_access_marker(ty).1,
                        self.types,
                    )
                })
            {
                let mut reads = ReadsMap {
                    types: self.types,
                    binding,
                    found: false,
                };
                radix_hir::visit::walk_expr(&mut reads, value);
                self.found |= reads.found;
            }
            if !self.found {
                radix_hir::visit::walk_expr(self, expr);
            }
        }
    }

    let mut visitor = StoresMapReadModifyWrite {
        types,
        found: false,
    };
    radix_hir::visit::walk_program(&mut visitor, hir);
    visitor.found
}

pub(super) fn param_info<'a>(
    param: &'a HirParam,
    generics: &CallableGenerics,
) -> FunctionParamInfo<'a> {
    FunctionParamInfo {
        def_id: param.def_id,
        ty: param.ty,
        mode: param.mode,
        inferred_borrow: None,
        optional: param.optional,
        default: param.default.as_ref(),
        default_literal: None,
        default_uncarried: false,
        generics: generics.clone(),
    }
}

pub(super) fn function_param_info(
    func: &HirFunction,
    genus: Arc<[Symbol]>,
) -> Vec<FunctionParamInfo<'_>> {
    let generics = CallableGenerics {
        genus,
        own: func.type_params.iter().map(|param| param.name).collect(),
        sizes: func
            .type_params
            .iter()
            .filter(|param| param.kind == GenericParamKind::Size)
            .map(|param| param.name)
            .collect(),
        ret: func.ret_ty,
    };
    func.params
        .iter()
        .map(|param| param_info(param, &generics))
        .collect()
}

pub(super) fn annotations_contain_family(
    annotations: &[HirAnnotation],
    codegen: &RustCodegen<'_>,
    family: &str,
) -> bool {
    annotations
        .iter()
        .any(|annotation| codegen.resolve_symbol(annotation.family) == family)
}

pub(super) fn json_annotation_nomen(annotation: &HirAnnotation) -> Option<Symbol> {
    let field = annotation.fields.iter().find(|field| {
        matches!(
            &field.value,
            HirAnnotationValue::String(_) | HirAnnotationValue::Expr(_)
        )
    })?;
    match &field.value {
        HirAnnotationValue::String(symbol) => Some(*symbol),
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::String(symbol)) => Some(*symbol),
            _ => None,
        },
        _ => None,
    }
}

/// Coordinate binders do not have an explicit type field in HIR. Their
/// checked path uses carry the narrowed type, so retain that fact for Rust
/// loop-carrier emission just as the element binder's declared type is kept.
pub(super) fn binding_use_type(def_id: DefId, block: &HirBlock) -> Option<TypeId> {
    struct BindingUseScan {
        def_id: DefId,
        found: Option<TypeId>,
    }

    impl radix_hir::visit::HirVisitor for BindingUseScan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_none()
                && let HirExpressionKind::Path(def) = &expr.kind
                && *def == self.def_id
            {
                self.found = expr.ty;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut scan = BindingUseScan {
        def_id,
        found: None,
    };
    scan.visit_block(block);
    scan.found
}

/// the default `numerus` walk cursor. `IteraRange` does not carry the checked
/// binder type that the N=1 `Itera` node carries; `None` means no body use
/// supplies `inf`.
pub(super) fn binder_use_type(
    types: &TypeTable,
    def_id: DefId,
    block: &HirBlock,
) -> Option<TypeId> {
    struct BinderUseScan<'a> {
        def_id: DefId,
        types: &'a TypeTable,
        found: Option<TypeId>,
    }

    impl radix_hir::visit::HirVisitor for BinderUseScan<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_none()
                && let HirExpressionKind::Path(def) = &expr.kind
                && *def == self.def_id
                && let Some(ty) = expr.ty
                && radix_types::numeric_width::numerus_integer_width(
                    self.types,
                    self.types.peel_access_marker(ty).1,
                ) == Some(radix_types::numeric_width::NumericWidth::Inf)
            {
                self.found = Some(ty);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut scan = BinderUseScan {
        def_id,
        types,
        found: None,
    };
    scan.visit_block(block);
    scan.found
}

/// Return whether a type contains an unresolved inference hole.
///
/// The semantic pass canonicalizes the HIR types that survive into codegen,
/// but the append-only type arena also retains intermediate record shapes from
/// before that canonicalization. Those stale shapes must not become Rust
/// carrier declarations: `Type::Infer` would render as `_`, which is invalid
/// in a struct field signature. Keep this guard at the declaration boundary so
/// only complete carriers receive generated names.
pub(super) fn type_contains_unresolved_hole(type_id: TypeId, types: &TypeTable) -> bool {
    fn visit(type_id: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(type_id) {
            return false;
        }
        match types.get(type_id) {
            Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::TensorEdgePolicy(_)
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. } => true,
            Type::Field { element: inner, .. }
            | Type::Array(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Heap { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Alias(_, inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => visit(*inner, types, seen),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => visit(*element, types, seen),
            Type::Map(key, value)
            | Type::Ledger(key, value)
            | Type::PromiseFailable(key, value)
            | Type::AsyncCursor(key, value) => {
                visit(*key, types, seen) || visit(*value, types, seen)
            }
            Type::Record(fields) => fields.values().any(|field| visit(*field, types, seen)),
            Type::Func(signature) => {
                signature
                    .params
                    .iter()
                    .any(|param| visit(param.ty, types, seen))
                    || visit(signature.ret, types, seen)
                    || signature.err.is_some_and(|err| visit(err, types, seen))
                    || signature.type_params.iter().any(|param| {
                        matches!(
                            &param.constraint,
                            radix_types::TypeParamConstraint::OneOf(members)
                                if members.iter().any(|ty| visit(*ty, types, seen))
                        )
                    })
            }
            Type::Applied(base, args) => {
                visit(*base, types, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => visit(*id, types, seen),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                members.iter().any(|member| visit(*member, types, seen))
            }
            Type::Primitive(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(_, _)
            | Type::ModularWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Bits(_)
            | Type::Pages { .. }
            | Type::SaturatingWord(_)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::Complex(_)
            | Type::Rational
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Space(_)
            | Type::Point(_)
            | Type::Error => false,
        }
    }

    visit(type_id, types, &mut FxHashSet::default())
}

pub(super) fn collect_cli_record_types(hir: &HirModule) -> FxHashSet<TypeId> {
    let mut records = FxHashSet::default();
    for item in &hir.items {
        if let HirItemKind::Function(function) = &item.kind
            && let Some(cli_args) = &function.cli_args
        {
            records.insert(cli_args.ty);
        }
    }

    if let Some(entry_name) = hir.entry_args_name {
        struct EntryCliRecordCollector {
            name: Symbol,
            records: FxHashSet<TypeId>,
        }

        impl radix_hir::visit::HirVisitor for EntryCliRecordCollector {
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if local.runtime_provided
                    && local.name == self.name
                    && let Some(ty) = local.ty
                {
                    self.records.insert(ty);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }

        let mut collector = EntryCliRecordCollector {
            name: entry_name,
            records: FxHashSet::default(),
        };
        if let Some(entry) = &hir.entry {
            radix_hir::visit::HirVisitor::visit_block(&mut collector, entry);
        }
        records.extend(collector.records);
    }
    records
}
