//! Extract literal vector width from a type index.
//!
//! Backend utility for the Rust codegen intrinsic path. Takes an `IndexId` and
//! `TypeTable`; returns `Some(width)` only for concrete literal or single-element
//! tuple shapes.

use radix_types::{IndexExpr, IndexId, TypeTable};

#[must_use]
pub fn literal_vector_width(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => index_value_u8(index_id, types),
        IndexExpr::Tuple(dims) if dims.len() == 1 => index_value_u8(dims[0], types),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
        | IndexExpr::Tuple(_) => None,
    }
}

fn index_value_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let value = radix_types::evaluate_index_dimension(index_id, types).ok()??;
    u8::try_from(value).ok()
}

/// Collect size-parameter symbols reachable from one index term (tuples recurse).
pub fn index_param_symbols(
    index_id: IndexId,
    types: &TypeTable,
    out: &mut Vec<radix_lexer::Symbol>,
) {
    match types.get_index(index_id) {
        IndexExpr::Param(symbol) => out.push(*symbol),
        IndexExpr::Tuple(dims) => {
            for dim in dims {
                index_param_symbols(*dim, types, out);
            }
        }
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            index_param_symbols(*base, types, out)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_param_symbols(*lhs, types, out);
            index_param_symbols(*rhs, types, out);
        }
        IndexExpr::Divide { numerator, .. } => index_param_symbols(*numerator, types, out),
        _ => {}
    }
}

/// Collect size-parameter symbols reachable from a type's structure.
///
/// S0-G3R: const-generic emission is gated on these symbols so tensor-era
/// defs (whose `faber::Tensor<T>` carrier erases shape) never gain an
/// uninferable `const N: usize`.
#[must_use]
pub fn size_params_in_type(ty: radix_types::TypeId, types: &TypeTable) -> Vec<radix_lexer::Symbol> {
    let mut out = Vec::new();
    let mut seen_nominals = handroll::FxHashSet::default();
    visit_type_indices(ty, types, &mut out, false, None, &mut seen_nominals);
    out
}

/// [`size_params_in_type`] scoped to a module's emitted nominal definitions:
/// `AppliedArg::Size` arguments to a local nominal def only count when that
/// nominal def actually emits the corresponding const-generic slot.
#[must_use]
pub(crate) fn size_params_in_type_in_module(
    codegen: &crate::module::RustCodegen<'_>,
    ty: radix_types::TypeId,
    types: &TypeTable,
    seen_nominals: &mut handroll::FxHashSet<radix_types::DefId>,
) -> Vec<radix_lexer::Symbol> {
    let mut out = Vec::new();
    visit_type_indices(ty, types, &mut out, false, Some(codegen), seen_nominals);
    out
}

/// [`size_params_in_type`] plus the size parameters named by tensor and sparsa
/// shapes, which the const-generic gate deliberately skips.
#[must_use]
pub fn all_size_params_in_type(
    ty: radix_types::TypeId,
    types: &TypeTable,
) -> Vec<radix_lexer::Symbol> {
    let mut out = Vec::new();
    let mut seen_nominals = handroll::FxHashSet::default();
    visit_type_indices(ty, types, &mut out, true, None, &mut seen_nominals);
    out
}

fn visit_type_indices(
    ty: radix_types::TypeId,
    types: &TypeTable,
    out: &mut Vec<radix_lexer::Symbol>,
    tensor_shapes: bool,
    codegen: Option<&crate::module::RustCodegen<'_>>,
    seen_nominals: &mut handroll::FxHashSet<radix_types::DefId>,
) {
    use radix_types::Type;
    match types.get(ty) {
        Type::Field { element: elem, .. }
        | Type::Array(elem)
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::Set(elem)
        | Type::Promise(elem)
        | Type::Cursor(elem)
        | Type::Atomic(elem)
        | Type::Range(elem, _)
        | Type::Option(elem) => {
            visit_type_indices(*elem, types, out, tensor_shapes, codegen, seen_nominals);
        }
        Type::Heap {
            element, capacity, ..
        } => {
            visit_type_indices(*element, types, out, tensor_shapes, codegen, seen_nominals);
            if let Some(capacity) = capacity {
                index_param_symbols(*capacity, types, out);
            }
        }
        Type::RangedArray { element, .. } => {
            visit_type_indices(*element, types, out, tensor_shapes, codegen, seen_nominals);
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            visit_type_indices(*element, types, out, tensor_shapes, codegen, seen_nominals);
            index_param_symbols(*capacity, types, out);
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => {
            index_param_symbols(*capacity, types, out);
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            index_param_symbols(*sign, types, out);
            index_param_symbols(*exp, types, out);
            index_param_symbols(*mant, types, out);
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => {
            index_param_symbols(*width, types, out);
        }
        Type::SymbolicDecimal { width, scale } => {
            index_param_symbols(*width, types, out);
            index_param_symbols(*scale, types, out);
        }
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => {
            visit_type_indices(*key, types, out, tensor_shapes, codegen, seen_nominals);
            visit_type_indices(*value, types, out, tensor_shapes, codegen, seen_nominals);
        }
        // S0-G3R erasure policy: tensor/sparsa carriers render as
        // `faber::Tensor<T>` / `faber::Sparsa<T>` (shape erased), so a size
        // param referenced only by their index would lower as an uninferable
        // const generic on the def. Vector/matrix widths render
        // width-preserving, so their params stay const-generic slots.
        Type::Tensor(elem, shape) | Type::Sparse(elem, shape) => {
            visit_type_indices(*elem, types, out, tensor_shapes, codegen, seen_nominals);
            if tensor_shapes {
                index_param_symbols(*shape, types, out);
            }
        }
        Type::Vector(elem, index) | Type::Matrix(elem, index) => {
            visit_type_indices(*elem, types, out, tensor_shapes, codegen, seen_nominals);
            index_param_symbols(*index, types, out);
        }
        Type::Record(fields) => {
            for field in fields.values() {
                visit_type_indices(*field, types, out, tensor_shapes, codegen, seen_nominals);
            }
        }
        Type::Ref(_, inner) => {
            visit_type_indices(*inner, types, out, tensor_shapes, codegen, seen_nominals);
        }
        Type::Alias(_, resolved) => {
            visit_type_indices(*resolved, types, out, tensor_shapes, codegen, seen_nominals);
        }
        Type::Func(sig) => {
            for param in &sig.params {
                visit_type_indices(param.ty, types, out, tensor_shapes, codegen, seen_nominals);
            }
            visit_type_indices(sig.ret, types, out, tensor_shapes, codegen, seen_nominals);
            if let Some(err) = sig.err {
                visit_type_indices(err, types, out, tensor_shapes, codegen, seen_nominals);
            }
        }
        Type::Applied(base, args) => {
            visit_type_indices(*base, types, out, tensor_shapes, codegen, seen_nominals);
            let nominal_filter = if !tensor_shapes
                && let Some(cg) = codegen
                && let Type::Struct(def_id) | Type::Enum(def_id) = types.get(*base)
            {
                if seen_nominals.contains(def_id) {
                    Some(None)
                } else {
                    Some(crate::decl::nominal_def_params_in(
                        cg,
                        *def_id,
                        types,
                        seen_nominals,
                    ))
                }
            } else {
                None
            };
            for (index_in_args, arg) in args.iter().enumerate() {
                match arg {
                    radix_types::AppliedArg::Type(child) => {
                        visit_type_indices(
                            *child,
                            types,
                            out,
                            tensor_shapes,
                            codegen,
                            seen_nominals,
                        );
                    }
                    radix_types::AppliedArg::Size(index) => {
                        let include = match &nominal_filter {
                            Some(None) => false,
                            Some(Some((params, emitted))) if params.len() == args.len() => {
                                let param = &params[index_in_args];
                                param.kind == radix_syntax::GenericParamKind::Size
                                    && emitted.contains(&param.name)
                            }
                            _ => true,
                        };
                        if include {
                            index_param_symbols(*index, types, out);
                        }
                    }
                    radix_types::AppliedArg::Policy(_) => {}
                }
            }
        }
        Type::Union(variants) | Type::Tuple(variants) | Type::Intersection(variants) => {
            for variant in variants {
                visit_type_indices(*variant, types, out, tensor_shapes, codegen, seen_nominals);
            }
        }
        Type::Complex(inner) => {
            visit_type_indices(*inner, types, out, tensor_shapes, codegen, seen_nominals);
        }
        Type::WitnessRangedInt { lo, hi, .. } => {
            // Witness ranges have a plain integer Rust carrier, just like
            // tensor shapes their ends cannot infer a const-generic slot.
            if tensor_shapes {
                index_param_symbols(*lo, types, out);
                index_param_symbols(*hi, types, out);
            }
        }
        Type::Pages { count } => {
            index_param_symbols(*count, types, out);
        }
        Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::RangedInt { .. }
        | Type::Bits(_)
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::Rational
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Error => {}
    }
}
