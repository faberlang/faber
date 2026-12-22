//! Result-shape parameter of a generic tensor-returning function.
//!
//! The Rust tensor carrier (`faber::Tensor<T>`) erases shape, so a generic
//! `fn construct<T, size Shape>(list<T> data) → tensor<T, Shape>` has no value
//! of `Shape` in its body: nothing in its arguments names it, and a size
//! parameter has no const-generic slot on a tensor signature. The caller is
//! the only place that knows the instantiated shape, so the def takes it as a
//! trailing runtime argument and a call site passes the shape its result type
//! was instantiated with.
//!
//! The slot is `&[Option<i64>]`, the operand `Tensor::structa_with_holes`
//! reads: a known extent is `Some`, an inferred one `None`.

use radix_lexer::Symbol;
use radix_types::{IndexExpr, Type, TypeId, TypeTable};

/// Rust type of the trailing result-shape argument.
pub(crate) const RETURN_SHAPE_RUST_TYPE: &str = "&[Option<i64>]";

/// The size parameter that is the whole result shape of a free function and
/// that no parameter type mentions.
///
/// `size_params` are the function's declared size parameters; `param_tys` and
/// `ret` are its signature. The result must be a tensor whose shape is
/// exactly one of those parameters.
#[must_use]
pub(crate) fn return_shape_param(
    size_params: impl IntoIterator<Item = Symbol>,
    param_tys: &[TypeId],
    ret: Option<TypeId>,
    types: &TypeTable,
) -> Option<Symbol> {
    // The flag rides on the first parameter's generics, so a nullary function
    // keeps the shape-less emit.
    if param_tys.is_empty() {
        return None;
    }
    let Type::Tensor(_, shape) = crate::type_shape::type_from_id(ret?, types) else {
        return None;
    };
    let name = single_param_shape(shape, types)?;
    let declared = size_params.into_iter().any(|param| param == name);
    let mentioned = param_tys
        .iter()
        .any(|ty| crate::vector_width::all_size_params_in_type(*ty, types).contains(&name));
    (declared && !mentioned).then_some(name)
}

/// The size parameter a shape consists of: the bare parameter, or a
/// one-axis shape `[S]` over it.
#[must_use]
pub(crate) fn single_param_shape(shape: radix_types::IndexId, types: &TypeTable) -> Option<Symbol> {
    match types.get_index(shape) {
        IndexExpr::Param(name) => Some(*name),
        IndexExpr::Tuple(dims) if dims.len() == 1 => match types.get_index(dims[0]) {
            IndexExpr::Param(name) => Some(*name),
            _ => None,
        },
        _ => None,
    }
}

/// Rust identifier of the result-shape parameter of the function being
/// emitted, given the size parameter's source name.
#[must_use]
pub(crate) fn return_shape_ident(size_name: &str) -> String {
    format!("s_{size_name}")
}

/// Whether a call to the callable described by `params` passes a trailing
/// result-shape argument.
#[must_use]
pub(crate) fn callee_takes_return_shape(
    params: &[crate::FunctionParamInfo<'_>],
    types: &TypeTable,
) -> bool {
    let Some(first) = params.first() else {
        return false;
    };
    let param_tys: Vec<TypeId> = params.iter().map(|param| param.ty).collect();
    return_shape_param(
        first.generics.sizes.iter().copied(),
        &param_tys,
        first.generics.ret,
        types,
    )
    .is_some()
}
