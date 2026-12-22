//! Faithful Python type spellings (PY-TYPE).

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use radix_codegen_shared::CodegenError;
use radix_types::numeric_width::NumericWidth;
use radix_types::{Primitive, Type, TypeId};

/// Map an analyzed type to a Python annotation, or reject it.
///
/// # Errors
///
/// Returns [`CodegenError`] when the type has no faithful floor spelling.
pub fn type_to_python(
    codegen: &PythonCodegen<'_>,
    type_id: TypeId,
) -> Result<String, CodegenError> {
    match codegen.types.get(type_id) {
        Type::Rational => Err(not_yet("type", "rational")),
        Type::Primitive(prim) | Type::SizedNumeric(prim, _) => primitive_to_python(*prim),
        // An `instans` is nanoseconds since the Unix epoch, with the declared
        // precision static at each use site. Modular and saturating words are
        // exact Python `int`s, and a raw-bits value is a non-negative `int`
        // held inside its N bits; the slot policy (reduce or clamp) runs at
        // the store.
        // A 4 KiB page-aligned buffer `pages[N]` rides a flat `list[int]` of
        // `1024 * N` unsigned 32-bit words; its compiler-generated 32-word
        // block carrier (`bits[1024]`) rides a 32-element `list[int]`.
        Type::Pages { .. } | Type::Bits(radix_types::BitsWidth::Width(1024)) => {
            Ok("list[int]".to_owned())
        }
        Type::SizedInstant(_) | Type::ModularWord(_) | Type::SaturatingWord(_) | Type::Bits(_) => {
            Ok("int".to_owned())
        }
        Type::Option(inner) => {
            let inner = inner_type_to_python(codegen, *inner)?;
            Ok(format!("{inner} | None"))
        }
        Type::Tuple(elems) => {
            let mut parts = Vec::with_capacity(elems.len());
            for elem in elems {
                parts.push(type_to_python(codegen, *elem)?);
            }
            Ok(format!("tuple[{}]", parts.join(", ")))
        }
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } | Type::Vector(elem, _) => {
            Ok(format!("list[{}]", type_to_python(codegen, *elem)?))
        }
        Type::Matrix(elem, _) => Ok(format!("list[list[{}]]", type_to_python(codegen, *elem)?)),
        Type::Tensor(elem, shape) => match codegen.types.get_index(*shape) {
            radix_types::IndexExpr::Tuple(axes) if axes.len() == 1 => {
                Ok(format!("list[{}]", type_to_python(codegen, *elem)?))
            }
            // Rank zero and every rank above one ride the shared tensor carrier.
            _ => Ok("_FaberTensor".to_owned()),
        },
        Type::Map(key, value) => {
            let key = type_to_python(codegen, *key)?;
            let value = type_to_python(codegen, *value)?;
            Ok(format!("dict[{key}, {value}]"))
        }
        // `copia` iteration order is language-unspecified, not insertion
        // ordered: the runner perturbs the hash order deliberately
        // (`radix-mir-interpreter/src/shuffle.rs`, D19.2/D19.6, ledger O6), so no
        // target order is a promise this carrier must reproduce. Python's own
        // `set` is the faithful floor spelling; snapshots that need an order
        // sort or accept the unspecified one, exactly as the runner does.
        Type::Set(element) => Ok(format!("set[{}]", type_to_python(codegen, *element)?)),
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            Ok(codegen.resolve_def(*def_id)?.to_owned())
        }
        Type::Ref(_, inner) | Type::Alias(_, inner) => type_to_python(codegen, *inner),
        // The `Callable` import is inline so no module-level name can be
        // shadowed by a Faber identifier (the `copy` spelling does the same).
        Type::Func(sig) => {
            let params = sig
                .params
                .iter()
                .map(|param| type_to_python(codegen, param.ty))
                .collect::<Result<Vec<_>, _>>()?;
            let ret = match codegen.types.get(sig.ret) {
                Type::Primitive(Primitive::Never) => "None".to_owned(),
                _ => type_to_python(codegen, sig.ret)?,
            };
            Ok(format!(
                "__import__(\"collections.abc\").abc.Callable[[{}], {ret}]",
                params.join(", ")
            ))
        }
        Type::Union(members) => {
            let parts = members
                .iter()
                .map(|member| type_to_python(codegen, *member))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(parts.join(" | "))
        }
        // N7e: a float cell is the bare float of its width; the `trapping`
        // check lives at the store node (`store.rs`), not in the annotation.
        Type::PolicyFloat(_, _) => Ok("float".to_owned()),
        // A type parameter is a PEP 695 parameter of the enclosing `def` or
        // `class`; an application subscripts the generic class.
        Type::Promise(inner) | Type::PromiseFailable(inner, _) => Ok(format!(
            "__import__(\"collections.abc\").abc.Awaitable[{}]",
            type_to_python(codegen, *inner)?
        )),
        Type::Cursor(inner) => Ok(format!(
            "__import__(\"collections.abc\").abc.Iterator[{}]",
            type_to_python(codegen, *inner)?
        )),
        Type::AsyncCursor(item, _) => Ok(format!(
            "__import__(\"collections.abc\").abc.AsyncIterator[{}]",
            type_to_python(codegen, *item)?
        )),
        // A bounded text is a `str`; the capacity is enforced where text is
        // converted into it (a conversion this target refuses by name).
        Type::BoundedAscii { .. } | Type::BoundedString { .. } => Ok("str".to_owned()),
        Type::BoundedBytes { .. } => Ok("list[int]".to_owned()),
        // A sparse tensor is a coordinate map keyed by the index tuple; an
        // absent coordinate is the element type's zero (see `_faber_sparse_*`).
        Type::Sparse(_, _) => Ok("dict".to_owned()),
        Type::Param(name) => Ok(codegen.resolve_ident(*name)),
        Type::Applied(base, args) => {
            let mut parts = Vec::with_capacity(args.len());
            for arg in args {
                match arg {
                    radix_types::AppliedArg::Type(ty) => parts.push(type_to_python(codegen, *ty)?),
                    radix_types::AppliedArg::Size(_) => {
                        return Err(not_yet("type", "size argument of an applied type"));
                    }
                    // Compile-time policy arguments erase at runtime, matching
                    // `write_type_params` which omits non-type parameters.
                    radix_types::AppliedArg::Policy(_) => {}
                }
            }
            let base_name = type_to_python(codegen, *base)?;
            if parts.is_empty() {
                Ok(base_name)
            } else {
                Ok(format!("{base_name}[{}]", parts.join(", ")))
            }
        }
        // A stepped interval carries a fourth field (start, end, inclusive,
        // stride); an unstepped one keeps the canonical three-field carrier.
        Type::Range(bound, step) => {
            let bound = type_to_python(codegen, *bound)?;
            match radix_types::evaluate_index_dimension(*step, codegen.types)
                .ok()
                .flatten()
            {
                Some(stride) if stride != 1 => Ok(format!("tuple[{bound}, {bound}, bool, int]")),
                _ => Ok(format!("tuple[{bound}, {bound}, bool]")),
            }
        }
        // An anonymous `record<label: T, …>` is a by-label bag read with
        // `.label`; the runner carries one too.
        Type::Record(_) => Ok("object".to_owned()),
        other => Err(not_yet("type", format!("{other:?}"))),
    }
}

/// Collapse stacked options before adding Python's single `None` arm.
fn inner_type_to_python(
    codegen: &PythonCodegen<'_>,
    type_id: TypeId,
) -> Result<String, CodegenError> {
    match codegen.types.get(type_id) {
        Type::Option(inner) => inner_type_to_python(codegen, *inner),
        _ => type_to_python(codegen, type_id),
    }
}

fn primitive_to_python(prim: Primitive) -> Result<String, CodegenError> {
    Ok(match prim {
        Primitive::Int
        | Primitive::Signed
        | Primitive::Unsigned
        | Primitive::Decimal
        | Primitive::Instant => "int".to_owned(),
        Primitive::Float => "float".to_owned(),
        Primitive::Bool => "bool".to_owned(),
        Primitive::String | Primitive::Ascii => "str".to_owned(),
        // An `ignotum`, a `valor` or a `json` document is any Python object;
        // the `json` value is the dynamic JSON shape
        // (dict/list/str/int/float/bool/None), and the display and read rows
        // decide what each means.
        Primitive::Unknown | Primitive::Value | Primitive::Json => "object".to_owned(),
        Primitive::None | Primitive::Void => "None".to_owned(),
        Primitive::Regex | Primitive::Match => return crate::regex::carrier_annotation(prim),
        Primitive::Never => {
            return Err(unsupported(
                "type",
                "numquam has no annotation; omit the return slot",
            ));
        }
        Primitive::Bytes => "list[int]".to_owned(),
    })
}

/// Whether this type is Faber `numerus` after peeling refs.
#[must_use]
pub(crate) fn is_numerus(codegen: &PythonCodegen<'_>, type_id: TypeId) -> bool {
    match codegen.types.get(type_id) {
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Decimal,
        )
        | Type::SizedNumeric(Primitive::Int, _) => true,
        Type::Ref(_, inner) => is_numerus(codegen, *inner),
        _ => false,
    }
}

/// Whether this type is Faber `fractus` after peeling refs; a float cell is
/// the bare float of its width (N7e).
#[must_use]
pub(crate) fn is_fractus(codegen: &PythonCodegen<'_>, type_id: TypeId) -> bool {
    match codegen.types.get(type_id) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _) => true,
        Type::Ref(_, inner) => is_fractus(codegen, *inner),
        _ => false,
    }
}

/// The bare float type of `width`, which a float cell reads as in every
/// type-driven lookup (N7e D2): only the store node tells a cell from it.
pub(crate) fn bare_float_type(width: NumericWidth) -> &'static Type {
    static F16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F16);
    static BF16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::BF16);
    static F32: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F32);
    static F64: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F64);
    match width {
        NumericWidth::F16 => &F16,
        NumericWidth::BF16 => &BF16,
        NumericWidth::F32 => &F32,
        _ => &F64,
    }
}
