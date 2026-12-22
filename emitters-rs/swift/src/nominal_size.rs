//! Scalar size arguments of Swift class carriers. Swift generics retain type
//! arguments only; a class instance carries its size arguments in immutable
//! fields, including sizes that do not occur in any user field's shape.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirStruct};
use radix_lexer::Symbol;
use radix_types::{AppliedArg, IndexExpr, IndexId, Type, TypeId, TypeTable};

pub(crate) fn fields(codegen: &SwiftCodegen<'_>, strukt: &HirStruct) -> Vec<(usize, String)> {
    let used = |name: &str| {
        strukt
            .fields
            .iter()
            .any(|field| codegen.resolve_symbol(field.name) == name)
            || strukt
                .methods
                .iter()
                .any(|method| codegen.resolve_symbol(method.func.name) == name)
            || strukt
                .type_params
                .iter()
                .any(|param| codegen.resolve_symbol(param.name) == name)
    };
    strukt
        .type_params
        .iter()
        .enumerate()
        .filter_map(|(index, param)| {
            if param.kind != radix_syntax::GenericParamKind::Size {
                return None;
            }
            let mut name = format!("__faber_size_{index}");
            while used(name.as_str()) {
                name.push('_');
            }
            Some((index, name))
        })
        .collect()
}

pub(crate) fn unsupported(reason: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Swift cannot carry a nominal size argument: {reason}"),
        vec![DiagnosticArg::new(
            "issue",
            "swift_nominal_size_argument_unsupported",
        )],
    )
}

/// A class application through transparent wrappers, but not a container or
/// optional: those cannot supply an unconditional entry witness.
pub(crate) fn application(types: &TypeTable, mut ty: TypeId) -> Option<(DefId, &[AppliedArg])> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Applied(base, args) => match types.get(*base) {
                Type::Struct(def) => return Some((*def, args)),
                _ => return None,
            },
            _ => return None,
        }
    }
}

pub(crate) fn validate_application(
    codegen: &SwiftCodegen<'_>,
    def: DefId,
    args: &[AppliedArg],
) -> Result<(), CodegenError> {
    let slots = codegen.nominal_size_fields(def);
    let sizes = args
        .iter()
        .enumerate()
        .filter_map(|(index, arg)| match arg {
            AppliedArg::Size(size) => Some((index, *size)),
            _ => None,
        });
    if slots
        .iter()
        .map(|(index, _)| *index)
        .ne(sizes.clone().map(|(index, _)| index))
    {
        return Err(unsupported("the class has no matching Swift size slots"));
    }
    if sizes
        .into_iter()
        .any(|(_, size)| match codegen.types.get_index(size) {
            IndexExpr::Literal(value) => i64::try_from(*value).is_err(),
            IndexExpr::Param(_) | IndexExpr::Runtime(_) => false,
            _ => true,
        })
    {
        return Err(unsupported("the class requires resolved scalar sizes"));
    }
    Ok(())
}

pub(crate) fn mentions(types: &TypeTable, ty: TypeId, name: Symbol) -> bool {
    application(types, ty).is_some_and(|(_, args)| args.iter().any(|arg| {
        matches!(arg, AppliedArg::Size(index) if crate::shape_boundary::index_mentions_param(types, *index, name))
    }))
}

/// Return the class's stored field and the corresponding checked size term,
/// in generic declaration order (after peeling transparent wrappers).
pub(crate) fn applied_fields<'a>(
    codegen: &'a SwiftCodegen<'_>,
    ty: TypeId,
) -> impl Iterator<Item = (&'a str, IndexId)> + 'a {
    application(codegen.types, ty)
        .into_iter()
        .flat_map(|(def, args)| {
            codegen
                .nominal_size_fields(def)
                .iter()
                .filter_map(move |(index, field)| {
                    let AppliedArg::Size(size) = args.get(*index)? else {
                        return None;
                    };
                    Some((field.as_str(), *size))
                })
        })
}

/// A direct projection can bind a parameter; an arithmetic term cannot.
pub(crate) fn parameter_witness<'a>(
    codegen: &'a SwiftCodegen<'_>,
    ty: TypeId,
    name: Symbol,
) -> Option<&'a str> {
    applied_fields(codegen, ty).find_map(|(field, index)| {
        matches!(codegen.types.get_index(index), IndexExpr::Param(param) if *param == name)
            .then_some(field)
    })
}

pub(crate) fn construction_sizes(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    ty: Option<TypeId>,
) -> Result<Vec<(String, String)>, CodegenError> {
    let fields = codegen.nominal_size_fields(def_id);
    if fields.is_empty() {
        return Ok(Vec::new());
    }
    let Some((_, args)) = ty
        .and_then(|ty| application(codegen.types, ty))
        .filter(|(def, _)| *def == def_id)
    else {
        return Err(unsupported(
            "the constructor has no instantiated size arguments",
        ));
    };
    validate_application(codegen, def_id, args)?;
    fields
        .iter()
        .map(|(slot, label)| {
            let AppliedArg::Size(index) = args[*slot] else {
                return Err(unsupported(
                    "the constructor has no instantiated size arguments",
                ));
            };
            let size = crate::shape_boundary::local_size_value(codegen, index).map_err(|_| {
                unsupported("the constructor has no available runtime size witness")
            })?;
            Ok((label.clone(), size))
        })
        .collect()
}

pub(crate) fn write_arguments(
    writer: &mut CodeWriter,
    have_fields: bool,
    sizes: impl IntoIterator<Item = (impl AsRef<str>, String)>,
) {
    let mut separator = if have_fields { ", " } else { "" };
    for (label, value) in sizes {
        writer.write(&format!("{separator}{}: {value}", label.as_ref()));
        separator = ", ";
    }
}

pub(crate) fn match_return_size(
    types: &TypeTable,
    declared: TypeId,
    instantiated: TypeId,
    name: Symbol,
) -> Option<IndexId> {
    let (declared_def, declared) = application(types, declared)?;
    let (instantiated_def, instantiated) = application(types, instantiated)?;
    if declared_def != instantiated_def || declared.len() != instantiated.len() {
        return None;
    }
    let mut found = None;
    for (formal, actual) in declared.iter().zip(instantiated) {
        let AppliedArg::Size(formal) = formal else {
            continue;
        };
        if matches!(types.get_index(*formal), IndexExpr::Param(param) if *param == name) {
            let AppliedArg::Size(actual) = actual else {
                return None;
            };
            if found.is_some_and(|previous| !types.index_equals(previous, *actual)) {
                return None;
            }
            found = Some(*actual);
        } else if crate::shape_boundary::index_mentions_param(types, *formal, name) {
            return None;
        }
    }
    found
}
