//! Pattern emission for Rust `match`-like backend surfaces.
//!
//! Patterns are intentionally narrower than expressions: they can bind, alias,
//! match variants, or reuse literal emission. This module does not invent
//! destructuring behavior beyond the HIR shape.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Uniform result channel for caller symmetry.
#![allow(clippy::unnecessary_wraps)]
use super::{
    CodeWriter, CodegenError, DefId, HirPattern, Primitive, RustCodegen, Symbol, Type, TypeId,
    TypeTable, generate_literal, type_from_id,
};
use crate::type_shape::value_variant_name;
use radix_diagnostics::DiagnosticArg;
use radix_hir::HirLiteral;
/// Emit a literal pattern with its enclosing scrutinee type when that type
/// changes the Rust pattern representation. `littera` stores as `char`, while
/// an untyped ASCII literal would otherwise emit a runtime `Ascii` constructor.
///
/// GRAMMAR: `pattern` is lowered here using its enclosing scrutinee type.
pub(crate) fn generate_pattern_with_scrutinee_type(
    codegen: &RustCodegen<'_>,
    pattern: &HirPattern,
    scrutinee_ty: Option<TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Literal(HirLiteral::BigInt(_)) | HirPattern::NegatedLiteral(HirLiteral::BigInt(_))
            if scrutinee_ty.is_some_and(|ty| matches!(type_from_id(ty, types),
                Type::SizedNumeric(Primitive::Int, width) | Type::ModularWord(width) | Type::SaturatingWord(width)
                    if width.is_wide_int())) =>
        {
            Err(CodegenError::not_yet("wide integer literal patterns in Rust", vec![DiagnosticArg::new("issue", "rust_wide_integer_pattern")]))
        }
        HirPattern::Alias(def_id, _, inner) => {
            writer.write(resolved_binding_name(codegen, *def_id));
            writer.write(" @ ");
            generate_pattern_with_scrutinee_type(codegen, inner, scrutinee_ty, types, writer)
        }
        HirPattern::Or(patterns) => {
            for (index, pattern) in patterns.iter().enumerate() {
                if index > 0 {
                    writer.write(" | ");
                }
                generate_pattern_with_scrutinee_type(
                    codegen,
                    pattern,
                    scrutinee_ty,
                    types,
                    writer,
                )?;
            }
            Ok(())
        }
        _ => generate_pattern(codegen, pattern, writer),
    }
}

/// Generate a Rust pattern from HIR without additional scrutinee-type context.
pub(crate) fn generate_pattern(
    codegen: &RustCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Wildcard => {
            writer.write("_");
        }
        HirPattern::Binding(def_id, _) => {
            writer.write(resolved_binding_name(codegen, *def_id));
        }
        HirPattern::Alias(def_id, _, pattern) => {
            writer.write(resolved_binding_name(codegen, *def_id));
            writer.write(" @ ");
            generate_pattern(codegen, pattern, writer)?;
        }
        HirPattern::Or(patterns) => {
            for (index, pattern) in patterns.iter().enumerate() {
                if index > 0 {
                    writer.write(" | ");
                }
                generate_pattern(codegen, pattern, writer)?;
            }
        }
        HirPattern::Variant(def_id, fields) => {
            if let Some(variant) = codegen.variant_info(*def_id) {
                writer.write(&codegen.rust_type_path_for_def(variant.enum_def));
                writer.write("::");
                writer.write(codegen.resolve_def(*def_id));
                // Commune fields live on every Rust struct-variant. A unit-looking
                // source arm (`casu Incompatible`) still needs `{ .. }` once the
                // shared payload exists, or rustc rejects the pattern.
                if !variant.fields.is_empty() {
                    writer.write(" { ");
                    for (i, (field_name, pattern)) in
                        variant.fields.iter().zip(fields.iter()).enumerate()
                    {
                        if i > 0 {
                            writer.write(", ");
                        }
                        write_variant_field_pattern(codegen, *field_name, pattern, writer)?;
                    }
                    if fields.len() < variant.fields.len() {
                        if !fields.is_empty() {
                            writer.write(", ");
                        }
                        writer.write("..");
                    }
                    writer.write(" }");
                }
            } else {
                writer.write(codegen.resolve_def(*def_id));
                if !fields.is_empty() {
                    writer.write(" { ");
                    for (i, field) in fields.iter().enumerate() {
                        if i > 0 {
                            writer.write(", ");
                        }
                        generate_pattern(codegen, field, writer)?;
                    }
                    writer.write(" }");
                }
            }
        }
        HirPattern::TypeTest { .. } => {
            return Err(CodegenError {
                message: "type-test pattern requires match scrutinee context".to_owned(),
                args: Vec::new(),
            });
        }
        HirPattern::Family { .. } => {
            return Err(CodegenError::not_yet(
                "family patterns are not supported by the Rust emitter".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "rust_family_pattern_unsupported",
                )],
            ));
        }
        HirPattern::Literal(lit) => {
            // WHY: literal pattern codegen reuses expression literal emission.
            // bytes/Forma literals never reach pattern codegen (they error in
            // pattern lowering -> HirLiteral::Nil); Ascii can appear in patterns
            // but semantic validation already proved the payload decodes, so a
            // codegen decode failure here is unreachable on a clean compile.
            // Propagate it loudly rather than guessing a fabricated value.
            generate_literal(codegen, lit, writer)?;
        }
        HirPattern::NegatedLiteral(lit) => match lit {
            // Fold the sign into the float so `-∞` renders as the
            // `NEG_INFINITY` constant, which is legal pattern syntax where
            // `-f64::INFINITY` is not.
            HirLiteral::Infinity => {
                generate_literal(codegen, &HirLiteral::Float(f64::NEG_INFINITY), writer)?;
            }
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                generate_literal(codegen, &HirLiteral::Float(-value), writer)?;
            }
            _ => {
                writer.write("-");
                generate_literal(codegen, lit, writer)?;
            }
        },
    }
    Ok(())
}

/// Emit a type-test arm using the same native carriers as `est`.
///
/// Nominal unions use their sealed wrapper, primitive unions use `faber::Valor`,
/// and nullable storage uses `Option`. The caller only routes top-level arm
/// patterns here; nested type tests remain fail-closed.
pub(crate) fn generate_type_test_pattern(
    codegen: &RustCodegen<'_>,
    pattern: &HirPattern,
    scrutinee_ty: Option<TypeId>,
    types: &TypeTable,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirPattern::TypeTest {
        ty,
        binding,
        candidate,
    } = pattern
    else {
        return generate_pattern(codegen, pattern, writer);
    };
    if let Some(candidate) = candidate
        && codegen.variant_info(*candidate).is_some()
    {
        return generate_pattern(
            codegen,
            &HirPattern::Variant(*candidate, Vec::new()),
            writer,
        );
    }

    let binding_name = binding.map(|(def_id, _)| codegen.resolve_def(def_id));
    let target = type_from_id(*ty, types);
    let mut carrier_ty = None;
    let mut optional_wrap = false;
    if let Some(scrutinee_ty) = scrutinee_ty {
        match type_from_id(scrutinee_ty, types) {
            Type::Option(inner) => {
                if matches!(target, Type::Primitive(radix_types::Primitive::None)) {
                    writer.write("None");
                    return Ok(());
                }
                carrier_ty = Some(inner);
                optional_wrap = true;
                writer.write("Some(");
            }
            _ => carrier_ty = Some(scrutinee_ty),
        }
    }
    if let Some(carrier_ty) = carrier_ty
        && let Type::Union(members) = type_from_id(carrier_ty, types)
        && crate::heritage::union_is_nominal(&members, types)
    {
        let wrapper = codegen.union_wrapper_name_for(&members, types);
        let variant = crate::heritage::union_member_variant_name(codegen, &members, *ty, types);
        writer.write(&wrapper);
        writer.write("::");
        writer.write(&variant);
        writer.write("(");
        writer.write(binding_name.unwrap_or("_"));
        writer.write(")");
        if optional_wrap {
            writer.write(")");
        }
        return Ok(());
    }
    // A family type-test whose carrier already IS the target family (typed
    // `list<T>` scrutinee, `case list<T>` arm) is a catch-all binding, not a
    // `Valor` variant pattern — the scrutinee is not dynamic value.
    if let Some(carrier) = carrier_ty
        && type_test_target_covers_carrier(*ty, carrier, types)
    {
        writer.write(binding_name.unwrap_or("_"));
        if optional_wrap {
            writer.write(")");
        }
        return Ok(());
    }
    if let Some(variant) = value_variant_name(*ty, types) {
        writer.write("faber::Valor::");
        writer.write(variant);
        writer.write("(");
        writer.write(binding_name.unwrap_or("_"));
        writer.write(")");
        if optional_wrap {
            writer.write(")");
        }
        return Ok(());
    }
    writer.write(binding_name.unwrap_or("_"));
    if optional_wrap {
        writer.write(")");
    }
    Ok(())
}

/// Whether a type-test target already covers its scrutinee carrier: equal
/// types, or the same unbounded collection family with equal elements. The
/// arm is then an unconditional binding and no wildcard fallback is needed.
pub(crate) fn type_test_pattern_is_catchall(
    pattern: &HirPattern,
    scrutinee_ty: Option<TypeId>,
    types: &TypeTable,
) -> bool {
    let HirPattern::TypeTest { ty, .. } = pattern else {
        return false;
    };
    scrutinee_ty.is_some_and(|carrier| type_test_target_covers_carrier(*ty, carrier, types))
}

fn type_test_target_covers_carrier(target: TypeId, carrier: TypeId, types: &TypeTable) -> bool {
    if types.equals(target, carrier) {
        return true;
    }
    match (type_from_id(target, types), type_from_id(carrier, types)) {
        (Type::Array(target_elem), Type::Array(carrier_elem)) => {
            types.equals(target_elem, carrier_elem)
        }
        _ => false,
    }
}

fn write_variant_field_pattern(
    codegen: &RustCodegen<'_>,
    field_name: Symbol,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rust_field_name = codegen.rust_field_ident(field_name);
    match pattern {
        HirPattern::Binding(def_id, bind_name) if *bind_name == field_name => {
            let binding_name = resolved_binding_name(codegen, *def_id);
            if rust_field_name == binding_name {
                writer.write(binding_name);
            } else {
                writer.write(&rust_field_name);
                writer.write(": ");
                writer.write(binding_name);
            }
        }
        HirPattern::Binding(def_id, _) => {
            writer.write(&rust_field_name);
            writer.write(": ");
            writer.write(resolved_binding_name(codegen, *def_id));
        }
        HirPattern::Alias(def_id, _, _) => {
            writer.write(&rust_field_name);
            writer.write(": ");
            writer.write(resolved_binding_name(codegen, *def_id));
        }
        HirPattern::Wildcard => {
            writer.write(&rust_field_name);
            writer.write(": ");
            writer.write("_");
        }
        _ => {
            writer.write(&rust_field_name);
            writer.write(": ");
            generate_pattern(codegen, pattern, writer)?;
        }
    }
    Ok(())
}

fn resolved_binding_name<'a>(codegen: &'a RustCodegen<'_>, def_id: DefId) -> &'a str {
    codegen.resolve_def(def_id)
}

/// Bindings a pattern makes to recursive (boxed) variant payload fields
/// (D12.2), as `(rust name, carrier)`. The arm unboxes them before its body
/// so the body sees the same `T` / `Option<T>` it sees for inline fields.
///
/// A boxed field can only be bound or ignored: Rust patterns cannot match
/// through a `Box`, so a nested pattern there fails closed.
pub(crate) fn boxed_pattern_bindings(
    codegen: &RustCodegen<'_>,
    pattern: &HirPattern,
    out: &mut Vec<(String, crate::recursive_fields::BoxedField)>,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Alias(_, _, inner) => boxed_pattern_bindings(codegen, inner, out),
        HirPattern::Variant(def_id, fields) => {
            let Some(variant) = codegen.variant_info(*def_id) else {
                return Ok(());
            };
            for (field_name, sub) in variant.fields.iter().zip(fields.iter()) {
                let Some(boxed) = codegen.boxed_field(*def_id, *field_name) else {
                    boxed_pattern_bindings(codegen, sub, out)?;
                    continue;
                };
                match sub {
                    HirPattern::Wildcard => {}
                    HirPattern::Binding(bind_def, _) => {
                        let name = resolved_binding_name(codegen, *bind_def);
                        if !out.iter().any(|(existing, _)| existing == name) {
                            out.push((name.to_owned(), boxed));
                        }
                    }
                    _ => {
                        return Err(CodegenError::not_yet(
                            format!(
                                "nested pattern on recursive field `{}` is not supported on the Rust target",
                                codegen.resolve_symbol(*field_name)
                            ),
                            vec![radix_diagnostics::DiagnosticArg::new(
                                "issue",
                                "recursive_field_nested_pattern_unsupported",
                            )],
                        ));
                    }
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
