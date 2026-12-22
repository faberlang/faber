//! `discerne` / `elige` lowering: every arm is a boolean test over a subject
//! temporary (an `if` / `elif` chain), and the names its pattern binds are
//! assigned from the subject at the head of the arm.

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use crate::expr::{
    generate_control_stmt, generate_expr, is_statement_form, valor_probe, write_literal,
};
use crate::stmt::generate_block;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirLiteral, HirPattern};
use radix_types::{Primitive, Type, TypeId};

/// What one arm's patterns demand: the conjunction of tests, and the names to
/// bind once they hold (each paired with the Python access that yields it).
#[derive(Default)]
struct Compiled {
    tests: Vec<String>,
    binds: Vec<(DefId, String)>,
}

/// Emit a `discerne` in statement position.
///
/// # Errors
///
/// Returns [`CodegenError`] when a pattern or body has no Python lowering.
pub(crate) fn generate_discerne(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Match {
        scrutinees, arms, ..
    } = &expr.kind
    else {
        return Err(not_yet("discerne", "pattern dispatch"));
    };
    let subjects: Vec<String> = (0..scrutinees.len())
        .map(|i| format!("__d{}_{i}", expr.id.0))
        .collect();
    for (subject, scrutinee) in subjects.iter().zip(scrutinees) {
        writer.write(&format!("{subject} = "));
        generate_expr(codegen, scrutinee, writer)?;
        writer.newline();
    }
    let mut opened = false;
    for arm in arms {
        if arm.patterns.len() != subjects.len() {
            return Err(unsupported(
                "discerne",
                "arm pattern count differs from the scrutinees",
            ));
        }
        let mut compiled = Compiled::default();
        for ((pattern, subject), scrutinee) in arm.patterns.iter().zip(&subjects).zip(scrutinees) {
            compile(codegen, pattern, subject, scrutinee.ty, &mut compiled)?;
        }
        let always = compiled.tests.is_empty();
        let head = match (opened, always) {
            (false, true) => "if True:".to_owned(),
            (false, false) => format!("if {}:", compiled.tests.join(" and ")),
            (true, true) => "else:".to_owned(),
            (true, false) => format!("elif {}:", compiled.tests.join(" and ")),
        };
        writer.writeln(&head);
        opened = true;
        writer.indent();
        for (def_id, access) in &compiled.binds {
            writer.writeln(&format!("{} = {access}", codegen.resolve_def(*def_id)?));
        }
        let result = write_arm_body(codegen, &arm.body, writer);
        writer.dedent();
        result?;
        if always {
            break;
        }
    }
    Ok(())
}

fn write_arm_body(
    codegen: &PythonCodegen<'_>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &body.kind {
        HirExpressionKind::Block(block) => generate_block(codegen, block, writer),
        _ if is_statement_form(body) => generate_control_stmt(codegen, body, writer),
        _ => {
            generate_expr(codegen, body, writer)?;
            writer.newline();
            Ok(())
        }
    }
}

fn compile(
    codegen: &PythonCodegen<'_>,
    pattern: &HirPattern,
    subject: &str,
    subject_ty: Option<TypeId>,
    out: &mut Compiled,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Wildcard => {}
        HirPattern::Binding(def_id, _) => out.binds.push((*def_id, subject.to_owned())),
        HirPattern::Alias(def_id, _, inner) => {
            out.binds.push((*def_id, subject.to_owned()));
            compile(codegen, inner, subject, subject_ty, out)?;
        }
        HirPattern::Variant(def_id, subs) => compile_variant(codegen, *def_id, subs, subject, out)?,
        HirPattern::TypeTest {
            ty,
            candidate,
            binding,
        } => {
            match candidate {
                Some(def_id) if codegen.variant_fields(*def_id).is_some() => {
                    compile_variant(codegen, *def_id, &[], subject, out)?;
                }
                _ => out.tests.push(type_test(codegen, subject, *ty)?),
            }
            if let Some((def_id, _)) = binding {
                out.binds.push((*def_id, subject.to_owned()));
            }
        }
        HirPattern::Family {
            resolved, binding, ..
        } => {
            let Some(ty) = resolved else {
                return Err(unsupported(
                    "family",
                    "family pattern without a unique closed-set member",
                ));
            };
            out.tests
                .push(family_test(codegen, *ty, subject, subject_ty)?);
            if let Some((def_id, _)) = binding {
                out.binds.push((*def_id, subject.to_owned()));
            }
        }
        HirPattern::Or(alternatives) => {
            if alternatives.is_empty() {
                return Err(unsupported("discerne", "empty alternatives"));
            }
            let mut compiled = Vec::with_capacity(alternatives.len());
            for alternative in alternatives {
                let mut inner = Compiled::default();
                compile(codegen, alternative, subject, subject_ty, &mut inner)?;
                compiled.push(inner);
            }
            let binding_ids: Vec<_> = compiled
                .first()
                .map(|first| first.binds.iter().map(|(def_id, _)| *def_id).collect())
                .unwrap_or_default();
            if compiled.iter().any(|alternative| {
                alternative
                    .binds
                    .iter()
                    .map(|(def_id, _)| *def_id)
                    .ne(binding_ids.iter().copied())
            }) {
                return Err(unsupported(
                    "discerne",
                    "alternatives with inconsistent name bindings",
                ));
            }
            let conditions: Vec<_> = compiled
                .iter()
                .map(|alternative| {
                    if alternative.tests.is_empty() {
                        "True".to_owned()
                    } else {
                        alternative.tests.join(" and ")
                    }
                })
                .collect();
            out.tests.push(format!("({})", conditions.join(" or ")));
            for (binding_index, def_id) in binding_ids.iter().copied().enumerate() {
                let accesses: Vec<_> = compiled
                    .iter()
                    .map(|alternative| alternative.binds[binding_index].1.clone())
                    .collect();
                let mut access = accesses.last().cloned().unwrap_or_default();
                for (condition, alternative_access) in conditions
                    .iter()
                    .zip(&accesses)
                    .take(accesses.len().saturating_sub(1))
                    .rev()
                {
                    access = format!("({alternative_access} if ({condition}) else {access})");
                }
                out.binds.push((def_id, access));
            }
        }
        HirPattern::Literal(literal) => {
            out.tests
                .push(format!("{subject} == {}", literal_text(codegen, literal)?));
        }
        HirPattern::NegatedLiteral(literal) => {
            out.tests.push(format!(
                "{subject} == -({})",
                literal_text(codegen, literal)?
            ));
        }
    }
    Ok(())
}

fn literal_text(codegen: &PythonCodegen<'_>, literal: &HirLiteral) -> Result<String, CodegenError> {
    let mut writer = CodeWriter::new();
    write_literal(codegen, literal, &mut writer)?;
    Ok(writer.finish())
}

/// A variant test plus its positional sub-patterns, read off the payload fields
/// in declaration order (the union's shared fields first).
/// A resolved family arm tests the single member the closed scrutinee set
/// selected: a structural record rides `SimpleNamespace`, a dense tensor rides
/// its carrier. A rank-one tensor's list carrier is admitted only when no other
/// member of the closed set can also be a list; a tensor/list collision is
/// refused at code generation regardless of arm order.
fn family_test(
    codegen: &PythonCodegen<'_>,
    ty: TypeId,
    subject: &str,
    subject_ty: Option<TypeId>,
) -> Result<String, CodegenError> {
    match crate::arith::peel_type(codegen, ty) {
        Type::Record(_) => Ok(format!(
            "isinstance({subject}, __import__(\"types\").SimpleNamespace)"
        )),
        Type::Tensor(_, shape) => {
            let rank_one = tensor_rank_one(codegen, *shape)
                .ok_or_else(|| unsupported("family", "tensor family carrier rank is not known"))?;
            if !subject_ty.is_some_and(|subject_ty| {
                tensor_carrier_disjoint(codegen, subject_ty, ty, rank_one)
            }) {
                return Err(unsupported(
                    "family",
                    "tensor family arm collides with a list member or has an unproven carrier",
                ));
            }
            if rank_one {
                Ok(format!("isinstance({subject}, (list, _FaberTensor))"))
            } else {
                Ok(format!("isinstance({subject}, _FaberTensor)"))
            }
        }
        _ => Err(unsupported(
            "family",
            "family pattern outside records and tensors",
        )),
    }
}

fn tensor_rank_one(codegen: &PythonCodegen<'_>, shape: radix_types::IndexId) -> Option<bool> {
    match codegen.types.get_index(shape) {
        radix_types::IndexExpr::Literal(_) => Some(true),
        radix_types::IndexExpr::Tuple(axes) => Some(axes.len() == 1),
        _ => None,
    }
}

/// Prove every competing closed-set member has a distinct Python carrier.
fn tensor_carrier_disjoint(
    codegen: &PythonCodegen<'_>,
    subject: TypeId,
    selected: TypeId,
    rank_one: bool,
) -> bool {
    if codegen.types.equals(subject, selected) {
        return true;
    }
    match crate::arith::peel_type(codegen, subject) {
        Type::Union(members) => members
            .iter()
            .all(|member| tensor_carrier_disjoint(codegen, *member, selected, rank_one)),
        Type::Option(inner) => tensor_carrier_disjoint(codegen, *inner, selected, rank_one),
        Type::Primitive(
            Primitive::Int
            | Primitive::Float
            | Primitive::Bool
            | Primitive::String
            | Primitive::Ascii
            | Primitive::None,
        )
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::SizedNumeric(..)
        | Type::Bits(_)
        | Type::Record(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::RangedFloat { .. } => true,
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => !rank_one,
        _ => false,
    }
}

fn compile_variant(
    codegen: &PythonCodegen<'_>,
    def_id: DefId,
    subs: &[HirPattern],
    subject: &str,
    out: &mut Compiled,
) -> Result<(), CodegenError> {
    let class = codegen.resolve_def(def_id)?;
    let Some(fields) = codegen.variant_fields(def_id) else {
        return Err(unsupported("discerne", "variant of an unknown union"));
    };
    // A payload-free member is a value or the class standing for it.
    if fields.is_empty() {
        out.tests.push(format!(
            "({subject} is {class} or isinstance({subject}, {class}))"
        ));
    } else {
        out.tests.push(format!("isinstance({subject}, {class})"));
    }
    if subs.len() > fields.len() {
        return Err(unsupported(
            "discerne",
            "more sub-patterns than the variant has fields",
        ));
    }
    for (sub, field) in subs.iter().zip(fields) {
        let access = format!("{subject}.{}", codegen.resolve_ident(*field));
        compile(codegen, sub, &access, None, out)?;
    }
    Ok(())
}

/// The test of a type pattern over `subject`.
fn type_test(
    codegen: &PythonCodegen<'_>,
    subject: &str,
    ty: TypeId,
) -> Result<String, CodegenError> {
    let target = crate::arith::peel_type(codegen, ty);
    if matches!(target, Type::Primitive(Primitive::None)) {
        return Ok(format!("{subject} is None"));
    }
    if let Some(probe) = valor_probe(target) {
        return Ok(probe.replace('§', subject));
    }
    match target {
        Type::Struct(def_id) => Ok(format!(
            "isinstance({subject}, {})",
            codegen.resolve_def(*def_id)?
        )),
        _ => Err(not_yet(
            "discerne",
            "type pattern outside structs and valor tags",
        )),
    }
}
