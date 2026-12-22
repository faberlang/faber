//! Emit the checked field steps, each with its own typed return boundary.

use super::{generate_expr, normalize_receiver_type};
use crate::{GoCodegen, decl::capitalize, types::type_to_go};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirExpression, HirFieldStep};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};

#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    codegen: &GoCodegen<'_>,
    result: Option<TypeId>,
    source: &HirExpression,
    binder: DefId,
    additional: &[(HirExpression, DefId, Symbol)],
    name: Option<(DefId, Symbol)>,
    steps: &[HirFieldStep],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || {
        CodegenError::not_yet(
            "missing concrete field map shape".to_owned(),
            vec![DiagnosticArg::new("issue", "go_map_fields_unsupported")],
        )
    };
    let result = result.ok_or_else(unsupported)?;
    let result_go = type_to_go(codegen, result)?;
    let result_view = normalize_receiver_type(codegen.types.get(result), codegen.types);
    let (initializer, field_count) = match result_view {
        Type::Struct(def) => (
            format!("&{}", codegen.resolve_def(*def)),
            codegen.struct_fields(*def).ok_or_else(unsupported)?.len(),
        ),
        Type::Record(fields) => (result_go.clone(), fields.len()),
        _ => return Err(unsupported()),
    };
    let mut seen = handroll::FxHashSet::default();
    if steps.len() != field_count || !steps.iter().all(|step| seen.insert(step.name)) {
        return Err(unsupported());
    }
    writer.writeln(&format!("func() {result_go} {{"));
    let mut subjects = Vec::new();
    for (source, binder) in std::iter::once((source, binder)).chain(
        additional
            .iter()
            .map(|(source, binder, _)| (source, *binder)),
    ) {
        let subject = codegen.temp_name('m', codegen.next_site_key());
        writer.write(&format!("{subject} := "));
        generate_expr(codegen, source, writer)?;
        writer.newline();
        if steps.is_empty() {
            writer.writeln(&format!("_ = {subject}"));
        }
        subjects.push((subject, codegen.resolve_def(binder)));
    }
    writer.writeln(&format!("return {initializer}{{"));
    for step in steps {
        let field_ty = match result_view {
            Type::Record(fields) => fields.get(&step.name).copied(),
            Type::Struct(def) => codegen.struct_field_type(*def, step.name),
            _ => None,
        }
        .ok_or_else(unsupported)?;
        let label = codegen.resolve_symbol(step.name);
        let member = capitalize(label);
        writer.write(&format!(
            "{member}: func() {} ",
            type_to_go(codegen, field_ty)?
        ));
        let previous_ret = codegen.replace_current_return_ty(Some(field_ty));
        let previous_failable = codegen.replace_current_failable(false);
        let emitted = crate::stmt::write_prefixed_block(
            codegen,
            &step.body,
            writer,
            Some(field_ty),
            |writer| {
                for (subject, binder) in &subjects {
                    writer.writeln(&format!("{binder} := {subject}.{member}; _ = {binder}"));
                }
                if let Some((name, _)) = name {
                    let name = codegen.resolve_def(name);
                    let label = super::go_source_text_literal(label);
                    writer.writeln(&format!("{name} := {label}; _ = {name}"));
                }
                Ok(())
            },
        );
        codegen.replace_current_failable(previous_failable);
        codegen.replace_current_return_ty(previous_ret);
        emitted?;
        writer.writeln("(),");
    }
    writer.writeln("}");
    writer.write("}()");
    Ok(())
}
