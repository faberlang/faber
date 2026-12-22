//! HIR → Rust JSON conversion emission.
//!
//! Owns `Json ↔ Valor`, `Json ↔ Textus`, and `Json ↔ genus` (struct) conversion
//! codegen with recovery/propagation policy.

use super::{
    CodegenError, ExprEmitter, HirExpression, Primitive, ResultAbort, Type, TypeId,
    begin_handled_conversion_match, write_closed_result_conversion_outcome,
};

pub(super) fn try_emit_json_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    source_ty: &Type,
    target: TypeId,
    target_ty: &Type,
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    match (source_ty, target_ty) {
        (Type::Primitive(Primitive::Json), Type::Primitive(Primitive::Value)) => {
            emitter.writer.write("faber::Valor::from(");
            super::super::value_conversion::write_value_boxing_source(emitter, source)?;
            emitter.writer.write(")");
            Ok(true)
        }
        (Type::Primitive(Primitive::Json), Type::Primitive(Primitive::String)) => {
            emitter.expr(source)?;
            emitter.writer.write(".to_wire()");
            Ok(true)
        }
        (Type::Primitive(Primitive::Value), Type::Primitive(Primitive::Json)) => {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("faber::Json::try_from(");
            emitter.expr(source)?;
            write_closed_result_conversion_outcome(
                emitter,
                mark,
                recovery,
                "value to json conversion failed",
                ResultAbort::Ok,
            )?;
            Ok(true)
        }
        (Type::Primitive(Primitive::String), Type::Primitive(Primitive::Json)) => {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("faber::Json::parse(&");
            emitter.expr(source)?;
            write_closed_result_conversion_outcome(
                emitter,
                mark,
                recovery,
                "text to json conversion failed",
                ResultAbort::Ok,
            )?;
            Ok(true)
        }
        (Type::Struct(def_id), Type::Primitive(Primitive::Json)) => {
            super::super::conversion_outcome::refuse_unsupported_handled_conversion(
                emitter, recovery,
            )?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("faber::Json::try_from(");
            super::super::value_conversion::generate_json_genus_to_value(emitter, source, *def_id)?;
            write_closed_result_conversion_outcome(
                emitter,
                mark,
                recovery,
                "record to json conversion failed",
                ResultAbort::Ok,
            )?;
            Ok(true)
        }
        (Type::Primitive(Primitive::Json), Type::Struct(def_id)) => {
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("{ let __json = ");
            emitter.expr(source)?;
            emitter.writer.write("; ");
            super::super::value_conversion::write_json_struct_extract_from_binding(
                emitter,
                *def_id,
                target,
                "__json.as_valor()",
            )?;
            emitter.writer.write(" }");
            super::super::value_conversion::write_from_value_outcome(
                emitter,
                mark,
                recovery,
                "value to record conversion failed",
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
