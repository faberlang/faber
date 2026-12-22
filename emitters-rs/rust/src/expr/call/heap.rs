//! Priority heap emission shared by method and operator insertion.

use super::{
    CodegenError, ExprEmitter, HirCallArg, HirExpression, IntrinsicMirKind, MethodIntrinsic,
    MirCollectionOp, TypeId, write_list_append_element,
};
use crate::expr::conversion_outcome::{
    ResultAbort, begin_handled_conversion_match, write_result_conversion_outcome_at,
};

pub(super) fn generate_method(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    entry: &MethodIntrinsic,
    args: &[HirCallArg],
    element: TypeId,
    bounded: bool,
) -> Result<bool, CodegenError> {
    match entry.mir_kind {
        IntrinsicMirKind::Collection(MirCollectionOp::HeapPush) => {
            generate_heap_push(emitter, receiver, &args[0].expr, element, bounded)?;
        }
        IntrinsicMirKind::Collection(MirCollectionOp::HeapPop) => {
            emitter.generate_narrowed_use_mut(receiver)?;
            emitter.writer.write(".pop()");
        }
        IntrinsicMirKind::Collection(MirCollectionOp::HeapPeek) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".peek().cloned()");
        }
        IntrinsicMirKind::Collection(MirCollectionOp::Length) => {
            emitter.writer.write("(");
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".len() as i64)");
        }
        IntrinsicMirKind::Collection(MirCollectionOp::IsEmpty) => {
            emitter.generate_narrowed_use(receiver)?;
            emitter.writer.write(".is_empty()");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

pub(in crate::expr::call) fn generate_heap_push(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    item: &HirExpression,
    element: TypeId,
    bounded: bool,
) -> Result<(), CodegenError> {
    let mark = bounded.then(|| begin_handled_conversion_match(emitter, None));
    emitter.generate_narrowed_use_mut(receiver)?;
    emitter
        .writer
        .write(if bounded { ".try_push(" } else { ".push(" });
    write_list_append_element(emitter, item, element)?;
    emitter.writer.write(")");
    if let Some(mark) = mark {
        write_result_conversion_outcome_at(
            emitter,
            mark,
            None,
            radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
            ResultAbort::Ok,
        )?;
    }
    Ok(())
}
