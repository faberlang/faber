//! Bounded list storage remains an ordinary array with only live elements.

use crate::host::BufferHost;
use crate::{Runner, Value};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlockId, MirCollectionOp, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId,
    MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirType,
    MirValidationContext, MirValueId,
};
use radix_types::{IndexExpr, Primitive, Type, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

fn array_call(op: MirCollectionOp, args: Vec<MirOperand>, return_ty: MirType) -> MirRuntimeCall {
    MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(op),
        args,
        return_ty,
    }
}

#[test]
fn bounded_list_construction_and_shrink_then_append_have_no_spare_cells() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    let capacity = types.intern_index(IndexExpr::Literal(3));
    let bounded = types.bounded_array(element, capacity);
    let ordinary = types.intern(Type::Array(element));
    let vacuum = types.primitive(Primitive::Vacuum);
    let span = Span::default();
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(bounded),
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    });
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let source = Value::Array(Rc::new(RefCell::new(vec![Value::Int(10), Value::Int(20)])));
    let converted = runner
        .eval_runtime_convert(
            &MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(ordinary),
                target_ty: MirType::semantic(bounded),
                params: vec![],
                recovery: None,
                struct_defaults: vec![],
            },
            source,
            span,
        )
        .unwrap_or_else(|error| panic!("bounded list construction: {error:?}"));
    let Value::Array(cell) = &converted else {
        panic!("expected array carrier: {converted:?}")
    };
    assert_eq!(
        cell.borrow().len(),
        2,
        "construction has no spare capacity cells"
    );

    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .seed_local(MirLocalId(0), converted);
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let remove = array_call(
        MirCollectionOp::RemoveLast,
        vec![receiver.clone()],
        MirType::semantic(element),
    );
    assert_eq!(
        runner
            .eval_runtime_call(&remove, span)
            .unwrap_or_else(|error| panic!("shrink: {error:?}")),
        Value::Int(20)
    );
    let append = array_call(
        MirCollectionOp::Append,
        vec![receiver, MirOperand::Value(MirValueId(0))],
        MirType::semantic(vacuum),
    );
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Int(30));
    assert_eq!(
        runner
            .eval_runtime_call(&append, span)
            .unwrap_or_else(|error| panic!("append after shrink: {error:?}")),
        Value::Unit
    );
    let stored = runner
        .read_local(MirLocalId(0), span)
        .unwrap_or_else(|error| panic!("bounded list: {error:?}"));
    let Value::Array(cell) = stored else {
        panic!("expected array carrier: {stored:?}")
    };
    assert_eq!(cell.borrow().len(), 2);
    assert_eq!(cell.borrow().as_slice(), &[Value::Int(10), Value::Int(30)]);
}

#[test]
fn bounded_list_append_past_capacity_keeps_capacity_error() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    let capacity = types.intern_index(IndexExpr::Literal(1));
    let bounded = types.bounded_array(element, capacity);
    let vacuum = types.primitive(Primitive::Vacuum);
    let span = Span::default();
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(bounded),
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    });
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.frames.last_mut().unwrap().seed_local(
        MirLocalId(0),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(1)]))),
    );
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Int(2));
    let append = array_call(
        MirCollectionOp::Append,
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Value(MirValueId(0)),
        ],
        MirType::semantic(vacuum),
    );
    let error = match runner.eval_runtime_call(&append, span) {
        Err(error) => error,
        Ok(value) => panic!("append beyond capacity unexpectedly succeeded: {value:?}"),
    };
    assert_eq!(error.issue, "runner_collection_push_capacity");
}
