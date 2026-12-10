//! Tests for the in-process MIR runner.
//!
//! Proves tensor/vector/matrix elementwise dispatch, host fail-closed
//! defaults, runner issue encoding, regex patterns, constant/value
//! equality, and the F-0xx regression behaviors.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    // Bit-pattern fixtures (f64 bit images) read better unseparated.
    clippy::unreadable_literal,
    clippy::similar_names,
    clippy::approx_constant,
    clippy::cast_possible_wrap,
    clippy::needless_pass_by_value,
    clippy::float_cmp
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "test helpers promote Int elements to f64 for float comparison"
)]

use super::*;

use radix_mir::MirTerminator;
use radix_mir::MirType;
use radix_mir::{MirCollectionOp, MirDiagnosticKind, MirIntrinsic, MirProvider, MirRuntimeCall};
use radix_types::TypeId;

/// Canonical test program shape: one empty function with no params, locals, or blocks.
fn make_function() -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn closure_capture_projection_write_updates_environment_slot() {
    use crate::host::BufferHost;
    use handroll::FxHashMap;
    use radix_lexer::Interner;
    use radix_mir::{
        MirCaptureMode, MirClosureCapture, MirClosureEnvironment, MirClosureEnvironmentId,
        MirLocal, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
        MirValidationContext, MirValue, MirValueKind,
    };
    use radix_types::{Primitive, TypeTable};
    use std::cell::RefCell;
    use std::rc::Rc;

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let scalar = MirType::semantic(numerus);
    let span = Span::default();
    let mut interner = Interner::new();
    let name = interner.intern("c");
    let environment = MirClosureEnvironmentId(0);
    let source = radix_hir::DefId(7);
    let capture_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::ClosureCapture {
            environment,
            source,
        }],
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: scalar,
                mutable: true,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: capture_place.clone(),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(7),
                                )),
                                ty: scalar,
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                                args: vec![MirOperand::Place(capture_place)],
                                return_ty: MirType::semantic(vacuum),
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(vacuum),
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let mut context = MirValidationContext::new(&types);
    context.closure_environments.insert(
        environment,
        MirClosureEnvironment {
            id: environment,
            function: MirFunctionId(0),
            value_ty: scalar,
            environment_local: MirLocalId(0),
            captures: vec![MirClosureCapture {
                source,
                name,
                ty: scalar,
                source_place: MirPlace::local(MirLocalId(9)),
                mode: MirCaptureMode::Value,
            }],
        },
    );
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.frames.last_mut().expect("closure frame").seed_local(
        MirLocalId(0),
        Value::ClosureEnvironment(
            environment,
            Rc::new(RefCell::new(FxHashMap::from_iter([(name, Value::Int(1))]))),
        ),
    );

    runner.run_until_depth(0);

    assert!(runner.errors.is_empty(), "capture write should execute");
    drop(runner);
    assert_eq!(host.stdout_lines, ["7"]);
}

#[test]
fn repeated_numbered_hole_reads_one_argument() {
    // Operator ruling 2026-10-13: `"§0, §0, §0, and §1"("her", "me")`
    // renders `her, her, her, and me` — a numbered hole selects its argument
    // by number, and the same number may appear any number of times. The
    // template carries more holes than values; nothing may panic and no
    // value may be consumed positionally.
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::{Primitive, TypeTable};

    let types = TypeTable::new();
    let textus = MirType::semantic(types.primitive(Primitive::String));
    let span = Span::default();
    let mut interner = Interner::new();
    let template = interner.intern("§0, §0, §0, and §1");
    let her = interner.intern("her");
    let me = interner.intern("me");
    let program = MirProgram::new();
    let context = MirValidationContext::new(&types);
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let rendered = runner
        .eval_runtime_call(
            &MirRuntimeCall {
                intrinsic: MirIntrinsic::FormatString { template },
                args: vec![
                    MirOperand::Constant(MirConstant::String(her)),
                    MirOperand::Constant(MirConstant::String(me)),
                ],
                return_ty: textus,
            },
            span,
        )
        .expect("format call should execute");
    drop(runner);
    assert_eq!(rendered, Value::Str("her, her, her, and me".into()));
}

// ---------------------------------------------------------------------------
// TensorSoftmax runner dispatch smoke test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TensorGelu runner dispatch smoke test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TensorRelu runner dispatch smoke test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// MirUnOp::Gelu tensor dispatch test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// MirUnOp::Tanh tensor dispatch test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// MirUnOp::Exp tensor dispatch test (undocumented scope from original commit)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// tensor_elementwise_or_scalar broadcast test
// ---------------------------------------------------------------------------

#[test]
fn tensor_elementwise_or_scalar_broadcast() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Tensor: [1.0, 2.0, 3.0], scalar: 2.0 → expected: [2.0, 4.0, 6.0]
    let input_data: Vec<Value> = vec![Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)];
    let input_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        input_data,
        vec![3],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), input_tensor);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), Value::Float(2.0));

    // --- 3. Build TensorMul call with (tensor, scalar) ---
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
        args: vec![
            MirOperand::Value(MirValueId(0)), // tensor
            MirOperand::Value(MirValueId(1)), // scalar
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("tensor mul scalar broadcast should succeed");

    let output = match result {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor output, got {other:?}"),
    };
    let out = output.borrow();
    assert_eq!(out.shape, vec![3], "shape preserved");

    let expected_values = [2.0, 4.0, 6.0];
    for (idx, expected) in expected_values.iter().enumerate() {
        let actual = match &out.logical_values().expect("valid tensor layout")[idx] {
            Value::Float(f) => *f,
            other => panic!("item {idx}: expected float, got {other:?}"),
        };
        assert!(
            (actual - expected).abs() < 1e-15,
            "broadcast mul item {idx}: actual={actual}, expected={expected}"
        );
    }
}

// ---------------------------------------------------------------------------
// (scalar, Tensor) Div: 1.0 / [2.0, 4.0, 8.0] → [0.5, 0.25, 0.125]
// Exercises the (scalar, Tensor(cell)) arm added for non-commutative op
// operand-order correctness (fixed in 73f3db582).
// ---------------------------------------------------------------------------

#[test]
fn tensor_elementwise_or_scalar_broadcast_div_scalar_tensor() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Scalar: 1.0, Tensor: [2.0, 4.0, 8.0] → expected: [0.5, 0.25, 0.125]
    let input_data: Vec<Value> = vec![Value::Float(2.0), Value::Float(4.0), Value::Float(8.0)];
    let input_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        input_data,
        vec![3],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Float(1.0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), input_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
        args: vec![
            MirOperand::Value(MirValueId(0)), // scalar: 1.0
            MirOperand::Value(MirValueId(1)), // tensor: [2.0, 4.0, 8.0]
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("scalar div tensor broadcast should succeed");

    let output = match result {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor output, got {other:?}"),
    };
    let out = output.borrow();
    assert_eq!(out.shape, vec![3], "shape preserved");

    // 1.0 / [2.0, 4.0, 8.0] = [0.5, 0.25, 0.125]
    let expected_values = [0.5, 0.25, 0.125];
    for (idx, expected) in expected_values.iter().enumerate() {
        let actual = match &out.logical_values().expect("valid tensor layout")[idx] {
            Value::Float(f) => *f,
            other => panic!("item {idx}: expected float, got {other:?}"),
        };
        assert!(
            (actual - expected).abs() < 1e-15,
            "scalar/tensor div item {idx}: actual={actual}, expected={expected}"
        );
    }
}

// ---------------------------------------------------------------------------
// (scalar, Tensor) Sub: 10.0 - [1.0, 2.0, 3.0] → [9.0, 8.0, 7.0]
// Exercises the (scalar, Tensor(cell)) arm for non-commutative operand-order
// correctness (fixed in 73f3db582).
// ---------------------------------------------------------------------------

#[test]
fn tensor_elementwise_or_scalar_broadcast_sub_scalar_tensor() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Scalar: 10.0, Tensor: [1.0, 2.0, 3.0] → expected: [9.0, 8.0, 7.0]
    let input_data: Vec<Value> = vec![Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)];
    let input_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        input_data,
        vec![3],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), Value::Float(10.0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), input_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSub),
        args: vec![
            MirOperand::Value(MirValueId(0)), // scalar: 10.0
            MirOperand::Value(MirValueId(1)), // tensor: [1.0, 2.0, 3.0]
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("scalar sub tensor broadcast should succeed");

    let output = match result {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor output, got {other:?}"),
    };
    let out = output.borrow();
    assert_eq!(out.shape, vec![3], "shape preserved");

    // 10.0 - [1.0, 2.0, 3.0] = [9.0, 8.0, 7.0]
    let expected_values = [9.0, 8.0, 7.0];
    for (idx, expected) in expected_values.iter().enumerate() {
        let actual = match &out.logical_values().expect("valid tensor layout")[idx] {
            Value::Float(f) => *f,
            other => panic!("item {idx}: expected float, got {other:?}"),
        };
        assert!(
            (actual - expected).abs() < 1e-15,
            "scalar/tensor sub item {idx}: actual={actual}, expected={expected}"
        );
    }
}

// ---------------------------------------------------------------------------
// MirUnOp::Sqrt on Value::Tensor unit test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TensorFill prefix broadcast [B]→[B,D] unit test
// ---------------------------------------------------------------------------

#[test]
fn tensor_fill_prefix_broadcast() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // --- 1. Create receiver [2,3] tensor and fill [2] tensor ---
    let receiver_data = vec![Value::Float(0.0); 6];
    let receiver_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        receiver_data,
        vec![2, 3],
    ))));

    // Fill tensor shape [2] — prefix broadcast: each element repeats 3 times.
    let fill_data = vec![Value::Float(10.0), Value::Float(20.0)];
    let fill_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        fill_data,
        vec![2],
    ))));

    // --- 2. Build minimal runner context ---
    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), receiver_tensor);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), fill_tensor);

    // --- 3. Build TensorFill call ---
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
        args: vec![
            MirOperand::Value(MirValueId(0)), // receiver tensor [2,3]
            MirOperand::Value(MirValueId(1)), // fill tensor [2]
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    // --- 4. Evaluate ---
    let result = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("tensor fill prefix broadcast should succeed");

    // --- 5. Verify: [2,3] filled from [2] prefix → [10, 10, 10, 20, 20, 20] ---
    let output = match result {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor output, got {other:?}"),
    };
    let out = output.borrow();
    assert_eq!(out.shape, vec![2, 3], "output shape must be [2, 3]");

    let expected = [10.0, 10.0, 10.0, 20.0, 20.0, 20.0];
    for (idx, expected_val) in expected.iter().enumerate() {
        let actual = match &out.logical_values().expect("valid tensor layout")[idx] {
            Value::Float(f) => *f,
            other => panic!("item {idx}: expected float, got {other:?}"),
        };
        let diff = (actual - expected_val).abs();
        assert!(
            diff < 1e-15,
            "fill prefix item {idx}: actual={actual}, expected={expected_val}, diff={diff:.6e}"
        );
    }
}

// ---------------------------------------------------------------------------
// TensorFill suffix broadcast [D]→[B,D] unit test
// ---------------------------------------------------------------------------

#[test]
fn tensor_fill_suffix_broadcast() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // --- 1. Create receiver [2,3] tensor and fill [3] tensor ---
    let receiver_data = vec![Value::Float(0.0); 6];
    let receiver_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        receiver_data,
        vec![2, 3],
    ))));

    // Fill tensor shape [3] — suffix broadcast: cycle the block 2 times.
    let fill_data = vec![
        Value::Float(100.0),
        Value::Float(200.0),
        Value::Float(300.0),
    ];
    let fill_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        fill_data,
        vec![3],
    ))));

    // --- 2. Build minimal runner context ---
    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), receiver_tensor);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), fill_tensor);

    // --- 3. Build TensorFill call ---
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFill),
        args: vec![
            MirOperand::Value(MirValueId(0)), // receiver tensor [2,3]
            MirOperand::Value(MirValueId(1)), // fill tensor [3]
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    // --- 4. Evaluate ---
    let result = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("tensor fill suffix broadcast should succeed");

    // --- 5. Verify: [2,3] filled from [3] suffix → [100, 200, 300, 100, 200, 300] ---
    let output = match result {
        Value::Tensor(tensor) => tensor,
        other => panic!("expected tensor output, got {other:?}"),
    };
    let out = output.borrow();
    assert_eq!(out.shape, vec![2, 3], "output shape must be [2, 3]");

    let expected = [100.0, 200.0, 300.0, 100.0, 200.0, 300.0];
    for (idx, expected_val) in expected.iter().enumerate() {
        let actual = match &out.logical_values().expect("valid tensor layout")[idx] {
            Value::Float(f) => *f,
            other => panic!("item {idx}: expected float, got {other:?}"),
        };
        let diff = (actual - expected_val).abs();
        assert!(
            diff < 1e-15,
            "fill suffix item {idx}: actual={actual}, expected={expected_val}, diff={diff:.6e}"
        );
    }
}

// ---------------------------------------------------------------------------
// TensorCruxEntropia runner dispatch smoke test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Host default fail-closed smoketests (PRP-001, PRP-002)
// ---------------------------------------------------------------------------

struct MinimalHost;

impl Host for MinimalHost {
    fn scribe(&mut self, _kind: MirDiagnosticKind, _text: &str) -> Result<(), RunnerError> {
        Ok(())
    }
    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        Ok(None)
    }
    fn abort(&mut self, reason: &str) -> ! {
        panic!("runner abort: {reason}")
    }
    fn provider(&mut self, _provider: &MirProvider) -> Result<Value, RunnerError> {
        Err(RunnerError::unsupported(Span::default(), "provider"))
    }
    fn exit(&mut self, code: i32) -> ! {
        panic!("runner exit: {code}")
    }
}

#[test]
fn host_argumenta_default_rejects() {
    let host = MinimalHost;
    let result = host.argumenta();
    assert!(result.is_err(), "default argumenta must reject");
}

#[test]
fn host_pid_default_rejects() {
    let host = MinimalHost;
    let result = host.pid();
    assert!(result.is_err(), "default pid must reject");
}

#[test]
fn host_env_get_default_rejects() {
    let host = MinimalHost;
    let result = host.env_get("PATH");
    assert!(result.is_err(), "default env_get must reject");
}

#[test]
fn host_env_set_default_rejects() {
    let mut host = MinimalHost;
    let result = host.env_set("PATH", "/usr/bin");
    assert!(result.is_err(), "default env_set must reject");
}

#[test]
fn host_cwd_default_rejects() {
    let host = MinimalHost;
    let result = host.cwd();
    assert!(result.is_err(), "default cwd must reject");
}

#[test]
fn host_set_cwd_default_rejects() {
    let mut host = MinimalHost;
    let result = host.set_cwd("/tmp");
    assert!(result.is_err(), "default set_cwd must reject");
}

// ---------------------------------------------------------------------------
// Tensor shape-mismatch rejection (PRP-011)
// ---------------------------------------------------------------------------

#[test]
fn tensor_elementwise_shape_mismatch_rejected() {
    use crate::Value;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // [2,3] tensor (6 elements)
    let left_data: Vec<Value> = (1..=6).map(Value::Int).collect();
    let left_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        left_data,
        vec![2, 3],
    ))));

    // [6] tensor (6 elements — same count, different shape)
    let right_data: Vec<Value> = (10..=15).map(Value::Int).collect();
    let right_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        right_data,
        vec![6],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), left_tensor);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), right_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, Span::default());
    assert!(result.is_err(), "[2,3] + [6] must reject on shape mismatch");
    let err = result.unwrap_err();
    // S6-C2: typed issue for non-same-shape / non-rank-extension pairs (not
    // the old generic "shape mismatch" issue). Assert issue id only —
    // hygiene forbids message/help prose asserts outside renderers.
    assert_eq!(
        err.issue, "runner_tensor_tensor_broadcast_unsupported",
        "error issue must name the broadcast rejection, got: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// PRP-077 — Backing-length mismatch rejection
// ---------------------------------------------------------------------------

#[test]
fn tensor_elementwise_backing_length_mismatch_rejected() {
    use crate::Value;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Both tensors have shape [2,2] but different backing lengths.
    let left_data: Vec<Value> = (1..=4).map(Value::Int).collect();
    let left_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        left_data,
        vec![2, 2],
    ))));

    // Same shape [2,2], but only 3 elements (should be 4).
    let right_data: Vec<Value> = (10..=12).map(Value::Int).collect();
    let right_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        right_data,
        vec![2, 2],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), left_tensor);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), right_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, Span::default());
    assert!(
        result.is_err(),
        "[2,2] + [2,2] with mismatched backing length must reject"
    );
    let err = result.unwrap_err();
    assert!(
        err.issue.contains("backing_length_mismatch"),
        "error issue must mention backing-length mismatch, got: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Zero-width shape rejection (PRP-012)
// ---------------------------------------------------------------------------

#[test]
fn tensor_softmax_zero_width_rejected() {
    use crate::Value;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Shape [0] — zero-width rank-1 tensor
    let input = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![],
        vec![0],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), input);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSoftmax),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, Span::default());
    assert!(
        result.is_err(),
        "softmax on shape [0] must reject zero-width dimension"
    );
    let err = result.unwrap_err();
    assert!(
        err.issue.contains("positive"),
        "error issue must mention positive dimensions, got: {err:?}"
    );
}

#[test]
fn tensor_softmax_rank2_zero_width_rejected() {
    use crate::Value;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Shape [2, 0] — rank-2 with zero last dim
    let input = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![],
        vec![2, 0],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), input);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSoftmax),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, Span::default());
    assert!(
        result.is_err(),
        "softmax on shape [2,0] must reject zero-width dimension"
    );
}

#[test]
fn tensor_crux_entropia_zero_width_rejected() {
    use crate::Value;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Shape [3, 0] — rank-2 with zero last dim, both logits and targets
    let logits = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![],
        vec![3, 0],
    ))));
    let targets = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![],
        vec![3, 0],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), logits);
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), targets);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, Span::default());
    assert!(
        result.is_err(),
        "cross-entropy on shape [3,0] must reject zero-width dimension"
    );
}

#[test]
fn cross_entropy_stable_log_softmax() {
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    let mut host = BufferHost::default();
    let types = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(make_function());
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(program.functions[0].id, MirBlockId(0));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCruxEntropia),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    for (case, (logits, targets, shape, expected)) in [
        (vec![1000.0, -1000.0], vec![0.0, 1.0], vec![2], 2000.0),
        (vec![1000.0, -1000.0], vec![1.0, 0.0], vec![2], 0.0),
        (
            vec![0.0, -40.0],
            vec![1.0, 0.0],
            vec![2],
            (-40.0_f64).exp().ln_1p(),
        ),
        (
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![2, 2],
            2.0_f64.ln(),
        ),
        (
            vec![0.0, -745.0, 0.0, -745.0],
            vec![1.0, 0.0, 1.0, 0.0],
            vec![2, 2],
            f64::from_bits(1),
        ),
        // Extreme logits across several rows: the batch mean must combine
        // the saturated row losses, masked and fractional targets included.
        (
            vec![1000.0, -1000.0, -1000.0, 1000.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.5, 0.5, 1.0, 0.0],
            vec![3, 2],
            (2000.0 + 1000.0 + 2.0_f64.ln()) / 3.0,
        ),
        (vec![f64::MAX, -f64::MAX], vec![0.0, 0.5], vec![2], f64::MAX),
        (vec![f64::MAX, -f64::MAX], vec![1.0, 0.0], vec![2], 0.0),
        (
            vec![f64::MAX, 0.0, f64::MAX, 0.0],
            vec![0.0, 1.0, 0.0, 1.0],
            vec![2, 2],
            f64::MAX,
        ),
        // Finite f32 logits whose max-subtracted difference is beyond f32
        // range: the f64 row math keeps a masked row at zero loss and a
        // fractional-target row at a finite, exact loss.
        (
            vec![f64::from(f32::MAX), -f64::from(f32::MAX)],
            vec![1.0, 0.0],
            vec![2],
            0.0,
        ),
        (
            vec![f64::from(f32::MAX), -f64::from(f32::MAX)],
            vec![0.5, 0.5],
            vec![2],
            f64::from(f32::MAX),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for (id, values) in [(0, logits), (1, targets)] {
            let tensor = TensorValue::contiguous(
                values.into_iter().map(Value::Float).collect(),
                shape.clone(),
            );
            runner
                .frames
                .last_mut()
                .unwrap()
                .values
                .insert(MirValueId(id), Value::Tensor(Rc::new(RefCell::new(tensor))));
        }
        let Value::Float(loss) = runner.eval_runtime_call(&call, Span::default()).unwrap() else {
            panic!("expected float")
        };
        // Only the small-tail case needs a relative tolerance; retain the
        // original absolute bound for all pre-existing cases.
        assert!(
            if expected == f64::from_bits(1) {
                loss == expected
            } else if case == 2 {
                (loss - expected).abs() / expected.abs() < 1e-12
            } else if expected == 0.0 {
                loss == 0.0
            } else {
                (loss - expected).abs() < 1e-12
            },
            "expected {expected}, got {loss}"
        );
    }
}

// ---------------------------------------------------------------------------
// Utility function unit tests: runner_issue
// ---------------------------------------------------------------------------

#[test]
fn runner_issue_simple_message() {
    let issue = runner_issue("hello world");
    assert_eq!(issue, "runner_hello_world");
}

#[test]
fn runner_issue_alphanumeric_only() {
    let issue = runner_issue("convert! fallback?");
    assert_eq!(issue, "runner_convert_fallback");
}

#[test]
fn runner_issue_special_chars_collapsed() {
    let issue = runner_issue("foo---bar___baz");
    assert_eq!(issue, "runner_foo_bar_baz");
}

#[test]
fn runner_issue_trailing_underscore_trimmed() {
    let issue = runner_issue("shape mismatch!!! ");
    assert_eq!(issue, "runner_shape_mismatch");
}

#[test]
fn runner_issue_empty_input() {
    let issue = runner_issue("");
    assert_eq!(issue, "runner");
}

// ---------------------------------------------------------------------------
// Utility function unit tests: regex_pattern
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Utility function unit tests: constant_equals_value
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// F-029: tensor ops width-checked arithmetic — red tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// F-082…F-087: red-green tests
// ---------------------------------------------------------------------------

/// F-082: reversed intervallum bounds must be rejected at construction.
#[test]
fn f082_reversed_interval_bounds_rejected() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId,
        MirOperand, MirProgram, MirType, MirValidationContext, MirValueId,
    };
    use radix_types::{TypeId, TypeTable};

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    // Store start=5, end=1 (reversed) as MIR values.
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), crate::Value::Int(5));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), crate::Value::Int(1));

    let aggregate = MirAggregate {
        kind: MirAggregateKind::Interval { inclusive: false },
        ty: MirType::semantic(TypeId(0)),
        fields: MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(MirOperand::Value(MirValueId(0))),
            MirAggregateItem::Operand(MirOperand::Value(MirValueId(1))),
        ]),
    };

    let result = runner.eval_construct(&aggregate, radix_lexer::Span::default());
    assert!(
        result.is_err(),
        "F-082: reversed interval bounds must be rejected, got {result:?}"
    );
    let err = result.unwrap_err();
    assert!(
        err.issue.contains("monotonic"),
        "F-082: error issue must mention monotonic, got: {}",
        err.issue
    );
}

/// F-082: valid (monotonic) intervallum bounds must succeed.
#[test]
fn f082_valid_interval_bounds_accepted() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId,
        MirOperand, MirProgram, MirType, MirValidationContext, MirValueId,
    };
    use radix_types::{TypeId, TypeTable};

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), crate::Value::Int(1));
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), crate::Value::Int(5));

    let aggregate = MirAggregate {
        kind: MirAggregateKind::Interval { inclusive: true },
        ty: MirType::semantic(TypeId(0)),
        fields: MirAggregateFields::Ordered(vec![
            MirAggregateItem::Operand(MirOperand::Value(MirValueId(0))),
            MirAggregateItem::Operand(MirOperand::Value(MirValueId(1))),
        ]),
    };

    let result = runner.eval_construct(&aggregate, radix_lexer::Span::default());
    assert!(
        result.is_ok(),
        "F-082: valid interval bounds must succeed, got {result:?}"
    );
    assert_eq!(
        result.unwrap(),
        crate::Value::Tuple(vec![
            crate::Value::Int(1),
            crate::Value::Int(5),
            crate::Value::Bool(true),
        ])
    );
}

/// F-088: interval clamp on a legal empty exclusive interval `[5, 5)` must
/// not panic — the clamp target has no valid output, so the source value is
/// returned unchanged (identity on the empty set).
#[test]
fn f088_interval_clamp_empty_exclusive_interval_no_panic() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirBlockId, MirCollectionOp, MirIntrinsic, MirOperand, MirProgram, MirRuntimeCall, MirType,
        MirValidationContext, MirValueId,
    };
    use radix_types::{TypeId, TypeTable};

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    // Clamp a value against the empty exclusive interval `[5, 5)`.
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), crate::Value::Int(3));
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(5),
            crate::Value::Int(5),
            crate::Value::Bool(false),
        ]),
    );

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::IntervalClamp),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, radix_lexer::Span::default());
    assert_eq!(
        result.expect("empty exclusive clamp must not panic"),
        crate::Value::Int(3),
        "clamping to an empty exclusive interval returns the source unchanged"
    );

    // Clamp against `[i64::MIN, i64::MIN)` as well: empty detection must run
    // before saturating subtraction on the exclusive upper bound.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(i64::MIN),
            crate::Value::Int(i64::MIN),
            crate::Value::Bool(false),
        ]),
    );
    let min_result = runner.eval_runtime_call(&call, radix_lexer::Span::default());
    assert_eq!(
        min_result.expect("min-bound empty exclusive clamp must not panic"),
        crate::Value::Int(3),
        "clamping to `[i64::MIN, i64::MIN)` returns the source unchanged"
    );

    // Descending exclusive `(10 ‥ 5)` clamps into `[6, 10]`, and descending
    // inclusive `(10 … 5)` clamps into `[5, 10]`.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(10),
            crate::Value::Int(5),
            crate::Value::Bool(false),
        ]),
    );
    assert_eq!(
        runner
            .eval_runtime_call(&call, radix_lexer::Span::default())
            .expect("descending exclusive clamp"),
        crate::Value::Int(6),
    );
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), crate::Value::Int(12));
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(10),
            crate::Value::Int(5),
            crate::Value::Bool(true),
        ]),
    );
    assert_eq!(
        runner
            .eval_runtime_call(&call, radix_lexer::Span::default())
            .expect("descending inclusive clamp"),
        crate::Value::Int(10),
    );
}

/// F-088 companion: a non-empty exclusive interval still clamps the source
/// into `[start, end)`.
#[test]
fn f088_interval_clamp_exclusive_interval_clamps_into_range() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirBlockId, MirCollectionOp, MirIntrinsic, MirOperand, MirProgram, MirRuntimeCall, MirType,
        MirValidationContext, MirValueId,
    };
    use radix_types::{TypeId, TypeTable};

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    // Clamp 10 into `[5, 10)` → 9 (exclusive upper bound), and 3 → 5 (floor).
    for (source, expected) in [(10, 9), (3, 5), (7, 7)] {
        runner
            .frames
            .last_mut()
            .unwrap()
            .values
            .insert(MirValueId(0), crate::Value::Int(source));
        runner.frames.last_mut().unwrap().values.insert(
            MirValueId(1),
            crate::Value::Tuple(vec![
                crate::Value::Int(5),
                crate::Value::Int(10),
                crate::Value::Bool(false),
            ]),
        );
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::IntervalClamp),
            args: vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(1)),
            ],
            return_ty: MirType::semantic(TypeId(0)),
        };
        let result = runner.eval_runtime_call(&call, radix_lexer::Span::default());
        assert_eq!(
            result.expect("exclusive clamp must not panic"),
            crate::Value::Int(expected),
            "clamp of {source} into [5, 10)"
        );
    }

    // Disjoint range-to-range clamp traps with `INTERVAL_CLAMP_EMPTY`.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(0),
        crate::Value::Tuple(vec![
            crate::Value::Int(0),
            crate::Value::Int(5),
            crate::Value::Bool(false),
        ]),
    );
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(5),
            crate::Value::Int(10),
            crate::Value::Bool(true),
        ]),
    );
    let disjoint_call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::IntervalClamp),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let err = runner
        .eval_runtime_call(&disjoint_call, radix_lexer::Span::default())
        .expect_err("disjoint range clamp must trap");
    assert_eq!(
        err.issue,
        "runner_interval_clamp_produced_an_empty_interval"
    );

    // Descending range-to-range clamp preserves receiver direction and intersects bounds.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(0),
        crate::Value::Tuple(vec![
            crate::Value::Int(10),
            crate::Value::Int(0),
            crate::Value::Bool(true),
        ]),
    );
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(2),
            crate::Value::Int(8),
            crate::Value::Bool(true),
        ]),
    );
    let desc_result = runner
        .eval_runtime_call(&disjoint_call, radix_lexer::Span::default())
        .expect("descending range clamp must succeed");
    assert_eq!(
        desc_result,
        crate::Value::Tuple(vec![
            crate::Value::Int(8),
            crate::Value::Int(2),
            crate::Value::Bool(true),
        ])
    );

    // Target stride is preserved on range-to-range clamp.
    runner.frames.last_mut().unwrap().values.insert(
        MirValueId(1),
        crate::Value::Tuple(vec![
            crate::Value::Int(0),
            crate::Value::Int(10),
            crate::Value::Bool(true),
            crate::Value::Int(2),
        ]),
    );
    let stepped_result = runner
        .eval_runtime_call(&disjoint_call, radix_lexer::Span::default())
        .expect("stepped target range clamp must succeed");
    assert_eq!(
        stepped_result,
        crate::Value::Tuple(vec![
            crate::Value::Int(10),
            crate::Value::Int(0),
            crate::Value::Bool(true),
            crate::Value::Int(2),
        ])
    );
}

/// F-083: optional enum variant field projection must return Nil, not error.
#[test]
fn f083_optional_variant_field_nil_fallback() {
    use crate::host::BufferHost;
    use handroll::{FxHashMap, FxHashSet};
    use radix_hir::DefId;
    use radix_lexer::{Interner, Symbol};
    use radix_mir::{MirBlockId, MirProgram, MirValidationContext};
    use radix_types::TypeTable;
    use std::cell::RefCell;
    use std::rc::Rc;

    let variant_def = DefId(100);
    let optional_field = Symbol(42);

    let type_table = TypeTable::new();
    let mut context = MirValidationContext::new(&type_table);
    context
        .optional_struct_fields
        .insert(variant_def, FxHashSet::from_iter([optional_field]));

    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    // EnumVariant with empty field map — the optional field is not present.
    let variant_value =
        crate::Value::EnumVariant(variant_def, Rc::new(RefCell::new(FxHashMap::default())));

    let result = runner.project_variant_field(
        variant_value,
        variant_def,
        optional_field,
        radix_lexer::Span::default(),
    );

    assert!(
        result.is_ok(),
        "F-083: optional variant field must return Nil, not error, got {result:?}"
    );
    assert_eq!(
        result.unwrap(),
        crate::Value::Nil,
        "F-083: optional variant field must return Nil"
    );
}

/// F-083: missing non-optional variant field must still error.
#[test]
fn f083_required_variant_field_errors() {
    use crate::host::BufferHost;
    use handroll::FxHashMap;
    use radix_hir::DefId;
    use radix_lexer::{Interner, Symbol};
    use radix_mir::{MirBlockId, MirProgram, MirValidationContext};
    use radix_types::TypeTable;
    use std::cell::RefCell;
    use std::rc::Rc;

    let variant_def = DefId(100);
    let missing_field = Symbol(99);

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);

    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    let variant_value =
        crate::Value::EnumVariant(variant_def, Rc::new(RefCell::new(FxHashMap::default())));

    let result = runner.project_variant_field(
        variant_value,
        variant_def,
        missing_field,
        radix_lexer::Span::default(),
    );

    assert!(
        result.is_err(),
        "F-083: non-optional variant field must error, got {result:?}"
    );
}

/// F-086: byte append on a non-Place must return the modified bytes.
#[test]
fn f086_bytes_append_non_place_returns_modified() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirBlockId, MirCollectionOp, MirIntrinsic, MirOperand, MirProgram, MirRuntimeCall, MirType,
        MirValidationContext, MirValueId,
    };
    use radix_types::{TypeId, TypeTable};

    let type_table = TypeTable::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut host = BufferHost::default();
    let interner = Interner::new();
    let mut runner = crate::Runner::new(&program, &context, &type_table, &interner, &mut host);

    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));

    // Create an empty byte value (not a Place).
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(0), crate::Value::Bytes(vec![].into()));
    // Byte to append: 42.
    runner
        .frames
        .last_mut()
        .unwrap()
        .values
        .insert(MirValueId(1), crate::Value::Int(42));

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let result = runner.eval_runtime_call(&call, radix_lexer::Span::default());
    assert!(
        result.is_ok(),
        "F-086: octeti append must succeed, got {result:?}"
    );
    assert_eq!(
        result.unwrap(),
        crate::Value::Bytes(vec![42].into()),
        "F-086: octeti append must return modified octeti"
    );
}

// ── S6-C2: tensor-tensor rank-extension broadcast (the [8]-bias add) ─────

/// Helper: build a `[2,8]` left tensor, a `[8]` bias tensor, and a `TensorAdd`
/// runtime call, then evaluate it through the runner.
fn eval_tensor_add_bias(x_data: Vec<f64>, b_data: Vec<f64>) -> Value {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    let x_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        x_data.into_iter().map(Value::Float).collect(),
        vec![2, 8],
    ))));
    let b_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        b_data.into_iter().map(Value::Float).collect(),
        vec![8],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(MirValueId(0), x_tensor);
    frame.values.insert(MirValueId(1), b_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect("tensor-tensor rank-extension add should succeed")
}

/// S6-C2: the `[2,8]` + `[8]` tensor-tensor add broadcasts the bias across
/// the leading axis (row b added to every row of x).
#[test]
fn tensor_add_rank_extension_broadcasts_8_bias_over_2_rows() {
    let result = eval_tensor_add_bias(
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0,
        ],
        vec![100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
    );

    let Value::Tensor(cell) = result else {
        panic!("expected tensor result");
    };
    let out = cell.borrow();
    assert_eq!(out.shape, vec![2, 8], "result keeps the higher-rank shape");
    let expected = [
        101.0, 202.0, 303.0, 404.0, 505.0, 606.0, 707.0, 808.0, // row 0 + b
        110.0, 220.0, 330.0, 440.0, 550.0, 660.0, 770.0, 880.0, // row 1 + b
    ];
    for (index, (actual, expected)) in out
        .logical_values()
        .expect("valid tensor layout")
        .iter()
        .zip(expected)
        .enumerate()
    {
        let Value::Float(actual) = actual else {
            panic!("expected float element at {index}");
        };
        assert!(
            (actual - expected).abs() < 1e-9,
            "element {index}: expected {expected}, got {actual}"
        );
    }
}

/// S6-C2: a tensor-tensor pair that is neither same-shape nor a valid
/// rank-extension broadcast fails closed with the typed diagnostic.
#[test]
fn tensor_add_invalid_broadcast_pair_fails_closed() {
    use crate::Value;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    // Left `[2,8]`, right `[2]` — the bias dims are not the trailing dims.
    let x_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![Value::Float(1.0); 16],
        vec![2, 8],
    ))));
    let wrong_tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
        vec![Value::Float(2.0); 2],
        vec![2],
    ))));

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());

    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    frame.values.insert(MirValueId(0), x_tensor);
    frame.values.insert(MirValueId(1), wrong_tensor);

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };

    let error = runner
        .eval_runtime_call(&call, radix_lexer::Span::default())
        .expect_err("an invalid broadcast pair must fail closed");
    assert_eq!(error.issue, "runner_tensor_tensor_broadcast_unsupported");
}

// ---------------------------------------------------------------------------
// CCI-1: TensorRmsNorm / TensorRope / TensorGather runner dispatch
// ---------------------------------------------------------------------------

/// Evaluate a single collection runtime call with the given input value
/// slots (mirrors the inline harness of the LayerNorm/Softmax smoke tests).
pub(super) fn evaluate_collection_call(
    call: &MirRuntimeCall,
    inputs: Vec<(MirValueId, Value)>,
) -> Result<Value, RunnerError> {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::TypeTable;

    let mut host = BufferHost::default();
    let type_table = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&type_table);
    let mut program = MirProgram::new();
    program.functions.push(make_function());
    let mut runner = Runner::new(&program, &context, &type_table, &interner, &mut host);
    let fn0 = program.functions.first().unwrap();
    runner.push_frame(fn0.id, MirBlockId(0));
    for (id, value) in inputs {
        runner.frames.last_mut().unwrap().values.insert(id, value);
    }
    runner.eval_runtime_call(call, Span::default())
}

fn tensor_value(data: Vec<Value>, shape: Vec<i64>) -> Value {
    use crate::value::TensorValue;
    Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(data, shape))))
}

fn assert_numeric_close(out: &[Value], expected: &[f64], tolerance: f64) {
    assert_eq!(out.len(), expected.len(), "output length mismatch");
    for (idx, (actual, expected_val)) in out.iter().zip(expected).enumerate() {
        let actual = match actual {
            Value::Float(f) => *f,
            Value::Int(i) => *i as f64,
            other => panic!("item {idx}: expected numeric, got {other:?}"),
        };
        let diff = (actual - expected_val).abs();
        assert!(
            diff < tolerance,
            "item {idx}: actual={actual}, expected={expected_val}, diff={diff:.6e}"
        );
    }
}

#[test]
fn tensor_gather_copies_repeated_rows_in_order() {
    let table = tensor_value((0..6).map(Value::Int).collect(), vec![3, 2]);
    let ids = tensor_value(vec![Value::Int(2), Value::Int(0), Value::Int(2)], vec![3]);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let result =
        evaluate_collection_call(&call, vec![(MirValueId(0), table), (MirValueId(1), ids)])
            .expect("valid gather");
    let Value::Tensor(result) = result else {
        panic!("expected tensor")
    };
    assert_eq!(result.borrow().shape, vec![3, 2]);
    assert_eq!(
        result.borrow().logical_values(),
        Some(vec![
            Value::Int(4),
            Value::Int(5),
            Value::Int(0),
            Value::Int(1),
            Value::Int(4),
            Value::Int(5),
        ])
    );
}

#[test]
fn tensor_gather_rejects_a_table_above_rank_two() {
    // Rows are cut at the second extent, so a rank-3 table would silently
    // lose its trailing extent instead of failing closed.
    let table = tensor_value(vec![Value::Float(1.0); 8], vec![2, 2, 2]);
    let ids = tensor_value(vec![Value::Int(1)], vec![1]);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    evaluate_collection_call(&call, vec![(MirValueId(0), table), (MirValueId(1), ids)])
        .expect_err("a rank-3 gather table must fail closed");
}

#[test]
fn tensor_gather_out_of_range_reports_host_gather_text() {
    let table = tensor_value(vec![Value::Float(1.0); 8], vec![4, 2]);
    let ids = tensor_value(vec![Value::Int(2), Value::Int(9), Value::Int(0)], vec![3]);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGather),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error = evaluate_collection_call(&call, vec![(MirValueId(0), table), (MirValueId(1), ids)])
        .expect_err("an out-of-range gather id must fail closed");
    assert_eq!(
        error.arg("detail").as_deref(),
        Some("tensor gather id 9 is out of range for table rows 4")
    );
}

/// ScatterAdd is the Gather VJP, so its destination rows are the gathered
/// table's rows: repeated ids accumulate in source order, untouched rows stay
/// zero, and an out-of-range id fails closed with the host gather's error text
/// against the table rows the result type carries.
#[test]
fn tensor_scatter_add_accumulates_repeated_ids_and_fails_closed_on_bad_id() {
    use crate::dense::DenseStorage;
    use crate::host::BufferHost;
    use crate::value::TensorValue;
    use radix_lexer::Interner;
    use radix_mir::MirValidationContext;
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

    // Updates carry an f32 backing kind, as the MIR path materializes them, so
    // the initial zero and the untouched rows follow that kind.
    let updates = || {
        Value::Tensor(Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(DenseStorage::F32(vec![1.0; 6]), vec![3, 2])
                .expect("a [3, 2] f32 updates tensor"),
        )))
    };

    let mut types = TypeTable::new();
    let element = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let dims: Vec<_> = [4, 2]
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    let gradient_ty = MirType::semantic(types.tensor_with_shape(element, shape));

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: gradient_ty,
    };
    let run = |ids: Value, updates: Value, types: &TypeTable| {
        let mut host = BufferHost::default();
        let interner = Interner::new();
        let context = MirValidationContext::new(types);
        let mut program = MirProgram::new();
        program.functions.push(make_function());
        let mut runner = Runner::new(&program, &context, types, &interner, &mut host);
        let fn0 = program.functions.first().unwrap();
        runner.push_frame(fn0.id, MirBlockId(0));
        runner
            .frames
            .last_mut()
            .unwrap()
            .values
            .insert(MirValueId(0), ids);
        runner
            .frames
            .last_mut()
            .unwrap()
            .values
            .insert(MirValueId(1), updates);
        runner.eval_runtime_call(&call, Span::default())
    };

    // ids [2, 0, 2] into the [4, 2] table gradient with 1.0 update rows:
    // row 2 accumulates twice, row 0 once, untouched rows 1 and 3 stay zero.
    let ids = tensor_value(vec![Value::Int(2), Value::Int(0), Value::Int(2)], vec![3]);
    let accumulated = run(ids, updates(), &types).expect("repeated ids accumulate");
    let Value::Tensor(accumulated) = accumulated else {
        panic!("scatter-add must produce a tensor, got {accumulated:?}");
    };
    assert_eq!(accumulated.borrow().shape, vec![4, 2]);
    assert_eq!(
        accumulated.borrow().logical_values(),
        Some(vec![
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(0.0),
            Value::Float(0.0),
            Value::Float(2.0),
            Value::Float(2.0),
            Value::Float(0.0),
            Value::Float(0.0),
        ])
    );

    // An id at or past the table rows fails closed with the host gather's text.
    let ids = tensor_value(vec![Value::Int(2), Value::Int(9), Value::Int(0)], vec![3]);
    let error =
        run(ids, updates(), &types).expect_err("an out-of-range scatter-add id must fail closed");
    // The wording travels as the constructor's structured `detail` fact, so the
    // assertion pins the identity fact, not the rendered message field.
    assert_eq!(
        error.arg("detail").as_deref(),
        Some("tensor gather id 9 is out of range for table rows 4")
    );
}

// ---------------------------------------------------------------------------
// `est <type>` variant-tag dispatch (S5-U3): positive/negative type checks
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Matrix display (runner display contract: nested rows, matching the
// compiled host route goldens)
// ---------------------------------------------------------------------------

#[test]
fn matrix_display_emits_nested_rows() {
    use crate::Value;
    use crate::value::MatrixValue;
    use radix_lexer::Interner;

    let matrix = Value::Matrix(Rc::new(RefCell::new(MatrixValue {
        rows: 3,
        columns: 2,
        data: vec![
            Value::Float(16.0),
            Value::Float(25.0),
            Value::Float(64.0),
            Value::Float(100.0),
            Value::Float(144.0),
            Value::Float(225.0),
        ],
    })));

    let interner = Interner::new();
    let text = matrix
        .display(
            &interner,
            FieldOrder::new(&FxHashMap::default(), &FxHashMap::default()),
            Span::default(),
        )
        .expect("matrix display must succeed");
    assert_eq!(text, "[[16.0, 25.0], [64.0, 100.0], [144.0, 225.0]]");
}

#[test]
fn matrix_display_rows_split_on_column_count() {
    use crate::Value;
    use crate::value::MatrixValue;
    use radix_lexer::Interner;

    let matrix = Value::Matrix(Rc::new(RefCell::new(MatrixValue {
        rows: 2,
        columns: 3,
        data: vec![
            Value::Int(1),
            Value::Int(2),
            Value::Int(3),
            Value::Int(4),
            Value::Int(5),
            Value::Int(6),
        ],
    })));

    let interner = Interner::new();
    let text = matrix
        .display(
            &interner,
            FieldOrder::new(&FxHashMap::default(), &FxHashMap::default()),
            Span::default(),
        )
        .expect("matrix display must succeed");
    assert_eq!(text, "[[1, 2, 3], [4, 5, 6]]");
}

// ---------------------------------------------------------------------------
// Bounded byte-buffer display typing (`list<b8, N>` prints as bit tokens)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// tensor_matmul correctness + measurement (perf-A F1)
// ---------------------------------------------------------------------------

fn eval_tensor_matmul(left: Value, right: Value) -> Result<Value, RunnerError> {
    evaluate_collection_call(
        &MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
            args: vec![
                MirOperand::Value(MirValueId(0)),
                MirOperand::Value(MirValueId(1)),
            ],
            return_ty: MirType::semantic(TypeId(0)),
        },
        vec![(MirValueId(0), left), (MirValueId(1), right)],
    )
}

fn dense_float_tensor(rows: i64, cols: i64, fill: impl Fn(i64, i64) -> f64) -> Value {
    let mut data = Vec::with_capacity((rows * cols) as usize);
    for i in 0..rows {
        for j in 0..cols {
            data.push(Value::Float(fill(i, j)));
        }
    }
    tensor_value(data, vec![rows, cols])
}

#[test]
fn tensor_batched_matmul_rank3_and_rank4_prefix_rhs() {
    let rank3_left = tensor_value(
        (1..=8)
            .map(|value| Value::Float(f64::from(value)))
            .collect(),
        vec![2, 2, 2],
    );
    let rank2_rhs = tensor_value(vec![Value::Float(1.0), Value::Float(1.0)], vec![2, 1]);
    let rank3 = eval_tensor_matmul(rank3_left, rank2_rhs).expect("rank-3 batched matmul");
    let Value::Tensor(rank3) = rank3 else {
        panic!("expected rank-3 tensor result");
    };
    let rank3 = rank3.borrow();
    assert_eq!(rank3.shape, vec![2, 2, 1]);
    assert_numeric_close(
        &rank3.logical_values().expect("valid tensor layout"),
        &[3.0, 7.0, 11.0, 15.0],
        1e-9,
    );

    // The rank-3 RHS batch `[2]` is a prefix of the rank-4 receiver's
    // `[2,2]` batch axes, so each RHS matrix repeats across the last batch.
    let rank4_left = tensor_value(
        (1..=8)
            .map(|value| Value::Float(f64::from(value)))
            .collect(),
        vec![2, 2, 1, 2],
    );
    let rank3_rhs = tensor_value(
        vec![
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(1.0),
        ],
        vec![2, 2, 1],
    );
    let rank4 = eval_tensor_matmul(rank4_left, rank3_rhs).expect("rank-4 batched matmul");
    let Value::Tensor(rank4) = rank4 else {
        panic!("expected rank-4 tensor result");
    };
    let rank4 = rank4.borrow();
    assert_eq!(rank4.shape, vec![2, 2, 1, 1]);
    assert_numeric_close(
        &rank4.logical_values().expect("valid tensor layout"),
        &[3.0, 7.0, 11.0, 15.0],
        1e-9,
    );
}

/// The receiver's batch prefix may be the shorter one: a rank-2 `[M, K]` matrix
/// contracts each `[K, N]` matrix of a rank-3..4 argument, and the result carries
/// the argument's batch axes. Neither batch being a prefix of the other is refused.
#[test]
fn tensor_batched_matmul_symmetric_shorter_receiver_prefix() {
    let rank2_left = tensor_value(
        (1..=4)
            .map(|value| Value::Float(f64::from(value)))
            .collect(),
        vec![2, 2],
    );
    let rank3_rhs = tensor_value(
        vec![
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(1.0),
            Value::Float(2.0),
            Value::Float(3.0),
            Value::Float(4.0),
            Value::Float(1.0),
            Value::Float(0.0),
            Value::Float(0.0),
            Value::Float(1.0),
        ],
        vec![3, 2, 2],
    );
    let rank3 =
        eval_tensor_matmul(rank2_left.clone(), rank3_rhs.clone()).expect("rank-2 by rank-3 matmul");
    let Value::Tensor(rank3) = rank3 else {
        panic!("expected rank-3 tensor result");
    };
    let rank3 = rank3.borrow();
    assert_eq!(rank3.shape, vec![3, 2, 2]);
    assert_numeric_close(
        &rank3.logical_values().expect("valid tensor layout"),
        &[
            3.0, 3.0, 7.0, 7.0, 7.0, 10.0, 15.0, 22.0, 1.0, 2.0, 3.0, 4.0,
        ],
        1e-9,
    );

    // A rank-4 argument repeats the rank-2 receiver over both of its batch axes.
    let rank4_rhs = {
        let Value::Tensor(rank3_rhs) = &rank3_rhs else {
            panic!("expected rank-3 tensor operand");
        };
        let values = rank3_rhs
            .borrow()
            .logical_values()
            .expect("valid tensor layout");
        tensor_value(
            values.iter().cycle().take(24).cloned().collect(),
            vec![2, 3, 2, 2],
        )
    };
    let rank4 = eval_tensor_matmul(rank2_left, rank4_rhs).expect("rank-2 by rank-4 matmul");
    let Value::Tensor(rank4) = rank4 else {
        panic!("expected rank-4 tensor result");
    };
    let rank4 = rank4.borrow();
    assert_eq!(rank4.shape, vec![2, 3, 2, 2]);
    assert_numeric_close(
        &rank4.logical_values().expect("valid tensor layout"),
        &[
            3.0, 3.0, 7.0, 7.0, 7.0, 10.0, 15.0, 22.0, 1.0, 2.0, 3.0, 4.0, 3.0, 3.0, 7.0, 7.0, 7.0,
            10.0, 15.0, 22.0, 1.0, 2.0, 3.0, 4.0,
        ],
        1e-9,
    );

    // Neither batch is a prefix of the other: `[2, 1]` against `[3]`.
    let mismatched_left = tensor_value(
        (1..=8)
            .map(|value| Value::Float(f64::from(value)))
            .collect(),
        vec![2, 1, 2, 2],
    );
    let mismatched_rhs = tensor_value(vec![Value::Float(1.0); 12], vec![3, 2, 2]);
    assert!(
        eval_tensor_matmul(mismatched_left, mismatched_rhs).is_err(),
        "a shared-prefix batch mismatch must be refused"
    );
}

#[test]
fn tensor_shape_check_evaluates_dynamic_axis_and_affine_terms() {
    use radix_mir::{MirShapeCheck, MirShapeExpr, MirShapeRelation};

    let tensor = tensor_value((0..12).map(Value::Int).collect(), vec![3, 4]);
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![
                MirShapeRelation {
                    left: MirShapeExpr::TensorAxis {
                        argument: 0,
                        axis: 1,
                    },
                    right: MirShapeExpr::ScalarArgument { argument: 1 },
                },
                MirShapeRelation {
                    left: MirShapeExpr::TensorAxis {
                        argument: 0,
                        axis: 0,
                    },
                    right: MirShapeExpr::Affine {
                        base: Box::new(MirShapeExpr::Literal(1)),
                        offset: 2,
                    },
                },
                MirShapeRelation {
                    left: MirShapeExpr::Literal(2),
                    right: MirShapeExpr::Divide {
                        numerator: Box::new(MirShapeExpr::Literal(8)),
                        divisor: 4,
                    },
                },
            ],
            size_bindings: vec![],
        }),
        args: vec![
            MirOperand::Value(MirValueId(0)),
            MirOperand::Value(MirValueId(1)),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    assert_eq!(
        evaluate_collection_call(
            &call,
            vec![(MirValueId(0), tensor), (MirValueId(1), Value::Int(4)),],
        )
        .expect("matching runtime shapes"),
        Value::Unit
    );
}

#[test]
fn tensor_shape_check_mismatch_has_recoverable_issue_identity() {
    use radix_mir::{MirShapeCheck, MirShapeExpr, MirShapeRelation};

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![MirShapeRelation {
                left: MirShapeExpr::TensorAxis {
                    argument: 0,
                    axis: 0,
                },
                right: MirShapeExpr::Literal(3),
            }],
            size_bindings: vec![],
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error = evaluate_collection_call(
        &call,
        vec![(MirValueId(0), tensor_value(vec![Value::Int(1); 2], vec![2]))],
    )
    .expect_err("runtime extent mismatch");
    assert_eq!(error.issue, "runner_tensor_shape_mismatch");
    assert_eq!(error.code, RUNNER_CODE_INTERNAL);
}

#[test]
fn tensor_shape_guard_before_try_call_uses_the_call_error_block() {
    use radix_mir::{
        MirBlock, MirBlockId, MirLocal, MirParam, MirParamMode, MirShapeBinding, MirShapeCheck,
        MirShapeExpr, MirShapeRelation, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let first_shape = types.intern_index(IndexExpr::Tuple(vec![two]));
    let second_shape = types.intern_index(IndexExpr::Tuple(vec![three]));
    let first_tensor = MirType::semantic(types.tensor_with_shape(element, first_shape));
    let second_tensor = MirType::semantic(types.tensor_with_shape(element, second_shape));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let mut interner = Interner::new();
    let entered = interner.intern("entered");
    let args = vec![
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    ];
    let first_axis = MirShapeExpr::TensorAxis {
        argument: 0,
        axis: 0,
    };
    let second_axis = MirShapeExpr::TensorAxis {
        argument: 1,
        axis: 0,
    };
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: first_tensor,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: second_tensor,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: text,
                mutable: false,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: text,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
                                relations: vec![MirShapeRelation {
                                    left: first_axis.clone(),
                                    right: second_axis,
                                }],
                                size_bindings: vec![MirShapeBinding {
                                    parameter: 0,
                                    witness: first_axis,
                                }],
                            }),
                            args: args.clone(),
                            return_ty: vacuum,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::TryCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args,
                        ok_block: MirBlockId(1),
                        error_place: MirPlace::local(MirLocalId(2)),
                        error_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(3),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(2),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        return_ty: text,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: first_tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: second_tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::String(
                    entered,
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: text,
        error_ty: Some(text),
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![caller, callee],
    };
    let context = MirValidationContext::new(&types);
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().expect("caller frame");
    frame.seed_local(
        MirLocalId(0),
        tensor_value(vec![Value::Int(1), Value::Int(2)], vec![2]),
    );
    frame.seed_local(
        MirLocalId(1),
        tensor_value(vec![Value::Int(1), Value::Int(2), Value::Int(3)], vec![3]),
    );

    runner.run_until_depth(0);

    assert!(
        runner.errors.is_empty(),
        "the call boundary catches its guard failure"
    );
    assert_eq!(
        runner.return_value,
        Some(Value::Str(
            "tensor runtime shape mismatch: 2 != 3".to_owned().into()
        ))
    );
    assert_eq!(runner.return_error, None);
}

#[test]
fn tensor_shape_check_reads_vector_axis_zero_and_rejects_other_axes() {
    use radix_mir::{MirShapeCheck, MirShapeExpr, MirShapeRelation};

    let call = |axis| MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![MirShapeRelation {
                left: MirShapeExpr::TensorAxis { argument: 0, axis },
                right: MirShapeExpr::Literal(1),
            }],
            size_bindings: vec![],
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let vector = Value::Vector(Rc::new(RefCell::new(vec![Value::Int(7)])));

    assert_eq!(
        evaluate_collection_call(&call(0), vec![(MirValueId(0), vector.clone())])
            .expect("vector axis zero is its lane count"),
        Value::Unit
    );

    let error = evaluate_collection_call(&call(1), vec![(MirValueId(0), vector)])
        .expect_err("vectors have no axis beyond zero");
    assert_eq!(error.issue, "runner_tensor_shape_invalid_extent");
    assert_eq!(error.code, RUNNER_CODE_INTERNAL);
}

#[test]
fn tensor_shape_check_rejects_inexact_division() {
    use radix_mir::{MirShapeCheck, MirShapeExpr, MirShapeRelation};

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![MirShapeRelation {
                left: MirShapeExpr::Divide {
                    numerator: Box::new(MirShapeExpr::ScalarArgument { argument: 0 }),
                    divisor: 2,
                },
                right: MirShapeExpr::Literal(2),
            }],
            size_bindings: vec![],
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error = evaluate_collection_call(&call, vec![(MirValueId(0), Value::Int(5))])
        .expect_err("shape division must be exact");
    assert_eq!(error.code, RUNNER_CODE_INTERNAL);
    assert_eq!(error.issue, "runner_tensor_shape_invalid_extent");
}

#[test]
fn tensor_shape_check_validates_size_bindings_without_relations() {
    use radix_mir::{MirShapeBinding, MirShapeCheck, MirShapeExpr};

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeCheck(MirShapeCheck {
            relations: vec![],
            size_bindings: vec![MirShapeBinding {
                parameter: 17,
                witness: MirShapeExpr::ScalarArgument { argument: 0 },
            }],
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error = evaluate_collection_call(&call, vec![(MirValueId(0), Value::Int(-1))])
        .expect_err("invalid unreferenced size binding");
    // The size slot is a lift store, so a witness that fails here is the lift
    // failing its `>= 0` check, named as such since size-type Z1 (cb95f1807);
    // this pinned the generic invalid-extent issue it replaced.
    assert_eq!(error.issue, "size_lift_negative");
}

#[test]
fn tensor_shape_size_evaluates_explicit_runtime_terms() {
    use radix_mir::MirShapeExpr;

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeSize(MirShapeExpr::Divide {
            numerator: Box::new(MirShapeExpr::TensorAxis {
                argument: 0,
                axis: 1,
            }),
            divisor: 2,
        }),
        args: vec![MirOperand::Value(MirValueId(0))],
        return_ty: MirType::semantic(TypeId(0)),
    };
    assert_eq!(
        evaluate_collection_call(
            &call,
            vec![(
                MirValueId(0),
                tensor_value(vec![Value::Int(0); 12], vec![3, 4]),
            )],
        )
        .expect("shape size runtime term"),
        Value::Float(2.0)
    );
}

#[test]
fn tensor_shape_size_checked_product_preserves_rank_zero_identity() {
    use radix_mir::MirShapeExpr;

    let call = |expression| MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeSize(expression),
        args: vec![],
        return_ty: MirType::semantic(TypeId(0)),
    };
    assert_eq!(
        evaluate_collection_call(
            &call(MirShapeExpr::Product(vec![
                MirShapeExpr::Literal(2),
                MirShapeExpr::Literal(3),
            ])),
            vec![],
        )
        .expect("shape product"),
        Value::Float(6.0)
    );
    assert_eq!(
        evaluate_collection_call(&call(MirShapeExpr::Product(vec![])), vec![])
            .expect("rank-zero empty product"),
        Value::Float(1.0)
    );

    let error = evaluate_collection_call(
        &call(MirShapeExpr::Product(vec![
            MirShapeExpr::Literal(u64::MAX),
            MirShapeExpr::Literal(2),
        ])),
        vec![],
    )
    .expect_err("shape product overflow");
    assert_eq!(error.issue, "runner_tensor_shape_invalid_extent");
}

#[test]
fn tensor_shape_size_reports_recoverable_extent_overflow() {
    use radix_mir::MirShapeExpr;

    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorShapeSize(MirShapeExpr::Affine {
            base: Box::new(MirShapeExpr::Literal(u64::MAX)),
            offset: i128::MAX,
        }),
        args: vec![],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let error = evaluate_collection_call(&call, vec![]).expect_err("checked affine overflow");
    assert_eq!(error.code, RUNNER_CODE_INTERNAL);
    assert_eq!(error.issue, "runner_tensor_shape_invalid_extent");
}

#[test]
fn tensor_shape_size_int_preserves_high_i64_witnesses_without_f64_rounding() {
    use radix_mir::MirShapeExpr;
    use radix_types::{Primitive, TypeTable};

    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    for witness in [(1_i64 << 53) + 1, i64::MAX - 512, i64::MAX - 511, i64::MAX] {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::TensorShapeSize(MirShapeExpr::ScalarArgument { argument: 0 }),
            args: vec![MirOperand::Value(MirValueId(0))],
            return_ty: int_ty,
        };
        assert_eq!(
            evaluate_collection_call(&call, vec![(MirValueId(0), Value::Int(witness))])
                .expect("exact integer shape extent"),
            Value::Int(witness),
            "witness {witness} must not lose precision through f64"
        );
    }
}

#[test]
#[ignore = "manual before/after bench; run with --ignored"]
fn measure_tensor_matmul_128() {
    use std::time::Instant;

    let dim = 128_i64;
    let left = dense_float_tensor(dim, dim, |i, j| ((i * 17 + j) % 13) as f64);
    let right = dense_float_tensor(dim, dim, |i, j| ((i * 13 + j) % 11) as f64 * 0.5);
    // Warmup
    let _ = eval_tensor_matmul(left.clone(), right.clone()).expect("warmup");
    let mut samples = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        let result = eval_tensor_matmul(left.clone(), right.clone()).expect("timed matmul");
        samples.push(start.elapsed());
        let Value::Tensor(cell) = result else {
            panic!("expected tensor");
        };
        assert_eq!(cell.borrow().shape, vec![dim, dim]);
        assert_eq!(
            cell.borrow()
                .logical_values()
                .expect("valid tensor layout")
                .len(),
            (dim * dim) as usize
        );
    }
    samples.sort();
    let median = samples[samples.len() / 2];
    eprintln!(
        "MEASURE tensor_matmul {dim}x{dim}x{dim} n={} samples={:?} median={median:?}",
        samples.len(),
        samples
    );
}

// --- Test-path limits: default step budget, wall-clock deadline, and the
// --- explicit-unbounded program-execution variant.

fn validated_loop_function<'a>(
    interner: &'a mut Interner,
    types: &'a radix_types::TypeTable,
    blocks: Vec<MirBlock>,
) -> ValidatedMir<'a> {
    let name = interner.intern("case");
    let vacuum = MirType::semantic(types.primitive(radix_types::Primitive::Void));
    let mut context = MirValidationContext::new(types);
    context.interner = radix_mir::MirInterner::Borrowed(interner);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(name),
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks,
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        context,
    )
    .expect("loop fixture validates")
}

/// Validator-legal infinite loop: `loop { if true { continue } else { return } }`
/// expressed as a branch whose condition is the constant `true`. Lowered
/// `dum verum` loops have the same shape, so the validator accepts them.
fn self_loop_blocks() -> Vec<MirBlock> {
    vec![
        MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                    then_block: MirBlockId(0),
                    else_block: MirBlockId(1),
                },
                span: Span::default(),
            },
            span: Span::default(),
        },
        MirBlock {
            id: MirBlockId(1),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        },
    ]
}

fn block_chain(len: u32) -> Vec<MirBlock> {
    (0..len)
        .map(|index| MirBlock {
            id: MirBlockId(index),
            statements: vec![],
            terminator: MirTerminator {
                kind: if index + 1 < len {
                    MirTerminatorKind::Goto(MirBlockId(index + 1))
                } else {
                    MirTerminatorKind::Return(None)
                },
                span: Span::default(),
            },
            span: Span::default(),
        })
        .collect()
}

#[test]
fn none_step_budget_applies_default_guard_to_infinite_loop() {
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    // One block that jumps to itself: unbounded work, no host calls.
    let loop_blocks = self_loop_blocks();
    let validated = validated_loop_function(&mut interner, &types, loop_blocks);
    let mut host = BufferHost::default();
    let result = run_function_with_limits(&validated, MirFunctionId(0), &mut host, None, None);
    let errors = result.expect_err("default step budget must stop an infinite loop");
    // Issue identity only: the exhaustion identity is a named constant, so the
    // step count never enters the diagnostic identity (hygiene:
    // `non_renderer_tests_do_not_assert_diagnostic_text`).
    let exhaustion = RUNNER_ISSUE_STEP_BUDGET_EXHAUSTED;
    assert!(
        errors.iter().any(|error| error.issue == exhaustion),
        "expected default-budget exhaustion, got: {errors:?}"
    );
}

#[test]
fn stats_entry_without_an_explicit_entry_reports_the_runner_identity() {
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    // The fixture's only function is named, so there is no explicit entry.
    let validated = validated_loop_function(&mut interner, &types, self_loop_blocks());
    let mut host = BufferHost::default();
    let errors = run_entry_with_stats(&validated, &mut host)
        .expect_err("a program without an explicit entry cannot start");
    assert_eq!(errors[0].issue, "runner_no_entry_function_in_mir_program");
}

#[test]
fn explicit_unbounded_variant_completes_bounded_program() {
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    // 300-block chain: far beyond a small budget, far below the default.
    let validated = validated_loop_function(&mut interner, &types, block_chain(300));
    let mut host = BufferHost::default();
    run_function_unbounded(&validated, MirFunctionId(0), &mut host)
        .expect("program execution is explicitly unbounded and completes");
    // The test path on the same shape: a small budget trips, the default
    // (None -> 1e8) does not — the variants differ.
    let validated = validated_loop_function(&mut interner, &types, block_chain(300));
    let mut host = BufferHost::default();
    assert!(
        run_function_with_limits(&validated, MirFunctionId(0), &mut host, Some(64), None).is_err(),
        "explicit small budget must trip on a 300-step chain"
    );
    let mut host = BufferHost::default();
    run_function_with_limits(&validated, MirFunctionId(0), &mut host, None, None)
        .expect("default budget (1e8) does not trip a 300-step chain");
}

#[test]
fn wall_clock_deadline_stops_infinite_loop() {
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    let loop_blocks = self_loop_blocks();
    let validated = validated_loop_function(&mut interner, &types, loop_blocks);
    let mut host = BufferHost::default();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
    let result = run_function_with_limits(
        &validated,
        MirFunctionId(0),
        &mut host,
        None,
        Some(deadline),
    );
    let errors = result.expect_err("wall-clock deadline must stop an infinite loop");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "runner_wall_clock_timeout_exceeded"),
        "expected wall-clock timeout, got: {errors:?}"
    );
}

/// Red-first twin of `none_step_budget_applies_default_guard_to_infinite_loop`:
/// the explicit-unbounded variant must NOT stop on the default guard. Runs
/// forever by design — only execute under an external timeout.
#[test]
#[ignore = "infinite by design: run under an external timeout (need evidence)"]
fn explicit_unbounded_variant_does_not_stop_on_default_guard() {
    let mut interner = Interner::new();
    let types = radix_types::TypeTable::new();
    let loop_blocks = self_loop_blocks();
    let validated = validated_loop_function(&mut interner, &types, loop_blocks);
    let mut host = BufferHost::default();
    let result = run_function_unbounded(&validated, MirFunctionId(0), &mut host);
    panic!("unbounded variant must never return from an infinite loop: {result:?}");
}

#[test]
fn direct_kernel_function_run_follows_the_kernel_policy() {
    let mut interner = Interner::new();
    let marked = interner.intern("marked");
    let types = radix_types::TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    let vacuum = MirType::semantic(types.primitive(radix_types::Primitive::Void));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(marked),
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: Some(radix_mir::MirKernelShaderStage::Compute),
        span: Span::default(),
    };
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        context,
    )
    .expect("kernel refusal fixture validates");
    let mut host = BufferHost::default();

    // Default policy: the run is refused, with the stable identity.
    let errors = run_function(&validated, MirFunctionId(0), &mut host)
        .expect_err("the runner must refuse direct kernel execution");
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].issue, RUNNER_KERNEL_REFUSED_ISSUE);
    assert_eq!(RunnerKernelPolicy::default(), RunnerKernelPolicy::Refuse);
    let explicit = run_function_with_kernel_policy(
        &validated,
        MirFunctionId(0),
        &mut host,
        RunnerKernelPolicy::Refuse,
    )
    .expect_err("an explicit Refuse policy refuses like the default");
    assert_eq!(explicit[0].issue, RUNNER_KERNEL_REFUSED_ISSUE);

    // CPU policy: the same program runs to completion.
    run_function_with_kernel_policy(
        &validated,
        MirFunctionId(0),
        &mut host,
        RunnerKernelPolicy::Execute,
    )
    .expect("the Execute policy runs a compute-stage function");
}

fn assign_statement(
    destination: MirTempId,
    value_id: MirValueId,
    operand: MirOperand,
) -> radix_mir::MirStatement {
    radix_mir::MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(destination),
            value: MirValue {
                id: value_id,
                kind: MirValueKind::Operand(operand),
                ty: MirType::semantic(TypeId(0)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

/// Run two `Assign` statements in one frame. The second reads the first
/// statement's value id when `read_value` is set. Returns the second temp and
/// whether the frame recorded no statement results.
fn run_two_assigns(read_value: bool) -> (Option<Value>, bool) {
    let types = TypeTable::default();
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let first = assign_statement(
        MirTempId(0),
        MirValueId(0),
        MirOperand::Constant(MirConstant::Int(7)),
    );
    let second_operand = if read_value {
        MirOperand::Value(MirValueId(0))
    } else {
        MirOperand::Temp(MirTempId(0))
    };
    let second = assign_statement(MirTempId(1), MirValueId(1), second_operand);
    let mut function = make_function();
    // The slot-indexed frame sizes itself from the declared temps, so the
    // fixture declares the ids its statements write (validated MIR always
    // does).
    function.temps = [MirTempId(0), MirTempId(1)]
        .into_iter()
        .map(|id| radix_mir::MirTemp {
            id,
            ty: MirType::semantic(TypeId(0)),
            span: Span::default(),
        })
        .collect();
    function.blocks.push(MirBlock {
        id: MirBlockId(0),
        statements: vec![first.clone(), second.clone()],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    });
    let mut program = MirProgram::new();
    program.functions.push(function);
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.execute_statement(&first).expect("first assign");
    runner.execute_statement(&second).expect("second assign");
    let frame = runner.frames.last().expect("frame");
    (
        frame.temps.get(1).cloned().flatten(),
        frame.values.is_empty(),
    )
}

#[test]
fn assign_results_are_readable_through_value_operands() {
    let (read, recorded_nothing) = run_two_assigns(true);
    assert_eq!(read, Some(Value::Int(7)));
    assert!(
        !recorded_nothing,
        "a value-reading function records Assign results"
    );
}

#[test]
fn functions_without_value_operands_record_no_assign_results() {
    let (read, recorded_nothing) = run_two_assigns(false);
    assert_eq!(read, Some(Value::Int(7)));
    assert!(
        recorded_nothing,
        "no Value operand, so no per-Assign value record"
    );
}

fn run_witness_ended_store(
    policy: radix_types::IntPolicy,
    width: radix_types::NumericWidth,
    value: i64,
    low: i64,
    high: i64,
) -> Result<Value, RunnerError> {
    use crate::host::BufferHost;
    use radix_hir::{HirStoreKind, HirStoreSite};
    use radix_lexer::{Interner, Symbol};
    use radix_mir::{MirConversion, MirConversionFlavor, MirValidationContext};
    use radix_types::{IndexExpr, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let low_index = types.intern_index(IndexExpr::Literal(
        u64::try_from(low).expect("witness lower bounds in this test are nonnegative"),
    ));
    let high_index = types.intern_index(IndexExpr::Param(Symbol(1)));
    let witness = types.witness_ranged_int(policy, width, low_index, high_index);
    let program = MirProgram::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let conversion = MirConversion {
        store: Some(HirStoreSite {
            kind: HirStoreKind::Declaration,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        }),
        flavor: MirConversionFlavor::Runtime,
        source_ty: MirType::semantic(numerus),
        target_ty: MirType::semantic(witness),
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };
    let args = [
        MirOperand::Constant(MirConstant::Int(value)),
        MirOperand::Constant(MirConstant::Int(low)),
        MirOperand::Constant(MirConstant::Int(high)),
    ];
    runner.eval_convert(&conversion, &args, Span::default())
}

#[test]
fn witness_ended_stores_apply_runtime_bounds_and_all_policies() {
    use radix_types::{IntPolicy, NumericWidth};

    assert_eq!(
        run_witness_ended_store(IntPolicy::Saturating, NumericWidth::U8, 260, 0, 299)
            .expect("saturating store clamps to width-range intersection"),
        Value::Int(255)
    );
    assert_eq!(
        run_witness_ended_store(IntPolicy::Wrapping, NumericWidth::U8, 260, 0, 299)
            .expect("wrapping store reduces over width-range intersection"),
        Value::Int(4)
    );
    let wide_trap = run_witness_ended_store(IntPolicy::Trapping, NumericWidth::U8, 260, 0, 299)
        .expect_err("trapping store rejects values outside the width-range intersection");
    assert_eq!(wide_trap.issue, "implicit_store_out_of_range");
    assert_eq!(
        wide_trap
            .args
            .iter()
            .find(|(name, _)| name == "type")
            .map(|(_, value)| value.as_str()),
        Some("trapping<u8, witness range>")
    );

    assert_eq!(
        run_witness_ended_store(IntPolicy::Wrapping, NumericWidth::U32, 8, 0, 5)
            .expect("wrapping store uses its witness range"),
        Value::Int(2)
    );
    assert_eq!(
        run_witness_ended_store(IntPolicy::Saturating, NumericWidth::I32, 20, 0, 5)
            .expect("saturating store clamps to its witness range"),
        Value::Int(5)
    );
    assert_eq!(
        run_witness_ended_store(IntPolicy::Trapping, NumericWidth::I32, 3, 0, 5)
            .expect("in-range trapping store is unchanged"),
        Value::Int(3)
    );

    let trap = run_witness_ended_store(IntPolicy::Trapping, NumericWidth::I32, 5, 0, 3)
        .expect_err("an out-of-range trapping store aborts");
    assert_eq!(trap.issue, "implicit_store_out_of_range");
    assert_eq!(
        trap.args
            .iter()
            .find(|(name, _)| name == "type")
            .map(|(_, value)| value.as_str()),
        Some("trapping<i32, witness range>")
    );

    for (policy, name) in [
        (IntPolicy::Trapping, "trapping"),
        (IntPolicy::Wrapping, "wrapping"),
        (IntPolicy::Saturating, "saturating"),
    ] {
        let trap = run_witness_ended_store(policy, NumericWidth::I32, 0, 1, 0)
            .expect_err("every policy traps on an empty witness range");
        assert_eq!(trap.issue, "implicit_store_out_of_range");
        assert_eq!(
            trap.args
                .iter()
                .find(|(name, _)| name == "type")
                .map(|(_, value)| value.as_str()),
            Some(format!("{name}<i32, witness range>").as_str())
        );
    }
}

fn run_int_unsigned_cast(value: i64) -> Result<Value, RunnerError> {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{MirConversion, MirConversionFlavor, MirValidationContext};
    use radix_types::{Primitive, TypeTable};

    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let unsigned = types.primitive(Primitive::Unsigned);
    let program = MirProgram::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let conversion = MirConversion {
        store: None,
        flavor: MirConversionFlavor::Cast,
        source_ty: MirType::semantic(numerus),
        target_ty: MirType::semantic(unsigned),
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };
    runner.eval_convert(
        &conversion,
        &[MirOperand::Constant(MirConstant::Int(value))],
        Span::default(),
    )
}

#[test]
fn int_to_unsigned_cast_carries_magnitude_and_refuses_negative_values() {
    assert_eq!(
        run_int_unsigned_cast(0).expect("zero carries to the unsigned carrier"),
        Value::UInt(0)
    );
    assert_eq!(
        run_int_unsigned_cast(i64::MAX).expect("the full nonnegative range carries"),
        Value::UInt(i64::MAX as u64)
    );
    let trap = run_int_unsigned_cast(-1)
        .expect_err("a negative integer is out of range for the unsigned carrier");
    assert_eq!(trap.code, "runner_conversion");
    assert_eq!(trap.issue, "runner_integer_conversion_out_of_range");
}

fn run_saturating_float_int_conversion(
    source_width: radix_types::NumericWidth,
    constant: MirConstant,
    target_format: radix_types::FloatFormat,
) -> Result<Value, RunnerError> {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{MirConversion, MirConversionFlavor, MirValidationContext};
    use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeTable};

    let mut types = TypeTable::new();
    let source_ty = types.intern(Type::SizedNumeric(Primitive::Int, source_width));
    let target_ty = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::FloatBits(target_format),
    ));
    let program = MirProgram::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let conversion = MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty: MirType::semantic(source_ty),
        target_ty: MirType::semantic(target_ty),
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    };
    runner.eval_convert(
        &conversion,
        &[MirOperand::Constant(constant)],
        Span::default(),
    )
}

#[test]
fn saturating_float_integer_conversions_clamp_both_carriers_and_round_in_domain() {
    use radix_types::{FloatFormat, NumericWidth};

    let signed_exp_only = FloatFormat::new(true, 4, 0).expect("valid float[1, 4, 0]");
    let unsigned_exp_only = FloatFormat::new(false, 4, 0).expect("valid float[0, 4, 0]");
    let signed_e4m3 = FloatFormat::new(true, 4, 3).expect("valid float[1, 4, 3]");

    // Signed exponent-only negative and positive overflow on `Value::Int`, plus positive on `Value::UInt`.
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::I64,
            MirConstant::Int(-1000),
            signed_exp_only,
        )
        .expect("signed exponent-only negative overflow clamps to min_finite"),
        Value::Float(signed_exp_only.min_finite())
    );
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::I64,
            MirConstant::Int(1000),
            signed_exp_only,
        )
        .expect("signed exponent-only positive overflow clamps to max_finite"),
        Value::Float(signed_exp_only.max_finite())
    );
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::U64,
            MirConstant::UInt(1000),
            signed_exp_only,
        )
        .expect("unsigned carrier positive overflow clamps to max_finite"),
        Value::Float(signed_exp_only.max_finite())
    );
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::U64,
            MirConstant::UInt(1000),
            unsigned_exp_only,
        )
        .expect("unsigned exponent-only positive overflow clamps to max_finite"),
        Value::Float(unsigned_exp_only.max_finite())
    );

    // Zero in exponent-only (`M = 0`) clamps to `min_positive`.
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::I64,
            MirConstant::Int(0),
            signed_exp_only,
        )
        .expect("signed exponent-only zero clamps to min_positive"),
        Value::Float(signed_exp_only.min_positive())
    );
    assert_eq!(
        run_saturating_float_int_conversion(
            NumericWidth::U64,
            MirConstant::UInt(0),
            unsigned_exp_only,
        )
        .expect("unsigned exponent-only zero clamps to min_positive"),
        Value::Float(unsigned_exp_only.min_positive())
    );

    // In-domain rounding on both carriers.
    assert_eq!(
        run_saturating_float_int_conversion(NumericWidth::I64, MirConstant::Int(17), signed_e4m3)
            .expect("in-domain i64 rounds to nearest-even"),
        Value::Float(16.0)
    );
    assert_eq!(
        run_saturating_float_int_conversion(NumericWidth::I64, MirConstant::Int(-17), signed_e4m3)
            .expect("in-domain negative i64 rounds to nearest-even"),
        Value::Float(-16.0)
    );
    assert_eq!(
        run_saturating_float_int_conversion(NumericWidth::U64, MirConstant::UInt(17), signed_e4m3)
            .expect("in-domain u64 rounds to nearest-even"),
        Value::Float(16.0)
    );
}

#[test]
fn gather_axis_and_scatter_axis_dispatch() {
    let call = |op, args| MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(op),
        args,
        return_ty: MirType::semantic(TypeId(0)),
    };
    let v = |n| MirOperand::Value(MirValueId(n));
    let c = |n| MirOperand::Constant(MirConstant::Int(n));
    let data = || tensor_value((0..6).map(Value::Int).collect(), vec![2, 3]);
    let ids = || {
        tensor_value(
            vec![Value::UInt(2), Value::UInt(0), Value::UInt(2)],
            vec![3],
        )
    };
    let gather = call(MirCollectionOp::TensorIndexedGather, vec![v(0), v(1), c(1)]);
    let Value::Tensor(out) = evaluate_collection_call(
        &gather,
        vec![(MirValueId(0), data()), (MirValueId(1), ids())],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(out.borrow().shape, vec![2, 3]);
    assert_eq!(
        out.borrow().logical_values(),
        Some(vec![2, 0, 2, 5, 3, 5].into_iter().map(Value::Int).collect())
    );
    let short_ids = tensor_value(vec![Value::Int(1)], vec![1]);
    let Value::Tensor(short) = evaluate_collection_call(
        &gather,
        vec![(MirValueId(0), data()), (MirValueId(1), short_ids)],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(short.borrow().shape, vec![2, 1]);
    assert_eq!(
        short.borrow().logical_values(),
        Some(vec![Value::Int(1), Value::Int(4)])
    );
    let scatter = call(
        MirCollectionOp::TensorIndexedScatter,
        vec![v(0), v(1), v(2), c(1), c(0)],
    );
    let updates = tensor_value(
        vec![10, 11, 12, 13, 14, 15]
            .into_iter()
            .map(Value::Int)
            .collect(),
        vec![2, 3],
    );
    let Value::Tensor(out) = evaluate_collection_call(
        &scatter,
        vec![
            (MirValueId(0), data()),
            (MirValueId(1), ids()),
            (MirValueId(2), updates),
        ],
    )
    .unwrap() else {
        panic!("tensor")
    };
    assert_eq!(
        out.borrow().logical_values(),
        Some(
            vec![11, 1, 12, 14, 4, 15]
                .into_iter()
                .map(Value::Int)
                .collect()
        )
    );
    let bad = tensor_value(vec![Value::Int(-1)], vec![1]);
    let error =
        evaluate_collection_call(&gather, vec![(MirValueId(0), data()), (MirValueId(1), bad)])
            .unwrap_err();
    assert_eq!(
        error.arg("detail").as_deref(),
        Some("tensor gather id -1 is out of range for table rows 3")
    );
}

#[test]
fn scatter_axis_dispatch_policies_and_invalid_shapes() {
    let v = |n| MirOperand::Value(MirValueId(n));
    let c = |n| MirOperand::Constant(MirConstant::Int(n));
    let call = |policy| MirRuntimeCall {
        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter),
        args: vec![v(0), v(1), v(2), c(0), c(policy)],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let inputs = || {
        vec![
            (
                MirValueId(0),
                tensor_value(vec![Value::Int(10), Value::Int(5), Value::Int(20)], vec![3]),
            ),
            (
                MirValueId(1),
                tensor_value(vec![Value::Int(1), Value::Int(1), Value::Int(1)], vec![3]),
            ),
            (
                MirValueId(2),
                tensor_value(vec![Value::Int(2), Value::Int(3), Value::Int(4)], vec![3]),
            ),
        ]
    };
    for (policy, expected) in [(0, 4), (1, 14), (2, 120), (3, 5), (4, 2)] {
        let Value::Tensor(out) = evaluate_collection_call(&call(policy), inputs()).unwrap() else {
            panic!("tensor")
        };
        assert_eq!(out.borrow().shape, vec![3]);
        assert_eq!(
            out.borrow().logical_values(),
            Some(vec![Value::Int(10), Value::Int(expected), Value::Int(20)])
        );
    }
    assert!(evaluate_collection_call(&call(5), inputs()).is_err());
    let mut wrong_shape = inputs();
    wrong_shape[2].1 = tensor_value(
        vec![Value::Int(2), Value::Int(3), Value::Int(4)],
        vec![1, 3],
    );
    assert!(evaluate_collection_call(&call(0), wrong_shape).is_err());
    let mut bad_ids = inputs();
    bad_ids[1].1 = tensor_value(vec![Value::UInt(3)], vec![1]);
    let error = evaluate_collection_call(&call(0), bad_ids).unwrap_err();
    assert_eq!(
        error.arg("detail").as_deref(),
        Some("tensor gather id 3 is out of range for table rows 3")
    );
}

#[test]
fn indexed_tensor_dispatch_rejects_wrong_arity() {
    for op in [
        MirCollectionOp::TensorIndexedGather,
        MirCollectionOp::TensorIndexedScatter,
    ] {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args: vec![],
            return_ty: MirType::semantic(TypeId(0)),
        };
        assert!(evaluate_collection_call(&call, vec![]).is_err());
    }
}
