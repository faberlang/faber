//! Exercise emitted callback addresses with a small host edge-provider test double.

use super::*;
use radix_mir_values::RunnerError;
use radix_mir_values::tensor_edge::{
    CustomEdgePolicyError, CustomEdgeValueError, custom_edge_error, resolve_custom_value,
};
use std::ffi::c_void;

thread_local! {
    static CALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FRAMES: std::cell::RefCell<Vec<Box<[i64]>>> = const { std::cell::RefCell::new(Vec::new()) };
    static LISTS: std::cell::RefCell<Vec<Box<Vec<i64>>>> = const { std::cell::RefCell::new(Vec::new()) };
}

extern "C" fn tokens(
    _: *const c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}
extern "C" fn finish(_: *const c_void) {}
extern "C" fn empty(_: *const c_void) -> i64 {
    17
}
extern "C" fn record(_: *const c_void, _: *const c_void, _: i32) -> i64 {
    23
}
extern "C" fn frame_enter(_: *const c_void, count: i64) -> *mut i64 {
    let mut words = vec![0_i64; usize::try_from(count).unwrap().max(1)].into_boxed_slice();
    let address = words.as_mut_ptr();
    FRAMES.with(|frames| frames.borrow_mut().push(words));
    address
}
extern "C" fn frame_leave(_: *const c_void, frame: *mut i64) {
    FRAMES.with(|frames| {
        let mut frames = frames.borrow_mut();
        let words = frames.pop().expect("matching frame");
        assert_eq!(words.as_ptr(), frame);
    });
}

extern "C" fn list_new(_: *const c_void) -> *mut Vec<i64> {
    let mut list = Box::new(Vec::new());
    let address = &mut *list as *mut Vec<i64>;
    LISTS.with(|lists| lists.borrow_mut().push(list));
    address
}
extern "C" fn list_push(_: *const c_void, list: *mut Vec<i64>, tag: i32, value: i64) {
    assert_eq!(i64::from(tag), crate::abi::TAG_INT);
    // SAFETY: list_new allocated this live list and the test runs on one thread.
    unsafe { &mut *list }.push(value);
}

extern "C" fn custom(
    arena: *const c_void,
    handle: i64,
    receiver: i64,
    remap: *const u8,
    transform: *const u8,
) -> i64 {
    assert_eq!(handle, 17);
    assert_eq!(receiver, 23);
    assert!(!remap.is_null());
    let has_transform = !transform.is_null();
    // SAFETY: the lowering supplies function-value shims with these ABI signatures.
    let remap: unsafe extern "C" fn(*const c_void, i64, i64, i64) -> i64 =
        unsafe { std::mem::transmute(remap) };
    // SAFETY: the policy's transform is a floating-point callback shim.
    let transform: Option<unsafe extern "C" fn(*const c_void, i64, i64, i64, f64) -> f64> =
        if has_transform {
            Some(unsafe { std::mem::transmute(transform) })
        } else {
            None
        };
    let data = [1.0, 2.0, 3.0];
    let mut result = Vec::new();
    for coordinate in 0..3 {
        let value: Result<f64, CustomEdgeValueError<RunnerError>> = resolve_custom_value(
            &[coordinate],
            &[1],
            &[3],
            |displaced| {
                assert_eq!(displaced, &[3]);
                CALLBACKS.with(|count| count.set(count.get() + 1));
                let input = displaced.to_vec();
                let list = (&input as *const Vec<i64>) as i64;
                // SAFETY: the input remains live; the emitted callback constructs a list using
                // the test runtime, and its returned handle is owned by LISTS until run ends.
                let mapped = unsafe { remap(arena, 0, receiver, list) } as *const Vec<i64>;
                assert!(!mapped.is_null());
                Ok(unsafe { &*mapped }.clone())
            },
            |mapped| Ok(data[mapped[0]]),
            |displaced, value| {
                assert_eq!(displaced, &[3]);
                if let Some(transform) = transform {
                    CALLBACKS.with(|count| count.set(count.get() + 1));
                    let coordinates = displaced.to_vec();
                    let list = (&coordinates as *const Vec<i64>) as i64;
                    // SAFETY: the coordinate list is live, and the generated callback only
                    // negates its float argument.
                    Ok(unsafe { transform(arena, 0, receiver, list, value) })
                } else {
                    Ok(value)
                }
            },
        );
        match value {
            Ok(value) => result.push(value),
            Err(error) => {
                let error = custom_edge_error(error, sample_span());
                eprintln!("edge diagnostic identity: {} {}", error.code, error.issue);
                std::process::exit(error.exit_status());
            }
        }
    }
    assert_eq!(
        result,
        vec![2.0, 3.0, if has_transform { -1.0 } else { 1.0 }]
    );
    assert_eq!(
        CALLBACKS.with(std::cell::Cell::get),
        if has_transform { 2 } else { 1 },
        "in-bounds reads must bypass both callbacks"
    );
    19
}

fn run(has_transform: bool) {
    CALLBACKS.with(|count| count.set(0));
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let coordinates = MirType::semantic(types.array(integer));
    let floats = MirType::semantic(float);
    let extent = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, shape)));
    let receiver = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(9))));
    let parameter = |id, ty| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: sample_span(),
    };
    let callback =
        |id, params: Vec<MirParam>, locals: Vec<MirLocal>, statements, result, return_ty| {
            MirFunction {
                id: MirFunctionId(id),
                source: None,
                name: None,
                params,
                locals,
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements,
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(result),
                        )))),
                        span: sample_span(),
                    },
                    span: sample_span(),
                }],
                return_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span: sample_span(),
            }
        };
    let mut program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, tensor), local(1, tensor)],
        temps: vec![],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(vec![]),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                    policy_def: radix_hir::DefId(9),
                    remap: MirFunctionId(1),
                    transform: has_transform.then_some(MirFunctionId(2)),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                tensor,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mapped = if std::env::var_os("CLIF_EDGE_OOB_CHILD").is_some() {
        7
    } else {
        0
    };
    let remap_result = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(2)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: coordinates,
                fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                    MirOperand::Constant(MirConstant::Int(mapped)),
                )]),
            },
        },
        span: sample_span(),
    };
    program.functions.push(callback(
        1,
        vec![parameter(0, receiver), parameter(1, coordinates)],
        vec![
            local(0, receiver),
            local(1, coordinates),
            local(2, coordinates),
        ],
        vec![remap_result],
        2,
        coordinates,
    ));
    let negate = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(3)),
            value: MirValue {
                id: MirValueId(0),
                ty: floats,
                kind: MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                },
                span: sample_span(),
            },
        },
        span: sample_span(),
    };
    program.functions.push(callback(
        2,
        vec![
            parameter(0, receiver),
            parameter(1, coordinates),
            parameter(2, floats),
        ],
        vec![
            local(0, receiver),
            local(1, coordinates),
            local(2, floats),
            local(3, floats),
        ],
        vec![negate],
        3,
        floats,
    ));
    let interner = Interner::new();
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let symbols = [
        (crate::abi::SET_DISPLAY_TOKENS.name, tokens as *const u8),
        (crate::abi::CALL_ENTER.name, finish as *const u8),
        (crate::abi::CALL_LEAVE.name, finish as *const u8),
        (crate::abi::RECORD_NEW.name, record as *const u8),
        (crate::abi::LIST_NEW.name, list_new as *const u8),
        (crate::abi::LIST_PUSH.name, list_push as *const u8),
        (crate::abi::device::TENSOR_EMPTY.name, empty as *const u8),
        (
            crate::abi::device::TENSOR_LIMES_CUSTOM.name,
            custom as *const u8,
        ),
        (
            crate::abi::device::FRAME_ENTER.name,
            frame_enter as *const u8,
        ),
        (
            crate::abi::device::FRAME_LEAVE.name,
            frame_leave as *const u8,
        ),
        (crate::abi::device::DEVICE_FINISH.name, finish as *const u8),
    ];
    let image = crate::lower::lower_program_jit(&input, &symbols).expect("JIT compilation");
    // SAFETY: the test doubles use no arena state, and the image stays live during the call.
    let status = unsafe { (image.incipit())(std::ptr::null()) };
    assert_eq!(status, 0);
    LISTS.with(|lists| lists.borrow_mut().clear());
}

#[test]
fn custom_edge_jit_callbacks_evaluate_values() {
    run(true);
}

#[test]
fn custom_edge_jit_without_transform_preserves_value() {
    run(false);
}

#[test]
fn custom_edge_jit_oob_terminates_with_identity() {
    const CHILD: &str = "CLIF_EDGE_OOB_CHILD";
    if std::env::var_os(CHILD).is_some() {
        run(true);
        panic!("out-of-bounds remap returned normally");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!(
                "{}::custom_edge_jit_oob_terminates_with_identity",
                module_path!().split_once("::").unwrap().1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run OOB child");
    let expected = custom_edge_error(
        CustomEdgeValueError::Policy(CustomEdgePolicyError::MappedCoordinateOutOfBounds),
        sample_span(),
    );
    assert_eq!(expected.code, radix_mir_values::RUNNER_CODE_INTERNAL);
    assert_eq!(
        expected.issue,
        "runner_tensor_edge_policy_mapping_failed_mappedcoordinateoutofbounds"
    );
    assert_eq!(output.status.code(), Some(expected.exit_status()));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr).trim(),
        "edge diagnostic identity: runner_internal runner_tensor_edge_policy_mapping_failed_mappedcoordinateoutofbounds"
    );
}
