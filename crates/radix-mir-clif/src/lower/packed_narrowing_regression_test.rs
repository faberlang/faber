//! Lowering regressions for checked tensor conversion dispatch and failure routing.

use super::*;
use std::sync::atomic::Ordering;

fn packed_program(
    handle: i64,
    recovery: bool,
    uncaught: bool,
) -> (MirProgram, TypeTable, Interner) {
    let (mut program, mut types, interner) = checked_tensor_narrowing_program(handle, false);
    let six = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let five = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(5));
    let two = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![two]));
    let source = MirType::semantic(types.intern(Type::Tensor(six, shape)));
    let target = MirType::semantic(types.intern(Type::Tensor(five, shape)));
    let callee = &mut program.functions[0];
    callee.return_ty = target;
    callee.locals[0].ty = target;
    if uncaught {
        callee.error_ty = None;
    }
    let MirStatementKind::RuntimeCall { call, .. } = &mut callee.blocks[0].statements[0].kind
    else {
        panic!()
    };
    call.return_ty = target;
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        panic!()
    };
    conversion.source_ty = source;
    conversion.target_ty = target;
    if recovery {
        conversion.recovery = Some(MirOperand::Place(MirPlace::local(MirLocalId(1))));
        let mut fallback = callee.blocks[0].statements[0].clone();
        let MirStatementKind::RuntimeCall { destination, call } = &mut fallback.kind else {
            panic!()
        };
        *destination = Some(MirPlace::local(MirLocalId(1)));
        let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
            panic!()
        };
        conversion.recovery = None;
        call.args = vec![MirOperand::Constant(MirConstant::Int(299))];
        let mut local = callee.locals[0].clone();
        local.id = MirLocalId(1);
        callee.locals.push(local);
        callee.blocks[0].statements.insert(0, fallback);
    }
    let entry = &mut program.functions[1];
    entry.locals[0].ty = target;
    if uncaught {
        entry.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(MirPlace::local(MirLocalId(0))),
                callee: MirCallee::Function(MirFunctionId(0)),
                args: vec![],
            },
            span: Span::default(),
        });
        entry.blocks[0].terminator.kind = MirTerminatorKind::Goto(MirBlockId(1));
    }
    (program, types, interner)
}

#[test]
fn packed_narrowing_uses_checked_bridge_for_recovery_and_uncaught() {
    let _guard = NARROW_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (handle, expected) in [
        (NARROW_FITTING_HANDLE, NARROW_FITTING_HANDLE + 1),
        (NARROW_OUT_OF_RANGE_HANDLE, 300),
    ] {
        let (program, types, interner) = packed_program(handle, true, false);
        NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
        NARROW_LENGTH_INPUT.store(0, Ordering::SeqCst);
        assert_eq!(run_narrowing_program(&program, &types, &interner), 0);
        assert_eq!(NARROW_CHECKED_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(
            NARROW_CHECKED_KIND.load(Ordering::SeqCst),
            abi::device::packed_kind_code(5, false).unwrap()
        );
        assert_eq!(NARROW_LENGTH_INPUT.load(Ordering::SeqCst), expected);
    }
    let (program, types, interner) = packed_program(NARROW_FITTING_HANDLE, false, true);
    NARROW_CHECKED_CALLS.store(0, Ordering::SeqCst);
    NARROW_LENGTH_INPUT.store(0, Ordering::SeqCst);
    assert_eq!(run_narrowing_program(&program, &types, &interner), 0);
    assert_eq!(NARROW_CHECKED_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(
        NARROW_LENGTH_INPUT.load(Ordering::SeqCst),
        NARROW_FITTING_HANDLE + 1
    );
}

#[test]
fn packed_narrowing_object_imports_checked_bridge() {
    for (recovery, uncaught) in [(true, false), (false, true)] {
        let (program, types, interner) = packed_program(NARROW_FITTING_HANDLE, recovery, uncaught);
        let object = emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(1)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("object emission");
        let has = |name: &str| {
            object
                .bytes
                .windows(name.len())
                .any(|bytes| bytes == name.as_bytes())
        };
        assert!(has(abi::device::TENSOR_NARROW_CHECKED.name));
        assert!(!has(abi::device::TENSOR_MAP.name));
    }
}

unsafe extern "C" fn exit_with_conversion_message(
    _arena: *const std::ffi::c_void,
    handle: *const u8,
) {
    // SAFETY: `handle` points to a runtime text handle (inline `[i64 len][bytes]` or `TextView`).
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    let message = if word0 < 0 {
        let len = usize::try_from(word0 & ((1_i64 << 62) - 1)).unwrap();
        let ptr = unsafe { *handle.add(8).cast::<*const u8>() };
        unsafe { std::slice::from_raw_parts(ptr, len) }
    } else {
        let len = usize::try_from(word0).unwrap();
        unsafe { std::slice::from_raw_parts(handle.add(8), len) }
    };
    eprintln!("{}", String::from_utf8_lossy(message));
    std::process::exit(70);
}

#[test]
fn packed_narrowing_uncaught_overflow_traps() {
    const CHILD: &str = "RADIX_PACKED_NARROW_TRAP_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let (program, types, interner) = packed_program(NARROW_OUT_OF_RANGE_HANDLE, false, true);
        run_narrowing_program_with_trap(
            &program,
            &types,
            &interner,
            (exit_with_conversion_message as *const ()).cast(),
        );
        panic!("uncaught narrowing returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lower::convert::convert_test::packed_narrowing_regression_test::packed_narrowing_uncaught_overflow_traps", "--nocapture"])
        .env(CHILD, "1")
        .output().unwrap();
    assert_eq!(output.status.code(), Some(70));
    let expected =
        radix_runtime_contract::trap::text::conversion_out_of_range("numerus", "numerus");
    assert!(String::from_utf8_lossy(&output.stderr).contains(&expected));
}
