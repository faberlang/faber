//! Full-width unsigned arithmetic across the native call boundary.

use super::*;

#[test]
fn checked_u64_arithmetic_return_keeps_the_high_bit() {
    const CHILD: &str = "RADIX_CLIF_UNSIGNED_RETURN_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let child = Command::new(std::env::current_exe().expect("test executable"))
            .arg("--exact")
            .arg(concat!(
                "lower::jit::jit_test::jit_unsigned_return_test::",
                "checked_u64_arithmetic_return_keeps_the_high_bit"
            ))
            .arg("--nocapture")
            .env(CHILD, "1")
            .output()
            .expect("run the unsigned-return image in a subprocess");
        assert!(
            child.status.success(),
            "{:?}: {}\n{}",
            child.status,
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(String::from_utf8_lossy(&child.stdout).contains("18446744073709551614"));
        return;
    }

    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let span = Span::default();
    let slot = MirLocalId(0);
    let temp = MirTempId(0);
    let helper = MirFunctionId(1);
    let function = |id, params, locals, statements| MirFunction {
        id,
        source: None,
        name: None,
        params,
        locals,
        temps: vec![MirTemp { id: temp, ty, span }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(temp))),
                span,
            },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let program = MirProgram {
        functions: vec![
            function(
                MirFunctionId(0),
                vec![],
                vec![],
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(temp)),
                        callee: MirCallee::Function(helper),
                        args: vec![MirOperand::Constant(MirConstant::UInt(u64::MAX - 2))],
                    },
                    span,
                }],
            ),
            function(
                helper,
                vec![MirParam {
                    local: slot,
                    name: None,
                    ty,
                    mode: MirParamMode::Owned,
                    span,
                }],
                vec![integer_local(0, ty)],
                vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(temp),
                        value: MirValue {
                            id: MirValueId(0),
                            ty,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(slot)),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            span,
                        },
                    },
                    span,
                }],
            ),
        ],
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            bare_int_set_tokens as *const u8,
        ),
        (
            crate::abi::CALL_ENTER.name,
            call_boundary_value as *const u8,
        ),
        (
            crate::abi::CALL_LEAVE.name,
            call_boundary_value as *const u8,
        ),
        (crate::abi::TRAP.name, bare_int_trap_probe as *const u8),
    ];
    let input = ProgramInput {
        structs: &crate::StructMeta::default(),
        program: &program,
        types: &types,
        interner: &Interner::new(),
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("lower unsigned call and return");
    let mut cell = [0_i64; 2];
    // SAFETY: The fixture imports only the callbacks above, which never dereference the arena.
    let status = unsafe { (jit.value_entry())(std::ptr::null_mut(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_U64, (u64::MAX - 1).cast_signed()]);
    println!("{}", cell[1].cast_unsigned());
}
