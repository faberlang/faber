use super::*;

#[test]
fn aot_inline_call_depth_balances_and_traps_at_limit() {
    let (mut program, types) = fixture(vec![], vec![]);
    // Turn factorial into countdown, avoiding arithmetic overflow while retaining
    // the recursive call and both return paths.
    let recursive = &mut program.functions[0].blocks[2];
    recursive.statements.pop();
    recursive.terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2))));
    let entry = &mut program.functions[1].blocks[0];
    entry.statements.truncate(2);
    let MirStatementKind::Call { args, .. } = &mut entry.statements[0].kind else {
        panic!("fixture entry must call countdown");
    };
    args[0] = MirOperand::Constant(MirConstant::Int(9999));
    // A second full-depth call proves all frames were left on the first return.
    entry.statements.extend(entry.statements.clone());
    let object = radix_mir_clif::emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(1)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &radix_mir_clif::StructMeta::default(),
    )
    .unwrap();
    for symbol in ["__faber_clif_v1_call_enter", "__faber_clif_v1_call_leave"] {
        assert!(
            !object
                .bytes
                .windows(symbol.len())
                .any(|bytes| bytes == symbol.as_bytes())
        );
    }
    let run = build_and_run("depth-ok", &program, &types, &mut Interner::new());
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(run.stdout, b"1\n1\n");

    let entry = &mut program.functions[1].blocks[0];
    let MirStatementKind::Call { args, .. } = &mut entry.statements[0].kind else {
        unreachable!()
    };
    args[0] = MirOperand::Constant(MirConstant::Int(10000));
    let run = build_and_run("depth-trap", &program, &types, &mut Interner::new());
    assert_eq!(run.status.code(), Some(70));
    assert!(run.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&run.stderr)
            .contains(radix_runtime_contract::trap::text::CALL_DEPTH_LIMIT_EXCEEDED)
    );
}
