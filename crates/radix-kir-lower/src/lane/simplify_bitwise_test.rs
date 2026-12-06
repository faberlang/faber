use super::simplify;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, CompareOp, Expr, FaultRecord, Stmt};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_msl::kir::MetalPrinter;

#[test]
fn bitwise_ranges_prune_u32_faults_before_metal_emission() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("bits");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let x = k.bind(expr::convert(a.load(expr::lit_u32(0)), ScalarType::I64));
    let y = k.bind(expr::convert(b.load(expr::lit_u32(0)), ScalarType::I64));
    let mask = expr::lit_int(ScalarType::I64, 0x8fff8fff);
    let salt = expr::lit_int(ScalarType::I64, 0x3b603b60);
    let values = [
        Expr::arith(ArithOp::BitOr, x.clone(), y.clone()),
        Expr::arith(ArithOp::BitXor, x.clone(), y.clone()),
        Expr::arith(ArithOp::Shr, x.clone(), y.clone()),
        Expr::arith(ArithOp::BitXor, Expr::arith(ArithOp::BitAnd, x, mask), salt),
    ];
    for (i, value) in values.into_iter().enumerate() {
        let value = k.bind(value);
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let check = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(0)),
            Expr::compare(CompareOp::Gt, value.clone(), int(u32::MAX.into())),
        );
        k.push(Stmt::If {
            cond: check,
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        k.store(
            out.at(expr::lit_u32(i as u32)),
            expr::convert(value, ScalarType::U32),
        );
    }
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let mut p = ProgramBuilder::new("bits", &target, KernelTier::Default);
    p.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = MetalPrinter.print(&p.build(), &target).unwrap();
    let source = printed.artifact.text().unwrap();
    assert!(
        source.contains(" | ") && source.contains(" ^ ") && source.contains(" >> "),
        "{source}"
    );
    assert!(!source.contains("kir_fault_write("), "{source}");
}

#[test]
fn signed_bitwise_results_keep_u32_fault_guards() {
    let mut k = KernelBuilder::new("signed_bits");
    let x = k.scalar("x", ScalarType::I64);
    let y = k.scalar("y", ScalarType::I64);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    for (i, op) in [ArithOp::BitOr, ArithOp::BitXor, ArithOp::Shr]
        .into_iter()
        .enumerate()
    {
        let value = k.bind(Expr::arith(op, x.clone(), y.clone()));
        let int = |v| expr::lit_int(ScalarType::I64, v);
        let check = Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, value.clone(), int(0)),
            Expr::compare(CompareOp::Gt, value.clone(), int(u32::MAX.into())),
        );
        k.push(Stmt::If {
            cond: check,
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        k.store(
            out.at(expr::lit_u32(i as u32)),
            expr::convert(value, ScalarType::U32),
        );
    }
    let kernel = k.finish();
    let body = simplify(kernel.body, &kernel.params, None);
    assert_eq!(
        body.iter()
            .filter(|stmt| matches!(stmt, Stmt::If { .. }))
            .count(),
        3,
        "{body:#?}"
    );
}
