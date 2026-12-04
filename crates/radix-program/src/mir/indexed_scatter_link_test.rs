//! Linked forward AIR scatter instances for local and imported policy wrappers.
#![cfg(all(feature = "interpreter", feature = "device"))]

use super::*;

#[test]
fn package_indexed_scatter_imported_policy_cross_locale() {
    use radix_mir::{
        MirCallee, MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind,
    };
    let dir = crate::test_support::test_temp_dir("indexed-scatter-cross-locale");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(dir.join("faber.toml"), "[package]\nname = \"scatter\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n").unwrap();
    let lib =
        include_str!("../../../../corpus/behavior/indexed-tensor/ar-forwarded-interpreter/lib.fab");
    let main = include_str!(
        "../../../../corpus/behavior/indexed-tensor/ar-forwarded-interpreter/main.fab"
    );
    let source = |s: &str, locale: &str| {
        format!(
            "+++\nlocale = \"{locale}\"\n+++\n{}",
            s.split("+++ faber\n")
                .nth(1)
                .unwrap()
                .split("+++ text")
                .next()
                .unwrap()
        )
    };
    fs::write(src.join("lib.fab"), source(lib, "la")).unwrap();
    fs::write(src.join("main.fab"), source(main, "ar")).unwrap();
    with_interpreted_lowered_package_mir(&Config::default(), &src.join("main.fab"), &crate::test_support::test_mir_seams(), |lowered| {
        let program = lowered.validated.program();
        let provider = program.functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "update")).expect("concrete provider");
        assert!(program.functions.iter().filter(|f| f.id != provider.id).flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == provider.id)), "caller must target the concrete provider");
        let calls: Vec<_> = provider.blocks.iter().flat_map(|b| &b.statements).filter_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) => Some(call),
            _ => None,
        }).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(&calls[0].args[3..], &[MirOperand::Constant(MirConstant::Int(1)), MirOperand::Constant(MirConstant::Int(1))]);
    }).unwrap_or_else(|errors| panic!("cross-locale scatter package: {errors:?}"));
}

#[test]
fn package_indexed_scatter_local_forward_policy() {
    use radix_mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirStatementKind};
    let dir = crate::test_support::test_temp_dir("indexed-scatter-local");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(dir.join("faber.toml"), "[package]\nname = \"scatter\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n").unwrap();
    let fixture = include_str!(
        "../../../../corpus/behavior/indexed-tensor/la-forwarded-interpreter/main.fab"
    );
    let body = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text")
        .next()
        .unwrap();
    fs::write(
        src.join("main.fab"),
        format!("+++\nlocale = \"la\"\n+++\n{body}"),
    )
    .unwrap();
    with_interpreted_lowered_package_mir(&Config::default(), &src.join("main.fab"), &crate::test_support::test_mir_seams(), |lowered| {
        let provider = lowered.validated.program().functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "update")).expect("concrete local wrapper");
        assert!(provider.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
            MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) && call.args[3..] == [MirOperand::Constant(MirConstant::Int(1)), MirOperand::Constant(MirConstant::Int(1))])));
    }).unwrap_or_else(|errors| panic!("local scatter package: {errors:?}"));
}
