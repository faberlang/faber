//! Linked forward AIR scatter instances for local and imported policy wrappers.
#![cfg(feature = "device")]

use super::*;

thread_local! {
    static FORWARD_AIR: std::cell::RefCell<Option<Vec<(String, radix_module::air::AirFunction, radix_mir::MirFunction)>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn record_forward_air(
    bundle: &radix_module::driver::AirBackwardBundle,
    interner: &radix_module::lexer::Interner,
) {
    FORWARD_AIR.with_borrow_mut(|records| {
        let Some(records) = records else { return };
        for air in &bundle.air_program.functions {
            if bundle.forward_sources.contains(&air.source)
                && let Some(mir) = bundle
                    .air_mir
                    .functions
                    .iter()
                    .find(|f| f.source == Some(air.source))
            {
                records.push((
                    interner.resolve(air.name).to_owned(),
                    air.clone(),
                    mir.clone(),
                ));
            }
        }
    });
}

#[cfg(feature = "interpreter")]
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
    FORWARD_AIR.with_borrow_mut(|records| *records = Some(Vec::new()));
    with_interpreted_lowered_package_mir(&Config::default(), &src.join("main.fab"), &crate::test_support::test_mir_seams(), |lowered| {
        let program = lowered.validated.program();
        let providers: Vec<_> = program.functions.iter().filter(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "update")).collect();
        assert_eq!(providers.len(), 1, "one linked concrete provider");
        let provider = providers[0];
        assert!(program.functions.iter().filter(|f| f.id != provider.id).flat_map(|f| &f.blocks).flat_map(|b| &b.statements).any(|s| matches!(&s.kind, MirStatementKind::Call { callee: MirCallee::Function(id), .. } if *id == provider.id)), "caller must target the concrete provider");
        let calls: Vec<_> = provider.blocks.iter().flat_map(|b| &b.statements).filter_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) => Some(call),
            _ => None,
        }).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(&calls[0].args[3..], &[MirOperand::Constant(MirConstant::Int(1)), MirOperand::Constant(MirConstant::Int(1))]);
        FORWARD_AIR.with_borrow(|records| {
            let records = records.as_ref().unwrap();
            let matching: Vec<_> = records.iter().filter(|(name, _, _)| name == "update").collect();
            assert_eq!(matching.len(), 1, "one concrete provider prepared");
            let (_, air, bridged) = matching[0];
            assert_eq!(bridged.source, Some(air.source));
            assert!(air.body.bindings.iter().any(|binding| matches!(binding.expr,
                radix_module::air::AirExpr::TensorOp { op: radix_module::air::AirTensorOp::IndexedScatter { axis: 1, policy: radix_module::air::IndexedScatterPolicy::Sum }, .. })));
            let bridged_call = bridged.blocks.iter().flat_map(|b| &b.statements).find_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) => Some(call),
                _ => None,
            }).expect("provider AIR bridged to indexed scatter");
            assert_eq!(&bridged_call.args[3..], &calls[0].args[3..]);
        });
    }).unwrap_or_else(|errors| panic!("cross-locale scatter package: {errors:?}"));
}

#[cfg(feature = "interpreter")]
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
    for (word, policy, tag) in [
        ("summa", radix_module::air::IndexedScatterPolicy::Sum, 1),
        (
            "factum",
            radix_module::air::IndexedScatterPolicy::Product,
            2,
        ),
    ] {
        let body = body.replace("update<via summa>(", &format!("update<via {word}>("));
        fs::write(
            src.join("main.fab"),
            format!("+++\nlocale = \"la\"\n+++\n{body}"),
        )
        .unwrap();
        FORWARD_AIR.with_borrow_mut(|records| *records = Some(Vec::new()));
        with_interpreted_lowered_package_mir(&Config::default(), &src.join("main.fab"), &crate::test_support::test_mir_seams(), |lowered| {
            let provider = lowered.validated.program().functions.iter().find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == "update")).expect("concrete local wrapper");
            assert!(provider.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorIndexedScatter) && call.args[3..] == [MirOperand::Constant(MirConstant::Int(1)), MirOperand::Constant(MirConstant::Int(tag))])));
            FORWARD_AIR.with_borrow(|records| {
                let records = records.as_ref().unwrap();
            let matching: Vec<_> = records.iter().filter(|(name, _, _)| name == "update").collect();
                assert_eq!(matching.len(), 1);
                assert!(matching[0].1.body.bindings.iter().any(|binding| matches!(binding.expr,
                    radix_module::air::AirExpr::TensorOp { op: radix_module::air::AirTensorOp::IndexedScatter { axis: 1, policy: p }, .. } if p == policy)));
            });
        }).unwrap_or_else(|errors| panic!("local scatter package: {errors:?}"));
    }
}
