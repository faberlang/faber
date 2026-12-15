use super::*;
use crate::semantic::{self, PassConfig};

#[test]
fn air_lower_expanded_axis_normalization() {
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let case = include_str!("../../../../corpus/behavior/ad-activation/axis-normalization/main.fab");
    let function = &case[case.find("@ radix").unwrap()..case.find("main {").unwrap()];
    for (axis, reduced, view) in [(1, vec![2], vec![2, 1]), (0, vec![3], vec![1, 3])] {
        let source = function
            .replace("axis 1", &format!("axis {axis}"))
            .replace("[2, 1]", &format!("{view:?}"));
        let mut parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(&source, &pack));
        let mut config = PassConfig::for_target(crate::codegen::Target::MirWasm);
        config.locale_pack = Some(pack.clone());
        let result = semantic::analyze(parsed.program.as_ref().unwrap(), &config, &mut parsed.interner);
        assert!(result.success(), "{:?}", result.diagnostics);
        let types = &result.types;
        let air = lower_program(result.hir.as_ref().unwrap(), &result.radix_lanes, &parsed.interner, types).unwrap();
        let f = &air.functions[0];
        let mut previous = f.params[0].value;
        let ops: Vec<_> = f
            .body
            .bindings
            .iter()
            .filter_map(|b| {
                let AirExpr::TensorOp { op, args } = &b.expr else {
                    return None;
                };
                if *op == AirTensorOp::Div {
                    assert_eq!(args, &[f.params[0].value, previous]);
                } else {
                    assert_eq!(args[0], previous);
                }
                previous = b.value;
                let Type::Tensor(_, shape) = types.get(b.ty) else {
                    panic!("{b:?}")
                };
                Some((*op, args.len(), radix_types::i64s_from_literal_index(*shape, types).unwrap()))
            })
            .collect();
        assert_eq!(f.body.result, Some(previous));
        assert_eq!(
            ops,
            vec![
                (AirTensorOp::SumAxis { axis }, 1, reduced),
                (AirTensorOp::Reshape, 2, view),
                (AirTensorOp::Expand, 2, vec![2, 3]),
                (AirTensorOp::Div, 2, vec![2, 3]),
            ]
        );
    }
}
