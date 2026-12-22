use super::*;

#[test]
fn assoc_size_owner_and_method_witness_ordinals() {
    let source = r#"
interface Measured { const size N }
class Box<T, size D> implements Measured {
    const size N = D
    fn read<size E>(tensor<f32, [D]> owner_shape, tensor<f32, [E]> method_shape) → signed {
        return Box.N
    }
}
"#;
    let mut config = crate::PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let rows = &result.result.shape_obligations.function_size_bindings;
    assert_eq!(rows.len(), 1);
    let bindings = rows.values().next().unwrap();
    assert_eq!(bindings.len(), 2);
    for (ordinal, parameter) in [(2, 0), (0, 1)] {
        let binding = bindings.iter().find(|b| b.parameter == ordinal).unwrap();
        assert!(matches!(result.result.types.get_index(binding.witness),
            IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter: found, axis: 0 }) if *found == parameter));
    }
}
