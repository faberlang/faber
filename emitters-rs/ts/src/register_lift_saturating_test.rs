use super::*;
use radix_hir::HirModule;
use radix_lexer::Interner;
use radix_types::TypeTable;

#[test]
fn saturating_float_lane_clamps_supported_widths_only() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    for width in [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::F32,
        NumericWidth::F64,
    ] {
        let target = types.intern(Type::PolicyFloat(FloatPolicy::Saturating, width));
        let codegen = TsCodegen::new(&module, &types, &interner);
        let mut writer = CodeWriter::new();
        write_float_result_store(
            &codegen,
            target,
            |w| {
                w.write("value");
                Ok(())
            },
            &mut writer,
        )
        .unwrap();
        let code = writer.finish();
        if matches!(width, NumericWidth::F32 | NumericWidth::F64) {
            assert!(
                code.contains("Number.isNaN(__r)") && code.contains("Math.min("),
                "{code}"
            );
            assert!(code.contains("(collection element)"), "{code}");
        } else {
            assert_eq!(code, "value");
        }
    }
}
