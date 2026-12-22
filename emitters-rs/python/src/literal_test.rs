use super::*;
use radix_hir::HirModule;
use radix_lexer::Interner;
use radix_types::TypeTable;

#[test]
fn non_finite_float_literals_use_python_spellings() {
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    let types = TypeTable::new();
    let codegen = PythonCodegen::new(&hir, &types, &interner);

    for (value, expected) in [
        (f64::INFINITY, "float(\"inf\")"),
        (f64::NEG_INFINITY, "float(\"-inf\")"),
        (f64::NAN, "float(\"nan\")"),
    ] {
        let mut writer = CodeWriter::new();
        write_literal(&codegen, &HirLiteral::Float(value), &mut writer)
            .expect("Python literal codegen");
        assert_eq!(writer.finish(), expected);
    }
}
