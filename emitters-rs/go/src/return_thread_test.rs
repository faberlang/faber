use crate::GoCodegen;
use radix_codegen_shared::CodeWriter;
use radix_semantic::test_support::analyze_source_for_target_la;
use radix_target::Target;

#[test]
fn nested_loop_return_continues_the_lane() {
    let source = r"
@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        itera ab 1 … 4 sit n {
            si n ≡ 2 { redde filum }
        }
        out[i] ← value
    }
}
";
    let fixture = analyze_source_for_target_la(source, Target::HirGo);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let codegen = GoCodegen::new(hir, &fixture.types, &fixture.interner);
    let mut writer = CodeWriter::new();
    for item in &hir.items {
        codegen.generate_item(item, &mut writer).unwrap();
    }
    let go = writer.finish();
    let line = go
        .lines()
        .find(|line| line.trim_start().starts_with("continue "))
        .expect(&go);
    let label = line.trim().strip_prefix("continue ").unwrap();
    let after_label = go.split_once(&format!("{label}:\n")).expect(&go).1;
    assert!(
        after_label
            .trim_start()
            .starts_with("for lane := lo; lane < hi; lane++"),
        "{go}"
    );
    assert!(
        after_label.find("for ").unwrap() < after_label.find(line.trim()).unwrap(),
        "{go}"
    );
}
