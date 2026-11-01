use super::LocalePack;

#[test]
fn issue_only_diagnostic_parent_needs_no_message() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la"

[diagnostics.CODEGEN001.issues.c_constant_initialization_cycle]
message = "initialization cycle: {cycle}"

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect("an issue-only diagnostic family is a valid reader pack");

    let codegen = &pack.diagnostics["CODEGEN001"];
    assert!(codegen.message.is_empty());
    assert_eq!(
        codegen.issues["c_constant_initialization_cycle"].message,
        "initialization cycle: {cycle}"
    );
}
