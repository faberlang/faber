use super::interpreter_requirement;

#[test]
fn python_requirement_is_declared_once_as_recipe_data() {
    let requirement = interpreter_requirement("python");
    assert!(requirement.is_some(), "Python recipe requirement");
    if let Some(requirement) = requirement {
        assert_eq!(requirement.program, "python3");
        assert_eq!(requirement.minimum_version, "3.9");
        assert_eq!(requirement.target_label, "faber python target");
        assert_eq!(requirement.version_label, "Python");
    }
    assert_eq!(interpreter_requirement("go"), None);
}
