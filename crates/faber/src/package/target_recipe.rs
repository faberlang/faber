//! Target-recipe metadata shared by product commands and the corpus harness.
//!
//! This module owns interpreter requirements declared by standard target recipes. Callers resolve
//! a requirement from the neutral CLI target spelling rather than matching backend variants.

use super::python_version::InterpreterRequirement;

/// Python emits PEP 585 built-in generic annotations such as `list[str]`, requiring Python 3.9.
const PYTHON_INTERPRETER_REQUIREMENT: InterpreterRequirement = InterpreterRequirement {
    program: "python3",
    minimum_version: "3.9",
    target_label: "faber python target",
    version_label: "Python",
};

/// Interpreter requirement supplied by the standard recipe for `target`, if any.
#[must_use]
pub fn interpreter_requirement(target: &str) -> Option<InterpreterRequirement> {
    match target {
        "python" => Some(PYTHON_INTERPRETER_REQUIREMENT),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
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
}
