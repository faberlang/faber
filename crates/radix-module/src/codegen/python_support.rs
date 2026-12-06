//! Optional helpers for assembling independently emitted Python modules.

/// Naming and shared-error operations supplied by the Python emitter.
pub struct PythonModuleHelpers {
    /// Name of the shared error module file.
    pub shared_error_file: &'static str,
    /// Source for the shared error module.
    pub shared_error_source: fn() -> String,
    /// Replace local error classes when multiple modules need a shared class.
    pub share_local_errors: fn(&mut String, &mut [String]) -> bool,
    /// Spell source module segments as a Python module name.
    pub module_spelling: fn(&[String]) -> String,
}

/// Return assembly helpers only when the Python emitter is available.
#[must_use]
pub fn helpers() -> Option<PythonModuleHelpers> {
    #[cfg(feature = "hir-python")]
    {
        return Some(PythonModuleHelpers {
            shared_error_file: super::python::SHARED_ERROR_FILE,
            shared_error_source: super::python::shared_error_source,
            share_local_errors: super::python::share_local_errors,
            module_spelling: super::python::python_module_spelling,
        });
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(test)]
#[path = "python_support_test.rs"]
mod tests;
