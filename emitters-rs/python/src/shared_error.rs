//! Sharing the failure carrier between independently emitted Python modules.

/// The local carrier emitted by single-file code generation.
pub(crate) const LOCAL_ERROR: &str = "class FaberError(Exception):\n    def __init__(self, value):\n        super().__init__(value)\n        self.value = value\n";

/// Replace local carriers when at least two emitted units need the same identity.
/// Returns whether the caller must write [`crate::SHARED_ERROR_FILE`].
pub fn share_local_errors(entry: &mut String, siblings: &mut [String]) -> bool {
    let definitions = usize::from(entry.contains(LOCAL_ERROR))
        + siblings
            .iter()
            .filter(|code| code.contains(LOCAL_ERROR))
            .count();
    if definitions < 2 {
        return false;
    }
    let import = format!("from {} import FaberError", crate::SHARED_ERROR_MODULE);
    *entry = entry.replace(LOCAL_ERROR, &import);
    for code in siblings {
        *code = code.replace(LOCAL_ERROR, &import);
    }
    true
}
