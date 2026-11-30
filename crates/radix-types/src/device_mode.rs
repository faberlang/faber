use serde::{Deserialize, Serialize};

/// Compilation authority for admitting proved device variants.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceMode {
    /// Explicit device annotations; verified local ordinary helpers are
    /// admitted as device variants in this mode too.
    #[default]
    Explicit,
    /// Same admission, and compiled device bodies record this policy so an
    /// explicit consumer refuses them.
    Eligible,
}

impl DeviceMode {
    /// Verified local ordinary helpers are admitted as device variants in
    /// every mode; eligible additionally names the artifact identity that
    /// records that admission policy explicitly.
    #[must_use]
    pub const fn infers_local_kernel_helpers(self) -> bool {
        true
    }

    /// Canonical spelling used by artifact and cache identities.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Eligible => "eligible",
        }
    }
}

#[cfg(test)]
#[path = "device_mode_test.rs"]
mod tests;
