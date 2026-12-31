//! Validation boundary for prepared AIR documents, including builds without AIR support.

#[cfg(feature = "device")]
mod implementation {
    /// Whether AIR document preparation and validation are compiled in.
    pub const AVAILABLE: bool = true;
    /// AIR codec schema advertised to plugins.
    pub const SCHEMA: u32 = crate::air::sexp::SCHEMA_VERSION as u32;

    /// Decode a complete AIR document and validate its cross-section graph.
    pub fn validate(text: &str) -> Result<(), String> {
        crate::air::sexp::decode_document_validated(text, &mut crate::lexer::Interner::new())
            .map(|_| ())
            .map_err(|error| format!("invalid prepared AIR document: {error}"))
    }
}

#[cfg(not(feature = "device"))]
mod implementation {
    /// Whether AIR document preparation and validation are compiled in.
    pub const AVAILABLE: bool = false;
    /// Schema advertised for discovery even when AIR is unavailable.
    pub const SCHEMA: u32 = 1;

    /// Refuse validation when the AIR codec is unavailable.
    pub fn validate(_text: &str) -> Result<(), String> {
        Err("AIR preparation is unavailable".to_owned())
    }
}

pub use implementation::{AVAILABLE, SCHEMA, validate};

#[cfg(test)]
#[path = "air_validation_test.rs"]
mod tests;
