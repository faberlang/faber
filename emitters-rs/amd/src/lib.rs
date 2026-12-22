pub mod amd;
pub mod document;
#[cfg(test)]
mod document_test;
pub mod llvm_host;
pub mod protocol;
#[cfg(test)]
mod test_support;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;
