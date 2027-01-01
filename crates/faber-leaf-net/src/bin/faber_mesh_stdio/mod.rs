//! Unix implementation modules for the `faber-mesh-stdio` binary.

pub mod cli;
pub mod pump;

#[cfg(test)]
#[path = "cli_test.rs"]
mod cli_test;
#[cfg(test)]
#[path = "pump_test.rs"]
mod pump_test;

pub use cli::run_cli;
