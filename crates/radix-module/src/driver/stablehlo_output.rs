//! End-to-end tests for the external StableHLO plugin. No emitter is linked.
//! The XLA suite supplies the executable on PATH and verifies real plugin bytes.

#[cfg(test)]
#[path = "stablehlo_parity_test.rs"]
mod parity_tests;

#[cfg(test)]
#[path = "stablehlo_output_test.rs"]
mod tests;
