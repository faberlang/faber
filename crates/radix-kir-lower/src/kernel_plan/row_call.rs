//! The operand layout of a row operation's runtime call, by name.
//!
//! A row operation is one collection call whose operands sit at fixed
//! positions. The layout is stated once in [`radix_mir::abi::recipe_shape`],
//! beside the arity table the validator checks (`validate/intrinsic.rs`), and
//! every reader (the plan builder, the KIR recipes, the old emitters) takes
//! operands through [`RowCall`] rather than by index:
//!
//! | Operation | Operands |
//! | --- | --- |
//! | `TensorSoftmax`, `TensorCausalMaskedSoftmax` | `[input]` |
//! | `TensorRmsNorm` | `[input, axis, epsilon, gamma]` |
//! | `TensorLayerNorm` | `[input, axis, epsilon]`, then optional `gamma`, then optional `beta` |

pub use radix_mir::abi::recipe_shape::{LogSumExpCall, RowCall};

#[cfg(test)]
#[path = "row_call_test.rs"]
mod tests;
