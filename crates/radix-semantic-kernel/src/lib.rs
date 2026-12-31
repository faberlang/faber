//! Device kernel, AIR, thread-independence, and callable-discipline semantic passes for Radix.

pub(crate) use radix_semantic_core::locale::LocalePack;
pub(crate) use radix_semantic_core::*;
pub(crate) use radix_semantic_facts::{capability, function_facts};

pub mod passes;
