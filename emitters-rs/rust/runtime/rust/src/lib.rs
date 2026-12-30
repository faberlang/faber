//! Faber language runtime types for generated Rust code.
//!
//! Standalone public package (faber/runtime/rust) — no private Radix/Hosts
//! dependency. Contract material Radix owns is committed in
//! [`contract`]; concrete built-in effects split to Hosts in S1-U3.

pub mod arena;
pub mod ascii;
pub mod ascii_bounded;
#[cfg(feature = "regex")]
pub mod char_classification;
pub mod contract;
pub mod cursor_stream;
pub mod dec;
pub mod display;
pub mod exact;
mod exact_wide;
pub mod failable;
pub mod float;
pub mod format;
pub mod frame;
pub mod r#gen;
pub mod heap;
pub mod inf;
pub mod instans;
pub mod integer_map;
pub mod intervallum;
pub mod json;
pub mod lane_launch;
#[cfg(feature = "leaf")]
pub mod leaf;
#[cfg(feature = "leaf")]
mod leaf_wait;
pub mod lista_bounded;
pub mod lista_range;
pub mod lista_window;
pub mod magnus;
pub mod octeti_bounded;
pub mod or_recovery;
mod paginae;
pub mod queue_stack;
#[cfg(feature = "regex")]
pub mod regex;
pub mod sparsa;
pub mod stdout;
pub mod tensor;
mod tensor_edge;
mod tensor_edge_policy;
mod tensor_loop_access;
pub mod tensor_packed;
pub mod textus;
pub mod textus_bounded;
#[cfg(feature = "leaf")]
mod timer;
pub mod trap;
pub mod valor;
pub mod zero;

pub use arena::{Arena, ArenaHandle};
pub use ascii::Ascii;
pub use ascii_bounded::{AsciiN, AsciiNOverflow};
pub use cursor_stream::{CursorStreamSink, materialize_cursor_stream};
pub use display::FractusDisplay;
pub use format::Fmt;
pub use frame::{
    AnsweringTier, Cancellation, DispatchError, FrameStatus, HostDispatch, IntoFrameStatus,
    IntoScrinium, Meus, ResponseSender, Scrinium, Sermo, SermoRequest, StaticRoute, Tuus,
    install_host_dispatch, install_static_routes, sermo_open_with_dispatch,
    with_thread_host_dispatch,
};
pub use r#gen::{AsyncCursor, AsyncCursorNext, AsyncCursorShared, Gen, Yield};
pub use heap::{Heap, HeapN};
pub use instans::{Instans, InstansPraecisio};
pub use integer_map::IntegerMap;
pub use intervallum::{Intervallum, IntervallumKind, IntervallumNumeric, IntervallumWalk};
pub use json::{Json, JsonError, JsonErrorKind};
pub use lista_bounded::{ListaN, ListaNOverflow};
pub use magnus::{Magnus, MagnusError, Radix};
pub use octeti_bounded::{OctetiN, OctetiNOverflow};
pub use or_recovery::{
    instans_from_text_or, instans_from_valor_or, octeti_get_ascii_or, octeti_get_text_or,
    valor_get_array_or, valor_get_ascii_or, valor_get_f64_or, valor_get_genus_or, valor_get_i1_or,
    valor_get_i64_or, valor_get_map_or, valor_get_octeti_or, valor_get_text_or,
};
pub use paginae::Paginae;
pub use queue_stack::{Queue, QueueN, QueueStackError, QueueStackOverflow, Stack, StackN};
#[cfg(feature = "regex")]
pub use regex::{Match, Regex, RegexError};
pub use sparsa::Sparsa;
pub use tensor::{Tensor, TensorEdgePolicy, TensorRopeLayout, TensorSoftmaxMask};
pub use tensor_edge_policy::{
    ClampEdgePolicy, ReflectEdgePolicy, TensorEdgePolicyProvider, WrapEdgePolicy,
};
pub use tensor_packed::{PackedNative, TensorPacked};
pub use textus::unicode_scalar_value;
pub use textus_bounded::{TextusN, TextusNOverflow};
pub use trap::Trap;
pub use valor::{FromValor, Tabula, Valor};
pub use zero::FaberZero;

#[cfg(test)]
#[path = "tensor_packed_test.rs"]
mod tensor_packed_test;

#[cfg(test)]
#[path = "lane_launch_test.rs"]
mod lane_launch_test;

#[cfg(test)]
#[path = "display_test.rs"]
mod display_test;

#[cfg(test)]
#[path = "valor_test.rs"]
mod valor_test;

#[cfg(test)]
#[path = "textus_test.rs"]
mod textus_test;

#[cfg(test)]
#[path = "instans_test.rs"]
mod instans_test;

#[cfg(all(test, feature = "regex"))]
#[path = "regex_test.rs"]
mod regex_test;

#[cfg(test)]
#[path = "intervallum_test.rs"]
mod intervallum_test;

#[cfg(test)]
#[path = "trap_test.rs"]
mod trap_test;

#[cfg(test)]
#[path = "tensor_edge_policy_test.rs"]
mod tensor_edge_policy_test;

#[cfg(test)]
#[path = "valor_from_valor_test.rs"]
mod valor_from_valor_test;

#[cfg(test)]
#[path = "valor_aggregate_test.rs"]
mod valor_aggregate_test;

#[cfg(test)]
#[path = "valor_magnus_test.rs"]
mod valor_magnus_test;

#[cfg(test)]
#[path = "integer_map_test.rs"]
mod integer_map_test;

#[cfg(test)]
#[path = "json_test.rs"]
mod json_test;

#[cfg(test)]
#[path = "frame_test.rs"]
mod frame_test;

#[cfg(test)]
#[path = "frame_live_test.rs"]
mod frame_live_test;

#[cfg(test)]
#[path = "frame_router_test.rs"]
mod frame_router_test;

#[cfg(test)]
#[path = "frame_pool_test.rs"]
mod frame_pool_test;

#[cfg(test)]
#[path = "frame_close_test.rs"]
mod frame_close_test;
