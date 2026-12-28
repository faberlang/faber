//! Non-blocking HTTP/1.1 codec, RFC 6455 WebSocket framer, generational slab,
//! deadline timer heap, shrink-on-drain byte queue, and cross-Unix socket/TLS
//! primitives backing the reactor-based HTTP runtime.

// Primitives land ahead of the reactor event-loop integration; keep builds quiet until wired.
#![allow(dead_code, unused_imports)]

pub(crate) mod parser;
pub(crate) mod slab;
pub(crate) mod sys;
pub(crate) mod ws_codec;
