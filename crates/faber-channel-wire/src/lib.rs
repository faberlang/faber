//! Canonical binary wire framing and cross-Unix OS reactor for Faber channels,
//! autonomous multi-hop mesh routing, and non-blocking child-process supervision.
//!
//! This crate intentionally depends only on `std` (plus `libc` on Unix) so both
//! `faber-leaf` and lightweight external peer binaries can share one exact wire
//! specification without pulling in database, HTTP, or TLS dependencies.

pub mod protocol;
pub mod reactor;
pub mod relay;
pub mod routing;
pub mod sys;

pub use protocol::{
    DECODER_SHRINK_THRESHOLD, DEFAULT_TTL, FLAG_END_STREAM, FrameDecoder, FrameKind, HEADER_LEN,
    MAGIC, MAX_PAYLOAD_BYTES, MAX_ROUTE_BYTES, ProtoError, RawFrame, Value, decode_value,
    decode_window_update, encode_raw_frame, encode_value, encode_value_vec, encode_window_update,
};
pub use reactor::{Event, Reactor};
pub use routing::{
    LsaData, decode_dbd_summary, decode_lsa, encode_dbd_summary, encode_lsa, fnv1a_64,
};
pub use sys::{
    DEFAULT_UDS_BUF_BYTES, current_rss_bytes, current_uid, ignore_sigpipe, peer_uid,
    raise_nofile_soft_limit, set_nonblocking, tune_socket_buffers,
};
