//! FCH1 wire protocol schema and worker-unique routing for the mesh-reactor corpus runner.
//!
//! `faber-leaf/src/mesh/router.rs` uses deterministic single-winner anycast `(hops, origin_id)`
//! with no ECMP, so workers advertise unique routes (`corpus:w/<worker_id>` and
//! `corpus:compile/<worker_id>`) and register on `corpus:coord/register`.

#[cfg(test)]
#[path = "protocol_test.rs"]
mod protocol_test;

use faber_leaf::{Arg, Reply};
use serde::{Deserialize, Serialize};
use std::fmt;

pub(crate) const PROTOCOL_VERSION: u32 = 1;
pub(crate) const COORD_REGISTER_ROUTE: &str = "corpus:coord/register";
pub(crate) const COORD_DRAIN_ROUTE: &str = "corpus:coord/drain";
/// Matches `faber_channel_wire::protocol::MAX_PAYLOAD_BYTES`.
pub(crate) const MAX_WIRE_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Matches `faber_channel_wire::protocol::MAX_ROUTE_BYTES`.
pub(crate) const MAX_ROUTE_BYTES: usize = 4096;

#[must_use]
pub(crate) fn worker_route(id: &str) -> String {
    format!("corpus:w/{id}")
}
#[must_use]
pub(crate) fn compile_worker_route(id: &str) -> String {
    format!("corpus:compile/{id}")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProtocolError {
    UnsupportedVersion {
        expected: u32,
        actual: u32,
    },
    EmptyField(&'static str),
    InvalidWorkerId {
        value: String,
        reason: &'static str,
    },
    InvalidRoute {
        route: String,
        reason: &'static str,
    },
    PayloadTooLarge {
        field: &'static str,
        actual: usize,
        limit: usize,
    },
    InvalidShape(&'static str),
    MissingField {
        message: &'static str,
        field: &'static str,
    },
    UnexpectedType {
        field: &'static str,
        expected: &'static str,
    },
    InvalidEnum {
        field: &'static str,
        value: String,
    },
    IntegerOutOfRange {
        field: &'static str,
        value: i64,
    },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion { expected, actual } => {
                write!(f, "unsupported version {actual} (expected {expected})")
            }
            Self::EmptyField(field) => write!(f, "field `{field}` must not be empty"),
            Self::InvalidWorkerId { value, reason } => {
                write!(f, "invalid worker_id `{value}`: {reason}")
            }
            Self::InvalidRoute { route, reason } => write!(f, "invalid route `{route}`: {reason}"),
            Self::PayloadTooLarge {
                field,
                actual,
                limit,
            } => write!(f, "`{field}` exceeds limit ({actual} > {limit})"),
            Self::InvalidShape(msg) => write!(f, "invalid {msg} shape"),
            Self::MissingField { message, field } => write!(f, "missing `{field}` in {message}"),
            Self::UnexpectedType { field, expected } => write!(f, "`{field}` expected {expected}"),
            Self::InvalidEnum { field, value } => write!(f, "invalid `{value}` for `{field}`"),
            Self::IntegerOutOfRange { field, value } => {
                write!(f, "{value} out of range for `{field}`")
            }
        }
    }
}
impl std::error::Error for ProtocolError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Tier {
    Check,
    Run,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum WorkerKind {
    Compile,
    Target,
}

macro_rules! impl_str_enum {
    ($ty:ident, $field:literal, $($var:ident => $s:literal),+) => {
        impl $ty {
            #[must_use] pub(crate) const fn as_str(self) -> &'static str { match self { $(Self::$var => $s),+ } }
            pub(crate) fn parse(raw: &str) -> Result<Self, ProtocolError> {
                match raw { $($s => Ok(Self::$var),)+ v => Err(ProtocolError::InvalidEnum { field: $field, value: v.to_owned() }) }
            }
        }
        impl ReplyValue for $ty {
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> { Ok(Reply::Str(self.as_str().to_owned())) }
            fn dec(field: &'static str, r: &Reply) -> Result<Self, ProtocolError> { Self::parse(&String::dec(field, r)?) }
        }
    };
}
impl_str_enum!(Tier, "tier", Check => "check", Run => "run");
impl_str_enum!(WorkerKind, "kind", Compile => "compile", Target => "target");

impl WorkerKind {
    #[must_use]
    pub(crate) fn expected_route(self, id: &str) -> String {
        match self {
            Self::Compile => compile_worker_route(id),
            Self::Target => worker_route(id),
        }
    }
}

pub(crate) fn validate_worker_id(id: &str) -> Result<(), ProtocolError> {
    let reason = if id.is_empty() {
        Some("must not be empty")
    } else if id.len() > 128 {
        Some("exceeds 128 bytes")
    } else if id
        .bytes()
        .any(|b| !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')))
    {
        Some("contains disallowed characters")
    } else {
        None
    };
    reason.map_or(Ok(()), |r| {
        Err(ProtocolError::InvalidWorkerId {
            value: id.to_owned(),
            reason: r,
        })
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "lowercase")]
pub(crate) enum ArtifactContent {
    Text(String),
    Bytes(Vec<u8>),
}

impl ArtifactContent {
    #[must_use]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(s) => s.as_bytes(),
            Self::Bytes(b) => b,
        }
    }
    #[must_use]
    pub(crate) fn byte_len(&self) -> usize {
        self.as_bytes().len()
    }
}

trait ReplyValue: Sized {
    fn enc(&self, field: &'static str) -> Result<Reply, ProtocolError>;
    fn dec(field: &'static str, r: &Reply) -> Result<Self, ProtocolError>;
}

macro_rules! reply_scalar {
    ($($ty:ty => $var:ident : $name:literal),+) => {$(
        impl ReplyValue for $ty {
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> { Ok(Reply::$var(self.clone())) }
            fn dec(field: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
                match r { Reply::$var(v) => Ok(v.clone()), _ => Err(unexpected(field, $name)) }
            }
        }
    )+};
}
reply_scalar!(String => Str : "str", bool => Bool : "bool");
impl ReplyValue for Vec<String> {
    fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> {
        Ok(Reply::Strs(self.clone()))
    }
    fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
        match r {
            Reply::Strs(v) => Ok(v.clone()),
            Reply::List(items) => items.iter().map(|it| String::dec(f, it)).collect(),
            _ => Err(unexpected(f, "strs or list<str>")),
        }
    }
}

macro_rules! reply_int {
    ($($ty:ty => $name:literal),+) => {$(
        impl ReplyValue for $ty {
            fn enc(&self, field: &'static str) -> Result<Reply, ProtocolError> {
                i64::try_from(*self).map(Reply::Int).map_err(|_| out_of_range(field, i64::MAX))
            }
            fn dec(field: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
                match r { Reply::Int(v) => Self::try_from(*v).map_err(|_| out_of_range(field, *v)), _ => Err(unexpected(field, $name)) }
            }
        }
    )+};
}
reply_int!(u32 => "u32 int", u64 => "non-negative int", i32 => "i32 int");

impl ReplyValue for Vec<u8> {
    fn enc(&self, f: &'static str) -> Result<Reply, ProtocolError> {
        check_len(f, self.len())?;
        Ok(Reply::Bytes(self.clone()))
    }
    fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
        let Reply::Bytes(b) = r else {
            return Err(unexpected(f, "bytes"));
        };
        check_len(f, b.len())?;
        Ok(b.clone())
    }
}
impl ReplyValue for Vec<Tier> {
    fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> {
        Ok(Reply::Strs(
            self.iter().map(|t| t.as_str().to_owned()).collect(),
        ))
    }
    fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
        Vec::<String>::dec(f, r)?
            .iter()
            .map(|s| Tier::parse(s))
            .collect()
    }
}
impl ReplyValue for ArtifactContent {
    fn enc(&self, f: &'static str) -> Result<Reply, ProtocolError> {
        check_len(f, self.byte_len())?;
        Ok(match self {
            Self::Text(s) => Reply::Str(s.clone()),
            Self::Bytes(b) => Reply::Bytes(b.clone()),
        })
    }
    fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
        match r {
            Reply::Str(s) => {
                check_len(f, s.len())?;
                Ok(Self::Text(s.clone()))
            }
            Reply::Bytes(b) => {
                check_len(f, b.len())?;
                Ok(Self::Bytes(b.clone()))
            }
            _ => Err(unexpected(f, "str or bytes")),
        }
    }
}
impl<T: ReplyValue> ReplyValue for Option<T> {
    fn enc(&self, f: &'static str) -> Result<Reply, ProtocolError> {
        self.as_ref().map_or(Ok(Reply::Nil), |v| v.enc(f))
    }
    fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
        if matches!(r, Reply::Nil) {
            Ok(None)
        } else {
            T::dec(f, r).map(Some)
        }
    }
}

macro_rules! reply_list {
    ($($ty:ty),+) => {$(
        impl ReplyValue for Vec<$ty> {
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> { Ok(Reply::List(self.iter().map(<$ty>::encode_reply).collect::<Result<_, _>>()?)) }
            fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
                let Reply::List(v) = r else { return Err(unexpected(f, "list")); };
                v.iter().map(<$ty>::decode_reply).collect()
            }
        }
    )+};
}
reply_list!(
    TargetCapability,
    ArtifactFile,
    TargetArtifactSet,
    PreJudgedOutcome
);

macro_rules! wire_msg {
    ($name:ident { $($field:ident : $ty:ty),+ $(,)? } => $val:expr;) => {
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub(crate) struct $name { $(pub(crate) $field: $ty,)+ }
        impl $name {
            pub(crate) fn validate(&self) -> Result<(), ProtocolError> { let f: fn(&Self) -> Result<(), ProtocolError> = $val; f(self) }
            pub(crate) fn encode_reply(&self) -> Result<Reply, ProtocolError> {
                self.validate()?;
                Ok(Reply::Map(vec![$((stringify!($field).to_owned(), ReplyValue::enc(&self.$field, stringify!($field))?)),+]))
            }
            pub(crate) fn decode_reply(reply: &Reply) -> Result<Self, ProtocolError> {
                let Reply::Map(e) = reply else { return Err(ProtocolError::InvalidShape(stringify!($name))); };
                let out = Self { $($field: decode_field(stringify!($name), e, stringify!($field))?,)+ };
                out.validate()?; Ok(out)
            }
            pub(crate) fn encode_arg(&self) -> Result<Arg, ProtocolError> { reply_to_arg(self.encode_reply()?) }
            pub(crate) fn decode_arg(arg: &Arg) -> Result<Self, ProtocolError> { Self::decode_reply(&arg_to_reply(arg)) }
        }
    };
}

fn decode_field<T: ReplyValue>(
    message: &'static str,
    entries: &[(String, Reply)],
    field: &'static str,
) -> Result<T, ProtocolError> {
    let val = entries
        .iter()
        .find(|(k, _)| k == field)
        .map(|(_, v)| v)
        .ok_or(ProtocolError::MissingField { message, field })?;
    T::dec(field, val)
}

wire_msg!(TargetCapability { target: String, tiers: Vec<Tier>, toolchain_id: String, max_payload_bytes: u64 } => |s| {
    non_empty("target", &s.target)?; non_empty("toolchain_id", &s.toolchain_id)?;
    if s.tiers.is_empty() { return Err(ProtocolError::EmptyField("tiers")); }
    if s.max_payload_bytes > MAX_WIRE_PAYLOAD_BYTES as u64 {
        return Err(ProtocolError::PayloadTooLarge { field: "max_payload_bytes", actual: usize::try_from(s.max_payload_bytes).unwrap_or(usize::MAX), limit: MAX_WIRE_PAYLOAD_BYTES });
    }
    require_pos("max_payload_bytes", s.max_payload_bytes)
};);
wire_msg!(RegisterRequest {
    protocol_version: u32, worker_id: String, node_id: String, route: String,
    kind: WorkerKind, slots: u32, max_inflight_bytes: u64, capabilities: Vec<TargetCapability>,
} => |s| {
    if s.protocol_version != PROTOCOL_VERSION { return Err(ProtocolError::UnsupportedVersion { expected: PROTOCOL_VERSION, actual: s.protocol_version }); }
    validate_worker_id(&s.worker_id)?; non_empty("node_id", &s.node_id)?;
    if s.route.len() > MAX_ROUTE_BYTES { return Err(ProtocolError::InvalidRoute { route: s.route.clone(), reason: "exceeds MAX_ROUTE_BYTES" }); }
    if s.route != s.kind.expected_route(&s.worker_id) { return Err(ProtocolError::InvalidRoute { route: s.route.clone(), reason: "must match worker-unique route" }); }
    require_pos("slots", u64::from(s.slots))?; require_pos("max_inflight_bytes", s.max_inflight_bytes)?;
    s.capabilities.iter().try_for_each(TargetCapability::validate)
};);
wire_msg!(RegisterAck { accepted: bool, reason: Option<String> } => |_| Ok(()););
wire_msg!(DrainNotice { worker_id: String, reason: String } => |s| validate_worker_id(&s.worker_id););
wire_msg!(ArtifactFile { path: String, content: ArtifactContent } => |s| non_empty("path", &s.path););
wire_msg!(TargetArtifactSet { target: String, entry: String, files: Vec<ArtifactFile> } => |s| { non_empty("target", &s.target)?; check_files("files", &s.files) };);
wire_msg!(PreJudgedOutcome {
    target: String, ok: bool, phase: String, refusal_class: Option<String>,
    refusal_feature: Option<String>, diagnostics: String, timing_ms: u64,
} => |s| non_empty("target", &s.target););
wire_msg!(CompileCaseRequest {
    job_id: String, case_id: String, input_path: String, targets: Vec<String>, tier: Tier, timeout_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?; non_empty("case_id", &s.case_id)?; non_empty("input_path", &s.input_path)?;
    if s.targets.is_empty() { Err(ProtocolError::EmptyField("targets")) } else { Ok(()) }
};);
wire_msg!(CompileCaseResponse {
    job_id: String, case_id: String, artifacts: Vec<TargetArtifactSet>, outcomes: Vec<PreJudgedOutcome>,
    frontend_analyses: u64, shared_mir_lowerings: u64, cache_hit: bool, timing_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?; non_empty("case_id", &s.case_id)?;
    check_len("artifacts", s.artifacts.iter().flat_map(|a| &a.files).fold(0usize, |acc, f| acc.saturating_add(f.content.byte_len())))
};);
wire_msg!(TargetJobRequest {
    job_id: String, case_id: String, target: String, tier: Tier, entry: String,
    files: Vec<ArtifactFile>, args: Vec<String>, stdin: Option<ArtifactContent>, timeout_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?; non_empty("case_id", &s.case_id)?; non_empty("target", &s.target)?;
    check_files("files", &s.files)?;
    s.stdin.as_ref().map_or(Ok(()), |c| check_len("stdin", c.byte_len()))
};);
wire_msg!(TargetJobResponse {
    job_id: String, ok: bool, phase: String, refusal_class: Option<String>, refusal_feature: Option<String>,
    diagnostics: String, exit_code: Option<i32>, stdout: Vec<u8>, stderr: Vec<u8>, files: Vec<ArtifactFile>, timing_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?; check_len("stdout", s.stdout.len())?; check_len("stderr", s.stderr.len())?;
    check_files("files", &s.files)?;
    check_len("response", s.files.iter().fold(s.stdout.len().saturating_add(s.stderr.len()), |acc, f| acc.saturating_add(f.content.byte_len())))
};);

fn unexpected(field: &'static str, expected: &'static str) -> ProtocolError {
    ProtocolError::UnexpectedType { field, expected }
}
fn out_of_range(field: &'static str, value: i64) -> ProtocolError {
    ProtocolError::IntegerOutOfRange { field, value }
}
fn non_empty(f: &'static str, v: &str) -> Result<(), ProtocolError> {
    if v.is_empty() {
        Err(ProtocolError::EmptyField(f))
    } else {
        Ok(())
    }
}
fn require_pos(f: &'static str, v: u64) -> Result<(), ProtocolError> {
    if v == 0 {
        Err(out_of_range(f, 0))
    } else {
        Ok(())
    }
}
fn check_len(field: &'static str, actual: usize) -> Result<(), ProtocolError> {
    if actual > MAX_WIRE_PAYLOAD_BYTES {
        Err(ProtocolError::PayloadTooLarge {
            field,
            actual,
            limit: MAX_WIRE_PAYLOAD_BYTES,
        })
    } else {
        Ok(())
    }
}
fn check_files(field: &'static str, files: &[ArtifactFile]) -> Result<(), ProtocolError> {
    check_len(
        field,
        files
            .iter()
            .fold(0usize, |acc, f| acc.saturating_add(f.content.byte_len())),
    )
}
fn arg_to_reply(arg: &Arg) -> Reply {
    match arg {
        Arg::Nil => Reply::Nil,
        Arg::Str(s) => Reply::Str(s.clone()),
        Arg::Int(v) => Reply::Int(*v),
        Arg::Float(v) => Reply::Float(*v),
        Arg::Bool(v) => Reply::Bool(*v),
        Arg::Bytes(b) => Reply::Bytes(b.clone()),
        Arg::Strs(v) => Reply::Strs(v.clone()),
        Arg::Map(e) => Reply::Map(
            e.iter()
                .map(|(k, v)| (k.clone(), arg_to_reply(v)))
                .collect(),
        ),
        Arg::List(v) => Reply::List(v.iter().map(arg_to_reply).collect()),
    }
}
fn reply_to_arg(reply: Reply) -> Result<Arg, ProtocolError> {
    match reply {
        Reply::Unit => Err(unexpected("value", "non-unit reply")),
        Reply::Nil => Ok(Arg::Nil),
        Reply::Bool(v) => Ok(Arg::Bool(v)),
        Reply::Int(v) => Ok(Arg::Int(v)),
        Reply::Float(v) => Ok(Arg::Float(v)),
        Reply::Str(s) => Ok(Arg::Str(s)),
        Reply::Bytes(b) => Ok(Arg::Bytes(b)),
        Reply::Strs(v) => Ok(Arg::Strs(v)),
        Reply::Map(e) => Ok(Arg::Map(
            e.into_iter()
                .map(|(k, v)| Ok((k, reply_to_arg(v)?)))
                .collect::<Result<_, ProtocolError>>()?,
        )),
        Reply::List(v) => Ok(Arg::List(
            v.into_iter()
                .map(reply_to_arg)
                .collect::<Result<_, ProtocolError>>()?,
        )),
    }
}
