//! Canonical `FCH1` corpus mesh wire protocol schema and worker-unique routing.
//!
//! `faber-leaf/src/mesh/router.rs` uses deterministic single-winner anycast `(hops, origin_id)`
//! with no ECMP, so workers advertise unique routes (`corpus:w/<worker_id>` and
//! `corpus:compile/<worker_id>`) and register on `corpus:coord/register`.

#[cfg(test)]
#[path = "protocol_test.rs"]
mod tests;

pub use crate::protocol_error::{MAX_ROUTE_BYTES, MAX_WIRE_PAYLOAD_BYTES, ProtocolError};
use crate::protocol_error::{check_len, non_empty, out_of_range, require_pos, unexpected};
use faber_leaf::{Arg, Reply};
use serde::{Deserialize, Serialize};

pub const PROTOCOL_VERSION: u32 = 1;
pub const COORD_REGISTER_ROUTE: &str = "corpus:coord/register";
pub const COORD_DRAIN_ROUTE: &str = "corpus:coord/drain";

/// Worker-unique route advertised by a target check worker.
pub fn worker_route(id: &str) -> String {
    format!("corpus:w/{id}")
}

/// Worker-unique route advertised by a compile worker.
pub fn compile_worker_route(id: &str) -> String {
    format!("corpus:compile/{id}")
}

/// Execution tier requested for a corpus case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Check,
    Run,
}

/// Role advertised by a worker during registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkerKind {
    Compile,
    Target,
}

macro_rules! impl_str_enum {
    ($ty:ident, $field:literal, $($var:ident => $s:literal),+) => {
        impl $ty {
            pub const fn as_str(self) -> &'static str { match self { $(Self::$var => $s),+ } }
            /// Parse the lowercase wire spelling of this enum.
            ///
            /// # Errors
            /// Returns [`ProtocolError::InvalidEnum`] for unknown values.
            pub fn parse(raw: &str) -> Result<Self, ProtocolError> {
                match raw {
                    $($s => Ok(Self::$var),)+
                    v => Err(ProtocolError::InvalidEnum { field: $field, value: v.to_owned() }),
                }
            }
        }
        impl ReplyValue for $ty {
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> {
                Ok(Reply::Str(self.as_str().to_owned()))
            }
            fn dec(field: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
                Self::parse(&String::dec(field, r)?)
            }
        }
    };
}
impl_str_enum!(Tier, "tier", Check => "check", Run => "run");
impl_str_enum!(WorkerKind, "kind", Compile => "compile", Target => "target");

impl WorkerKind {
    /// Expected worker-unique route matching this worker kind and ID.
    pub fn expected_route(self, id: &str) -> String {
        match self {
            Self::Compile => compile_worker_route(id),
            Self::Target => worker_route(id),
        }
    }
}

/// Validate a worker identifier (`[A-Za-z0-9._-]{1,128}`).
///
/// # Errors
/// Returns [`ProtocolError::InvalidWorkerId`] when empty, too long, or containing disallowed bytes.
pub fn validate_worker_id(id: &str) -> Result<(), ProtocolError> {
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

/// Text or binary payload carried inside an [`ArtifactFile`] or stdin field.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "lowercase")]
pub enum ArtifactContent {
    Text(String),
    Bytes(Vec<u8>),
}

impl ArtifactContent {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(s) => s.as_bytes(),
            Self::Bytes(b) => b,
        }
    }

    pub fn byte_len(&self) -> usize {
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
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> {
                Ok(Reply::$var(self.clone()))
            }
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
                match r {
                    Reply::Int(v) => Self::try_from(*v).map_err(|_| out_of_range(field, *v)),
                    _ => Err(unexpected(field, $name)),
                }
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
            fn enc(&self, _: &'static str) -> Result<Reply, ProtocolError> {
                Ok(Reply::List(self.iter().map(<$ty>::encode_reply).collect::<Result<_, _>>()?))
            }
            fn dec(f: &'static str, r: &Reply) -> Result<Self, ProtocolError> {
                let Reply::List(v) = r else { return Err(unexpected(f, "list")); };
                v.iter().map(<$ty>::decode_reply).collect()
            }
        }
    )+};
}
reply_list!(TargetCapability, ArtifactFile);

macro_rules! wire_msg {
    ($name:ident { $($field:ident : $ty:ty),+ $(,)? } => $val:expr;) => {
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub struct $name { $(pub $field: $ty,)+ }
        impl $name {
            /// Validate wire invariants for this message.
            ///
            /// # Errors
            /// Returns [`ProtocolError`] when any field violates schema bounds.
            pub fn validate(&self) -> Result<(), ProtocolError> {
                let f: fn(&Self) -> Result<(), ProtocolError> = $val;
                f(self)
            }
            /// Encode this message as a leaf [`Reply`] map after validating.
            ///
            /// # Errors
            /// Returns [`ProtocolError`] on invalid fields or oversized payloads.
            pub fn encode_reply(&self) -> Result<Reply, ProtocolError> {
                self.validate()?;
                Ok(Reply::Map(vec![$((stringify!($field).to_owned(), ReplyValue::enc(&self.$field, stringify!($field))?)),+]))
            }
            /// Decode and validate this message from a leaf [`Reply`] map.
            ///
            /// # Errors
            /// Returns [`ProtocolError`] on shape, type, missing field, or bound failures.
            pub fn decode_reply(reply: &Reply) -> Result<Self, ProtocolError> {
                let Reply::Map(e) = reply else { return Err(ProtocolError::InvalidShape(stringify!($name))); };
                let out = Self { $($field: decode_field(stringify!($name), e, stringify!($field))?,)+ };
                out.validate()?;
                Ok(out)
            }
            /// Encode this message as a leaf [`Arg`] map after validating.
            ///
            /// # Errors
            /// Returns [`ProtocolError`] on invalid fields or oversized payloads.
            pub fn encode_arg(&self) -> Result<Arg, ProtocolError> {
                reply_to_arg(self.encode_reply()?)
            }
            /// Decode and validate this message from a leaf [`Arg`] map.
            ///
            /// # Errors
            /// Returns [`ProtocolError`] on shape, type, missing field, or bound failures.
            pub fn decode_arg(arg: &Arg) -> Result<Self, ProtocolError> {
                Self::decode_reply(&arg_to_reply(arg))
            }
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

wire_msg!(TargetCapability {
    target: String, tiers: Vec<Tier>, toolchain_id: String, max_payload_bytes: u64,
} => |s| {
    non_empty("target", &s.target)?;
    non_empty("toolchain_id", &s.toolchain_id)?;
    if s.tiers.is_empty() { return Err(ProtocolError::EmptyField("tiers")); }
    if s.max_payload_bytes > MAX_WIRE_PAYLOAD_BYTES as u64 {
        return Err(ProtocolError::PayloadTooLarge {
            field: "max_payload_bytes",
            actual: usize::try_from(s.max_payload_bytes).unwrap_or(usize::MAX),
            limit: MAX_WIRE_PAYLOAD_BYTES,
        });
    }
    require_pos("max_payload_bytes", s.max_payload_bytes)
};);

wire_msg!(RegisterRequest {
    protocol_version: u32, worker_id: String, node_id: String, route: String,
    kind: WorkerKind, slots: u32, max_inflight_bytes: u64, capabilities: Vec<TargetCapability>,
} => |s| {
    if s.protocol_version != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion { expected: PROTOCOL_VERSION, actual: s.protocol_version });
    }
    validate_worker_id(&s.worker_id)?;
    non_empty("node_id", &s.node_id)?;
    if s.route.len() > MAX_ROUTE_BYTES {
        return Err(ProtocolError::InvalidRoute { route: s.route.clone(), reason: "exceeds MAX_ROUTE_BYTES" });
    }
    if s.route != s.kind.expected_route(&s.worker_id) {
        return Err(ProtocolError::InvalidRoute { route: s.route.clone(), reason: "must match worker-unique route" });
    }
    require_pos("slots", u64::from(s.slots))?;
    require_pos("max_inflight_bytes", s.max_inflight_bytes)?;
    s.capabilities.iter().try_for_each(TargetCapability::validate)
};);

wire_msg!(RegisterAck { accepted: bool, reason: Option<String> } => |_| Ok(()););
wire_msg!(DrainNotice { worker_id: String, reason: String } => |s| validate_worker_id(&s.worker_id););
wire_msg!(ArtifactFile { path: String, content: ArtifactContent } => |s| non_empty("path", &s.path););

wire_msg!(TargetJobRequest {
    job_id: String, case_id: String, target: String, tier: Tier, entry: String,
    files: Vec<ArtifactFile>, args: Vec<String>, stdin: Option<ArtifactContent>, timeout_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?;
    non_empty("case_id", &s.case_id)?;
    non_empty("target", &s.target)?;
    check_files("files", &s.files)?;
    s.stdin.as_ref().map_or(Ok(()), |c| check_len("stdin", c.byte_len()))
};);

wire_msg!(TargetJobResponse {
    job_id: String, ok: bool, phase: String, refusal_class: Option<String>, refusal_feature: Option<String>,
    diagnostics: String, exit_code: Option<i32>, stdout: Vec<u8>, stderr: Vec<u8>, files: Vec<ArtifactFile>, timing_ms: u64,
} => |s| {
    non_empty("job_id", &s.job_id)?;
    check_len("stdout", s.stdout.len())?;
    check_len("stderr", s.stderr.len())?;
    check_files("files", &s.files)?;
    check_len("response", s.files.iter().fold(s.stdout.len().saturating_add(s.stderr.len()), |acc, f| acc.saturating_add(f.content.byte_len())))
};);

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
