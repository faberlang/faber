//! Owned arguments for opt-in deferred, proven-infallible submissions.
use super::{Arg, LaunchGeometry, SessionHandle};

pub(super) enum OwnedArg {
    Buffer {
        id: u64,
        offset_bytes: u64,
        span_bytes: u64,
    },
    Bytes(Vec<u8>),
}
impl OwnedArg {
    fn borrowed(&self) -> Arg<'_> {
        match self {
            Self::Buffer {
                id,
                offset_bytes,
                span_bytes,
            } => Arg::Buffer {
                id: *id,
                offset_bytes: *offset_bytes,
                span_bytes: *span_bytes,
            },
            Self::Bytes(bytes) => Arg::Bytes(bytes),
        }
    }
}
pub(super) struct ProvenLaunch {
    pub module: SessionHandle,
    pub entry: String,
    pub args: Vec<OwnedArg>,
    pub geometry: LaunchGeometry,
    pub readonly: Vec<SessionHandle>,
}
impl ProvenLaunch {
    pub fn set_start(&mut self, start: u32) -> bool {
        let Some(OwnedArg::Bytes(bytes)) = self.args.first_mut() else {
            return false;
        };
        let Some(prefix) = bytes.get_mut(..4) else {
            return false;
        };
        prefix.copy_from_slice(&start.to_le_bytes());
        true
    }

    pub fn new(
        module: SessionHandle,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        readonly: &[SessionHandle],
    ) -> Self {
        Self {
            module,
            entry: entry.to_owned(),
            args: args
                .iter()
                .map(|arg| match arg {
                    Arg::Buffer {
                        id,
                        offset_bytes,
                        span_bytes,
                    } => OwnedArg::Buffer {
                        id: *id,
                        offset_bytes: *offset_bytes,
                        span_bytes: *span_bytes,
                    },
                    Arg::Bytes(bytes) => OwnedArg::Bytes(bytes.to_vec()),
                })
                .collect(),
            geometry,
            readonly: readonly.to_vec(),
        }
    }
    pub fn args(&self) -> Vec<Arg<'_>> {
        self.args.iter().map(OwnedArg::borrowed).collect()
    }
    pub fn holds(&self, id: u64) -> bool {
        self.args
            .iter()
            .any(|arg| matches!(arg, OwnedArg::Buffer { id: held, .. } if *held == id))
    }
}
