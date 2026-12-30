//! Process-local runtime identities. A handle identifies a record, never
//! authorizes access. The owning session still checks each lookup.
//!
//! The high byte is an ASCII kind. The low 24 bits form a single monotonic
//! index shared by agents (a), tasks (t), artifacts (r), worker connections
//! (w) and inbox events (e). Text carries three to six lowercase hexadecimal
//! digits, e.g. `t004`, `a00f`, `r1000`. A handle remains valid only within
//! the allocating process. Use inbox order for delivery sequencing.
use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::sync::atomic::{AtomicU32, Ordering};

const INDEX_MASK: u32 = 0x00ff_ffff;
static NEXT_INDEX: AtomicU32 = AtomicU32::new(1);

/// All five kinds draw from one index space.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum HandleKind {
    Agent,
    Task,
    Artifact,
    Worker,
    Event,
}

impl HandleKind {
    const fn tag(self) -> u8 {
        match self {
            Self::Agent => b'a',
            Self::Task => b't',
            Self::Artifact => b'r',
            Self::Worker => b'w',
            Self::Event => b'e',
        }
    }

    fn from_tag(tag: u8) -> Result<Self, String> {
        match tag {
            b'a' => Ok(Self::Agent),
            b't' => Ok(Self::Task),
            b'r' => Ok(Self::Artifact),
            b'w' => Ok(Self::Worker),
            b'e' => Ok(Self::Event),
            _ => Err(format!("unknown handle tag: {tag:#04x}")),
        }
    }
}

/// Packed ASCII tag and 24-bit index. Raw zero is reserved for an unset handle.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AgentHandle(NonZeroU32);

impl AgentHandle {
    /// Allocate without reuse. Exhaustion is permanent for this process.
    pub fn allocate(kind: HandleKind) -> Result<Self, String> {
        allocate_from(&NEXT_INDEX, kind)
    }

    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0.get()
    }

    #[must_use]
    pub const fn is_kind(self, kind: HandleKind) -> bool {
        (self.raw() >> 24) as u8 == kind.tag()
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.raw() & INDEX_MASK
    }
}

fn allocate_from(counter: &AtomicU32, kind: HandleKind) -> Result<AgentHandle, String> {
    allocate_with_limit(counter, kind, INDEX_MASK)
}

fn allocate_with_limit(
    counter: &AtomicU32,
    kind: HandleKind,
    limit: u32,
) -> Result<AgentHandle, String> {
    debug_assert!(limit <= INDEX_MASK);
    let index = counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            if next <= limit { Some(next + 1) } else { None }
        })
        .map_err(|_| "handle indices exhausted".to_owned())?;
    AgentHandle::try_from((u32::from(kind.tag()) << 24) | index)
}

impl TryFrom<u32> for AgentHandle {
    type Error = String;

    fn try_from(raw: u32) -> Result<Self, Self::Error> {
        HandleKind::from_tag((raw >> 24) as u8)?;
        NonZeroU32::new(raw)
            .map(Self)
            .ok_or_else(|| "unset handle".to_owned())
    }
}

impl fmt::Display for AgentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{:03x}",
            char::from((self.raw() >> 24) as u8),
            self.index()
        )
    }
}

impl FromStr for AgentHandle {
    type Err = String;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let bytes = input.as_bytes();
        if !(4..=7).contains(&bytes.len()) || !bytes[1..].iter().all(u8::is_ascii_hexdigit) {
            return Err("invalid handle format".to_owned());
        }
        let kind = HandleKind::from_tag(bytes[0])?;
        let index =
            u32::from_str_radix(&input[1..], 16).map_err(|_| "invalid handle index".to_owned())?;
        Self::try_from((u32::from(kind.tag()) << 24) | index)
    }
}

#[cfg(test)]
#[path = "handles_test.rs"]
mod tests;
