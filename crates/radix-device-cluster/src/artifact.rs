//! Incremental, bounded artifact preparation; artifact contents are validated separately.

use crate::protocol::{ArtifactId, ArtifactSpec, Digest, Limits, ProtocolError};

pub struct ArtifactAssembler {
    spec: ArtifactSpec,
    bytes: Vec<u8>,
    chunk_limit: usize,
}

impl ArtifactAssembler {
    /// # Errors
    /// Rejects a mismatched ABI or an artifact outside the admitted byte budget.
    pub fn new(spec: ArtifactSpec, limits: &Limits) -> Result<Self, ProtocolError> {
        limits.validate()?;
        spec.validate(limits)?;
        Ok(Self {
            spec,
            bytes: Vec::new(),
            chunk_limit: limits.max_chunk_bytes as usize,
        })
    }

    #[must_use]
    pub fn spec(&self) -> &ArtifactSpec {
        &self.spec
    }

    /// # Errors
    /// Rejects another artifact, a repeated/out-of-order chunk, or bytes beyond the declared size.
    pub fn push(
        &mut self,
        artifact: ArtifactId,
        offset: u64,
        chunk: &[u8],
    ) -> Result<(), ProtocolError> {
        if artifact != self.spec.id {
            return Err(ProtocolError::StaleHandle);
        }
        if offset != self.bytes.len() as u64 {
            return Err(ProtocolError::Range);
        }
        if chunk.is_empty() || chunk.len() > self.chunk_limit {
            return Err(ProtocolError::Budget);
        }
        let end = offset
            .checked_add(chunk.len() as u64)
            .ok_or(ProtocolError::Range)?;
        if end > self.spec.bytes {
            return Err(ProtocolError::Range);
        }
        self.bytes
            .try_reserve(chunk.len())
            .map_err(|_| ProtocolError::Budget)?;
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }

    /// # Errors
    /// Rejects an incomplete artifact or a content digest mismatch.
    pub fn finish(self) -> Result<Vec<u8>, ProtocolError> {
        if self.bytes.len() as u64 != self.spec.bytes {
            return Err(ProtocolError::Range);
        }
        if Digest::of(&self.bytes) != self.spec.digest {
            return Err(ProtocolError::Digest);
        }
        Ok(self.bytes)
    }
}
