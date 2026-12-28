//! Compact binary codecs for OSPF-lite Link-State Advertisements (LSA)
//! and Database Description (DBD) summaries carried over `FCH1` frames.

#[cfg(test)]
#[path = "routing_test.rs"]
mod tests;

/// Decoded Link-State Advertisement payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LsaData {
    pub origin: u16,
    pub incarnation: u64,
    pub seq: u64,
    pub neighbors: Vec<u16>,
    pub routes: Vec<String>,
}

/// Deterministic 64-bit FNV-1a hash used for route signature and digest calculations.
pub fn fnv1a_64(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn read_slice<'a>(bytes: &'a [u8], pos: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = pos.checked_add(len)?;
    let slice = bytes.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

fn read_u16(bytes: &[u8], pos: &mut usize) -> Option<u16> {
    let arr: [u8; 2] = read_slice(bytes, pos, 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let arr: [u8; 8] = read_slice(bytes, pos, 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

/// Encode a compact Link-State Advertisement:
/// `[origin: u16][incarnation: u64][seq: u64][nbr_count: u16][nbrs: u16*k][route_count: u16]([rlen: u16][utf8])*m`
pub fn encode_lsa(
    origin: u16,
    incarnation: u64,
    seq: u64,
    neighbors: &[u16],
    routes: &[String],
) -> Vec<u8> {
    let nbr_count = u16::try_from(neighbors.len()).unwrap_or(u16::MAX);
    let route_count = u16::try_from(routes.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(22 + neighbors.len() * 2 + routes.len() * 24);
    out.extend_from_slice(&origin.to_le_bytes());
    out.extend_from_slice(&incarnation.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&nbr_count.to_le_bytes());
    for &nbr in neighbors.iter().take(usize::from(nbr_count)) {
        out.extend_from_slice(&nbr.to_le_bytes());
    }
    out.extend_from_slice(&route_count.to_le_bytes());
    for route in routes.iter().take(usize::from(route_count)) {
        let rb = route.as_bytes();
        let rlen = u16::try_from(rb.len()).unwrap_or(u16::MAX);
        out.extend_from_slice(&rlen.to_le_bytes());
        out.extend_from_slice(&rb[..usize::from(rlen)]);
    }
    out
}

/// Decode a compact Link-State Advertisement payload.
pub fn decode_lsa(bytes: &[u8]) -> Option<LsaData> {
    let mut pos = 0;
    let origin = read_u16(bytes, &mut pos)?;
    let incarnation = read_u64(bytes, &mut pos)?;
    let seq = read_u64(bytes, &mut pos)?;
    let nbr_count = usize::from(read_u16(bytes, &mut pos)?);
    let mut neighbors = Vec::with_capacity(nbr_count.min(1024));
    for _ in 0..nbr_count {
        neighbors.push(read_u16(bytes, &mut pos)?);
    }
    let route_count = usize::from(read_u16(bytes, &mut pos)?);
    let mut routes = Vec::with_capacity(route_count.min(256));
    for _ in 0..route_count {
        let rlen = usize::from(read_u16(bytes, &mut pos)?);
        let raw = read_slice(bytes, &mut pos, rlen)?;
        let text = std::str::from_utf8(raw).ok()?.to_owned();
        routes.push(text);
    }
    if pos != bytes.len() {
        return None;
    }
    Some(LsaData {
        origin,
        incarnation,
        seq,
        neighbors,
        routes,
    })
}

/// Encode a compact OSPF Database Description (DBD) summary:
/// `[count: u16]([origin: u16][incarnation: u64][seq: u64])*count`
pub fn encode_dbd_summary(entries: &[(u16, u64, u64)]) -> Vec<u8> {
    let count = u16::try_from(entries.len()).unwrap_or(u16::MAX);
    let mut out = Vec::with_capacity(2 + usize::from(count) * 18);
    out.extend_from_slice(&count.to_le_bytes());
    for &(origin, incarnation, seq) in entries.iter().take(usize::from(count)) {
        out.extend_from_slice(&origin.to_le_bytes());
        out.extend_from_slice(&incarnation.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
    }
    out
}

/// Decode a compact OSPF Database Description (DBD) summary.
pub fn decode_dbd_summary(bytes: &[u8]) -> Option<Vec<(u16, u64, u64)>> {
    let mut pos = 0;
    let count = usize::from(read_u16(bytes, &mut pos)?);
    let expected = 2usize.checked_add(count.checked_mul(18)?)?;
    if bytes.len() != expected {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let origin = read_u16(bytes, &mut pos)?;
        let incarnation = read_u64(bytes, &mut pos)?;
        let seq = read_u64(bytes, &mut pos)?;
        out.push((origin, incarnation, seq));
    }
    Some(out)
}
