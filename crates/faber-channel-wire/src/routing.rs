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
    pub endpoints: Vec<String>,
}

/// Accept newer advertisements, including an endpoint-aware upgrade at equal version.
pub fn should_accept_lsa(previous: &LsaData, incoming: &LsaData) -> bool {
    should_accept_lsa_parts(
        (previous.incarnation, previous.seq),
        &previous.neighbors,
        &previous.routes,
        &previous.endpoints,
        incoming,
    )
}

/// Compare an advertisement against borrowed prior fields without copying them.
pub fn should_accept_lsa_parts(
    old: (u64, u64),
    neighbors: &[u16],
    routes: &[String],
    endpoints: &[String],
    incoming: &LsaData,
) -> bool {
    let new = (incoming.incarnation, incoming.seq);
    new > old
        || (new == old
            && endpoints.is_empty()
            && !incoming.endpoints.is_empty()
            && neighbors == incoming.neighbors
            && routes == incoming.routes)
}

/// Whether a conversation frame terminates both halves of a transit splice.
pub fn splice_terminal(kind: crate::FrameKind, flags: u8, initiator: bool) -> bool {
    use crate::{FLAG_END_STREAM, FrameKind};
    matches!(kind, FrameKind::Error | FrameKind::Cancel)
        || (!initiator
            && (kind == FrameKind::Done
                || (kind == FrameKind::Item && flags & FLAG_END_STREAM != 0)))
}

/// Populate reusable BFS scratch buffers for symmetric, live mesh adjacencies.
pub fn shortest_paths<'a>(
    me: u16,
    neighbors: impl Fn(u16) -> Option<&'a [u16]>,
    live: impl Fn(u16) -> bool,
    dist: &mut [u32],
    first: &mut [u32],
    visited: &mut Vec<u16>,
    queue: &mut std::collections::VecDeque<u16>,
) {
    for &id in visited.iter() {
        if let Some(d) = dist.get_mut(usize::from(id)) {
            *d = u32::MAX;
        }
        if let Some(f) = first.get_mut(usize::from(id)) {
            *f = u32::MAX;
        }
    }
    visited.clear();
    queue.clear();
    dist[usize::from(me)] = 0;
    first[usize::from(me)] = u32::MAX;
    visited.push(me);
    queue.push_back(me);
    while let Some(u) = queue.pop_front() {
        let d = dist[usize::from(u)];
        let fh = first[usize::from(u)];
        let Some(adjacent) = neighbors(u) else {
            continue;
        };
        for &v in adjacent {
            let idx = usize::from(v);
            if idx >= dist.len()
                || dist[idx] != u32::MAX
                || (u == me && !live(v))
                || !neighbors(v).is_some_and(|other| other.binary_search(&u).is_ok())
            {
                continue;
            }
            dist[idx] = d.saturating_add(1);
            first[idx] = if fh == u32::MAX { u32::from(v) } else { fh };
            visited.push(v);
            queue.push_back(v);
        }
    }
}

/// Maximum number of advertised network endpoints in one LSA.
pub const MAX_LSA_ENDPOINTS: usize = 16;
const MAX_ENDPOINT_LEN: usize = 512;
const ENDPOINT_TRAILER: &[u8] = b"EP\x01";

/// Validate a dialable mesh endpoint without resolving its host.
pub fn valid_mesh_endpoint(endpoint: &str) -> bool {
    if endpoint.len() > MAX_ENDPOINT_LEN
        || !endpoint.bytes().all(|b| b.is_ascii_graphic() && b != b'\\')
        || endpoint.contains(['?', '#', '@'])
    {
        return false;
    }
    let Some((scheme, rest)) = endpoint.split_once("://") else {
        return false;
    };
    let ws = matches!(scheme, "ws" | "wss");
    if !ws && !matches!(scheme, "tcp" | "tls") {
        return false;
    }
    let authority = match rest.split_once('/') {
        Some((authority, path)) if ws && valid_path(path) => authority,
        Some(_) => return false,
        None => rest,
    };
    let (host, port) = if let Some(rest) = authority.strip_prefix('[') {
        let Some((host, port)) = rest.split_once("]:") else {
            return false;
        };
        let Ok(ip) = host.parse::<std::net::Ipv6Addr>() else {
            return false;
        };
        if ip.is_unspecified() || ip.to_ipv4_mapped().is_some_and(|ip| ip.is_unspecified()) {
            return false;
        }
        (host, port)
    } else {
        let Some((host, port)) = authority.rsplit_once(':') else {
            return false;
        };
        if !valid_host(host) {
            return false;
        }
        (host, port)
    };
    !host.is_empty()
        && !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
        && port.parse::<u16>().is_ok_and(|port| port != 0)
}

fn valid_path(path: &str) -> bool {
    let mut bytes = path.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let Some(high) = bytes.next().and_then(|b| (b as char).to_digit(16)) else {
                return false;
            };
            let Some(low) = bytes.next().and_then(|b| (b as char).to_digit(16)) else {
                return false;
            };
            let Ok(decoded) = u8::try_from(high * 16 + low) else {
                return false;
            };
            if !decoded.is_ascii_graphic() || decoded == b'\\' {
                return false;
            }
        } else if !(byte.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=:@/".contains(&byte)) {
            return false;
        }
    }
    true
}

fn valid_host(host: &str) -> bool {
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return !ip.is_unspecified();
    }
    if host.len() > 253 || host.is_empty() || host.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && label.as_bytes()[0].is_ascii_alphanumeric()
            && label.as_bytes()[label.len() - 1].is_ascii_alphanumeric()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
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

/// Encode an LSA with an optional versioned endpoint trailer.
/// The trailer is `EP`, version 1, a u8 count, then u16-length-prefixed UTF-8 endpoints.
pub fn encode_lsa_with_endpoints(
    origin: u16,
    incarnation: u64,
    seq: u64,
    neighbors: &[u16],
    routes: &[String],
    endpoints: &[String],
) -> Option<Vec<u8>> {
    if endpoints.len() > MAX_LSA_ENDPOINTS || !endpoints.iter().all(|e| valid_mesh_endpoint(e)) {
        return None;
    }
    let mut out = encode_lsa(origin, incarnation, seq, neighbors, routes);
    if !endpoints.is_empty() {
        out.extend_from_slice(ENDPOINT_TRAILER);
        out.push(u8::try_from(endpoints.len()).ok()?);
        for endpoint in endpoints {
            out.extend_from_slice(&u16::try_from(endpoint.len()).ok()?.to_le_bytes());
            out.extend_from_slice(endpoint.as_bytes());
        }
    }
    Some(out)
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
    let mut endpoints = Vec::new();
    if pos != bytes.len() {
        if read_slice(bytes, &mut pos, ENDPOINT_TRAILER.len())? != ENDPOINT_TRAILER {
            return None;
        }
        let count = usize::from(*read_slice(bytes, &mut pos, 1)?.first()?);
        if count == 0 || count > MAX_LSA_ENDPOINTS {
            return None;
        }
        for _ in 0..count {
            let len = usize::from(read_u16(bytes, &mut pos)?);
            if len > MAX_ENDPOINT_LEN {
                return None;
            }
            let endpoint = std::str::from_utf8(read_slice(bytes, &mut pos, len)?).ok()?;
            if !valid_mesh_endpoint(endpoint) {
                return None;
            }
            endpoints.push(endpoint.to_owned());
        }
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
        endpoints,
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

/// Encode a DBD summary with an optional endpoint-knowledge bitmap.
/// Like the legacy encoder, at most `u16::MAX` entries are encoded. A trailer
/// consists of `EP`, version 1, and one bit per entry, least significant first.
pub fn encode_endpoint_dbd(entries: &[(u16, u64, u64, bool)]) -> Vec<u8> {
    let entries = &entries[..entries.len().min(usize::from(u16::MAX))];
    let summary: Vec<_> = entries.iter().map(|&(o, i, s, _)| (o, i, s)).collect();
    let mut out = encode_dbd_summary(&summary);
    if entries.iter().any(|entry| entry.3) {
        out.extend_from_slice(ENDPOINT_TRAILER);
        for chunk in entries.chunks(8) {
            let bitmap = chunk
                .iter()
                .enumerate()
                .fold(0u8, |bits, (i, entry)| bits | (u8::from(entry.3) << i));
            out.push(bitmap);
        }
    }
    out
}

/// Decode a legacy or endpoint-aware DBD summary, rejecting malformed trailers.
pub fn decode_endpoint_dbd(bytes: &[u8]) -> Option<Vec<(u16, u64, u64, bool)>> {
    let mut pos = 0;
    let count = usize::from(read_u16(bytes, &mut pos)?);
    let summary_len = 2usize.checked_add(count.checked_mul(18)?)?;
    let summary = decode_dbd_summary(bytes.get(..summary_len)?)?;
    let trailer = bytes.get(summary_len..)?;
    let bitmap = if trailer.is_empty() {
        None
    } else {
        let bitmap = trailer.strip_prefix(ENDPOINT_TRAILER)?;
        if bitmap.len() != count.div_ceil(8) {
            return None;
        }
        let remainder = count % 8;
        if remainder != 0 && bitmap.last()? >> remainder != 0 {
            return None;
        }
        Some(bitmap)
    };
    Some(
        summary
            .into_iter()
            .enumerate()
            .map(|(index, (o, i, s))| {
                let known = bitmap.is_some_and(|bits| bits[index / 8] & (1 << (index % 8)) != 0);
                (o, i, s, known)
            })
            .collect(),
    )
}
