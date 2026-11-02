//! Allocation-free incremental SHA-256 compression and finalization.
//!
//! This module owns byte hashing only: it does not encode input text, read files, salt messages,
//! or construct an authenticated MAC. Arbitrary byte slices enter `Sha256::update`; consuming
//! `finalize` returns 32 digest bytes in network byte order, and `hex` optionally allocates their
//! lowercase textual representation. Only the prefix identified by `buffered` is pending input;
//! complete blocks have already been folded into the chaining words. Length accounting wraps
//! modulo 2^64 bits; messages outside the SHA-256 length domain are not rejected. State and scratch
//! bytes are not explicitly zeroized.
//!
//! There is currently no production caller: `lib.rs` declares this private module, while
//! `sha256_test.rs` exercises vectors and chunk boundaries. File reading and route dispatch belong
//! to `fs.rs`, not this engine. Hashing does no I/O and returns no errors; a content digest alone
//! provides no authentication. Side-channel resistance for secret processing is not verified.

#[cfg(test)]
#[path = "sha256_test.rs"]
mod tests;

/// One SHA-256 block, in bytes (FIPS 180-4 §5.1.1).
const BLOCK_BYTES: usize = 64;

/// Round constants `K[0..64]` (FIPS 180-4 §4.2.2): the first 32 bits of the
/// fractional parts of the cube roots of the first 64 primes.
const ROUND_CONSTANTS: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Initial hash state `H0` (FIPS 180-4 §5.3.3): the first 32 bits of the
/// fractional parts of the square roots of the first 8 primes.
const INITIAL_STATE: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Incremental hash state with fewer than `BLOCK_BYTES` pending bytes after every update.
///
/// Construct with `new`, feed any number of slices, then consume with `finalize`. No message
/// bytes outside the pending block are needed for later updates, and no update allocates. At
/// operation boundaries, `buffered` equals the total message length modulo 64. Unused buffer bytes
/// can still contain old message data; they are not part of the pending prefix. The state uses
/// fixed-size storage regardless of input length; the 64-word compression schedule is temporary
/// stack storage rather than retained message data. This type has no reset operation: start a
/// separate `new` state for a separate message.
#[allow(dead_code)]
pub(crate) struct Sha256 {
    /// Chaining words after all complete blocks, before final padding.
    state: [u32; 8],
    /// Only the prefix of length `buffered` belongs to the pending message.
    buffer: [u8; BLOCK_BYTES],
    /// Pending prefix length; always less than one block between public operations.
    buffered: usize,
    /// Message byte count modulo 2^64, excluding final padding.
    total_bytes: u64,
}

#[allow(dead_code)]
impl Sha256 {
    /// Create the FIPS 180-4 initial state with no pending bytes; finalizing it hashes empty input.
    pub(crate) fn new() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0; BLOCK_BYTES],
            buffered: 0,
            total_bytes: 0,
        }
    }

    /// Extend the digest with `data` without allocation or I/O.
    ///
    /// Any chunking, including empty slices, gives the same digest as their concatenation.
    /// Complete blocks are compressed immediately and at most 63 bytes remain buffered. The
    /// caller can reuse or drop the input slice immediately after return. Length overflow wraps
    /// rather than returning an error; the SHA-256 domain is messages shorter than 2^64 bits.
    pub(crate) fn update(&mut self, data: &[u8]) {
        self.total_bytes = self
            .total_bytes
            .wrapping_add(u64::try_from(data.len()).unwrap_or(u64::MAX));
        let mut rest = data;
        // A previous short update must be completed before borrowing full blocks directly from
        // this slice; otherwise changing the caller's chunk boundaries would change the message.
        if self.buffered != 0 {
            let take = (BLOCK_BYTES - self.buffered).min(rest.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&rest[..take]);
            self.buffered += take;
            rest = &rest[take..];
            if self.buffered == BLOCK_BYTES {
                compress(&mut self.state, &self.buffer);
                self.buffered = 0;
            }
        }
        // Full blocks need no copy into the persistent buffer; only the incomplete suffix must
        // outlive this call. An empty suffix must not erase a still-incomplete earlier prefix.
        let (blocks, tail) = rest.as_chunks::<BLOCK_BYTES>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        if !tail.is_empty() {
            self.buffer[..tail.len()].copy_from_slice(tail);
            self.buffered = tail.len();
        }
    }

    /// Consume the state and return the 32-byte digest in big-endian word order.
    ///
    /// Appends `0x80`, zero padding, and the original bit length modulo 2^64. This allocates
    /// nothing and cannot be followed by another update because ownership has been consumed.
    /// The result is raw digest data, not UTF-8 or hexadecimal; use `hex` for its text form.
    /// Length accounting includes only message bytes, so padding cannot change the encoded length.
    pub(crate) fn finalize(mut self) -> [u8; 32] {
        // The length field is the message length in bits, mod 2^64 (§5.1.2).
        let bit_len = self.total_bytes.wrapping_mul(8);
        // `buffered` is always below BLOCK_BYTES: `update` flushes a full block.
        self.buffer[self.buffered] = 0x80;
        self.buffered += 1;
        // The final eight bytes belong to the length, so padding that reaches them needs its
        // own block rather than displacing any message or length bytes.
        if self.buffered > 56 {
            self.buffer[self.buffered..].fill(0);
            compress(&mut self.state, &self.buffer);
            self.buffered = 0;
        }
        self.buffer[self.buffered..56].fill(0);
        self.buffer[56..BLOCK_BYTES].copy_from_slice(&bit_len.to_be_bytes());
        compress(&mut self.state, &self.buffer);
        let mut digest = [0_u8; 32];
        let (slots, _tail) = digest.as_chunks_mut::<4>();
        for (slot, word) in slots.iter_mut().zip(&self.state) {
            *slot = word.to_be_bytes();
        }
        digest
    }
}

/// Allocate exactly 64 lowercase hexadecimal characters, including leading zeroes, with no prefix.
///
/// Each digest byte contributes two characters in input order, so the text preserves `finalize`'s
/// big-endian word encoding. The fixed input length makes this conversion infallible apart from
/// the allocator's failure policy; the input digest is not changed.
#[allow(dead_code)]
pub(crate) fn hex(digest: &[u8; 32]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// One FIPS 180-4 compression over a single 64-byte block.
///
/// Mutates the eight chaining words only. Block decoding is big-endian and addition wraps modulo
/// 2^32 regardless of build mode. Padding and message-length accounting belong to `finalize`, so
/// this routine can process both original data blocks and synthetic final blocks.
#[allow(clippy::many_single_char_names)] // FIPS 180-4 working-variable names (a–h)
fn compress(state: &mut [u32; 8], block: &[u8; BLOCK_BYTES]) {
    // Decode the first sixteen words directly; later schedule words depend on earlier words,
    // not further input bytes. The full schedule is scratch state, never retained by the hasher.
    let mut w = [0_u32; 64];
    let (words, _tail) = block.as_chunks::<4>();
    for (word, bytes) in w.iter_mut().zip(words) {
        *word = u32::from_be_bytes(*bytes);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    // Keep the incoming chaining words intact until feed-forward combines them with the round
    // result. The FIPS working-variable names make the round equations directly comparable.
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (&k, &wi) in ROUND_CONSTANTS.iter().zip(&w) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(wi);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    // Feed-forward binds this block's result to the state of all preceding blocks (§6.2.2).
    for (slot, word) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(word);
    }
}
