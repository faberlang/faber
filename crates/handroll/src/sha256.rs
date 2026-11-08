//! SHA-256 byte digests with portable compression and optional aarch64 SHA-2 acceleration.
//!
//! This module owns streaming, padding, compression, and lowercase hexadecimal encoding. Callers
//! supply bytes in their chosen order; artifact schemas and canonical encodings live with those
//! callers. `Sha256` retains fewer than 64 pending bytes between updates and produces the standard
//! 32-byte big-endian digest on finalization, including for an empty message. There are no compiler
//! arenas, diagnostics, file accesses, or process launches here. Hardware selection probes CPU
//! features. Hexadecimal output allocates a local string and follows allocator failure policy.
//!
//! FIPS 180-4 specifies lengths below 2^64 bits (fewer than 2^61 whole bytes). This API does
//! not reject oversized streams: its byte counter and final bit length wrap modulo 2^64. Standard
//! digest behavior requires the caller to respect that limit. Compression uses the same block
//! protocol on both backends; non-aarch64 targets always use the portable implementation.
//!
//! These are unkeyed content hashes, not authentication or encryption. No side-channel hardening
//! is attempted. `crate::fx` instead provides non-cryptographic hashes for in-memory collections.

/// Round constants `K[0..64]` (FIPS 180-4 §4.2.2): the first 32 bits of the
/// fractional parts of the cube roots of the first 64 primes.
const K: [u32; 64] = [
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
const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Owned incremental SHA-256 state; `Default` is the same as [`Sha256::new`].
///
/// Updates append bytes without preserving call boundaries. Cloning copies the current prefix,
/// allowing separate suffixes to be hashed independently. Finalization consumes one state so its
/// padding cannot accidentally be included in a later update. Empty input is valid. Respect the
/// module's message-length limit for standard SHA-256 behavior.
///
/// This example hashes the concatenation of two slices, not two independently framed fields.
///
/// ```
/// let mut hasher = handroll::Sha256::new();
/// hasher.update(b"hello ");
/// hasher.update(b"world");
/// assert_eq!(
///     hasher.finalize_hex(),
///     "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
/// );
/// ```
#[derive(Debug, Clone)]
pub struct Sha256 {
    // Chaining state after all complete message blocks already passed to compression.
    state: [u32; 8],
    // Only `buffer[..buffered]` is pending input; the rest may contain stale block bytes.
    buffer: [u8; 64],
    // Always less than 64 at public call boundaries, leaving space for the padding marker.
    buffered: usize,
    // Message bytes including the buffered tail, excluding padding; intentionally wraps.
    total_bytes: u64,
}

impl Sha256 {
    /// Construct a fresh FIPS 180-4 state for an empty message, without allocating or probing CPU
    /// features. Finalizing immediately gives the standard empty-message digest.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: H0,
            buffer: [0; 64],
            buffered: 0,
            total_bytes: 0,
        }
    }

    /// Append the bytes borrowed from `data` to the running message, without allocating.
    ///
    /// Empty input leaves the digest unchanged. Splitting input across updates, including inside
    /// blocks, is equivalent to hashing its concatenation. Complete blocks are compressed during
    /// the call; only the final partial block is retained. No length-limit error is returned:
    /// callers must keep the total message below 2^61 bytes for standard SHA-256 behavior.
    pub fn update(&mut self, data: impl AsRef<[u8]>) {
        self.update_with(data.as_ref(), compress_blocks);
    }

    /// Update through an explicit backend, allowing tests to compare identical chunk boundaries.
    /// The backend must process all supplied whole blocks in order and accept an existing state.
    fn update_with(&mut self, mut data: &[u8], compress_blocks: BlocksFn) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        // An old partial block precedes all new full blocks; compressing new blocks first would
        // reorder the message. If this update cannot fill it, leave it pending.
        if self.buffered != 0 {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered == 64 {
                compress_blocks(&mut self.state, &self.buffer);
                self.buffered = 0;
            }
        }
        // Give contiguous full blocks to the backend together so hardware state can stay in
        // registers across blocks. The backend must never receive a partial block.
        let full = data.len() - data.len() % 64;
        if full != 0 {
            compress_blocks(&mut self.state, &data[..full]);
            data = &data[full..];
        }
        // The next update (or finalization) must see this tail after all compressed blocks.
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffered = data.len();
        }
    }

    /// Consume the state and return 32 digest bytes in standard SHA-256 big-endian word order.
    ///
    /// Appends FIPS padding internally, not through `update`, so padding does not contribute to
    /// the recorded message length. Uses no heap allocation and reports no oversized-stream error;
    /// see the module's length limit. Clone before finalizing if the same prefix must be reused.
    #[must_use]
    pub fn finalize(self) -> [u8; 32] {
        self.finalize_with(compress_blocks)
    }

    /// Finalize through a backend with the same block/state contract as `update_with`.
    fn finalize_with(mut self, compress_blocks: BlocksFn) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        // FIPS 180-4 §5.1.1 padding: `0x80`, zeroes, then the 64-bit
        // big-endian message length (in bits) in the final block.
        self.buffer[self.buffered] = 0x80;
        self.buffered += 1;
        // The length occupies the final eight bytes. If the marker passed byte 55, it and the
        // length cannot share a block, so compress an extra zero-padded block first.
        if self.buffered > 56 {
            self.buffer[self.buffered..].fill(0);
            compress_blocks(&mut self.state, &self.buffer);
            self.buffered = 0;
        }
        self.buffer[self.buffered..56].fill(0);
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        compress_blocks(&mut self.state, &self.buffer);
        let mut digest = [0_u8; 32];
        let (outs, _) = digest.as_chunks_mut::<4>();
        for (out, &word) in outs.iter_mut().zip(&self.state) {
            out.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    /// Consume the state and allocate exactly 64 lowercase hexadecimal digest characters.
    ///
    /// Encodes [`Sha256::finalize`]'s bytes with [`hex`], without a prefix or newline.
    #[must_use]
    pub fn finalize_hex(self) -> String {
        hex(&self.finalize())
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

/// Hash exactly the bytes borrowed from `data`, returning the 32-byte SHA-256 digest.
///
/// Equivalent to creating a [`Sha256`], updating once, and finalizing; empty input is valid.
/// This does not allocate or frame fields. The module's message-length limit still applies.
#[must_use]
pub fn sha256(data: impl AsRef<[u8]>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

/// Hash `data` and allocate its digest as 64 lowercase hex characters without prefix or newline.
///
/// Uses [`sha256`] followed by [`hex`]. Empty input gives the ordinary empty-message digest.
#[must_use]
pub fn sha256_hex(data: impl AsRef<[u8]>) -> String {
    hex(&sha256(data))
}

/// Encode arbitrary bytes as two lowercase hexadecimal characters each, preserving byte order.
///
/// Every byte is zero-padded; no prefix, separators, or newline are added. Empty input produces
/// an empty string. This only allocates and encodes: it does not hash or validate a digest.
///
/// # Panics
/// Panics if twice the input length overflows `usize` or exceeds the string capacity limit.
/// Allocation failure follows the allocator's policy.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let capacity = bytes
        .len()
        .checked_mul(2)
        .expect("hex output capacity overflows usize");
    let mut out = String::with_capacity(capacity);
    for &byte in bytes {
        out.push(HEX_DIGITS[(byte >> 4) as usize] as char);
        out.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// A block-compress backend: folds every 64-byte block of the slice (whose
/// length is a multiple of 64) into the state, in order.
type BlocksFn = fn(&mut [u32; 8], &[u8]);

/// Compress `blocks` with the SHA-2 hardware path when this CPU has it, else
/// the portable path. Both produce identical state for identical input.
fn compress_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    match hardware_blocks() {
        Some(hardware) => hardware(state, blocks),
        None => compress_blocks_portable(state, blocks),
    }
}

/// The hardware block-compress backend, if this CPU supports it (decided at
/// run time; the feature probe is a cached atomic load after the first call).
#[cfg(target_arch = "aarch64")]
fn hardware_blocks() -> Option<BlocksFn> {
    std::arch::is_aarch64_feature_detected!("sha2").then_some(compress_blocks_sha2 as BlocksFn)
}

/// No hardware backend off aarch64: the portable path is used.
#[cfg(not(target_arch = "aarch64"))]
fn hardware_blocks() -> Option<BlocksFn> {
    None
}

/// Portable backend over whole 64-byte blocks. Debug builds reject a partial tail; callers must
/// supply a multiple of 64 because release builds would otherwise ignore the tail.
fn compress_blocks_portable(state: &mut [u32; 8], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    for block in blocks.as_chunks::<64>().0 {
        compress(state, block);
    }
}

/// Safe wrapper for the aarch64 SHA-2 backend, selected through the CPU feature probe.
/// Rechecks the feature before the unsafe call; whole-block input is an internal precondition.
#[cfg(target_arch = "aarch64")]
fn compress_blocks_sha2(state: &mut [u32; 8], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    assert!(
        std::arch::is_aarch64_feature_detected!("sha2"),
        "SHA-2 backend selected on a CPU without the sha2 feature"
    );
    // SAFETY: the `sha2` target feature required by `compress_sha2` was just
    // confirmed present on the running CPU by `is_aarch64_feature_detected!`.
    // All memory access inside is through in-bounds pointers derived from
    // `state` (8 words) and 64-byte chunks of `blocks`.
    unsafe { compress_sha2(state, blocks) };
}

/// aarch64 SHA-2 instruction compression over every 64-byte block of
/// `blocks` (ARM crypto extension: 4 rounds per `sha256h`/`sha256h2` pair).
///
/// # Safety
/// The executing CPU must support `sha2`, as confirmed by the wrapper's runtime feature check.
/// The internal block protocol also requires a multiple-of-64 length; all actual loads use full
/// chunks, so a partial tail would be ignored rather than read out of bounds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn compress_sha2(state: &mut [u32; 8], blocks: &[u8]) {
    use std::arch::aarch64::{
        vaddq_u32, vld1q_u8, vld1q_u32, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };
    // SAFETY: `state` holds 8 u32 (two 4-lane loads/stores); each block chunk
    // is exactly 64 bytes (four 16-byte loads); `K` holds 64 u32 (sixteen
    // 4-lane loads).
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        for block in blocks.as_chunks::<64>().0 {
            let (abcd_in, efgh_in) = (abcd, efgh);
            let mut msg = [
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr()))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48)))),
            ];
            for group in 0..16 {
                let slot = group % 4;
                if group >= 4 {
                    // W[4g..4g+4] from the previous four groups (same slot holds g-4).
                    msg[slot] = vsha256su1q_u32(
                        vsha256su0q_u32(msg[slot], msg[(group + 1) % 4]),
                        msg[(group + 2) % 4],
                        msg[(group + 3) % 4],
                    );
                }
                let wk = vaddq_u32(msg[slot], vld1q_u32(K.as_ptr().add(4 * group)));
                let prev_abcd = abcd;
                abcd = vsha256hq_u32(abcd, efgh, wk);
                efgh = vsha256h2q_u32(efgh, prev_abcd, wk);
            }
            abcd = vaddq_u32(abcd, abcd_in);
            efgh = vaddq_u32(efgh, efgh_in);
        }
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

/// Compress one complete 64-byte block with all 64 FIPS 180-4 rounds and feed-forward.
/// The caller supplies exactly 64 bytes; shorter input would panic on schedule reads.
#[allow(clippy::many_single_char_names)] // FIPS 180-4 working-variable names (a–h)
fn compress(state: &mut [u32; 8], block: &[u8]) {
    debug_assert_eq!(block.len(), 64);
    // Message schedule W[0..64] (§6.2.2 step 1).
    let mut w = [0_u32; 64];
    for (i, word) in w.iter_mut().take(16).enumerate() {
        *word = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    // Working variables + the 64 rounds (§6.2.2 steps 2–3).
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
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
    // Feed-forward binds this block's rounds to the incoming chaining state (§6.2.2 step 4);
    // replacing the state with the working variables alone would not implement SHA-256.
    for (s, &word) in state.iter_mut().zip(&[a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(word);
    }
}

#[cfg(test)]
#[path = "sha256_test.rs"]
mod tests;
