//! Deterministic sampling, platform entropy access, and RFC 4122 version-4 UUID formatting.
//!
//! `Rng` owns its xoshiro256** state; explicit seeds and the same sequence of method calls give
//! reproducible results across platforms. Seeding uses SplitMix64, float sampling assembles 52
//! random fraction bits, and inclusive integer sampling uses multiply-shift rejection. Sampling
//! mutates only the generator: it does not read the clock or the OS. Host-level seed storage and
//! runtime error/diagnostic policy belong to callers, not this module.
//!
//! `os_entropy` reads `/dev/urandom` on Unix and returns open/read failures without a fallback.
//! On other platforms it expands a degraded clock/process/address-derived seed and returns success.
//! `Rng::from_entropy` also uses a degraded seed after a Unix read failure or an all-zero state;
//! it cannot report that degradation. UUIDs call `os_entropy` directly, independently of any `Rng`.
//! No files are written, processes launched, or diagnostics emitted.
//!
//! The PRNG and all degraded sources are **not cryptographically secure**. UUID version/variant
//! formatting does not establish unpredictability or uniqueness. For content hashing rather than
//! sampling, see `crate::sha256`; security-sensitive callers must choose their entropy policy.

use std::io;

/// Owned xoshiro256** generator with a nonzero 256-bit state and 64-bit output.
///
/// The algorithm is the Blackman/Vigna reference generator (<https://prng.di.unimi.it/>).
/// Its state is private: constructors avoid the all-zero absorbing state. All sampling methods
/// advance this same stream, so reproducibility requires identical seeds, calls, and arguments,
/// not just the same number of returned bytes. This is not a cryptographic generator.
pub struct Rng {
    // The all-zero state would produce only zeroes and is excluded by both constructors.
    state: [u64; 4],
}

impl Rng {
    /// Seed from a single `u64` via `SplitMix64` (deterministic, cross-platform).
    ///
    /// Every seed, including zero, is accepted. No I/O or ambient state is used; identical seeds
    /// and sampling calls reproduce identical outputs.
    #[must_use]
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0_u64; 4];
        for word in &mut state {
            *word = splitmix64(&mut sm);
        }
        Self { state }
    }

    /// Construct a generator from 32 bytes supplied by [`os_entropy`].
    ///
    /// Successful bytes become four little-endian state words. An I/O failure or all-zero state
    /// instead seeds through `SplitMix64` using the clock, process ID, and a stack address. On
    /// non-Unix systems `os_entropy` itself is already degraded. No error or degradation flag is
    /// returned; callers needing reproducibility should use [`Rng::seed_from_u64`], and callers
    /// needing mandatory OS entropy must handle [`os_entropy`] errors themselves.
    #[must_use]
    pub fn from_entropy() -> Self {
        let mut seed = [0_u8; 32];
        let mut state = [0_u64; 4];
        if os_entropy(&mut seed).is_ok() {
            // 32 bytes split into four exact 8-byte words; no remainder.
            let (words, _) = seed.as_chunks::<8>();
            for (word, bytes) in state.iter_mut().zip(words) {
                *word = u64::from_le_bytes(*bytes);
            }
        }
        if state == [0_u64; 4] {
            // A failed read leaves `state` zero, but a successful source can also supply zeroes.
            // Both must avoid xoshiro256**'s absorbing state.
            Self::seed_from_u64(degraded_seed())
        } else {
            Self { state }
        }
    }

    /// Advance one xoshiro256** step and return its 64-bit `rotl(s[1] * 5, 7) * 9` output.
    ///
    /// Arithmetic wraps as required by the generator. No entropy is fetched after construction.
    pub fn next_u64(&mut self) -> u64 {
        let state = &mut self.state;
        let result = state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = state[1] << 17;
        state[2] ^= state[0];
        state[3] ^= state[1];
        state[1] ^= state[2];
        state[0] ^= state[3];
        state[2] ^= t;
        state[3] = state[3].rotate_left(45);
        result
    }

    /// Fill `buf` from successive outputs in little-endian byte order.
    ///
    /// Empty buffers do not advance the stream. A nonempty tail consumes a whole word and
    /// discards its unused high bytes, so splitting a fill at a non-eight-byte boundary can
    /// change subsequent bytes and state compared with a single fill.
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        let (chunks, remainder) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        if !remainder.is_empty() {
            let bytes = self.next_u64().to_le_bytes();
            remainder.copy_from_slice(&bytes[..remainder.len()]);
        }
    }

    /// Uniform `f64` in `[0, 1)` — 52 random mantissa bits over `[1, 2)` minus
    /// 1.0. Each call consumes one word, retaining its high 52 bits; possible outputs are
    /// multiples of `2^-52`. Zero is possible, one is excluded, and no float cast is needed.
    pub fn gen_f64(&mut self) -> f64 {
        const ONE_HALF_OPEN: u64 = 0x3FF0_0000_0000_0000;
        f64::from_bits(ONE_HALF_OPEN | (self.next_u64() >> 12)) - 1.0
    }

    /// Uniform `i64` in `[lo, hi]` inclusive — any span, including the full
    /// `i64::MIN..=i64::MAX` range. Unbiased via multiply-shift rejection.
    ///
    /// The caller must supply `lo <= hi`; reversed bounds have no supported result. A singleton
    /// range still consumes an output; rejection can consume additional words for other spans.
    ///
    /// # Panics
    /// Panics on reversed bounds when debug assertions are enabled.
    pub fn gen_i64_inclusive(&mut self, lo: i64, hi: i64) -> i64 {
        debug_assert!(lo <= hi);
        // Number of outcomes in [lo, hi] computed mod 2^64: the full i64
        // span wraps to 0, which the `== 0` branch handles by drawing a raw
        // word directly.
        let span = hi
            .cast_unsigned()
            .wrapping_sub(lo.cast_unsigned())
            .wrapping_add(1);
        if span == 0 {
            lo.wrapping_add(self.next_u64().cast_signed())
        } else {
            let sample = self.next_u64_below(span);
            lo.wrapping_add(sample.cast_signed())
        }
    }

    /// Uniform `u64` in `[0, range)` — Lemire (2019) multiply-shift with
    /// rejection; no modulo bias. `range` must be non-zero.
    #[allow(clippy::cast_possible_truncation)]
    // Both casts take one half of the 128-bit product deliberately: `low` is
    // the low 64 bits, and the high 64 bits are < 2^64 by construction.
    fn next_u64_below(&mut self, range: u64) -> u64 {
        let mut x = self.next_u64();
        let mut product = u128::from(x) * u128::from(range);
        let mut low = product as u64;
        if low < range {
            let threshold = range.wrapping_neg() % range;
            while low < threshold {
                x = self.next_u64();
                product = u128::from(x) * u128::from(range);
                low = product as u64;
            }
        }
        (product >> 64) as u64
    }
}

/// `SplitMix64` step (Steele, Lea & Flood 2014). Increments the seed and
/// returns the next scrambled 64-bit word.
fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fill `buf` by opening `/dev/urandom` and reading exactly its length on Unix.
///
/// Each call opens a new file, even for an empty buffer, and closes it on return. Success means
/// the whole buffer was filled; no PRNG, clock, or process-derived fallback is used here. The
/// same public function on non-Unix systems has a degraded-source contract instead.
///
/// # Errors
/// Returns the underlying open or `read_exact` error. On a read failure some bytes may already
/// have changed; the buffer is not rolled back or cleared and must not be treated as filled.
#[cfg(unix)]
pub fn os_entropy(buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(buf)
}

/// Fill `buf` on Windows using `BCryptGenRandom` with the system-preferred CSPRNG.
///
/// # Errors
/// Returns an `io::Error` if `BCryptGenRandom` returns a negative `NTSTATUS`.
#[cfg(windows)]
pub fn os_entropy(buf: &mut [u8]) -> io::Result<()> {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    for chunk in buf.chunks_mut(u32::MAX as usize) {
        let Ok(len) = u32::try_from(chunk.len()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "entropy buffer chunk exceeds u32::MAX",
            ));
        };
        // SAFETY: `chunk` is a valid writable buffer of `len` bytes, and
        // `h_algorithm` must be NULL when `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is set.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                chunk.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status < 0 {
            return Err(io::Error::other(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
                status.cast_unsigned()
            )));
        }
    }
    Ok(())
}

/// Fill `buf` on non-Unix, non-Windows systems using a degraded seed expanded by SplitMix64.
///
/// This reads the wall clock, process ID, and a stack address, not a kernel entropy API. Words
/// are emitted little-endian; an empty buffer emits no bytes but still obtains a seed. This is
/// not cryptographically secure and provides no collision or unpredictability guarantee.
///
/// # Errors
/// Always returns `Ok(())`; the result type matches the Unix implementation, whose file access
/// can fail. No OS-source availability check is performed on this path.
#[cfg(not(any(unix, windows)))]
pub fn os_entropy(buf: &mut [u8]) -> io::Result<()> {
    let seed = degraded_seed();
    let mut sm = seed;
    for chunk in buf.chunks_mut(8) {
        let bytes = splitmix64(&mut sm).to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    Ok(())
}

/// Mix wall-clock nanoseconds, process ID, and a stack address for a non-cryptographic seed.
///
/// Used directly on non-Unix systems and after failed reads or zero states in `from_entropy`.
/// A clock before the Unix epoch contributes zero nanoseconds. This mix is neither a uniqueness
/// guarantee nor evidence of available OS entropy.
fn degraded_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    // Fold the 128-bit count into 64 bits: low half ⊕ high half.
    let nanos_lo = u64::try_from(nanos & u128::from(u64::MAX)).unwrap_or_default();
    let nanos_hi = u64::try_from(nanos >> 64).unwrap_or_default();
    let local = 0_u64;
    let stack = std::ptr::addr_of!(local) as usize as u64;
    nanos_lo ^ nanos_hi ^ stack ^ u64::from(std::process::id()).rotate_left(17)
}

/// RFC 4122 version-4 UUID string, `8-4-4-4-12` lowercase hex.
///
/// Each call obtains 16 fresh bytes from [`os_entropy`], independently of all [`Rng`] state.
/// The version nibble is set to 4 in byte 6 and the variant to `10xx` in byte 8, leaving 122
/// source-derived bits. The 36-character string has no braces or prefix. On non-Unix systems
/// the source is degraded, so the v4 shape must not be mistaken for a security guarantee.
///
/// # Errors
///
/// Propagates Unix entropy open/read errors without producing a UUID. The non-Unix source
/// always returns success, without guaranteeing cryptographic randomness.
pub fn uuid_v4() -> io::Result<String> {
    let mut bytes = [0_u8; 16];
    os_entropy(&mut bytes)?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    ))
}

#[cfg(test)]
#[path = "entropy_test.rs"]
mod tests;
