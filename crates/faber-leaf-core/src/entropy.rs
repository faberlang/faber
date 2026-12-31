//! Seedable scalar randomness and byte/UUID generation for `aleator:*` routes.
//!
//! `Arg` positions become scalar, byte-vector, string, or unit replies. Positive `semina` values
//! install a process-global xoshiro256** stream expanded by SplitMix64; nonpositive values and
//! `reset_seed` clear it. The mutex serializes draws, but concurrent callers share the same stream
//! rather than independent execution state. Execution-boundary reset belongs to the crate facade.
//!
//! Unseeded scalar calls create a temporary generator from entropy, with a degraded time/address/
//! process seed if entropy fails or yields all zeroes. Bytes and UUIDs bypass the seedable stream:
//! Unix reads `/dev/urandom`; other platforms fail closed. Source failures return `Unavailable`.
//! Negative byte lengths and inverted ranges fail before drawing; allocations are not size-capped.
//! The sibling WebSocket leaf also uses `fill_random`, whose failure policy allows a PRNG fallback.

#[cfg(test)]
#[path = "entropy_test.rs"]
mod tests;

use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::io;
use std::sync::{Mutex, MutexGuard};

// `None` means unseeded; temporary entropy-backed generators are never stored here.
static RNG_STATE: Mutex<Option<Rng>> = Mutex::new(None);

/// Clear the shared deterministic stream so later scalar draws initialize from entropy.
///
/// Waits for any in-progress scalar draw and recovers a poisoned mutex. This affects every caller
/// in the process, so execution owners must coordinate resets; byte and UUID routes are unaffected.
pub fn reset_seed() {
    *rng_state() = None;
}

/// Recover a poisoned mutex so later executions can still reset or replace the stream.
fn rng_state() -> MutexGuard<'static, Option<Rng>> {
    match RNG_STATE.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Hold the mutex through a draw; unseeded draws use a fresh, unstored generator each time.
fn with_rng<R>(f: impl FnOnce(&mut Rng) -> R) -> R {
    let mut guard = rng_state();
    if let Some(rng) = guard.as_mut() {
        f(rng)
    } else {
        let mut rng = Rng::from_entropy();
        f(&mut rng)
    }
}

/// Route names this leaf serves. Must match the `serve` match arms below.
pub(crate) const ROUTES: &[&str] = &[
    "aleator:fractum",
    "aleator:sortire",
    "aleator:octetos",
    "aleator:uuid",
    "aleator:semina",
];

/// Whether `route` belongs to this leaf. Pure name lookup; draws no entropy.
#[must_use]
pub fn is_route(route: &str) -> bool {
    ROUTES.contains(&route)
}

/// Dispatch randomness requests, returning `None` only for an unrecognized route.
///
/// `fractum` takes no arguments and returns a float in `[0, 1)`; `sortire` reads integer minimum
/// and maximum positions and returns an integer in that inclusive interval. `octetos` reads a
/// nonnegative length and returns bytes, including an empty vector for zero. `uuid` takes no
/// arguments and returns a lowercase, hyphenated version-4 UUID string. `semina` reads an integer
/// seed and returns unit. Routes reading positions ignore trailing arguments.
///
/// # Errors
///
/// The inner result is `InvalidArgument` for wrong or missing argument types, unexpected arguments
/// on zero-arity routes, inverted bounds, or a byte length that is negative or cannot fit `usize`.
/// Byte and UUID entropy failures return `Unavailable`; scalar entropy failures fall back.
///
/// # Panics
///
/// An unbounded byte request can panic on a vector capacity overflow. Allocation failure follows
/// the allocator's policy rather than becoming a `LeafError`.
pub fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let result = match route {
        "aleator:fractum" => random_float(args),
        "aleator:sortire" => random_int(args),
        "aleator:octetos" => random_bytes(args),
        "aleator:uuid" => uuid(args),
        "aleator:semina" => seed(args),
        _ => return None,
    };
    Some(result)
}

/// Enforce exact zero arity for scalar-float and UUID requests.
fn empty_ok(route: &'static str, args: &[Arg]) -> Result<(), LeafError> {
    if args.is_empty() {
        Ok(())
    } else {
        Err(LeafError::invalid_argument(route, "unexpected arguments"))
    }
}

/// Read a required integer position without imposing a total argument count.
fn expect_int(
    route: &'static str,
    args: &[Arg],
    index: usize,
    name: &str,
) -> Result<i64, LeafError> {
    match args.get(index) {
        Some(Arg::Int(value)) => Ok(*value),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be numerus"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Reject arguments before advancing the shared stream; emit one half-open unit draw.
fn random_float(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "aleator:fractum";
    empty_ok(ROUTE, args)?;
    Ok(Reply::Float(with_rng(Rng::gen_f64)))
}

/// Validate inclusive signed bounds before sampling, including the full `i64` interval.
fn random_int(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "aleator:sortire";
    let min = expect_int(ROUTE, args, 0, "min")?;
    let max = expect_int(ROUTE, args, 1, "max")?;
    if min > max {
        return Err(LeafError::invalid_argument(ROUTE, "min must be ≼ max"));
    }
    Ok(Reply::Int(with_rng(|rng| rng.gen_i64_inclusive(min, max))))
}

/// Allocate the requested byte count and bypass deterministic seeding; zero needs no I/O.
fn random_bytes(args: &[Arg]) -> Result<Reply, LeafError> {
    random_bytes_with(args, os_entropy)
}

fn random_bytes_with(
    args: &[Arg],
    entropy: impl FnOnce(&mut [u8]) -> io::Result<()>,
) -> Result<Reply, LeafError> {
    const ROUTE: &str = "aleator:octetos";
    let n = expect_int(ROUTE, args, 0, "n")?;
    if n < 0 {
        return Err(LeafError::invalid_argument(ROUTE, "n must be non-negative"));
    }
    let len =
        usize::try_from(n).map_err(|_| LeafError::invalid_argument(ROUTE, "n is too large"))?;
    let mut bytes = vec![0_u8; len];
    if len > 0 {
        entropy(&mut bytes).map_err(|err| LeafError::unavailable(ROUTE, err.to_string()))?;
    }
    Ok(Reply::Bytes(bytes))
}

/// Return an OS-backed UUID or an unavailable error.
fn uuid(args: &[Arg]) -> Result<Reply, LeafError> {
    uuid_with(args, os_entropy)
}

fn uuid_with(
    args: &[Arg],
    entropy: impl FnOnce(&mut [u8]) -> io::Result<()>,
) -> Result<Reply, LeafError> {
    const ROUTE: &str = "aleator:uuid";
    empty_ok(ROUTE, args)?;
    uuid_v4(entropy)
        .map(Reply::Str)
        .map_err(|err| LeafError::unavailable(ROUTE, err.to_string()))
}

/// Replace the shared stream atomically; zero and negative inputs mean unseeded, not seed zero.
fn seed(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "aleator:semina";
    let n = expect_int(ROUTE, args, 0, "n")?;
    let mut guard = rng_state();
    *guard = if n > 0 {
        Some(Rng::seed_from_u64(n.cast_unsigned()))
    } else {
        None
    };
    Ok(Reply::Unit)
}

/// Four-word xoshiro256** state; reproducible for a given seed and sequence of draw operations.
///
/// This is a scalar sampling PRNG, not a cryptographic random source.
struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Expand the seed with four `SplitMix64` outputs; the caller chooses seed acceptance policy.
    fn seed_from_u64(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0_u64; 4];
        for word in &mut state {
            *word = splitmix64(&mut sm);
        }
        Self { state }
    }

    /// Prefer a 256-bit entropy state; avoid the absorbing all-zero state even on source failure.
    fn from_entropy() -> Self {
        let mut seed = [0_u8; 32];
        let mut state = [0_u64; 4];
        if os_entropy(&mut seed).is_ok() {
            let (words, _) = seed.as_chunks::<8>();
            for (word, bytes) in state.iter_mut().zip(words) {
                *word = u64::from_le_bytes(*bytes);
            }
        }
        if state == [0_u64; 4] {
            // An all-zero state makes xoshiro256** emit zero forever.
            Self::seed_from_u64(degraded_seed())
        } else {
            Self { state }
        }
    }

    /// Advance one xoshiro256** step using explicit wrapping arithmetic.
    fn next_u64(&mut self) -> u64 {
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

    /// Use 52 random mantissa bits to sample `[0, 1)` without rounding up to one.
    fn gen_f64(&mut self) -> f64 {
        // Bit pattern of 1.0 from the exponent alone; OR-ing in 52 random
        // mantissa bits lands in [1.0, 2.0), so subtracting 1.0 gives [0, 1).
        const ONE_HALF_OPEN: u64 = 0x3FF0_0000_0000_0000;
        f64::from_bits(ONE_HALF_OPEN | (self.next_u64() >> 12)) - 1.0
    }

    /// Sample the closed interval; requires `lo <= hi`, already checked at the route boundary.
    fn gen_i64_inclusive(&mut self, lo: i64, hi: i64) -> i64 {
        // Outcome count mod 2^64: the full i64 span wraps to 0, handled by
        // drawing a raw word and reinterpreting its bits.
        let span = hi
            .cast_unsigned()
            .wrapping_sub(lo.cast_unsigned())
            .wrapping_add(1);
        if span == 0 {
            lo.wrapping_add(self.next_u64().cast_signed())
        } else {
            lo.wrapping_add(self.next_u64_below(span).cast_signed())
        }
    }

    /// Sample `[0, range)` without modulo bias; requires a nonzero range.
    #[allow(clippy::cast_possible_truncation)]
    // Both casts take one half of the 128-bit product: `low` is the low 64
    // bits, and the high 64 bits are < 2^64 by construction.
    fn next_u64_below(&mut self, range: u64) -> u64 {
        let mut x = self.next_u64();
        let mut product = u128::from(x) * u128::from(range);
        let mut low = product as u64;
        // Multiplication maps into a range-sized grid. Reject the short low-product region so
        // every output bucket has the same number of source words, unlike a simple remainder.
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

/// Advance and mix one seed word to expand a scalar seed into generator state.
fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fill all of `buf`, preferring platform entropy and overwriting it with PRNG bytes on failure.
///
/// The fallback advances the shared deterministic stream if seeded, otherwise a temporary stream.
/// No error is returned and partial failed reads are not retained. An empty buffer is accepted.
/// This best-effort source must not be treated as guaranteed cryptographic entropy.
#[doc(hidden)]
pub fn fill_random(buf: &mut [u8]) {
    if os_entropy(buf).is_err() {
        with_rng(|rng| {
            for chunk in buf.chunks_mut(8) {
                let bytes = rng.next_u64().to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
        });
    }
}

/// Read exactly the requested bytes from `/dev/urandom`; I/O errors retain their host identity.
#[cfg(unix)]
fn os_entropy(buf: &mut [u8]) -> io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(buf)
}

/// Read cryptographically strong random bytes from Windows `BCryptGenRandom`.
#[cfg(windows)]
fn os_entropy(buf: &mut [u8]) -> io::Result<()> {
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

/// Non-Unix, non-Windows platforms without an OS entropy provider fail closed.
#[cfg(not(any(unix, windows)))]
fn os_entropy(_buf: &mut [u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "OS entropy unavailable",
    ))
}

/// Mix time, a stack address, and process identity when stronger entropy is unavailable.
fn degraded_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    // Fold the 128-bit count into 64 bits: low half ⊕ high half.
    let bytes = nanos.to_le_bytes();
    let (halves, _) = bytes.as_chunks::<8>();
    let nanos_lo = u64::from_le_bytes(halves[0]);
    #[allow(clippy::cast_possible_truncation)]
    let nanos_hi = (nanos >> 64) as u64;
    let local = 0_u64;
    let stack = std::ptr::addr_of!(local) as usize as u64;
    nanos_lo ^ nanos_hi ^ stack ^ u64::from(std::process::id()).rotate_left(17)
}

/// Set UUID version and variant bits after filling 16 bytes, then format lowercase hex.
fn uuid_v4(entropy: impl FnOnce(&mut [u8]) -> io::Result<()>) -> io::Result<String> {
    let mut bytes = [0_u8; 16];
    entropy(&mut bytes)?;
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
