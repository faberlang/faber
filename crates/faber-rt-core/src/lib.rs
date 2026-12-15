//! Minimal zero-dependency `std`-only core runtime primitives for
//! Faber-generated Rust crates inside the compiler workspace.
//!
//! Pure-logic Faber crates (no I/O, regex, rayon, or tokio) depend on this
//! crate via `faber = { package = "faber-rt-core", path = "../faber-rt-core" }`,
//! avoiding both heavy runtime dependencies and the package-name collision
//! between `runtime/rust` (`faber`) and the product CLI crate (`crates/faber`).

/// Zero-value marker trait implemented by generated Faber enums and carriers.
pub trait FaberZero {
    /// Return the default zero value for this carrier.
    fn faber_zero() -> Self;
}

/// Trap descriptor matching `runtime/rust`'s `faber::Trap` call surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trap(pub &'static str);

impl Trap {
    /// Out-of-bounds list index access (matches emitted `faber::Trap::ListaIndex`).
    #[allow(non_upper_case_globals)]
    pub const ListaIndex: Self = Self("list index out of range");
}

/// Checked option/trap helpers matching `runtime/rust`'s `faber::trap`.
pub mod trap {
    use super::Trap;

    /// Unwrap an `Option` or abort cleanly on trap.
    #[inline]
    pub fn some<T>(value: Option<T>, kind: Trap) -> T {
        if let Some(inner) = value {
            inner
        } else {
            abort_trap(kind)
        }
    }

    #[cold]
    fn abort_trap(kind: Trap) -> ! {
        eprintln!("faber runtime trap: {kind:?}");
        std::process::abort()
    }
}

/// Exact widening integer arithmetic helpers matching `runtime/rust`'s `faber::exact`.
pub mod exact {
    /// Exact addition on the `i128` carrier, aborting on `i128` overflow.
    #[inline]
    pub fn add(a: i128, b: i128) -> i128 {
        if let Some(sum) = a.checked_add(b) {
            sum
        } else {
            abort_overflow("exact::add")
        }
    }

    /// Exact subtraction on the `i128` carrier, aborting on `i128` overflow.
    #[inline]
    pub fn sub_wide(a: i128, b: i128) -> i128 {
        if let Some(diff) = a.checked_sub(b) {
            diff
        } else {
            abort_overflow("exact::sub_wide")
        }
    }

    /// Checked store from exact `i128` into a narrower integer carrier.
    #[inline]
    pub fn store<T: TryFrom<i128>>(value: i128, at: &str) -> T {
        if let Ok(converted) = T::try_from(value) {
            converted
        } else {
            abort_overflow(at)
        }
    }

    #[cold]
    fn abort_overflow(context: &str) -> ! {
        eprintln!("faber exact integer overflow at {context}");
        std::process::abort()
    }
}
