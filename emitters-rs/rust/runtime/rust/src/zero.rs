//! Typed zero values for `faber-rt-rust` carriers (re-exporting the core trait from `faber-rt-rust-base`).

pub use faber_rt_rust_base::zero::FaberZero;

impl<T: crate::intervallum::IntervallumNumeric> FaberZero for crate::Intervallum<T> {
    fn faber_zero() -> Self {
        Self {
            initium: T::zero(),
            finis: T::zero(),
            kind: crate::IntervallumKind::Exclusive,
            gradus: T::one(),
        }
    }
}

impl<T> FaberZero for crate::Queue<T> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<T> FaberZero for crate::Stack<T> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<T: FaberZero, const N: usize> FaberZero for crate::QueueN<T, N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<T: FaberZero, const N: usize> FaberZero for crate::StackN<T, N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl FaberZero for crate::Ascii {
    fn faber_zero() -> Self {
        Self::new("")
    }
}

impl FaberZero for crate::Magnus {
    fn faber_zero() -> Self {
        Self::zero()
    }
}

impl FaberZero for crate::Instans {
    fn faber_zero() -> Self {
        Self::from_epoch_seconds(0, crate::InstansPraecisio::Secunda)
    }
}

impl FaberZero for crate::Valor {
    fn faber_zero() -> Self {
        Self::Nihil
    }
}

impl FaberZero for crate::Json {
    fn faber_zero() -> Self {
        Self::parse("{}").expect("the empty JSON object is valid")
    }
}

impl<T: FaberZero> FaberZero for crate::Tensor<T> {
    fn faber_zero() -> Self {
        Self::from_contiguous(vec![T::faber_zero()], Vec::new())
    }
}

impl<const N: usize> FaberZero for crate::AsciiN<N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<const N: usize> FaberZero for crate::TextusN<N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<const N: usize> FaberZero for crate::OctetiN<N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

#[cfg(feature = "regex")]
impl FaberZero for crate::Regex {
    fn faber_zero() -> Self {
        Self::new("").expect("the empty regex is valid")
    }
}

#[cfg(test)]
#[path = "zero_test.rs"]
mod zero_test;
