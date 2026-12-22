//! Typed zero values used to initialize spare slots of bounded carriers.
//!
//! Faber zero is deliberately separate from Rust's `Default`: generated
//! nominal types can define their own finite recursive value (including an
//! enum variant) without promising that `Default` is part of their host API.

/// A well-defined typed zero for Faber runtime storage.
///
/// `ListaN` calls this for ordinary spare slots. Its public Faber surface
/// exposes only the initialized prefix, so spare values are never readable
/// as language list elements; generated recursive carriers can leave an
/// unreachable suffix unmaterialized to break recursive zero construction.
pub trait FaberZero: Sized {
    /// Construct the type's Faber zero value.
    fn faber_zero() -> Self;
}

macro_rules! impl_numeric_zero {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl FaberZero for $ty {
                fn faber_zero() -> Self { 0 }
            }
        )+
    };
}

impl_numeric_zero!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

impl FaberZero for () {
    fn faber_zero() -> Self {}
}

impl FaberZero for bool {
    fn faber_zero() -> Self {
        false
    }
}

impl FaberZero for f32 {
    fn faber_zero() -> Self {
        0.0
    }
}

impl FaberZero for f64 {
    fn faber_zero() -> Self {
        0.0
    }
}

impl FaberZero for char {
    fn faber_zero() -> Self {
        '\0'
    }
}

impl FaberZero for String {
    fn faber_zero() -> Self {
        Self::new()
    }
}

impl<T> FaberZero for Vec<T> {
    fn faber_zero() -> Self {
        Self::new()
    }
}

impl<T> FaberZero for Option<T> {
    fn faber_zero() -> Self {
        None
    }
}

impl<T: ?Sized> FaberZero for std::marker::PhantomData<T> {
    fn faber_zero() -> Self {
        Self
    }
}

impl<T: FaberZero> FaberZero for Box<T> {
    fn faber_zero() -> Self {
        Box::new(T::faber_zero())
    }
}

impl<K, V, S> FaberZero for std::collections::HashMap<K, V, S>
where
    K: Eq + std::hash::Hash,
    S: std::hash::BuildHasher + Default,
{
    fn faber_zero() -> Self {
        Self::default()
    }
}

impl<T> FaberZero for std::collections::HashSet<T>
where
    T: Eq + std::hash::Hash,
{
    fn faber_zero() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> FaberZero for [T; N]
where
    T: FaberZero,
{
    fn faber_zero() -> Self {
        std::array::from_fn(|_| T::faber_zero())
    }
}

macro_rules! impl_tuple_zero {
    ($($ty:ident),+ $(,)?) => {
        impl<$($ty: FaberZero),+> FaberZero for ($($ty,)+) {
            fn faber_zero() -> Self {
                ($($ty::faber_zero(),)+)
            }
        }
    };
}

impl_tuple_zero!(A);
impl_tuple_zero!(A, B);
impl_tuple_zero!(A, B, C);
impl_tuple_zero!(A, B, C, D);
impl_tuple_zero!(A, B, C, D, E);
impl_tuple_zero!(A, B, C, D, E, F);
impl_tuple_zero!(A, B, C, D, E, F, G);
impl_tuple_zero!(A, B, C, D, E, F, G, H);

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

impl<K, V> FaberZero for std::collections::BTreeMap<K, V> {
    fn faber_zero() -> Self {
        Self::new()
    }
}

impl<T> FaberZero for std::collections::BTreeSet<T> {
    fn faber_zero() -> Self {
        Self::new()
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

/// A shared mutable carrier's zero is a fresh carrier around its contents' zero.
impl<T: FaberZero> FaberZero for std::rc::Rc<std::cell::RefCell<T>> {
    fn faber_zero() -> Self {
        Self::new(std::cell::RefCell::new(T::faber_zero()))
    }
}
