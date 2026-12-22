//! Faber `lista<T, magnitudo N>` runtime carrier: length plus `N` typed slots.
//!
//! Every spare slot produced by the ordinary constructors contains a real
//! [`FaberZero`] value. Only `0..len` is readable through the language carrier;
//! spare values are never readable as list elements. Generated recursive
//! carriers may use [`ListaN::empty_uninitialized`] so an unreachable spare
//! suffix cannot recurse forever while constructing a cyclic zero.
//!
//! Bare `lista<T>` remains the unbounded `Vec<T>` carrier. `ListaN<T, N>` is a
//! distinct bounded type; its `len` is always in `0..=N`, and an append past
//! `N` returns [`ListaNOverflow`] without changing the initialized prefix.

use crate::FaberZero;

/// Recoverable overflow when a bounded list operation would exceed `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListaNOverflow {
    /// Declared capacity `N`.
    pub capacity: usize,
    /// Attempted total length that did not fit.
    pub attempted: usize,
}

/// Bounded `lista<T, magnitudo N>` with a readable prefix and typed-zero spare values.
///
/// Ordinary constructors materialize a full typed-zero spare suffix. The
/// generated recursive carrier escape hatch may leave that suffix
/// unmaterialized; it remains inaccessible, and append initializes its live
/// value before exposing it.
pub struct ListaN<T, const N: usize> {
    /// Initialized live prefix, followed logically by `spare` typed-zero values.
    /// Keeping the windows separate lets construction avoid manufacturing then
    /// discarding zeros for values that are already live.
    live: Vec<T>,
    spare: Vec<T>,
}

impl<T: FaberZero, const N: usize> ListaN<T, N> {
    /// Construct an empty bounded list with every spare slot set to typed zero.
    #[must_use]
    pub fn empty() -> Self {
        Self::empty_with(T::faber_zero)
    }

    /// Construct from an unbounded `Vec<T>`, failing closed when `len > N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn new(values: Vec<T>) -> Result<Self, ListaNOverflow> {
        Self::try_from_vec(values)
    }

    /// Construct from an unbounded `Vec<T>`, failing closed when `len > N`.
    /// The live prefix is moved directly; the zero factory is called only for
    /// the spare suffix.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_vec(values: Vec<T>) -> Result<Self, ListaNOverflow> {
        Self::try_from_vec_with(values, T::faber_zero)
    }
}

impl<T, const N: usize> ListaN<T, N> {
    /// Construct an empty bounded list using the supplied typed-zero factory.
    /// This is used by generated storage for shape-carrying element types.
    #[must_use]
    pub fn empty_with(mut zero: impl FnMut() -> T) -> Self {
        Self {
            live: Vec::with_capacity(N),
            spare: std::iter::repeat_with(&mut zero).take(N).collect(),
        }
    }

    /// Construct an empty recursive carrier without eagerly constructing
    /// unreachable spare values. Only live elements are observable; an append
    /// initializes its value before adding it to the live prefix. This avoids
    /// infinite zero recursion for types such as `Node { children: ListaN<Node> }`.
    #[must_use]
    pub fn empty_uninitialized() -> Self {
        Self {
            live: Vec::with_capacity(N),
            spare: Vec::with_capacity(N),
        }
    }

    /// Construct from values and call `zero` only for the spare suffix.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_vec_with(
        mut values: Vec<T>,
        mut zero: impl FnMut() -> T,
    ) -> Result<Self, ListaNOverflow> {
        let attempted = values.len();
        if attempted > N {
            return Err(ListaNOverflow {
                capacity: N,
                attempted,
            });
        }
        values.reserve(N - attempted);
        let spare = std::iter::repeat_with(&mut zero)
            .take(N - attempted)
            .collect();
        Ok(Self {
            live: values,
            spare,
        })
    }
}

impl<T, const N: usize> ListaN<T, N> {
    /// Append one element. Returns a recoverable error when `len == N` and
    /// leaves the initialized prefix unchanged.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn appende(&mut self, value: T) -> Result<(), ListaNOverflow> {
        if self.live.len() >= N {
            return Err(ListaNOverflow {
                capacity: N,
                attempted: self.live.len().saturating_add(1),
            });
        }

        // Discard an existing spare zero if there is one. Recursive carriers
        // may have no eagerly materialized spare values.
        self.spare.pop();
        self.live.push(value);
        Ok(())
    }

    /// Remove the last initialized element and restore its slot to typed zero.
    #[must_use]
    pub fn pop(&mut self) -> Option<T>
    where
        T: FaberZero,
    {
        let value = self.live.pop()?;
        self.spare.push(T::faber_zero());
        Some(value)
    }

    /// Remove an initialized element by index and restore the vacated slot to typed zero.
    #[must_use]
    pub fn remove(&mut self, index: usize) -> Option<T>
    where
        T: FaberZero,
    {
        if index >= self.live.len() {
            return None;
        }

        let value = self.live.remove(index);
        self.spare.push(T::faber_zero());
        Some(value)
    }

    /// Remove and return the first initialized element.
    #[must_use]
    pub fn remove_first(&mut self) -> Option<T>
    where
        T: FaberZero,
    {
        self.remove(0)
    }

    /// Remove and return the last initialized element.
    #[must_use]
    pub fn remove_last(&mut self) -> Option<T>
    where
        T: FaberZero,
    {
        self.pop()
    }

    /// Empty the live prefix, restoring every slot to typed zero.
    pub fn clear(&mut self)
    where
        T: FaberZero,
    {
        for value in self.live.drain(..) {
            drop(value);
            self.spare.push(T::faber_zero());
        }
    }

    /// Runtime length, never capacity.
    #[must_use]
    pub fn len(&self) -> usize {
        self.live.len()
    }

    /// `longitudo` — the runtime length as `i64`.
    ///
    /// # Panics
    ///
    /// Panics when the declared capacity permits a length above [`i64::MAX`].
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        i64::try_from(self.live.len()).expect("list length must fit in i64")
    }

    /// Whether the initialized prefix is empty.
    #[must_use]
    pub fn vacua(&self) -> bool {
        self.live.is_empty()
    }

    /// Rust empty predicate. Same as [`Self::vacua`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vacua()
    }

    /// Read an initialized element. Spare slots return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.as_slice().get(index)
    }

    /// Mutably borrow an initialized element. Spare slots return `None`.
    #[must_use]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.as_mut_slice().get_mut(index)
    }

    /// Read the initialized prefix. Spare slots are never represented as a
    /// slice of `T`.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.live
    }

    /// Mutably borrow only the initialized prefix; spare slots remain inaccessible.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.live
    }

    /// Iterate over the initialized prefix only.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    /// Iterate mutably over the initialized prefix only. Spare slots remain inaccessible.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    /// Bounded → unbounded: copy the initialized prefix into an unbounded
    /// `Vec<T>` (the bare `lista<T>` carrier).
    #[must_use]
    pub fn to_lista(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.as_slice().to_vec()
    }

    /// Alias for [`Self::to_lista`] using the Rust carrier name.
    #[must_use]
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.to_lista()
    }

    /// Move the initialized prefix into an unbounded `Vec<T>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        let Self { live, .. } = self;
        live
    }
}

impl<T: FaberZero, const N: usize> Default for ListaN<T, N> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: FaberZero, const N: usize> FaberZero for ListaN<T, N> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<T: Clone, const N: usize> Clone for ListaN<T, N> {
    fn clone(&self) -> Self {
        let mut live = self.live.clone();
        live.reserve(N - live.len());
        let mut spare = self.spare.clone();
        spare.reserve(N - spare.len());
        Self { live, spare }
    }
}

impl<T: PartialEq, const N: usize> PartialEq for ListaN<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const N: usize> Eq for ListaN<T, N> {}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for ListaN<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListaN")
            .field("n", &N)
            .field("len", &self.live.len())
            .field("items", &self.as_slice())
            .finish()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a ListaN<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T, const N: usize> AsRef<[T]> for ListaN<T, N> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> std::ops::Deref for ListaN<T, N> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T, const N: usize> From<ListaN<T, N>> for Vec<T> {
    fn from(value: ListaN<T, N>) -> Self {
        value.into_vec()
    }
}

impl<T: Clone + FaberZero, const N: usize> From<&ListaN<T, N>> for Vec<T> {
    fn from(value: &ListaN<T, N>) -> Self {
        value.to_vec()
    }
}

impl<T: FaberZero, const N: usize> TryFrom<Vec<T>> for ListaN<T, N> {
    type Error = ListaNOverflow;

    fn try_from(value: Vec<T>) -> Result<Self, Self::Error> {
        Self::try_from_vec(value)
    }
}

impl<T: Clone + FaberZero, const N: usize> TryFrom<&[T]> for ListaN<T, N> {
    type Error = ListaNOverflow;

    fn try_from(value: &[T]) -> Result<Self, Self::Error> {
        Self::try_from_lista(value)
    }
}

impl<T: Clone + FaberZero, const N: usize> TryFrom<&Vec<T>> for ListaN<T, N> {
    type Error = ListaNOverflow;

    fn try_from(value: &Vec<T>) -> Result<Self, Self::Error> {
        Self::try_from_lista(value)
    }
}

impl<T: Clone + FaberZero, const N: usize> ListaN<T, N> {
    /// Unbounded → bounded: copy a `lista<T>` prefix and fail closed when
    /// `len > N`.
    /// # Errors
    /// Returns an error when the requested operation cannot be completed.
    pub fn try_from_lista(values: &[T]) -> Result<Self, ListaNOverflow> {
        let attempted = values.len();
        if attempted > N {
            return Err(ListaNOverflow {
                capacity: N,
                attempted,
            });
        }

        Self::try_from_vec(values.to_vec())
    }

    /// Append one element, reporting the stable overflow text instead of the
    /// structured [`ListaNOverflow`]: the generated code traps this
    /// `Result<_, &'static str>` through [`crate::trap::ok_static`], which
    /// prints the `Err` text itself rather than the carrier error's `Debug`.
    ///
    /// # Errors
    /// Returns [`PUSH_PAST_CAPACITY`] when the list is at capacity; the list
    /// is unchanged.
    pub fn push(&mut self, value: T) -> Result<(), &'static str> {
        self.appende(value).map_err(|_| PUSH_PAST_CAPACITY)
    }
}

/// Message for a push past the capacity of a bounded list: the runner's own
/// wording for a bounded collection push.
pub const PUSH_PAST_CAPACITY: &str = "bounded collection push at capacity";

#[cfg(test)]
#[path = "lista_bounded_test.rs"]
mod tests;

#[cfg(test)]
#[path = "lista_bounded_recursive_test.rs"]
mod recursive_tests;
