//! Faber `queue<T[,N]>` / `stack<T[,N]>` runtime carrier family.
//!
//! Unbounded carriers use a `VecDeque`; bounded carriers allocate exactly `N`
//! typed-zero slots and maintain a live circular window in that storage. The
//! queue and stack access disciplines share the same carrier and differ only
//! in which end `pop` removes.
//!
//! | Faber type | Rust carrier | Discipline | Capacity |
//! | --- | --- | --- | --- |
//! | `queue<T>` | [`Queue`] | FIFO | unbounded |
//! | `stack<T>` | [`Stack`] | LIFO | unbounded |
//! | `queue<T, N>` | [`QueueN`] | FIFO | bound `N` |
//! | `stack<T, N>` | [`StackN`] | LIFO | bound `N` |
//!
//! Bounded appends fail closed at capacity; pops from an empty carrier return
//! `None`. Spare cells are initialized to typed zero at construction and
//! restored on every pop or clear. Only the live window is readable or yielded
//! by iteration. Elementwise operations pair equal-length windows, preserve
//! the queue/stack kind, and retain the minimum operand capacity.

use std::collections::VecDeque;
use std::marker::PhantomData;

use crate::FaberZero;

/// Access discipline: the end of the live window a removal takes.
pub trait Disciplina {
    /// Whether removal takes the oldest element (the front) rather than newest.
    const A_FRONTE: bool;
}

/// FIFO discipline — `queue`.
pub struct Fifo;

/// LIFO discipline — `stack`.
pub struct Lifo;

impl Disciplina for Fifo {
    const A_FRONTE: bool = true;
}

impl Disciplina for Lifo {
    const A_FRONTE: bool = false;
}

/// Capacity posture: unbounded, or a type-level bound `N`.
pub trait Capacitas {
    /// The declared capacity, or `None` for the unbounded posture.
    #[must_use]
    fn limes() -> Option<usize>;
}

/// Unbounded capacity posture — bare `queue<T>` / `stack<T>`.
pub struct Infinita;

/// Bounded capacity posture — `queue<T, N>` / `stack<T, N>`.
pub struct Finita<const N: usize>;

impl Capacitas for Infinita {
    fn limes() -> Option<usize> {
        None
    }
}

impl<const N: usize> Capacitas for Finita<N> {
    fn limes() -> Option<usize> {
        Some(N)
    }
}

/// Recoverable overflow when a bounded append would exceed declared `N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueStackOverflow {
    /// Declared capacity `N`.
    pub capacity: usize,
    /// Attempted total length that did not fit.
    pub attempted: usize,
}

/// Elementwise law violation over a carrier pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueStackError {
    /// Same-length law: the operands' live windows differ in length.
    Longitudo {
        /// Left operand live-window length.
        left: usize,
        /// Right operand live-window length.
        right: usize,
    },
    /// Capacity law: the declared result capacity is not `min(N1, N2)`.
    Capacitas {
        /// `min(N1, N2)`, `None` when both operands are unbounded.
        expected: Option<usize>,
        /// Capacity the caller declared on the result carrier.
        declared: Option<usize>,
    },
}

/// `min(N1, N2)` with `None` read as unbounded (the widest posture).
fn min_capacitas(left: Option<usize>, right: Option<usize>) -> Option<usize> {
    match (left, right) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Map a live-window offset to a physical slot without overflowing `usize`.
fn ring_index(head: usize, offset: usize, capacity: usize) -> usize {
    let to_end = capacity - head;
    if offset >= to_end {
        offset - to_end
    } else {
        head + offset
    }
}

enum Storage<T> {
    Unbounded(VecDeque<T>),
    Bounded {
        slots: Vec<T>,
        head: usize,
        len: usize,
    },
}

/// Shared storage and live window behind the four public shapes.
pub struct Fenestra<T, D: Disciplina, C: Capacitas> {
    storage: Storage<T>,
    marker: PhantomData<(D, C)>,
}

impl<T, D: Disciplina, C: Capacitas> Fenestra<T, D, C> {
    fn from_values(values: impl IntoIterator<Item = T>) -> Self
    where
        T: FaberZero,
    {
        match C::limes() {
            None => Self {
                storage: Storage::Unbounded(values.into_iter().collect()),
                marker: PhantomData,
            },
            Some(capacity) => {
                let mut slots: Vec<T> = values.into_iter().collect();
                let len = slots.len();
                assert!(
                    len <= capacity,
                    "bounded queue/stack result exceeds capacity"
                );
                slots.extend(std::iter::repeat_with(T::faber_zero).take(capacity - len));
                Self {
                    storage: Storage::Bounded {
                        slots,
                        head: 0,
                        len,
                    },
                    marker: PhantomData,
                }
            }
        }
    }

    fn insertion_iter(&self) -> Iter<'_, T> {
        match &self.storage {
            Storage::Unbounded(items) => Iter::Deque(items.iter()),
            Storage::Bounded { slots, head, len } => Iter::Fixed {
                slots,
                head: *head,
                front: 0,
                back: *len,
                reverse: false,
            },
        }
    }

    /// Runtime live-window length, never declared capacity.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            Storage::Unbounded(items) => items.len(),
            Storage::Bounded { len, .. } => *len,
        }
    }

    /// `longitudo` — the live-window length as `i64`.
    ///
    /// # Panics
    ///
    /// Panics when the declared capacity permits a length above [`i64::MAX`].
    #[must_use]
    pub fn longitudo(&self) -> i64 {
        i64::try_from(self.len()).expect("queue/stack live length must fit in i64")
    }

    /// Whether the live window is empty.
    #[must_use]
    pub fn vacua(&self) -> bool {
        self.len() == 0
    }

    /// Rust empty predicate. Same as [`Self::vacua`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vacua()
    }

    /// Declared capacity of this posture, not the live-window length.
    #[must_use]
    pub fn capacitas(&self) -> Option<usize> {
        C::limes()
    }

    /// Read a live-window element. Positions at or past `len` return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len() {
            return None;
        }
        match &self.storage {
            Storage::Unbounded(items) => items.get(index),
            Storage::Bounded { slots, head, .. } => {
                Some(&slots[ring_index(*head, index, slots.len())])
            }
        }
    }

    /// Iterate the live window in access order (oldest first for a queue,
    /// newest first for a stack). Spare slots are never yielded.
    #[must_use]
    pub fn iter(&self) -> Iter<'_, T> {
        match &self.storage {
            Storage::Unbounded(items) if D::A_FRONTE => Iter::Deque(items.iter()),
            Storage::Unbounded(items) => Iter::DequeRev(items.iter().rev()),
            Storage::Bounded { slots, head, len } => Iter::Fixed {
                slots,
                head: *head,
                front: 0,
                back: *len,
                reverse: !D::A_FRONTE,
            },
        }
    }

    /// Elementwise combination of two live windows of the same kind.
    ///
    /// `R` is the declared result capacity and must be `min(C, C2)`; unequal
    /// live-window lengths and an incorrect result bound fail closed.
    ///
    /// # Errors
    ///
    /// Returns [`QueueStackError::Capacitas`] for an incorrect result bound or
    /// [`QueueStackError::Longitudo`] when the live windows differ in length.
    pub fn combina<U, C2, R, F>(
        &self,
        other: &Fenestra<T, D, C2>,
        f: F,
    ) -> Result<Fenestra<U, D, R>, QueueStackError>
    where
        U: FaberZero,
        C2: Capacitas,
        R: Capacitas,
        F: Fn(&T, &T) -> U,
    {
        let expected = min_capacitas(C::limes(), C2::limes());
        if R::limes() != expected {
            return Err(QueueStackError::Capacitas {
                expected,
                declared: R::limes(),
            });
        }
        if self.len() != other.len() {
            return Err(QueueStackError::Longitudo {
                left: self.len(),
                right: other.len(),
            });
        }
        Ok(Fenestra::<U, D, R>::from_values(
            self.insertion_iter()
                .zip(other.insertion_iter())
                .map(|(left, right)| f(left, right)),
        ))
    }

    /// Broadcast one scalar against the carrier: `carrier ⊗ scalar`.
    /// The receiver's kind and capacity are preserved.
    pub fn sparge<U, F>(&self, scalar: &T, f: F) -> Fenestra<U, D, C>
    where
        U: FaberZero,
        F: Fn(&T, &T) -> U,
    {
        Fenestra::from_values(self.insertion_iter().map(|value| f(value, scalar)))
    }

    /// Broadcast one scalar against the carrier from the left: `scalar ⊗ carrier`.
    /// The collection's kind and capacity are preserved.
    pub fn sparge_sinistra<U, F>(scalar: &T, collection: &Self, f: F) -> Fenestra<U, D, C>
    where
        U: FaberZero,
        F: Fn(&T, &T) -> U,
    {
        Fenestra::from_values(collection.insertion_iter().map(|value| f(scalar, value)))
    }

    /// Copy the live window into an unbounded `Vec<T>` in insertion order.
    #[must_use]
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.insertion_iter().cloned().collect()
    }

    /// Move the live window into an unbounded `Vec<T>` in insertion order.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        match self.storage {
            Storage::Unbounded(items) => items.into_iter().collect(),
            Storage::Bounded { slots, head, len } => {
                let capacity = slots.len();
                let mut slots: Vec<Option<T>> = slots.into_iter().map(Some).collect();
                (0..len)
                    .map(|index| {
                        slots[ring_index(head, index, capacity)]
                            .take()
                            .expect("each live bounded slot is taken once")
                    })
                    .collect()
            }
        }
    }
}

impl<T, D: Disciplina> Fenestra<T, D, Infinita> {
    /// Empty unbounded carrier.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            storage: Storage::Unbounded(VecDeque::new()),
            marker: PhantomData,
        }
    }

    /// Append one element. The unbounded posture has no capacity to exceed.
    pub fn appende(&mut self, value: T) {
        let Storage::Unbounded(items) = &mut self.storage else {
            unreachable!("unbounded queue/stack must use growable storage")
        };
        items.push_back(value);
    }

    /// Remove and return the element the discipline selects, or `None` when empty.
    pub fn pop(&mut self) -> Option<T> {
        let Storage::Unbounded(items) = &mut self.storage else {
            unreachable!("unbounded queue/stack must use growable storage")
        };
        if D::A_FRONTE {
            items.pop_front()
        } else {
            items.pop_back()
        }
    }

    /// Empty the unbounded live window.
    pub fn clear(&mut self) {
        let Storage::Unbounded(items) = &mut self.storage else {
            unreachable!("unbounded queue/stack must use growable storage")
        };
        items.clear();
    }
}

impl<T: FaberZero, D: Disciplina, const N: usize> Fenestra<T, D, Finita<N>> {
    /// Empty bounded carrier with all `N` spare slots initialized to typed zero.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            storage: Storage::Bounded {
                slots: std::iter::repeat_with(T::faber_zero).take(N).collect(),
                head: 0,
                len: 0,
            },
            marker: PhantomData,
        }
    }

    /// Append one element, failing closed at declared capacity `N`.
    ///
    /// # Errors
    ///
    /// Returns [`QueueStackOverflow`] when the live window is already `N` wide.
    pub fn appende(&mut self, value: T) -> Result<(), QueueStackOverflow> {
        let Storage::Bounded { slots, head, len } = &mut self.storage else {
            unreachable!("bounded queue/stack must use fixed storage")
        };
        if *len >= N {
            return Err(QueueStackOverflow {
                capacity: N,
                attempted: len.saturating_add(1),
            });
        }
        let at = ring_index(*head, *len, N);
        slots[at] = value;
        *len += 1;
        Ok(())
    }

    /// Construct from a `Vec<T>`, failing closed when it is longer than `N`.
    /// The oversized input is not truncated.
    ///
    /// # Errors
    ///
    /// Returns [`QueueStackOverflow`] when `values.len() > N`.
    pub fn try_from_vec(values: Vec<T>) -> Result<Self, QueueStackOverflow> {
        let attempted = values.len();
        if attempted > N {
            return Err(QueueStackOverflow {
                capacity: N,
                attempted,
            });
        }
        let mut slots = values;
        let len = slots.len();
        slots.extend(std::iter::repeat_with(T::faber_zero).take(N - len));
        Ok(Self {
            storage: Storage::Bounded {
                slots,
                head: 0,
                len,
            },
            marker: PhantomData,
        })
    }

    /// Remove and return the selected end, restoring the vacated slot to typed zero.
    pub fn pop(&mut self) -> Option<T> {
        let Storage::Bounded { slots, head, len } = &mut self.storage else {
            unreachable!("bounded queue/stack must use fixed storage")
        };
        if *len == 0 {
            return None;
        }
        let zero = T::faber_zero();
        let at = if D::A_FRONTE {
            *head
        } else {
            ring_index(*head, *len - 1, N)
        };
        let value = std::mem::replace(&mut slots[at], zero);
        *len -= 1;
        if D::A_FRONTE && *len > 0 {
            *head = (*head + 1) % N;
        } else if *len == 0 {
            *head = 0;
        }
        Some(value)
    }

    /// Empty the bounded live window, restoring each removed value to typed zero.
    pub fn clear(&mut self) {
        let Storage::Bounded { slots, head, len } = &mut self.storage else {
            unreachable!("bounded queue/stack must use fixed storage")
        };
        for offset in 0..*len {
            let at = ring_index(*head, offset, N);
            slots[at] = T::faber_zero();
        }
        *head = 0;
        *len = 0;
    }
}

impl<T> Fenestra<T, Fifo, Infinita> {
    /// `decapita` — remove the oldest element (FIFO).
    #[must_use]
    pub fn decapita(&mut self) -> Option<T> {
        self.pop()
    }
}

impl<T: FaberZero, const N: usize> Fenestra<T, Fifo, Finita<N>> {
    /// `decapita` — remove the oldest element (FIFO).
    #[must_use]
    pub fn decapita(&mut self) -> Option<T> {
        self.pop()
    }
}

impl<T> Fenestra<T, Lifo, Infinita> {
    /// `detrahe` — remove the newest element (LIFO).
    #[must_use]
    pub fn detrahe(&mut self) -> Option<T> {
        self.pop()
    }
}

impl<T: FaberZero, const N: usize> Fenestra<T, Lifo, Finita<N>> {
    /// `detrahe` — remove the newest element (LIFO).
    #[must_use]
    pub fn detrahe(&mut self) -> Option<T> {
        self.pop()
    }
}

impl<T, D: Disciplina> From<Vec<T>> for Fenestra<T, D, Infinita> {
    fn from(values: Vec<T>) -> Self {
        Self {
            storage: Storage::Unbounded(values.into_iter().collect()),
            marker: PhantomData,
        }
    }
}

impl<T: Clone, D: Disciplina, C: Capacitas> Clone for Fenestra<T, D, C> {
    fn clone(&self) -> Self {
        let storage = match &self.storage {
            Storage::Unbounded(items) => Storage::Unbounded(items.clone()),
            Storage::Bounded { slots, head, len } => Storage::Bounded {
                slots: slots.clone(),
                head: *head,
                len: *len,
            },
        };
        Self {
            storage,
            marker: PhantomData,
        }
    }
}

impl<T: PartialEq, D: Disciplina, C: Capacitas> PartialEq for Fenestra<T, D, C> {
    fn eq(&self, other: &Self) -> bool {
        self.insertion_iter().eq(other.insertion_iter())
    }
}

impl<T: Eq, D: Disciplina, C: Capacitas> Eq for Fenestra<T, D, C> {}

impl<T, D: Disciplina> Default for Fenestra<T, D, Infinita> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: FaberZero, D: Disciplina, const N: usize> Default for Fenestra<T, D, Finita<N>> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: std::fmt::Debug, D: Disciplina, C: Capacitas> std::fmt::Debug for Fenestra<T, D, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fenestra")
            .field("disciplina", &if D::A_FRONTE { "fifo" } else { "lifo" })
            .field("capacitas", &C::limes())
            .field("len", &self.len())
            .field("items", &self.insertion_iter().collect::<Vec<_>>())
            .finish()
    }
}

impl<'a, T, D: Disciplina, C: Capacitas> IntoIterator for &'a Fenestra<T, D, C> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Borrowed iterator over a live window.
pub enum Iter<'a, T> {
    /// FIFO order for unbounded storage.
    Deque(std::collections::vec_deque::Iter<'a, T>),
    /// LIFO order for unbounded storage.
    DequeRev(std::iter::Rev<std::collections::vec_deque::Iter<'a, T>>),
    /// A typed-zero fixed ring; only its live positions are yielded.
    Fixed {
        slots: &'a [T],
        head: usize,
        front: usize,
        back: usize,
        reverse: bool,
    },
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Deque(inner) => inner.next(),
            Self::DequeRev(inner) => inner.next(),
            Self::Fixed {
                slots,
                head,
                front,
                back,
                reverse,
            } => {
                if *front >= *back {
                    return None;
                }
                let position = if *reverse {
                    *back -= 1;
                    *back
                } else {
                    let position = *front;
                    *front += 1;
                    position
                };
                Some(&slots[ring_index(*head, position, slots.len())])
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = match self {
            Self::Deque(inner) => inner.len(),
            Self::DequeRev(inner) => inner.len(),
            Self::Fixed { front, back, .. } => back - front,
        };
        (len, Some(len))
    }
}

impl<T> ExactSizeIterator for Iter<'_, T> {}

/// Unbounded FIFO carrier — Faber `queue<T>`.
pub type Queue<T> = Fenestra<T, Fifo, Infinita>;

/// Unbounded LIFO carrier — Faber `stack<T>`.
pub type Stack<T> = Fenestra<T, Lifo, Infinita>;

/// Bounded FIFO carrier — Faber `queue<T, N>`.
pub type QueueN<T, const N: usize> = Fenestra<T, Fifo, Finita<N>>;

/// Bounded LIFO carrier — Faber `stack<T, N>`.
pub type StackN<T, const N: usize> = Fenestra<T, Lifo, Finita<N>>;

#[cfg(test)]
#[path = "queue_stack_test.rs"]
mod tests;
