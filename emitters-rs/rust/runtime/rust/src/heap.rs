//! Priority-queue storage for generated Rust. Insertion and removal maintain a binary heap;
//! peeking and reading the live count do not modify it.

use std::marker::PhantomData;

use crate::queue_stack::{Capacitas, Finita, Infinita, QueueStackOverflow};

/// A priority queue. `DESC = false` puts the smallest element first.
pub struct Heap<T, const DESC: bool, C = Infinita> {
    values: Vec<T>,
    capacity: PhantomData<C>,
}

/// A priority queue with a static maximum live count.
pub type HeapN<T, const N: usize, const DESC: bool> = Heap<T, DESC, Finita<N>>;

impl<T: std::fmt::Debug, const DESC: bool, C> std::fmt::Debug for Heap<T, DESC, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Heap")
            .field("values", &self.values)
            .finish()
    }
}

impl<T, const DESC: bool, C> crate::FaberZero for Heap<T, DESC, C> {
    fn faber_zero() -> Self {
        Self::empty()
    }
}

impl<T: Clone, const DESC: bool, C> Clone for Heap<T, DESC, C> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            capacity: PhantomData,
        }
    }
}

impl<T, const DESC: bool, C> Default for Heap<T, DESC, C> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T, const DESC: bool, C> Heap<T, DESC, C> {
    /// Construct an empty heap without allocating storage for unused slots.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            values: Vec::new(),
            capacity: PhantomData,
        }
    }

    /// Number of live elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there are no live elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Borrow the next element without removing it.
    #[must_use]
    pub fn peek(&self) -> Option<&T> {
        self.values.first()
    }
}

impl<T: PartialOrd, const DESC: bool> Heap<T, DESC> {
    /// Insert an element into an unbounded heap.
    pub fn push(&mut self, value: T) {
        self.insert(value);
    }
}

impl<T: PartialOrd, const DESC: bool, C: Capacitas> Heap<T, DESC, C> {
    /// Insert an element, leaving the heap unchanged on bounded overflow.
    ///
    /// # Errors
    /// Returns [`QueueStackOverflow`] when there is no room for the new element.
    pub fn try_push(&mut self, value: T) -> Result<(), QueueStackOverflow> {
        let len = self.len();
        if let Some(capacity) = C::limes()
            && len >= capacity
        {
            return Err(QueueStackOverflow {
                capacity,
                attempted: len.saturating_add(1),
            });
        }
        self.insert(value);
        Ok(())
    }
}

impl<T: PartialOrd, const DESC: bool, C> Heap<T, DESC, C> {
    fn precedes(left: &T, right: &T) -> bool {
        if DESC { left > right } else { left < right }
    }

    fn insert(&mut self, value: T) {
        let mut child = self.len();
        self.values.push(value);
        while child > 0 {
            let parent = (child - 1) / 2;
            if !Self::precedes(&self.values[child], &self.values[parent]) {
                break;
            }
            self.values.swap(child, parent);
            child = parent;
        }
    }

    /// Remove the priority element, or return `None` if empty.
    pub fn pop(&mut self) -> Option<T> {
        if self.is_empty() {
            return None;
        }
        let first = self.values.swap_remove(0);
        let mut parent = 0;
        while parent < self.len() / 2 {
            let left = 2 * parent + 1;
            let right = left + 1;
            let child =
                if right < self.len() && Self::precedes(&self.values[right], &self.values[left]) {
                    right
                } else {
                    left
                };
            if !Self::precedes(&self.values[child], &self.values[parent]) {
                break;
            }
            self.values.swap(child, parent);
            parent = child;
        }
        Some(first)
    }
}

#[cfg(test)]
#[path = "heap_test.rs"]
mod tests;
